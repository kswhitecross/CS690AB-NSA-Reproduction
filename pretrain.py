"""Pretrain an NSA or full-attention model with HuggingFace Trainer.

Stage 1 (from-scratch): pass `--model-config` to specify architecture + tokenizer.

    python pretrain.py --model-config    model_configs/full_attention_366m.yaml \\
                       --pretrain-config pretrain_configs/stage1_4k.yaml \\
                       --run-name        fa-baseline

Stage 2 (continued training): omit `--model-config`. Architecture and tokenizer
are loaded from the Stage 1 checkpoint dir resolved by `init_from`. Stage 2's
YAML supplies `rope_parameters_override` and `context_length` which are passed
as `from_pretrained(...)` kwargs so the saved Stage 2 config advertises them.

    python pretrain.py --pretrain-config pretrain_configs/stage2_16k.yaml \\
                       --run-name        fa-baseline

CLI semantics:
    --init-from   PATH   weight-only init from a checkpoint dir.
                         Optimizer/scheduler/RNG start fresh. Stage 2 default.
    --resume-from PATH   continue an interrupted same-stage run from `PATH`.
                         Trainer restores model + optimizer + scheduler + RNG.

`--init-from` and `--resume-from` are mutually exclusive. Stage 2's YAML
includes a default `init_from: .../checkpoints/stage1/{run_name}` which
resolves automatically — pass `--init-from` explicitly only to override.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from data import PackedSeqCollator, build_dataset
from nsa.training import apply_liger, install_fused_linear_cross_entropy


# ----------------------------------------------------------------------------
# Trainer customizations
# ----------------------------------------------------------------------------

_DEFAULT_DIAGNOSTICS: dict[str, Any] = {
    "metrics_jsonl": True,
    "print_metrics_json": True,
    "fail_on_nonfinite_loss": True,
    "fail_on_nonfinite_grad_norm": True,
    "grad_norm_warn_threshold": None,
    "grad_norm_fail_threshold": None,
    "grad_norm_top_k": 20,
}


def _json_safe(value: Any) -> Any:
    """Convert Trainer metrics to strict-JSON values.

    JSON's non-standard NaN/Infinity spellings are annoying to parse reliably
    across tools, so nonfinite floats are emitted as strings.
    """
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return value.detach().cpu().tolist()
        value = value.detach().item()
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "nan"
        return "inf" if value > 0 else "-inf"
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"expected scalar tensor metric, got shape {tuple(value.shape)}")
        value = value.detach().item()
    return float(value)


class NSAPretrainTrainer(Trainer):
    """Trainer shim for NSA pretraining hot-path controls."""

    def __init__(self, *args: Any, diagnostics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.diagnostics = dict(_DEFAULT_DIAGNOSTICS)
        if diagnostics:
            self.diagnostics.update(diagnostics)
        self._metrics_jsonl_path = Path(self.args.output_dir) / "metrics.jsonl"
        self._diagnostics_jsonl_path = Path(self.args.output_dir) / "diagnostics.jsonl"
        self._last_preclip_top_grad_norms: list[dict[str, Any]] = []

    def _track_num_input_tokens(self, inputs: dict[str, Any]) -> None:
        if self.args.include_num_input_tokens_seen == "no":
            return
        if (
            self.args.include_num_input_tokens_seen == "all"
            and self.accelerator.num_processes == 1
        ):
            main_input_name = getattr(self.model, "main_input_name", None)
            if main_input_name is None:
                raise ValueError(
                    "Cannot track input tokens: model has no main_input_name."
                )
            self.state.num_input_tokens_seen += inputs[main_input_name].numel()
            return
        super()._track_num_input_tokens(inputs)

    def _get_grad_norm(self, model: Any, grad_norm: Any | None = None) -> Any | None:
        # Stock Trainer computes an unclipped norm for logging even when
        # clipping is disabled; this makes max_grad_norm=0 a true fast path.
        if grad_norm is None and self.args.max_grad_norm <= 0:
            return None
        grad_norm = super()._get_grad_norm(model, grad_norm=grad_norm)
        grad_norm_float = _as_float(grad_norm)
        if grad_norm_float is None:
            return grad_norm

        step = self.state.global_step + 1
        if (
            self.diagnostics["fail_on_nonfinite_grad_norm"]
            and not math.isfinite(grad_norm_float)
        ):
            detail = self._top_gradient_norms(model)
            self._write_diagnostic_event(
                "nonfinite_grad_norm",
                {"step": step, "grad_norm": grad_norm_float, "top_grad_norms": detail},
            )
            raise FloatingPointError(
                f"nonfinite grad_norm at optimizer step {step}: {grad_norm_float}; "
                f"top gradients: {detail}"
            )

        fail_threshold = self.diagnostics["grad_norm_fail_threshold"]
        if fail_threshold is not None and grad_norm_float >= float(fail_threshold):
            detail = self._top_gradient_norms(model)
            self._write_diagnostic_event(
                "grad_norm_threshold",
                {
                    "step": step,
                    "grad_norm": grad_norm_float,
                    "threshold": float(fail_threshold),
                    "top_grad_norms": detail,
                },
            )
            raise FloatingPointError(
                f"grad_norm {grad_norm_float:.6g} exceeded threshold "
                f"{float(fail_threshold):.6g} at optimizer step {step}; "
                f"top gradients: {detail}"
            )

        warn_threshold = self.diagnostics["grad_norm_warn_threshold"]
        if warn_threshold is not None and grad_norm_float >= float(warn_threshold):
            self._write_diagnostic_event(
                "grad_norm_warning",
                {
                    "step": step,
                    "grad_norm": grad_norm_float,
                    "threshold": float(warn_threshold),
                    "top_grad_norms": self._top_gradient_norms(model),
                },
            )
        return grad_norm

    def _clip_grad_norm(self, model: Any) -> Any:
        self._last_preclip_top_grad_norms = self._collect_top_gradient_norms(model)
        return super()._clip_grad_norm(model)

    def training_step(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor | Any],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        if self.diagnostics["fail_on_nonfinite_loss"] and not torch.isfinite(loss).all():
            loss_value = _json_safe(loss)
            self._write_diagnostic_event(
                "nonfinite_loss",
                {"step": self.state.global_step + 1, "loss": loss_value},
            )
            raise FloatingPointError(
                f"nonfinite training loss before optimizer step "
                f"{self.state.global_step + 1}: {loss_value}"
            )
        return loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        super().log(logs, start_time=start_time)
        if not self.is_world_process_zero():
            return
        if not self.diagnostics["metrics_jsonl"] and not self.diagnostics["print_metrics_json"]:
            return
        now = time.time()
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "wall_time": now,
            **self.state.log_history[-1],
        }
        record.update(self._progress_metrics(record, now=now, start_time=start_time))
        record = _json_safe(record)
        encoded = json.dumps(record, sort_keys=True, allow_nan=False)
        if self.diagnostics["metrics_jsonl"]:
            self._metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self._metrics_jsonl_path.open("a") as f:
                f.write(encoded + "\n")
        if self.diagnostics["print_metrics_json"]:
            progress = self._format_progress_line(record)
            if progress is not None:
                print(progress, flush=True)
            print(f"METRICS_JSON\t{encoded}", flush=True)

    def _write_diagnostic_event(self, event: str, payload: dict[str, Any]) -> None:
        if not self.is_world_process_zero():
            return
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "wall_time": time.time(),
            "event": event,
            **payload,
        }
        encoded = json.dumps(_json_safe(record), sort_keys=True, allow_nan=False)
        self._diagnostics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self._diagnostics_jsonl_path.open("a") as f:
            f.write(encoded + "\n")
        print(f"DIAGNOSTIC_JSON\t{encoded}", flush=True)

    def _top_gradient_norms(self, model: Any) -> list[dict[str, Any]]:
        if self._last_preclip_top_grad_norms:
            return self._last_preclip_top_grad_norms
        return self._collect_top_gradient_norms(model)

    def _collect_top_gradient_norms(self, model: Any) -> list[dict[str, Any]]:
        top_k = int(self.diagnostics["grad_norm_top_k"])
        if top_k <= 0:
            return []
        rows: list[tuple[float, float, str, tuple[int, ...]]] = []
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            norm = torch.linalg.vector_norm(grad.float()).item()
            norm = float(norm)
            sort_norm = norm if math.isfinite(norm) else float("inf")
            rows.append((sort_norm, norm, name, tuple(param.shape)))
        rows.sort(key=lambda row: row[0], reverse=True)
        return [
            {"name": name, "grad_norm": norm, "shape": shape}
            for _, norm, name, shape in rows[:top_k]
        ]

    def _progress_metrics(
        self,
        record: dict[str, Any],
        *,
        now: float,
        start_time: float | None,
    ) -> dict[str, Any]:
        step = int(record["step"])
        max_steps = int(self.args.max_steps)
        out: dict[str, Any] = {
            "max_steps": max_steps,
            "steps_remaining": max(max_steps - step, 0),
        }
        if max_steps > 0:
            out["progress_pct"] = 100.0 * step / max_steps
        elapsed = record.get("train_runtime")
        if elapsed is None and start_time is not None:
            elapsed = now - start_time
        if elapsed is None:
            return out
        elapsed = float(elapsed)
        out["elapsed_seconds"] = elapsed
        if step <= 0:
            return out
        seconds_per_step = elapsed / step
        eta_seconds = seconds_per_step * out["steps_remaining"]
        out["seconds_per_step"] = seconds_per_step
        out["eta_seconds"] = eta_seconds
        out["eta_finish_time"] = datetime.fromtimestamp(now + eta_seconds, UTC).isoformat()
        return out

    def _format_progress_line(self, record: dict[str, Any]) -> str | None:
        required = ("step", "max_steps", "progress_pct", "elapsed_seconds", "eta_seconds")
        if any(k not in record for k in required):
            return None
        return (
            "PROGRESS\t"
            f"step={int(record['step'])}/{int(record['max_steps'])} "
            f"pct={float(record['progress_pct']):.2f}% "
            f"elapsed={_format_duration(float(record['elapsed_seconds']))} "
            f"remaining={_format_duration(float(record['eta_seconds']))} "
            f"eta={record.get('eta_finish_time')} "
            f"loss={record.get('loss')} "
            f"grad_norm={record.get('grad_norm')} "
            f"tok_s={record.get('train_tokens_per_second')}"
        )


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86_400)
    hours, rem = divmod(rem, 3_600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d{hours:02d}h{minutes:02d}m{secs:02d}s"
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


# ----------------------------------------------------------------------------
# CLI + YAML loading
# ----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-config", type=Path, default=None,
                   help="model_configs/<name>.yaml. Required for from-scratch "
                        "(Stage 1) runs; omit for Stage 2 / resumes which load "
                        "architecture + tokenizer from the checkpoint dir.")
    p.add_argument("--pretrain-config", type=Path, required=True,
                   help="pretrain_configs/<name>.yaml")
    p.add_argument("--run-name", type=str, default=None,
                   help="Identifier used as the {run_name} placeholder in the "
                        "pretrain YAML's output_dir, run_name, and init_from "
                        "fields. Defaults to the model-config stem when "
                        "--model-config is given. Stage 2 must be run with the "
                        "same --run-name as the Stage 1 it loads weights from.")
    p.add_argument("--init-from", type=Path, default=None,
                   help="Weight-only init from a checkpoint dir (Stage 2 default).")
    p.add_argument("--resume-from", type=Path, default=None,
                   help="Resume an interrupted same-stage Trainer run.")
    p.epilog = (
        "Any extra --field_name VALUE (or --field_name=VALUE) flags whose "
        "name matches a `transformers.TrainingArguments` dataclass field "
        "override that field on top of the pretrain YAML's `training_args` "
        "block. VALUE is parsed as YAML so scalar types are preserved. "
        "Bare --field_name with no following value is treated as `true`. "
        "Examples: --per_device_train_batch_size 1 "
        "--gradient_accumulation_steps 128 --gradient_checkpointing true. "
        "Top-level flags use kebab-case (--run-name); TrainingArguments "
        "overrides use snake_case (--per_device_train_batch_size) — that's "
        "how we tell them apart."
    )
    args, unknown = p.parse_known_args()
    if args.init_from is not None and args.resume_from is not None:
        p.error("--init-from and --resume-from are mutually exclusive")
    args.training_arg_overrides = _parse_training_arg_overrides(unknown)
    return args


def _parse_training_arg_overrides(unknown: list[str]) -> dict[str, Any]:
    """Parse `--field VALUE` / `--field=VALUE` pairs from the leftovers of
    `parse_known_args()` into a dict suitable for splicing into the YAML's
    `training_args` block.

    Validates each field name against `TrainingArguments`'s dataclass fields
    so a typo errors out here, with a clear message, instead of much later
    inside `TrainingArguments(**...)`. Values are parsed as YAML scalars so
    `--per_device_train_batch_size 1` becomes `int(1)`, not `str("1")`.
    Bare `--field` (no `=`, no following non-flag token) is treated as
    `true` to match argparse store-true semantics, which matters for boolean
    fields like `--gradient_checkpointing`.
    """
    valid_fields = {f.name for f in fields(TrainingArguments)}
    out: dict[str, Any] = {}
    i = 0
    while i < len(unknown):
        tok = unknown[i]
        if not tok.startswith("--"):
            raise ValueError(
                f"Unrecognized positional argument {tok!r}; "
                "expected --field VALUE or --field=VALUE"
            )
        body = tok[2:]
        if "=" in body:
            key, _, raw = body.partition("=")
        else:
            key = body
            # Look-ahead: next token is the value unless it's another flag.
            if i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
                raw = unknown[i + 1]
                i += 1
            else:
                raw = "true"
        if key not in valid_fields:
            raise ValueError(
                f"Unknown TrainingArguments field --{key}. Top-level args "
                f"(model-config, pretrain-config, run-name, init-from, "
                f"resume-from) use kebab-case; TrainingArguments overrides "
                f"use snake_case (the same names as in the YAML)."
            )
        parsed = yaml.safe_load(raw)
        # YAML 1.1 (pyyaml's default) doesn't recognize `5e-4` as a float —
        # it needs the dot (`5.0e-4`) to match the YAML 1.1 float regex. CLI
        # users will reasonably type `--learning_rate 5e-4`; try float() as a
        # fallback when YAML hands back a string that looks numeric.
        if isinstance(parsed, str):
            try:
                parsed = float(parsed)
            except ValueError:
                pass
        out[key] = parsed
        i += 1
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def _expand(value: Any, **placeholders: str) -> Any:
    """Recursively run str.format(**placeholders) on every string in the structure."""
    if isinstance(value, str):
        return value.format(**placeholders)
    if isinstance(value, list):
        return [_expand(v, **placeholders) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v, **placeholders) for k, v in value.items()}
    return value


# ----------------------------------------------------------------------------
# wandb setup
# ----------------------------------------------------------------------------

def setup_wandb_env(pretrain_cfg: dict[str, Any], output_dir: Path, resume: bool) -> None:
    """Configure wandb via env vars and persist the run id under output_dir.

    Run-id persistence is what makes `--resume-from` continue the same wandb
    run instead of forking a new one. Fresh starts mint a new id; same-stage
    resumes require the previously-written id to still be on disk.
    """
    if "wandb" not in pretrain_cfg.get("training_args", {}).get("report_to", []):
        return

    os.environ["WANDB_PROJECT"] = (
        os.environ.get("WANDB_PROJECT")
        or pretrain_cfg.get("wandb_project")
        or "nsa-reproduction"
    )
    entity = os.environ.get("WANDB_ENTITY") or pretrain_cfg.get("wandb_entity")
    if entity is not None:
        os.environ["WANDB_ENTITY"] = str(entity)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_id_path = output_dir / "wandb_run_id.txt"

    if resume:
        if not run_id_path.exists():
            raise FileNotFoundError(
                f"--resume-from given but {run_id_path} is missing; "
                "cannot rejoin the previous wandb run"
            )
        os.environ["WANDB_RUN_ID"] = run_id_path.read_text().strip()
        os.environ["WANDB_RESUME"] = "must"
    else:
        import wandb
        run_id = wandb.util.generate_id()
        run_id_path.write_text(f"{run_id}\n")
        os.environ["WANDB_RUN_ID"] = run_id
        os.environ["WANDB_RESUME"] = "never"


# ----------------------------------------------------------------------------
# Model + tokenizer construction
# ----------------------------------------------------------------------------

def resolve_init_checkpoint(path: Path) -> Path:
    """Pick the actual checkpoint dir to load weights from inside `path`.

    Stage directories typically contain numbered `checkpoint-N/` subdirs and/or
    a `final/` produced at the end of training. Prefer numbered (latest), then
    `final/`, and accept `path` itself if it's already a checkpoint dir.
    """
    if (path / "config.json").exists():
        return path
    if path.exists() and (last := get_last_checkpoint(str(path))) is not None:
        return Path(last)
    if (final := path / "final").exists():
        return final
    raise FileNotFoundError(f"no checkpoint found under {path}")


def stage_config_overrides(pretrain_yaml: dict[str, Any]) -> dict[str, Any]:
    """Stage-specific config kwargs to pass through `from_pretrained(...)`.

    HF's `from_pretrained(path, **kwargs)` updates the loaded config in place
    before model construction, so the saved Stage 2 config advertises the
    YaRN-extended RoPE + max_position_embeddings honestly.
    """
    overrides: dict[str, Any] = {
        "max_position_embeddings": int(pretrain_yaml["context_length"]),
    }
    if (rope := pretrain_yaml.get("rope_parameters_override")) is not None:
        overrides["rope_parameters"] = rope
    return overrides


def build_model_and_tokenizer(
    args: argparse.Namespace,
    pretrain_yaml: dict[str, Any],
    model_yaml: dict[str, Any] | None,
) -> tuple[Any, Any]:
    """Construct the model + tokenizer for this stage.

    Three paths:
      * `--resume-from` set: load both from that checkpoint; Trainer will
        restore weights + optimizer state at .train() time.
      * `--init-from` (or YAML `init_from`) set: load from that checkpoint
        with stage-specific config overrides applied via from_pretrained kwargs.
      * Else (fresh start): require `--model-config`, build a fresh model + a
        fresh tokenizer from the YAML's `tokenizer.name`.
    """
    # Import nsa.modeling here (not at module level) so apply_liger() in main()
    # has run before HF Llama primitives are bound. The module's import
    # side-effects register NSA with `AutoConfig` + `AutoModelForCausalLM`,
    # which both `init-from` and `resume-from` paths below rely on.
    from nsa.modeling import NSAForCausalLM, build_config

    if args.resume_from is not None:
        ckpt = resolve_init_checkpoint(args.resume_from)
        print(f"[build_model] resuming model + tokenizer from {ckpt}")
        return (AutoModelForCausalLM.from_pretrained(ckpt),
                AutoTokenizer.from_pretrained(ckpt))

    init_from = args.init_from or pretrain_yaml.get("init_from")
    if init_from is not None:
        ckpt = resolve_init_checkpoint(Path(init_from))
        overrides = stage_config_overrides(pretrain_yaml)
        print(f"[build_model] init weights from {ckpt} with overrides {overrides}")
        return (AutoModelForCausalLM.from_pretrained(ckpt, **overrides),
                AutoTokenizer.from_pretrained(ckpt))

    # From-scratch path: --model-config is required.
    if model_yaml is None:
        raise ValueError(
            "--model-config is required for from-scratch runs (no --init-from / "
            "--resume-from / pretrain_yaml.init_from)"
        )
    model_block = dict(model_yaml["model"]) | stage_config_overrides(pretrain_yaml)
    return (NSAForCausalLM(build_config(model_block)),
            AutoTokenizer.from_pretrained(model_yaml["tokenizer"]["name"]))


# ----------------------------------------------------------------------------
# TrainingArguments derivation
# ----------------------------------------------------------------------------

def build_training_args(
    pretrain_yaml: dict[str, Any],
    run_name: str,
    overrides: dict[str, Any] | None = None,
) -> tuple[TrainingArguments, int]:
    """Build the Trainer's TrainingArguments from the YAML's training_args block.

    The YAML is passed through `TrainingArguments(**training_args)` essentially
    verbatim; only two values are derived here:
      * `max_steps` — from `total_tokens / (B * T * grad_accum)`.
      * defaults for `remove_unused_columns` (must be False so the dataset's
        `doc_lens` and `position_ids` columns reach the collator) and `run_name`.

    `overrides` is the dict of TrainingArguments fields parsed from CLI flags
    (`--field value`); merged in before `max_steps` is derived so the latter
    sees the post-override `per_device_train_batch_size` /
    `gradient_accumulation_steps`.
    """
    args_dict = dict(pretrain_yaml["training_args"])
    if overrides:
        args_dict.update(overrides)

    tokens_per_step = (
        int(args_dict["per_device_train_batch_size"])
        * int(pretrain_yaml["context_length"])
        * int(args_dict["gradient_accumulation_steps"])
    )
    # Derive max_steps from the token budget unless the caller explicitly
    # overrode it. setdefault means a YAML or CLI `max_steps` wins; bare
    # invocations still get the convenient `total_tokens / tokens_per_step`
    # auto-derivation.
    args_dict.setdefault(
        "max_steps", math.ceil(int(pretrain_yaml["total_tokens"]) / tokens_per_step)
    )
    args_dict.setdefault("remove_unused_columns", False)
    args_dict.setdefault("run_name", f"stage{pretrain_yaml['stage']}-{run_name}")
    # The HF default masks NaN/Inf training losses in logs. For this project
    # that hid the NSA blow-up; fail loudly and log the real value instead.
    args_dict.setdefault("logging_nan_inf_filter", False)
    args_dict.setdefault("disable_tqdm", True)

    return TrainingArguments(**args_dict), tokens_per_step


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def _resolve_run_name(args: argparse.Namespace) -> str:
    """Pick a run_name when --run-name is omitted.

    Priority: explicit --run-name > model-config stem (Stage 1) > init_from
    leaf dir (Stage 2) > resume_from leaf dir (resume). The fallback chain
    means simple cases work without typing while paired runs still get
    sensible directory + wandb names.
    """
    if args.run_name:
        return args.run_name
    if args.model_config:
        return args.model_config.stem
    if args.init_from:
        return Path(args.init_from).name
    if args.resume_from:
        return Path(args.resume_from).name
    raise ValueError(
        "Cannot resolve --run-name; pass one explicitly or supply --model-config "
        "(Stage 1), --init-from (Stage 2), or --resume-from."
    )


def main() -> None:
    args = parse_args()

    model_yaml = _load_yaml(args.model_config) if args.model_config else None
    run_name = _resolve_run_name(args)
    pretrain_yaml = _expand(_load_yaml(args.pretrain_config), run_name=run_name)

    output_dir = Path(pretrain_yaml["training_args"]["output_dir"])
    set_seed(int(pretrain_yaml.get("seed", 42)))
    setup_wandb_env(pretrain_yaml, output_dir, resume=args.resume_from is not None)

    # Liger MUST be patched before any `nsa.modeling` import: model.py binds
    # HF Llama classes (LlamaRMSNorm, LlamaMLP, LlamaRotaryEmbedding) into its
    # local namespace at module load time, after which the Liger monkey patch
    # is invisible to our model.
    use_liger = bool(pretrain_yaml.get("use_liger", True))
    if use_liger:
        apply_liger()

    model, tokenizer = build_model_and_tokenizer(args, pretrain_yaml, model_yaml)
    if use_liger:
        install_fused_linear_cross_entropy(model)

    dataset_cfg = pretrain_yaml["dataset"]
    train_ds = build_dataset(
        components=dataset_cfg["components"],
        seq_len=int(pretrain_yaml["context_length"]),
        tokenizer=tokenizer,
        seed=int(pretrain_yaml.get("seed", 42)),
        data_seed=int(pretrain_yaml.get("data_seed", pretrain_yaml.get("seed", 42))),
        shuffle_buffer=int(dataset_cfg.get("shuffle_buffer", 10_000)),
    )

    training_args, tokens_per_step = build_training_args(
        pretrain_yaml, run_name, overrides=args.training_arg_overrides,
    )
    print(
        f"[pretrain] stage={pretrain_yaml['stage']} "
        f"run_name={run_name} "
        f"context={pretrain_yaml['context_length']} "
        f"tokens/step={tokens_per_step:_} "
        f"max_steps={training_args.max_steps:_} "
        f"liger={use_liger}"
    )
    if args.training_arg_overrides:
        ovr = ", ".join(f"{k}={v!r}" for k, v in args.training_arg_overrides.items())
        print(f"[pretrain] training_args overrides: {ovr}")

    trainer = NSAPretrainTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=PackedSeqCollator(),
        # Trainer saves processing_class alongside the model on save_model() —
        # this is what makes Stage 2 / HELMET / lm-eval able to load tokenizer
        # straight from the checkpoint dir.
        processing_class=tokenizer,
        diagnostics=pretrain_yaml.get("diagnostics"),
    )
    trainer.train(resume_from_checkpoint=str(args.resume_from) if args.resume_from else None)
    model.generation_config = GenerationConfig.from_model_config(model.config)
    model.generation_config.use_cache = False
    trainer.save_model(str(output_dir / "final"))
    trainer.save_state()


if __name__ == "__main__":
    main()
