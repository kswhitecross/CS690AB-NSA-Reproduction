"""Single-GPU throughput probe for picking pretraining batch settings.

Usage (defaults match Stage 1 4k):

    python tools/throughput.py \\
        --model-config    model_configs/full_attention_366m.yaml \\
        --pretrain-config pretrain_configs/stage1_4k.yaml

Sweeps `--per-device-batch-size` against `--gradient-accumulation-steps` (with
the same effective batch) to find the (B, accum) that maximizes tokens/sec
without OOM. Reports tokens/sec and peak VRAM.

This deliberately bypasses HF Trainer / wandb / checkpointing — it's a kernel
throughput measurement, not a training run.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from data import PackedSeqCollator
from nsa.training import apply_liger, install_fused_linear_cross_entropy


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def _make_synthetic_batch(
    batch_size: int, seq_len: int, vocab_size: int, device: str
) -> dict[str, torch.Tensor]:
    """One row per batch element, each treated as one independent sequence.

    `position_ids = [0..T-1]` for every row tells the model's cu_seqlens
    derivation to partition the batch into B sequences of length T.
    """
    features = []
    for _ in range(batch_size):
        ids = torch.randint(0, vocab_size, (seq_len,)).tolist()
        labels = list(ids)
        labels[0] = -100
        features.append({
            "input_ids":    ids,
            "labels":       labels,
            "position_ids": list(range(seq_len)),
            "doc_lens":     [seq_len],
        })
    batch = PackedSeqCollator()(features)
    return {k: v.to(device) for k, v in batch.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-config", type=Path,
                   default=Path("model_configs/full_attention_366m.yaml"))
    p.add_argument("--pretrain-config", type=Path,
                   default=Path("pretrain_configs/stage1_4k.yaml"))
    p.add_argument("--per-device-batch-size", type=int, default=None,
                   help="override the YAML's per_device_train_batch_size")
    p.add_argument("--gradient-accumulation-steps", type=int, default=None,
                   help="override the YAML's gradient_accumulation_steps")
    p.add_argument("--steps", type=int, default=20, help="measured optimizer steps")
    p.add_argument("--warmup-steps", type=int, default=5, help="unmeasured warmup steps")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--no-liger", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("tools/throughput.py requires a CUDA GPU")

    pretrain_yaml = _load_yaml(args.pretrain_config)
    model_yaml = _load_yaml(args.model_config)
    train_args = pretrain_yaml["training_args"]

    batch_size = args.per_device_batch_size or int(train_args["per_device_train_batch_size"])
    accum = args.gradient_accumulation_steps or int(train_args["gradient_accumulation_steps"])
    seq_len = int(pretrain_yaml["context_length"])
    use_liger = bool(pretrain_yaml.get("use_liger", True)) and not args.no_liger

    if use_liger:
        apply_liger()
    from nsa.modeling import NSAForCausalLM, build_config

    model_block = dict(model_yaml["model"])
    if (rope_override := pretrain_yaml.get("rope_parameters_override")) is not None:
        model_block["rope_parameters"] = rope_override
    model_block["max_position_embeddings"] = seq_len
    config = build_config(model_block)

    model = NSAForCausalLM(config).cuda().to(torch.bfloat16).train()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if use_liger:
        install_fused_linear_cross_entropy(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_args["learning_rate"]),
        betas=(float(train_args["adam_beta1"]), float(train_args["adam_beta2"])),
        eps=float(train_args["adam_epsilon"]),
        weight_decay=float(train_args["weight_decay"]),
        fused=True,
    )
    batch = _make_synthetic_batch(batch_size, seq_len, config.vocab_size, "cuda")

    # Measured loop — warmup steps are not counted in the throughput tally.
    measured_tokens = 0
    start = None
    for step in range(args.warmup_steps + args.steps):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            loss = model(**batch).loss
            (loss / accum).backward()
        optimizer.step()
        torch.cuda.synchronize()
        if step == args.warmup_steps - 1:
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
        elif step >= args.warmup_steps:
            measured_tokens += batch_size * seq_len * accum

    elapsed = time.perf_counter() - start
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    print(f"batch_size={batch_size} grad_accum={accum} seq_len={seq_len} liger={use_liger}")
    print(f"tokens_per_step={batch_size * seq_len * accum:_}")
    print(f"tokens_per_second={measured_tokens / elapsed:_.0f}")
    print(f"peak_allocated_gib={peak_gib:.2f}")


if __name__ == "__main__":
    main()
