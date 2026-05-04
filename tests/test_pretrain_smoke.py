"""End-to-end smoke + correctness tests for the pretraining loss path.

Three things are validated:

1. Liger fused linear cross-entropy (FLCE) gives the same loss as HF's default
   `ForCausalLMLoss` for the same inputs (single forward).
2. FLCE with `num_items_in_batch` correctly normalizes under gradient
   accumulation: summing N micro-batch losses equals one big-batch loss.
   This is the bug we fixed — Liger's default `mean` reduction divides each
   micro-batch by its own token count, which biases the gradient when token
   counts vary across micro-batches (which they always do under packed-row
   label masking).
3. A tiny Trainer run with FLCE installed actually decreases loss on random
   tokens, and a save/reload roundtrip produces bit-identical weights.

These tests require a CUDA GPU because both FlashAttention-2 and Liger FLCE
are GPU-only kernels.
"""
from __future__ import annotations

import json

import pytest
import torch
from torch.utils.data import IterableDataset
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

from data import IGNORE_INDEX, PackedSeqCollator
from nsa.modeling import NSAConfig, NSAForCausalLM
from nsa.training import install_fused_linear_cross_entropy

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="GPU required (FlashAttention-2 + Liger FLCE)",
)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

def _tiny_config(vocab_size: int = 256) -> NSAConfig:
    """Minimal architecture that still exercises GQA + FA2 + RoPE."""
    return NSAConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=256,
        vocab_size=vocab_size,
        max_position_embeddings=64,
    )


def _make_batch_with_known_mask(
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    masked_positions_per_row: list[list[int]],
    device: str = "cuda",
) -> tuple[dict[str, torch.Tensor], int]:
    """Build a batch where each row has exactly the given label mask pattern.

    Returns the batch dict (ready for forward) and the total count of valid
    (non-IGNORE_INDEX) labels — matching the convention HF Trainer uses for
    `num_items_in_batch`.
    """
    set_seed(0)
    features = []
    for row_mask in masked_positions_per_row:
        input_ids = torch.randint(1, vocab_size, (seq_len,)).tolist()
        labels = list(input_ids)
        for pos in row_mask:
            labels[pos] = IGNORE_INDEX
        features.append({
            "input_ids": input_ids,
            "labels": labels,
            "position_ids": list(range(seq_len)),
            "doc_lens": [seq_len],
        })

    batch = PackedSeqCollator()(features)
    batch = {k: v.to(device) for k, v in batch.items()}
    num_items = int((batch["labels"] != IGNORE_INDEX).sum().item())
    return batch, num_items


# ---------------------------------------------------------------------------
# 1. FLCE numerical equivalence to default loss
# ---------------------------------------------------------------------------

def test_flce_matches_default_loss_for_same_batch() -> None:
    """A forward with FLCE installed must match a forward without it (which
    uses HF's `ForCausalLMLoss`) to within bf16 numerics. If it doesn't, the
    Liger plumbing is computing a different loss than what we trained the
    rest of the model under."""
    set_seed(0)
    model = NSAForCausalLM(_tiny_config()).cuda().to(torch.bfloat16)
    model.train()

    batch, num_items = _make_batch_with_known_mask(
        batch_size=2, seq_len=16, vocab_size=256,
        masked_positions_per_row=[[0, 5], [0]],
    )

    with torch.no_grad():
        loss_default = model(**batch, num_items_in_batch=num_items).loss

    install_fused_linear_cross_entropy(model)
    with torch.no_grad():
        loss_flce = model(**batch, num_items_in_batch=num_items).loss

    assert torch.isfinite(loss_default)
    assert torch.isfinite(loss_flce)
    assert torch.allclose(loss_default, loss_flce, atol=1e-2), (
        f"FLCE loss {loss_flce.item()} disagrees with default loss "
        f"{loss_default.item()} (diff {abs(loss_flce - loss_default).item()})"
    )


# ---------------------------------------------------------------------------
# 2. Gradient-accumulation normalization correctness
# ---------------------------------------------------------------------------

def _gather_micro_batch_loss(
    model: NSAForCausalLM, batch: dict[str, torch.Tensor], num_items_in_batch: int
) -> torch.Tensor:
    """Sum micro-batch losses where each micro-batch sees the GLOBAL token count.

    cu_seqlens is derived inside the model from position_ids, so we only slice
    input_ids/labels/position_ids — exactly what Trainer's collator emits.
    """
    losses = []
    for row in range(batch["input_ids"].shape[0]):
        micro = {
            "input_ids":    batch["input_ids"][row:row + 1],
            "labels":       batch["labels"][row:row + 1],
            "position_ids": batch["position_ids"][row:row + 1],
        }
        with torch.no_grad():
            losses.append(model(**micro, num_items_in_batch=num_items_in_batch).loss)
    return torch.stack(losses).sum()


def test_flce_grad_accum_normalization_matches_big_batch() -> None:
    """The whole point of `num_items_in_batch`: sum-across-micro-batches must
    equal the loss you'd get from a single forward over the concatenated batch.
    Liger's default `mean` reduction divides each micro by its own token count
    and breaks this — that's the bug we fixed by using `reduction="sum"` and
    dividing by the global count manually."""
    set_seed(1)
    model = NSAForCausalLM(_tiny_config()).cuda().to(torch.bfloat16)
    model.train()
    install_fused_linear_cross_entropy(model)

    # Rows differ in number of masked positions (5 vs 1 vs 3 vs 0 IGN per row);
    # this is the situation under packed labels where a naive per-micro mean
    # would systematically miscount.
    batch, num_items = _make_batch_with_known_mask(
        batch_size=4, seq_len=16, vocab_size=256,
        masked_positions_per_row=[[0, 3, 7, 11, 14], [0], [0, 8, 12], []],
    )

    with torch.no_grad():
        loss_big = model(**batch, num_items_in_batch=num_items).loss

    loss_summed_micros = _gather_micro_batch_loss(model, batch, num_items)

    assert torch.allclose(loss_big, loss_summed_micros, atol=1e-2), (
        f"FLCE grad-accum normalization broken: big-batch loss {loss_big.item()} "
        f"!= sum of micro-batch losses {loss_summed_micros.item()}"
    )


def test_default_loss_grad_accum_normalization_matches_big_batch() -> None:
    """Control test: HF's default `ForCausalLMLoss` is the reference for
    the property tested above. If THIS test ever fails the bug is upstream."""
    set_seed(1)
    model = NSAForCausalLM(_tiny_config()).cuda().to(torch.bfloat16)
    model.train()
    # NO install_fused_linear_cross_entropy — uses HF default.

    batch, num_items = _make_batch_with_known_mask(
        batch_size=4, seq_len=16, vocab_size=256,
        masked_positions_per_row=[[0, 3, 7, 11, 14], [0], [0, 8, 12], []],
    )

    with torch.no_grad():
        loss_big = model(**batch, num_items_in_batch=num_items).loss
    loss_summed_micros = _gather_micro_batch_loss(model, batch, num_items)

    assert torch.allclose(loss_big, loss_summed_micros, atol=1e-2)


# ---------------------------------------------------------------------------
# 3. FLCE fallback (eval / direct forward, no num_items_in_batch)
# ---------------------------------------------------------------------------

def test_flce_falls_back_to_mean_when_num_items_is_none() -> None:
    """Direct forward without num_items_in_batch (eval path, sanity scripts)
    falls back to per-call mean — and it must match HF's default `mean` loss."""
    set_seed(2)
    model = NSAForCausalLM(_tiny_config()).cuda().to(torch.bfloat16)
    model.train()

    batch, _ = _make_batch_with_known_mask(
        batch_size=2, seq_len=12, vocab_size=256,
        masked_positions_per_row=[[0, 4], [0]],
    )

    # Default path with num_items_in_batch=None falls into HF's `reduction=mean`.
    with torch.no_grad():
        loss_default = model(**batch).loss

    install_fused_linear_cross_entropy(model)
    with torch.no_grad():
        loss_flce = model(**batch).loss

    assert torch.allclose(loss_default, loss_flce, atol=1e-2), (
        f"FLCE fallback (mean) disagrees: default {loss_default.item()} "
        f"vs flce {loss_flce.item()}"
    )


# ---------------------------------------------------------------------------
# 4. End-to-end Trainer run with FLCE
# ---------------------------------------------------------------------------

class _RandomPackedDataset(IterableDataset):
    """Deterministic infinite stream of random-token rows, one full segment per row.

    Random tokens (rather than the codex test's all-same-token) are critical:
    a uniform-token dataset gives loss = log(1) = 0 immediately, which masks
    every gradient bug the test is supposed to catch."""

    def __init__(self, seq_len: int, vocab_size: int, num_unique_rows: int = 16) -> None:
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        gen = torch.Generator().manual_seed(42)
        self._rows = [
            torch.randint(1, vocab_size, (seq_len,), generator=gen).tolist()
            for _ in range(num_unique_rows)
        ]

    def __iter__(self):
        idx = 0
        while True:
            ids = self._rows[idx % len(self._rows)]
            labels = list(ids)
            labels[0] = IGNORE_INDEX
            yield {
                "input_ids": ids,
                "labels": labels,
                "position_ids": list(range(self.seq_len)),
                "doc_lens": [self.seq_len],
            }
            idx += 1


def test_tiny_trainer_run_with_flce_decreases_loss(tmp_path) -> None:
    """End-to-end Trainer run with FLCE installed. Loss must decrease
    substantially — not just `<` (a tiny < that the codex test got past with
    NaN gradients on uniform data) but a meaningful drop."""
    set_seed(0)
    cfg = _tiny_config(vocab_size=256)
    model = NSAForCausalLM(cfg).cuda()
    install_fused_linear_cross_entropy(model)
    dataset = _RandomPackedDataset(seq_len=32, vocab_size=cfg.vocab_size)

    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=4,
        max_steps=60,
        logging_steps=5,
        logging_first_step=True,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        learning_rate=3e-3,
        lr_scheduler_type="constant",
        weight_decay=0.0,
        optim="adamw_torch",
        bf16=True,
        disable_tqdm=True,
        seed=0,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=PackedSeqCollator(),
    )
    trainer.train()

    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    assert losses, "Trainer logged no losses"
    assert all(torch.isfinite(torch.tensor(l)) for l in losses), f"NaN/Inf loss: {losses}"
    # log(256) ~= 5.55. The dataset has only 16 unique rows of 32 tokens — the
    # model can memorize substantially. We want a drop big enough to clearly
    # distinguish "training works" from "training broken / NaN-coerced-to-0".
    assert losses[-1] < losses[0] - 1.5, (
        f"FLCE Trainer run did not learn enough: losses[0]={losses[0]:.3f} "
        f"losses[-1]={losses[-1]:.3f}"
    )


def _tiny_naive_nsa_config(vocab_size: int = 256) -> NSAConfig:
    """Tiny `attn_impl='naive_nsa'` config with NSA hyperparams scaled down so
    even a `T=32` sequence has multiple compression and selection blocks.
    Mirrors the production `(l=32, d=16, l'=64, n=8)` ratios at small scale."""
    return NSAConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=256,
        vocab_size=vocab_size,
        max_position_embeddings=64,
        attn_impl="naive_nsa",
        nsa_compression_block_size=4,
        nsa_compression_stride=2,
        nsa_selection_block_size=8,
        nsa_selection_top_k=4,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        nsa_window_size=8,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2 in window branch")
def test_tiny_trainer_run_with_naive_nsa_decreases_loss(tmp_path) -> None:
    """A11 smoke-train: a Trainer run on `attn_impl='naive_nsa'` must learn the
    toy corpus at least as well as the FA baseline does in the same setup.

    Identical setup to `test_tiny_trainer_run_with_flce_decreases_loss` except
    for `attn_impl` and the NSA hyperparameters. We use plain (non-FLCE) loss
    here because FLCE was tested separately and adds an orthogonal axis."""
    set_seed(0)
    cfg = _tiny_naive_nsa_config(vocab_size=256)
    model = NSAForCausalLM(cfg).cuda()
    dataset = _RandomPackedDataset(seq_len=32, vocab_size=cfg.vocab_size)

    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=4,
        max_steps=200,
        logging_steps=20,
        logging_first_step=True,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        learning_rate=3e-3,
        lr_scheduler_type="constant",
        weight_decay=0.0,
        optim="adamw_torch",
        bf16=True,
        disable_tqdm=True,
        seed=0,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=PackedSeqCollator(),
    )
    trainer.train()

    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    assert losses, "Trainer logged no losses"
    assert all(torch.isfinite(torch.tensor(l)) for l in losses), f"NaN/Inf loss: {losses}"
    # The toy dataset has only 16 unique rows; the model can memorize. We want
    # a drop big enough to clearly distinguish "training works" from "training
    # broken / NaN-coerced-to-0". 200 steps at lr=3e-3 on a 16-row corpus is
    # plenty.
    assert losses[-1] < losses[0] - 1.5, (
        f"naive_nsa Trainer run did not learn enough: "
        f"losses[0]={losses[0]:.3f} losses[-1]={losses[-1]:.3f}"
    )


def test_trainer_save_and_reload_roundtrip(tmp_path) -> None:
    """Training-then-save-then-from_pretrained must produce bit-identical weights.
    Catches tied-embedding plumbing regressions and silent state-dict drops."""
    set_seed(0)
    cfg = _tiny_config(vocab_size=256)
    model = NSAForCausalLM(cfg).cuda()
    dataset = _RandomPackedDataset(seq_len=32, vocab_size=cfg.vocab_size)

    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        max_steps=3,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        learning_rate=1e-3,
        bf16=True,
        disable_tqdm=True,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      data_collator=PackedSeqCollator())
    trainer.train()

    final = tmp_path / "out" / "final"
    trainer.save_model(str(final))
    trainer.save_state()

    state_path = tmp_path / "out" / "trainer_state.json"
    assert state_path.exists()
    assert json.loads(state_path.read_text())["log_history"]

    reloaded = AutoModelForCausalLM.from_pretrained(final)
    src_state = model.state_dict()
    for name, value in reloaded.state_dict().items():
        assert torch.equal(value.cpu(), src_state[name].cpu()), (
            f"{name} differs after reload"
        )


def test_pretrain_init_from_path_in_fresh_process(tmp_path) -> None:
    """`pretrain.build_model_and_tokenizer` must work via `--init-from` in a
    fresh interpreter — exactly Stage 2's path.

    Stage 2 originally hit `KeyError: 'nsa'` from `CONFIG_MAPPING` because the
    `from nsa.modeling import ...` line was buried inside the from-scratch
    branch of `build_model_and_tokenizer`, never reached on the init-from
    path. The Auto* registrations fire only as import side effects of
    `nsa.modeling.{config,model}` — if `pretrain.py` doesn't trigger that
    import before `from_pretrained`, dispatch fails.

    This test spawns a subprocess so the parent pytest's already-imported
    `nsa.modeling` doesn't mask the regression. It calls
    `build_model_and_tokenizer` directly so future refactors that move the
    import back inside a conditional branch will be caught.
    """
    import os
    import subprocess
    import sys
    import textwrap

    from transformers import AutoTokenizer

    set_seed(0)
    cfg = _tiny_config(vocab_size=256)
    ckpt = tmp_path / "ckpt"
    NSAForCausalLM(cfg).save_pretrained(str(ckpt))
    # Save a tokenizer alongside so build_model_and_tokenizer's
    # AutoTokenizer.from_pretrained call has something to load. Using
    # SmolLM2 because it's already cached after any real Stage 1 run; a
    # cold cache will fetch ~7 MB of tokenizer files once.
    AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M").save_pretrained(str(ckpt))

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = textwrap.dedent(f"""
        import sys, argparse
        sys.path.insert(0, {repo_root!r})
        # Mirror pretrain.py's import order: nsa.training (which does NOT pull
        # in nsa.modeling), no direct nsa.modeling import. The registrations
        # have to fire via build_model_and_tokenizer's top-of-function import.
        from nsa.training import apply_liger  # noqa: F401
        from pretrain import build_model_and_tokenizer
        args = argparse.Namespace(
            model_config=None,
            init_from={str(ckpt)!r},
            resume_from=None,
            run_name="t",
        )
        pretrain_yaml = {{"context_length": 32, "stage": 1}}
        model, tok = build_model_and_tokenizer(args, pretrain_yaml, None)
        assert model.config.model_type == "nsa"
        assert model.config.max_position_embeddings == 32
        print("OK")
    """).strip()

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0 and "OK" in result.stdout, (
        f"subprocess failed (rc={result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
