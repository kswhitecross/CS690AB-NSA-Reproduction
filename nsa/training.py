"""Shared helpers for the pretraining scripts (pretrain.py, tools/throughput.py).

Two responsibilities:

1. Liger Kernel setup. Liger's monkey patch rewrites HF Llama's RMSNorm / SwiGLU
   MLP / RoPE primitives with fused implementations. This MUST run before
   `nsa.modeling` is imported, because `nsa.modeling.model` binds those classes
   into local symbols at import time — once bound, the rebind by Liger is
   invisible to our model.

2. A correctly-normalized fused-linear-cross-entropy (FLCE) loss installed onto
   a model instance. The default Liger wrapper uses `reduction="mean"`, which
   divides each micro-batch's loss by the *micro-batch* token count. HF
   Trainer's `accepts_loss_kwargs=True` path expects
   `sum_per_micro / num_items_in_batch_GLOBAL` so summing across grad-accum
   micro-batches recovers the true global mean (see
   transformers/trainer.py training_step ~line 1680). Returning per-micro means
   silently biases gradients when token counts vary across micro-batches —
   which they always do under packed-sequence label masking.
"""
from __future__ import annotations

from typing import Any, Optional

from torch import Tensor, nn


def apply_liger() -> None:
    """Patch HF Llama RMSNorm / SwiGLU / RoPE with Liger fused versions.

    Call BEFORE importing nsa.modeling. We do not enable Liger's
    fused_linear_cross_entropy here because that path monkey-patches
    `LlamaForCausalLM.forward`, which we don't subclass; FLCE is installed onto
    the model instance via `install_fused_linear_cross_entropy` instead.

    Why not `TrainingArguments(use_liger_kernel=True)`: HF Trainer's built-in
    Liger path goes through `transformers.integrations.liger.apply_liger_kernel`
    -> `_apply_liger_kernel_to_instance`, which dispatches by
    `model.config.model_type`. Our `model_type="nsa"` is not in Liger's dispatch
    map (it knows about `llama`, `qwen2`, etc.), so setting `use_liger_kernel=True`
    would silently no-op — the wrong failure mode. Patching the HF Llama module
    directly works because our model imports HF Llama's primitives.
    """
    from liger_kernel.transformers import apply_liger_kernel_to_llama

    apply_liger_kernel_to_llama(
        rms_norm=True,
        swiglu=True,
        rope=True,
        fused_linear_cross_entropy=False,
        cross_entropy=False,
    )


def install_fused_linear_cross_entropy(model: nn.Module) -> None:
    """Install a Trainer-correct FLCE loss as `model.fused_lm_loss`.

    The wrapper mimics `transformers.loss.loss_utils.fixed_cross_entropy`:
      * with `num_items_in_batch` (Trainer path): sum reduction, divide by the
        global token count so gradient accumulation is unbiased.
      * without it (eval / direct forward): fall back to per-call mean.

    `NSAForCausalLM.forward` checks for `self.fused_lm_loss` and routes the
    training-time loss through it, skipping `(B,T,V)` logits materialization.
    """
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    fused_loss = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")

    def fused_lm_loss(
        hidden_states: Tensor,
        lm_head: nn.Linear,
        labels: Tensor,
        num_items_in_batch: Optional[Any] = None,
    ) -> Tensor:
        hidden_dim = hidden_states.shape[-1]
        shift_h = hidden_states[..., :-1, :].contiguous().view(-1, hidden_dim)
        shift_labels = labels[..., 1:].contiguous().view(-1)
        loss_sum = fused_loss(lm_head.weight, shift_h, shift_labels)
        if num_items_in_batch is None:
            # Eval / direct forward: no global token count to normalize against.
            n_valid = (shift_labels != -100).sum().clamp(min=1)
            return loss_sum / n_valid
        return loss_sum / num_items_in_batch

    model.fused_lm_loss = fused_lm_loss
