"""Model definitions: NSA and full-attention baseline.

A standard Llama-3-style decoder (RMSNorm pre-norm, SwiGLU MLP, RoPE, GQA, tied
embeddings) where the attention layer is selected at construction time via
`config.attn_impl`. NSA and full-attention variants share every other dim — see
`model_configs/full_attention_366m.yaml`.

The RMSNorm / MLP / RoPE primitives are imported from HF's Llama implementation
so future drop-in replacements (Liger Kernel, custom-kernel RMSNorm, etc.) work
without us touching this file.

Public classes:
    NSAModel           — backbone returning hidden states
    NSAForCausalLM     — adds tied LM head + cross-entropy loss

Both are registered with HF's Auto classes so downstream tools (HELMET,
lm-evaluation-harness) can `AutoModelForCausalLM.from_pretrained(...)`.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.models.llama.modeling_llama import (
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

from nsa.modeling.attention.base import AttentionMetadata, BaseAttention
from nsa.modeling.attention.full import FullAttention
from nsa.modeling.attention.naive_nsa import NaiveNSAttention, _compression_grid
from nsa.modeling.attention.triton_nsa import TritonNSAttention
from nsa.modeling.config import NSAConfig


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------

def build_attention(config: NSAConfig) -> BaseAttention:
    """Construct the attention impl named by config.attn_impl."""
    if config.attn_impl == "full":
        return FullAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
        )
    if config.attn_impl == "naive_nsa":
        return NaiveNSAttention(config)
    if config.attn_impl == "triton_nsa":
        return TritonNSAttention(config)
    raise ValueError(f"Unknown attn_impl: {config.attn_impl!r}")


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style block: RMSNorm -> attn -> residual -> RMSNorm -> MLP -> residual."""

    def __init__(self, config: NSAConfig) -> None:
        super().__init__()
        self.input_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = build_attention(config)
        self.post_attn_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = LlamaMLP(config)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: Tensor | AttentionMetadata | None = None,
    ) -> Tensor:
        h = self.attn(self.input_norm(hidden_states), position_embeddings, cu_seqlens)
        hidden_states = hidden_states + h
        h = self.mlp(self.post_attn_norm(hidden_states))
        return hidden_states + h


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def _derive_cu_seqlens(position_ids: Tensor) -> Tensor:
    """Build FA2's `cu_seqlens` from packed-batch `position_ids`.

    By convention `position_ids` resets to 0 at the start of every independent
    attention sequence inside the (B, T) batch — both per-row (one sequence per
    row) and per-segment-within-row (multiple docs packed into one row). A
    segment start is therefore any flat index where `position_id == 0`. The
    total token count `B*T` is appended so `cu_seqlens[-1]` matches FA2's
    `cu_seqlens_q[-1] == sum(seqlens)` requirement.

    We derive this in the model rather than passing it through the batch
    because Accelerate's `DataLoaderDispatcher.slice_fn` indiscriminately
    slices every batch tensor by `[:per_device_batch_size]`, which silently
    truncates a `cu_seqlens` of shape `(num_seqs+1,)` whenever it doesn't
    happen to equal the batch size (i.e. nearly always). `position_ids` has
    shape `(B, T)` and survives the dispatcher unscathed.
    """
    flat = position_ids.reshape(-1)
    starts = torch.nonzero(flat == 0, as_tuple=True)[0]
    end = torch.tensor([flat.numel()], device=flat.device, dtype=starts.dtype)
    return torch.cat([starts, end]).to(torch.int32)


def _build_triton_nsa_metadata(config: NSAConfig, cu_seqlens: Tensor, total_tokens: int) -> AttentionMetadata:
    """Precompute packed-sequence metadata shared by every Triton NSA layer."""
    cu_seqlens = cu_seqlens.to(dtype=torch.int32)
    seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
    max_seqlen = int(seqlens.max().item()) if seqlens.numel() > 0 else 0

    cmp_starts, cu_seqlens_cmp = _compression_grid(
        cu_seqlens,
        config.nsa_compression_block_size,
        config.nsa_compression_stride,
    )
    cmp_lens = cu_seqlens_cmp[1:] - cu_seqlens_cmp[:-1]
    max_seqlen_cmp = int(cmp_lens.max().item()) if cmp_lens.numel() > 0 else 0

    q_pos = torch.arange(total_tokens, dtype=torch.int64, device=cu_seqlens.device)
    cu_long = cu_seqlens.to(torch.int64)
    q_doc_ids = torch.searchsorted(cu_long[1:], q_pos, right=True)
    local_q = q_pos - cu_long[:-1][q_doc_ids]
    q_selection_blocks = (local_q // config.nsa_selection_block_size).to(torch.int32)

    seqblocks = (seqlens + config.nsa_selection_block_size - 1) // config.nsa_selection_block_size
    cu_seqblocks = torch.zeros(seqblocks.numel() + 1, dtype=torch.int32, device=cu_seqlens.device)
    cu_seqblocks[1:] = seqblocks.cumsum(0).to(torch.int32)
    total_seqblocks = int(cu_seqblocks[-1].item()) if cu_seqblocks.numel() > 0 else 0
    max_blocks_per_doc = int(seqblocks.max().item()) if seqblocks.numel() > 0 else 0

    return AttentionMetadata(
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        compression_block_starts=cmp_starts,
        cu_seqlens_cmp=cu_seqlens_cmp,
        max_seqlen_cmp=max_seqlen_cmp,
        q_selection_blocks=q_selection_blocks,
        q_doc_ids=q_doc_ids,
        cu_seqblocks=cu_seqblocks,
        total_seqblocks=total_seqblocks,
        max_blocks_per_doc=max_blocks_per_doc,
    )


class NSAPreTrainedModel(PreTrainedModel):
    """Common base for NSAModel + NSAForCausalLM.

    Inherits the v5 base `_init_weights` which already handles nn.Linear,
    nn.Embedding (with padding-idx zero), RMSNorm-by-class-name, and
    RotaryEmbedding-by-class-name via `transformers.initialization` wrappers
    that no-op on tensors flagged `_is_hf_initialized=True`. Overriding it
    with `.data.normal_(...)` would silently re-randomize loaded weights
    after `from_pretrained` (the cause of an earlier roundtrip bug).
    """

    config_class = NSAConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["TransformerBlock"]


class NSAModel(NSAPreTrainedModel):
    """Decoder backbone: embeddings + N x TransformerBlock + final RMSNorm.

    Computes RoPE `(cos, sin)` once per forward and passes the tuple down to
    every layer — matches the HF Llama pattern and avoids 28x recomputation.
    """

    def __init__(self, config: NSAConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_hidden_layers)]
        )
        # Tag each attention with its layer index for diagnostic logs.
        for li, layer in enumerate(self.layers):
            if hasattr(layer.attn, "_layer_id"):
                pass
            try:
                layer.attn._layer_id = li
            except Exception:
                pass
        self.final_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        # post_init() is called by NSAForCausalLM on the whole tree, or by the
        # AutoModel path when this class is used standalone. Calling it here
        # would double-init the embed/norm weights when wrapped.

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: Optional[Tensor] = None,      # (B, T) int64
        attention_mask: Optional[Tensor] = None, # (B, T) — generation-time
        position_ids: Optional[Tensor] = None,   # (B, T) int64
        past_key_values: Optional[object] = None,  # generation-time; we don't cache
        inputs_embeds: Optional[Tensor] = None,
        use_cache: Optional[bool] = None,        # generation-time; ignored
        cache_position: Optional[Tensor] = None, # generation-time; ignored
        cu_seqlens: Optional[Tensor] = None,     # (num_seqs + 1,) int32; derived from
                                                 # position_ids if not provided
        return_dict: bool = True,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        # NSA does not support a KV cache. past_key_values / use_cache /
        # cache_position are accepted from HF GenerationMixin but ignored —
        # every generation step re-runs the full prefill.
        if inputs_embeds is not None:
            raise NotImplementedError("NSAModel does not yet support inputs_embeds")
        if attention_mask is not None and not bool((attention_mask == 1).all()):
            raise NotImplementedError(
                "NSAModel.forward received a padded attention_mask. Padded inputs "
                "would need an attention_mask -> cu_seqlens conversion that respects "
                "left-vs-right padding; not implemented yet. Pass batch_size=1 "
                "unpadded inputs (HELMET / lm-eval batch=1 is the supported path)."
            )
        B, T = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(T, device=input_ids.device).expand(B, T)
        if cu_seqlens is None:
            cu_seqlens = _derive_cu_seqlens(position_ids)
        else:
            cu_seqlens = cu_seqlens.to(device=input_ids.device, dtype=torch.int32)
        attn_state: Tensor | AttentionMetadata = cu_seqlens
        if self.config.attn_impl == "triton_nsa":
            attn_state = _build_triton_nsa_metadata(self.config, cu_seqlens, B * T)

        h = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(h, position_ids)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                h = self._gradient_checkpointing_func(
                    layer.__call__,
                    h,
                    position_embeddings,
                    attn_state,
                )
            else:
                h = layer(h, position_embeddings, attn_state)
        h = self.final_norm(h)

        if not return_dict:
            return (h,)
        return BaseModelOutputWithPast(last_hidden_state=h)


class NSAForCausalLM(NSAPreTrainedModel, GenerationMixin):
    """Causal LM head on top of NSAModel.

    Inherits ``GenerationMixin`` explicitly: as of transformers 5.x,
    ``PreTrainedModel`` no longer pulls it in by default, so any model that
    needs ``model.generate(...)`` (e.g. HELMET / lm-eval) must opt in.
    """

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    accepts_loss_kwargs = True

    def __init__(self, config: NSAConfig) -> None:
        super().__init__(config)
        self.model = NSAModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        self.lm_head = value

    def prepare_inputs_for_generation(
        self,
        input_ids: Tensor,
        past_key_values: Optional[object] = None,
        attention_mask: Optional[Tensor] = None,
        inputs_embeds: Optional[Tensor] = None,
        cache_position: Optional[Tensor] = None,
        **kwargs,
    ) -> dict:
        """Always return the full input_ids — NSA has no KV cache.

        ``GenerationMixin``'s default implementation slices ``input_ids`` to the
        last token whenever ``past_key_values`` looks non-empty, then expects the
        model to read the prefix from cache. We don't have a cache, so
        re-prefill every step on the full prefix instead.

        Strips ``past_key_values`` / ``cache_position`` / ``use_cache`` from the
        downstream forward call so cache-machinery in our forward never fires.
        Also handles batched left-padding by *trimming* to the active region
        when ``B == 1`` so the forward's all-ones-mask precondition is met.
        """
        # B=1 left-padded: trim to active region. attention_mask shape (B, T).
        if (
            attention_mask is not None
            and input_ids.shape[0] == 1
            and not bool((attention_mask == 1).all())
        ):
            keep = attention_mask[0].bool()
            input_ids = input_ids[:, keep]
            attention_mask = attention_mask[:, keep]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": None,
            "use_cache": False,
        }

    def forward(
        self,
        input_ids: Optional[Tensor] = None,
        attention_mask: Optional[Tensor] = None,    # generation-time
        position_ids: Optional[Tensor] = None,
        past_key_values: Optional[object] = None,   # generation-time; ignored
        inputs_embeds: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        use_cache: Optional[bool] = None,           # generation-time; ignored
        cache_position: Optional[Tensor] = None,    # generation-time; ignored
        cu_seqlens: Optional[Tensor] = None,
        return_dict: bool = True,
        num_items_in_batch: Optional[Tensor] = None,
        logits_to_keep: int = 0,                    # generation-time; ignored
        **kwargs,
    ) -> CausalLMOutputWithPast:
        # See NSAModel.forward for why generation-time kwargs are accepted but
        # ignored (no NSA KV cache).
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            return_dict=True,
        )
        h = outputs.last_hidden_state

        loss = None
        logits = None
        fused_lm_loss = getattr(self, "fused_lm_loss", None)
        if labels is not None and fused_lm_loss is not None and self.training:
            # FLCE path skips materializing (B,T,V) logits — that is the only reason
            # to use it. If you also want logits during training, the memory win is
            # gone; recompute them outside `forward` only when actually needed.
            loss = fused_lm_loss(h, self.lm_head, labels, num_items_in_batch=num_items_in_batch)
        else:
            logits = self.lm_head(h)
            if labels is not None:
                loss = self.loss_function(
                    logits,
                    labels,
                    self.config.vocab_size,
                    num_items_in_batch=num_items_in_batch,
                )

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return CausalLMOutputWithPast(loss=loss, logits=logits)


# `AutoConfig.register("nsa", NSAConfig)` lives in `config.py` (which this
# module imports above), so by the time we reach this line both registrations
# are queued by the same import side effect. `from_pretrained(<nsa ckpt>)`
# dispatches AutoConfig (model_type="nsa" → NSAConfig) then AutoModelForCausalLM
# (NSAConfig → NSAForCausalLM); we need both for the init-from / resume-from
# paths in `pretrain.py`.
AutoModelForCausalLM.register(NSAConfig, NSAForCausalLM)


# ----------------------------------------------------------------------------
# Convenience constructor
# ----------------------------------------------------------------------------

def build_config(config_dict: dict) -> NSAConfig:
    """Build an `NSAConfig` from a parsed model_config YAML's `model:` block.

    The YAML nests NSA branch hyperparams under an `nsa:` sub-key; this
    flattens them into the `nsa_*` kwargs that `NSAConfig.__init__` expects.
    """
    cfg = dict(config_dict)
    nsa_block = cfg.pop("nsa", {})
    return NSAConfig(**cfg, **{f"nsa_{k}": v for k, v in nsa_block.items()})


def build_model(config_dict: dict) -> NSAForCausalLM:
    """Construct a fresh `NSAForCausalLM` from a parsed model_config YAML."""
    return NSAForCausalLM(build_config(config_dict))
