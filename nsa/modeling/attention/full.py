"""Standard full causal attention (GQA), our baseline.

Calls into FA2: `flash_attn_func` for unpacked batches, `flash_attn_varlen_func`
for packed sequences with cu_seqlens. RoPE is pre-computed at the model level
and passed in as `(cos, sin)` — see base.py.

We follow HF Llama's layout convention end-to-end: project to (B, T, H, D),
transpose to (B, H, T, D) for RoPE (matches `apply_rotary_pos_emb`'s default
`unsqueeze_dim=1` and is the layout every layout-bound Triton kernel in the
ecosystem — Liger included — was written for), then transpose back to
(B, T, H, D) for FA2. The transposes are stride-only (no memory copy); the
upside is drop-in compat with `apply_liger_kernel_to_llama(rope=True)` and
anything else that assumes the standard layout.
"""
from __future__ import annotations

from torch import Tensor, nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from nsa.modeling.attention.base import AttentionMetadata, BaseAttention

try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
except ImportError as e:  # pragma: no cover — flash-attn must be installed
    raise ImportError(
        "FullAttention requires flash-attn. Install per README.md."
    ) from e


class FullAttention(BaseAttention):
    """Llama-style GQA causal self-attention via FlashAttention-2."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
    ) -> None:
        super().__init__()
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads})"
            )
        if num_attention_heads * head_dim != hidden_size:
            # Soft constraint: many configs intentionally have hidden != n_h * d_h,
            # but we lean on the equality for shape clarity. Loosen with a deliberate
            # config change if a future model needs it.
            raise ValueError(
                f"hidden_size ({hidden_size}) must equal num_attention_heads * head_dim "
                f"({num_attention_heads * head_dim})"
            )

        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size

        kv_dim = num_key_value_heads * head_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,                            # (B, T, hidden_size)
        position_embeddings: tuple[Tensor, Tensor],       # (cos, sin), each (B, T, head_dim)
        cu_seqlens: Tensor | AttentionMetadata | None = None,
    ) -> Tensor:
        B, T, _ = hidden_states.shape
        metadata = cu_seqlens if isinstance(cu_seqlens, AttentionMetadata) else None
        if metadata is not None:
            cu_seqlens = metadata.cu_seqlens

        # HF Llama layout: (B, T, H, D) after projection, transpose to (B, H, T, D)
        # for RoPE so apply_rotary_pos_emb's default unsqueeze_dim=1 broadcasts
        # correctly and Liger's RoPE kernel sees its expected layout.
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # FA2 wants (B, T, H, D); the transposes are stride ops, free.
        # bf16/fp16 only — RoPE may have widened to fp32 under autocast.
        q = q.transpose(1, 2).to(v.dtype)
        k = k.transpose(1, 2).to(v.dtype)
        v = v.transpose(1, 2)

        if cu_seqlens is None:
            # FA2 handles GQA via head-count broadcasting.
            out = flash_attn_func(q, k, v, causal=True)  # (B, T, H, D)
        else:
            # Packed sequences: flatten the batch dim into the token dim.
            # cu_seqlens spans all rows; max_seqlen is needed by FA2 for kernel sizing.
            q_flat = q.reshape(B * T, self.num_heads, self.head_dim)
            k_flat = k.reshape(B * T, self.num_kv_heads, self.head_dim)
            v_flat = v.reshape(B * T, self.num_kv_heads, self.head_dim)
            max_seqlen = metadata.max_seqlen if metadata is not None else int(
                (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
            )
            out_flat = flash_attn_varlen_func(
                q_flat, k_flat, v_flat,
                cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
                causal=True,
            )
            out = out_flat.view(B, T, self.num_heads, self.head_dim)

        out = out.reshape(B, T, self.hidden_size)
        return self.o_proj(out)
