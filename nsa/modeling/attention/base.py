"""Abstract attention interface that NSA + full-attention both implement.

The interface lives at (hidden_states_in -> hidden_states_out) rather than
(q, k, v -> o) because NSA owns three sets of K/V projections internally and
swaps inside the layer, not above it. RoPE also happens inside `forward`
rather than above it — full-attention applies it to Q/K, but NSA's
compression branch K is a learned MLP over a token block with no
token-level keys for RoPE to act on, so the layer owns positional
encoding too.

`position_embeddings` is a precomputed `(cos, sin)` tuple. The model computes
it once per forward and shares it across layers (the HF Llama pattern); this
saves us 28x RoPE recomputation versus per-layer rotary instances.
"""
from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class AttentionMetadata:
    """Batch-level attention metadata shared by every layer in one forward.

    These values are pure functions of `cu_seqlens` and NSA hyperparameters.
    Building them once avoids 28 rounds of host syncs and packed-doc metadata
    tensor construction in the Triton NSA layer.
    """

    cu_seqlens: Tensor
    max_seqlen: int
    compression_block_starts: Tensor | None = None
    cu_seqlens_cmp: Tensor | None = None
    max_seqlen_cmp: int = 0
    q_selection_blocks: Tensor | None = None
    q_doc_ids: Tensor | None = None
    cu_seqblocks: Tensor | None = None
    total_seqblocks: int = 0
    max_blocks_per_doc: int = 0


class BaseAttention(nn.Module):
    """Owns its own Q/K/V projections and output projection.

    All implementations (FullAttention, NaiveNSAttention, TritonNSAttention)
    must accept the same `(hidden_states, position_embeddings, cu_seqlens)`
    signature and return a `(B, T, hidden_size)` tensor.
    """

    @abstractmethod
    def forward(
        self,
        hidden_states: Tensor,                            # (B, T, hidden_size)
        position_embeddings: tuple[Tensor, Tensor],       # (cos, sin), each (B, T, head_dim)
        cu_seqlens: Tensor | AttentionMetadata | None = None,
    ) -> Tensor:                                          # (B, T, hidden_size)
        ...
