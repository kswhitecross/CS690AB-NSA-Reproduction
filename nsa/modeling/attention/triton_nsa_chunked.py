"""Bench-only TritonNSAttention variant that uses chunked routing.

Inherits from production `TritonNSAttention` and overrides nothing about
the layer's compute graph except *which routing function* is called. The
only behavior change is that the materialized score buffer drops from
`(H_kv, T, T_c_max)` fp32 (~4.3 GiB at T=64k) to
`(H_kv, chunk_size, T_c_max)` fp32 (~128 MiB at T=64k, chunk_size=2048).

This file does not touch production code:
* `triton_nsa.TritonNSAttention` is reused unchanged.
* The chunked routing function lives in `kernels/scores_chunked.py`,
  also new and isolated from production.

Used by the report's efficiency benchmark to measure NSA's peak memory
*if* routing were fused / chunked the way the paper presumably does it.
The production layer continues to use the unchunked routing because
training contexts (Stage 1 = 4k, Stage 2 = 16k) fit the full score
buffer comfortably and there's no incentive to add chunking complexity
where memory is not the bottleneck.

Restrictions:
* B=1 single-doc batches only (the chunked routing kernels assume one
  document per call). Production training packs multiple docs per
  micro-batch so cannot use this drop-in. The benchmark uses B=1
  anyway, so this is not a limitation in scope.
"""
from __future__ import annotations

from torch import Tensor

from nsa.modeling.attention.kernels.scores_chunked import select_topk_blocks_chunked
from nsa.modeling.attention.triton_nsa import TritonNSAttention


class TritonNSAttentionChunkedRouting(TritonNSAttention):
    """TritonNSAttention with the routing call swapped to a chunked variant.

    Pass `chunk_size` at construction time (default 2048) to control the
    per-chunk score-buffer width. Smaller = less peak memory, more
    kernel launches per forward.
    """

    def __init__(self, config, chunk_size: int = 2048) -> None:
        super().__init__(config)
        self._chunk_size = chunk_size

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings,
        cu_seqlens=None,
    ) -> Tensor:
        # Monkey-patch select_topk_blocks_fused for the duration of this call.
        # The base class's forward calls `select_topk_blocks_fused(...)` from
        # the module namespace; we shadow it with a wrapper that forwards to
        # the chunked routing function with the same signature.
        from nsa.modeling.attention import triton_nsa as base_module

        original = base_module.select_topk_blocks_fused
        chunk_size = self._chunk_size

        def chunked_call(q, k_cmp, lse, cu_q, cu_k, **kwargs):
            kwargs.pop("max_seqlen_q", None)
            kwargs.pop("max_seqlen_k", None)
            kwargs.pop("q_selection_blocks", None)
            return select_topk_blocks_chunked(
                q, k_cmp, lse, cu_q, cu_k,
                chunk_size=chunk_size,
                **kwargs,
            )

        base_module.select_topk_blocks_fused = chunked_call
        try:
            return super().forward(hidden_states, position_embeddings, cu_seqlens)
        finally:
            base_module.select_topk_blocks_fused = original
