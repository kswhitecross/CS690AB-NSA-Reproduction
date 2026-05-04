"""Parity test: chunked routing produces the same block_indices as production.

The chunked routing in `nsa.modeling.attention.kernels.scores_chunked` is
a drop-in replacement for `select_topk_blocks_fused` (B=1 only). It does
not change the routing semantics — only the memory shape of the
intermediate score buffer. Outputs must be set-equal per query (top-k
ordering can vary on ties between equal scores).
"""
from __future__ import annotations

import math

import pytest
import torch

torch.manual_seed(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T,chunk_size", [
    (256, 256),       # single chunk == no chunking; sanity
    (1024, 512),      # 2 chunks
    (4096, 1024),     # 4 chunks
    (8192, 2048),     # 4 chunks at production-default chunk_size
])
def test_chunked_routing_matches_fused(T: int, chunk_size: int) -> None:
    from nsa.modeling.attention.kernels.compressed_attention import compressed_attention
    from nsa.modeling.attention.kernels.scores import select_topk_blocks_fused
    from nsa.modeling.attention.kernels.scores_chunked import select_topk_blocks_chunked

    device, dtype = "cuda", torch.bfloat16
    H_q, H_kv, D = 16, 4, 64
    l, d = 32, 16
    l_prime = 64
    n = 8
    init_blocks, local_blocks = 1, 2

    sm_scale = 1.0 / math.sqrt(D)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    Tc = (T - l) // d + 1
    cu_k = torch.tensor([0, Tc], dtype=torch.int32, device=device)

    q = torch.randn(T, H_q, D, dtype=dtype, device=device)
    k_cmp = torch.randn(Tc, H_kv, D, dtype=dtype, device=device)
    v_cmp = torch.randn(Tc, H_kv, D, dtype=dtype, device=device)

    # Need an LSE tensor matching what compressed_attention would produce.
    _, lse = compressed_attention(q, k_cmp, v_cmp, cu_q, cu_k, T, Tc, l, d, sm_scale)

    bi_prod = select_topk_blocks_fused(
        q, k_cmp, lse, cu_q, cu_k,
        kernel_size=l, kernel_stride=d,
        selection_block_size=l_prime, top_k=n,
        init_blocks=init_blocks, local_blocks=local_blocks,
        sm_scale=sm_scale,
    )
    bi_chunk = select_topk_blocks_chunked(
        q, k_cmp, lse, cu_q, cu_k,
        kernel_size=l, kernel_stride=d,
        selection_block_size=l_prime, top_k=n,
        init_blocks=init_blocks, local_blocks=local_blocks,
        sm_scale=sm_scale,
        chunk_size=chunk_size,
    )

    assert bi_prod.shape == bi_chunk.shape, (bi_prod.shape, bi_chunk.shape)

    # Set-equal per query (ordering can differ on ties between scores).
    # Production currently emits blocks sorted by topk pick order, which is
    # deterministic on score ties (smaller block index wins via the
    # `min(candidates)` step in the kernel). Chunked uses an identical kernel
    # for the topk pick, so the ordering should also match — try exact
    # equality first, fall back to set-equal if there's any divergence.
    if not torch.equal(bi_prod, bi_chunk):
        # Set-equal compare per (kv_head, query).
        H_kv = bi_prod.shape[0]
        for h in range(H_kv):
            for t in range(T):
                a = set(bi_prod[h, t].tolist()) - {-1}
                b = set(bi_chunk[h, t].tolist()) - {-1}
                assert a == b, (
                    f"set mismatch h={h} t={t}: prod={sorted(a)}, chunk={sorted(b)}"
                )
