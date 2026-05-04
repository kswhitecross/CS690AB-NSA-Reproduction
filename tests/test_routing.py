"""B-beta-1 PyTorch routing fallback parity vs the naive selection topk path."""
from __future__ import annotations

import math

import pytest
import torch

from nsa.modeling.attention.kernels.compressed_attention import compressed_attention
from nsa.modeling.attention.kernels.scores import (
    select_topk_blocks_fused,
    select_topk_blocks_pytorch,
)
from nsa.modeling.attention.naive_nsa import (
    _selection_topk,
    naive_compression_branch,
)


@pytest.mark.parametrize(
    "B,T,H_q,H_kv,D,l,d,l_prime,n,init_blocks,local_blocks",
    [
        (1, 256, 4, 1, 64, 32, 16, 64, 4, 1, 2),
        (1, 384, 16, 4, 64, 32, 16, 64, 8, 1, 2),
        (2, 192, 8, 2, 64, 32, 16, 64, 6, 1, 2),
    ],
)
def test_select_topk_blocks_matches_naive_topk(
    B, T, H_q, H_kv, D, l, d, l_prime, n, init_blocks, local_blocks,
):
    torch.manual_seed(13)
    device = "cuda"
    dtype = torch.bfloat16

    cu_q = torch.arange(B + 1, device=device, dtype=torch.int32) * T
    Tc = (T - l) // d + 1
    cu_k = torch.tensor(
        [0] + [(i + 1) * Tc for i in range(B)], dtype=torch.int32, device=device,
    )

    q = torch.randn(B * T, H_q, D, dtype=dtype, device=device)
    k_cmp = torch.randn(Tc * B, H_kv, D, dtype=dtype, device=device)
    v_cmp = torch.randn(Tc * B, H_kv, D, dtype=dtype, device=device)

    sm_scale = 1.0 / math.sqrt(D)

    # Naive path: compute p_cmp via naive_compression_branch, then run _selection_topk per doc.
    q_b = q.view(B, T, H_q, D)
    _, p_cmp_per_doc = naive_compression_branch(q_b, k_cmp, v_cmp, cu_q, cu_k, l, d)

    expected = q.new_full((H_kv, B * T, n), -1, dtype=torch.int32)
    cu_q_l = cu_q.tolist()
    for i, p_cmp_doc in enumerate(p_cmp_per_doc):
        q_start = cu_q_l[i]
        T_doc = cu_q_l[i + 1] - q_start
        if T_doc == 0:
            continue
        idx = _selection_topk(
            p_cmp_doc, T_doc, H_kv, l, d, l_prime, n, init_blocks, local_blocks,
        )
        expected[:, q_start:q_start + T_doc, :] = idx.to(torch.int32)

    actual = select_topk_blocks_pytorch(
        q, k_cmp, cu_q, cu_k,
        kernel_size=l, kernel_stride=d, selection_block_size=l_prime,
        top_k=n, init_blocks=init_blocks, local_blocks=local_blocks,
        sm_scale=sm_scale,
    )

    # top-n is set-valued (the order within the n picks is a tiebreaker that
    # depends on softmax ordering); compare as sorted sets per (kv-head, query).
    actual_sorted, _ = actual.sort(dim=-1)
    expected_sorted, _ = expected.sort(dim=-1)
    assert torch.equal(actual_sorted, expected_sorted), (
        f"index mismatch: count diff = "
        f"{(actual_sorted != expected_sorted).sum().item()}/{actual_sorted.numel()}"
    )


@pytest.mark.parametrize(
    "B,T,H_q,H_kv,D,l,d,l_prime,n,init_blocks,local_blocks",
    [
        (1, 256, 4, 1, 64, 32, 16, 64, 4, 1, 2),
        (1, 384, 16, 4, 64, 32, 16, 64, 8, 1, 2),
        (2, 192, 8, 2, 64, 32, 16, 64, 6, 1, 2),
    ],
)
def test_select_topk_blocks_fused_matches_pytorch(
    B, T, H_q, H_kv, D, l, d, l_prime, n, init_blocks, local_blocks,
):
    """Fused B-beta-2 must produce the same set of block_indices per query as the PyTorch fallback."""
    torch.manual_seed(17)
    device = "cuda"
    dtype = torch.bfloat16

    cu_q = torch.arange(B + 1, device=device, dtype=torch.int32) * T
    Tc = (T - l) // d + 1
    cu_k = torch.tensor(
        [0] + [(i + 1) * Tc for i in range(B)], dtype=torch.int32, device=device,
    )

    q = torch.randn(B * T, H_q, D, dtype=dtype, device=device)
    k_cmp = torch.randn(Tc * B, H_kv, D, dtype=dtype, device=device)
    v_cmp = torch.randn(Tc * B, H_kv, D, dtype=dtype, device=device)

    sm_scale = 1.0 / math.sqrt(D)
    max_seqlen_q = T
    max_seqlen_k = Tc

    # Need real LSE from the kernel.
    _, lse = compressed_attention(
        q, k_cmp, v_cmp, cu_q, cu_k, max_seqlen_q, max_seqlen_k, l, d, sm_scale,
    )

    fused = select_topk_blocks_fused(
        q, k_cmp, lse, cu_q, cu_k,
        kernel_size=l, kernel_stride=d, selection_block_size=l_prime,
        top_k=n, init_blocks=init_blocks, local_blocks=local_blocks,
        sm_scale=sm_scale,
    )
    fallback = select_topk_blocks_pytorch(
        q, k_cmp, cu_q, cu_k,
        kernel_size=l, kernel_stride=d, selection_block_size=l_prime,
        top_k=n, init_blocks=init_blocks, local_blocks=local_blocks,
        sm_scale=sm_scale,
    )

    a, _ = fused.sort(dim=-1)
    b, _ = fallback.sort(dim=-1)
    assert torch.equal(a, b), (
        f"fused vs fallback mismatch at "
        f"{(a != b).sum().item()}/{a.numel()} entries"
    )


def test_select_topk_blocks_no_grad():
    """Routing must not produce autograd state."""
    device = "cuda"
    B, T, H_q, H_kv, D, l, d, l_prime, n = 1, 128, 4, 1, 64, 32, 16, 64, 4
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=device)
    Tc = (T - l) // d + 1
    cu_k = torch.tensor([0, Tc], dtype=torch.int32, device=device)
    q = torch.randn(B * T, H_q, D, dtype=torch.bfloat16, device=device, requires_grad=True)
    k_cmp = torch.randn(Tc, H_kv, D, dtype=torch.bfloat16, device=device, requires_grad=True)
    out = select_topk_blocks_pytorch(
        q, k_cmp, cu_q, cu_k,
        kernel_size=l, kernel_stride=d, selection_block_size=l_prime,
        top_k=n, init_blocks=1, local_blocks=2,
    )
    assert not out.requires_grad
    assert out.grad_fn is None
