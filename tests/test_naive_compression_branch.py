"""Naive compression-branch attention (A3): block-aligned causal mask + GQA + per-doc.

Verifies the per-doc loop respects boundaries, early queries get zero output,
softmax rows are well-formed where causally visible, and gradients flow.
"""
from __future__ import annotations

import torch

from nsa.modeling.attention.naive_nsa import (
    CompressionAggregator,
    naive_compression_branch,
)


def _make_inputs(B=1, T=12, H_q=4, H_kv=2, D=4, l=4, d=2, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(B, T, H_q, D, requires_grad=True)
    k = torch.randn(B, T, H_kv, D)
    v = torch.randn(B, T, H_kv, D)
    agg_k = CompressionAggregator(H_kv, D, l, d)
    agg_v = CompressionAggregator(H_kv, D, l, d)
    return q, k, v, agg_k, agg_v


def test_compression_branch_unpacked_shapes() -> None:
    """Unpacked single-doc-per-row inputs produce the right output shape."""
    B, T, H_q, H_kv, D, l, d = 2, 12, 4, 2, 4, 4, 2
    q, k, v, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d)
    cu_q = torch.tensor([0, 12, 24], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k)
    v_cmp, _ = agg_v(v)
    o_cmp, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    assert o_cmp.shape == (B, T, H_q, D)
    assert len(p_per_doc) == 2
    T_c_doc = (T - l) // d + 1                                         # 5
    for p in p_per_doc:
        assert p.shape == (H_q, T, T_c_doc)


def test_compression_branch_zero_for_early_queries() -> None:
    """Queries at t < l-1 see no compressed blocks → output and p_cmp are zero."""
    B, T, H_q, H_kv, D, l, d = 1, 16, 4, 2, 4, 4, 2
    q, k, v, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d)
    cu_q = torch.tensor([0, 16], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k)
    v_cmp, _ = agg_v(v)
    o_cmp, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    # First l-1 = 3 queries see no blocks (block 0 ends at token 3, visible at t=3).
    assert o_cmp[0, : l - 1].abs().sum().item() == 0.0
    assert p_per_doc[0][:, : l - 1].abs().sum().item() == 0.0
    # Token at t = l-1 = 3 should see exactly one block.
    p_at_boundary = p_per_doc[0][:, l - 1]                              # (H_q, T_c_doc)
    nonzero_per_q = (p_at_boundary > 0).sum(dim=-1)                     # (H_q,)
    assert (nonzero_per_q == 1).all().item()


def test_compression_branch_softmax_rows_sum_to_one_when_visible() -> None:
    """Every causally-visible p_cmp row sums to 1 (NaN-safe softmax)."""
    B, T, H_q, H_kv, D, l, d = 1, 32, 4, 2, 4, 4, 2
    q, k, v, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d)
    cu_q = torch.tensor([0, 32], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k)
    v_cmp, _ = agg_v(v)
    _, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    p = p_per_doc[0]                                                    # (H_q, T, T_c_doc)
    row_sums = p.sum(dim=-1)                                            # (H_q, T)
    visible = row_sums > 0                                              # rows that aren't all-zero
    torch.testing.assert_close(
        row_sums[visible],
        torch.ones_like(row_sums[visible]),
        atol=1e-6, rtol=1e-6,
    )


def test_compression_branch_packed_respects_doc_boundaries() -> None:
    """Two docs packed: each query sees only its own doc's compression keys."""
    B, T, H_q, H_kv, D, l, d = 1, 16, 4, 2, 4, 4, 2
    q, k, v, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d)
    cu_q = torch.tensor([0, 8, 16], dtype=torch.int32)                  # docs of length 8 each
    k_cmp, cu_cmp = agg_k(k, cu_seqlens=cu_q)
    v_cmp, _ = agg_v(v, cu_seqlens=cu_q)
    # Each doc has T_c = (8 - 4) / 2 + 1 = 3 compressed positions.
    assert cu_cmp.tolist() == [0, 3, 6]
    _, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    assert len(p_per_doc) == 2
    # Each doc's p_cmp has T_c_doc = 3 columns (per-doc, not the full 6).
    for p in p_per_doc:
        assert p.shape == (H_q, 8, 3)


def test_compression_branch_short_doc_has_empty_p_cmp() -> None:
    """A doc shorter than l produces an empty per-doc p_cmp and zero output."""
    B, T, H_q, H_kv, D, l, d = 1, 6, 4, 2, 4, 4, 2
    q, k, v, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d)
    cu_q = torch.tensor([0, 3, 6], dtype=torch.int32)                   # both docs length 3 < l
    k_cmp, cu_cmp = agg_k(k, cu_seqlens=cu_q)
    v_cmp, _ = agg_v(v, cu_seqlens=cu_q)
    assert cu_cmp.tolist() == [0, 0, 0]
    o_cmp, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    # All queries are in too-short docs → output is everywhere zero.
    assert o_cmp.abs().sum().item() == 0.0
    for p in p_per_doc:
        assert p.shape[-1] == 0


def test_compression_branch_gradients_flow() -> None:
    """Backward pass produces non-zero gradients on q, K_cmp inputs, and aggregator params."""
    B, T, H_q, H_kv, D, l, d = 1, 16, 4, 2, 4, 4, 2
    q, k, v, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d)
    k.requires_grad_(True)
    v.requires_grad_(True)
    cu_q = torch.tensor([0, 16], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k)
    v_cmp, _ = agg_v(v)
    o_cmp, _ = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    o_cmp.sum().backward()
    assert q.grad is not None and q.grad.abs().sum() > 0
    assert k.grad is not None and k.grad.abs().sum() > 0
    assert v.grad is not None and v.grad.abs().sum() > 0
    assert agg_k.proj_in.weight.grad.abs().sum() > 0
    assert agg_v.proj_in.weight.grad.abs().sum() > 0
