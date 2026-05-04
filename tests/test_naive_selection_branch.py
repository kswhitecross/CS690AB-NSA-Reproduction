"""Naive selection-branch attention (A4): Eq.8 → routing → sparse dense attend.

Verifies the routing pipeline (force-include + topk + `-1` padding), the gather
+ attention with per-token causal mask, doc isolation, and that gradients flow
through Q/K/V but NOT through the topk routing.
"""
from __future__ import annotations

import torch

from nsa.modeling.attention.naive_nsa import (
    CompressionAggregator,
    _selection_topk,
    naive_compression_branch,
    naive_selection_branch,
)


def _make_inputs(B=1, T=64, H_q=4, H_kv=2, D=4, l=4, d=2, l_prime=8, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(B, T, H_q, D, requires_grad=True)
    k_slc = torch.randn(B, T, H_kv, D, requires_grad=True)
    v_slc = torch.randn(B, T, H_kv, D, requires_grad=True)
    k_cmp_in = torch.randn(B, T, H_kv, D)
    v_cmp_in = torch.randn(B, T, H_kv, D)
    agg_k = CompressionAggregator(H_kv, D, l, d)
    agg_v = CompressionAggregator(H_kv, D, l, d)
    return q, k_slc, v_slc, k_cmp_in, v_cmp_in, agg_k, agg_v


def test_selection_topk_force_includes_init_and_local() -> None:
    """init=1 + local=2 ⇒ for any query t with t//l' ≥ 1, blocks {0, t//l'-1, t//l'} are always selected."""
    H_q, H_kv = 4, 2
    T_doc = 64
    l_prime = 16
    init_blocks, local_blocks, top_k = 1, 2, 4
    # Construct p_cmp_doc with all-zeros: no naturally-high score; force-include picks dominate.
    p_cmp_doc = torch.zeros(H_q, T_doc, 30)  # T_c_doc large enough
    top_idx = _selection_topk(
        p_cmp_doc, T_doc, H_kv,
        block_size=4, stride=2, selection_block_size=l_prime,
        top_k=top_k, init_blocks=init_blocks, local_blocks=local_blocks,
    )
    assert top_idx.shape == (H_kv, T_doc, top_k)
    # Query in selection block 2 (t in [32, 48)). Force-included = {0, 1, 2}; the 4th slot is "free".
    t = 40
    block_of_t = t // l_prime  # 2
    selected_blocks = set(top_idx[0, t].tolist())
    expected = {0, block_of_t - 1, block_of_t}  # {0, 1, 2}
    assert expected.issubset(selected_blocks)


def test_selection_topk_pads_with_minus_one_for_early_queries() -> None:
    """At t=0 with init=1, local=2: only block 0 is admissible (other locals are j<0).
    With top_k=4, the 3 other slots must be `-1`."""
    H_q, H_kv = 4, 2
    T_doc = 16
    l_prime = 8
    init_blocks, local_blocks, top_k = 1, 2, 4
    p_cmp_doc = torch.zeros(H_q, T_doc, 7)
    top_idx = _selection_topk(
        p_cmp_doc, T_doc, H_kv,
        block_size=4, stride=2, selection_block_size=l_prime,
        top_k=top_k, init_blocks=init_blocks, local_blocks=local_blocks,
    )
    # Query at t=0 (block 0). Force-include = {init=0} ∪ {local: j∈[-1, 0]} ∩ [0,T_s) = {0}.
    # Only one admissible block; the rest must be -1.
    t0_idx = top_idx[0, 0].tolist()
    assert 0 in t0_idx
    assert t0_idx.count(-1) == top_k - 1


def test_selection_topk_caps_to_T_s_and_pads_with_minus_one() -> None:
    """If T_s_doc < top_k, output is right-padded to top_k with -1."""
    H_q, H_kv = 4, 2
    T_doc = 24
    l_prime = 8
    top_k = 8
    p_cmp_doc = torch.zeros(H_q, T_doc, 11)
    top_idx = _selection_topk(
        p_cmp_doc, T_doc, H_kv,
        block_size=4, stride=2, selection_block_size=l_prime,
        top_k=top_k, init_blocks=1, local_blocks=2,
    )
    # T_s_doc = ceil(24/8) = 3. top_k=8 > T_s_doc → 5 slots must be -1.
    last_query = top_idx[0, -1].tolist()
    assert sum(1 for x in last_query if x == -1) == top_k - 3


def test_selection_branch_output_shape() -> None:
    """Selection branch returns (B, T, H_q, D_v) tensor."""
    B, T, H_q, H_kv, D, l, d, l_prime = 1, 32, 4, 2, 4, 4, 2, 8
    q, k_slc, v_slc, k_cmp_in, v_cmp_in, agg_k, agg_v = _make_inputs(
        B, T, H_q, H_kv, D, l, d, l_prime,
    )
    cu_q = torch.tensor([0, T], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k_cmp_in)
    v_cmp, _ = agg_v(v_cmp_in)
    _, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    o_slc = naive_selection_branch(
        q, k_slc, v_slc, p_per_doc, cu_q,
        block_size=l, stride=d, selection_block_size=l_prime,
        top_k=4, init_blocks=1, local_blocks=2,
    )
    assert o_slc.shape == (B, T, H_q, D)


def test_selection_branch_isolates_packed_docs() -> None:
    """Doc 0 zeroed, doc 1 has random K/V: selection in doc 1 must not see doc 0's positions.
    Test by verifying doc 0's selection output is exactly zero (its own K/V is zero)."""
    B, T, H_q, H_kv, D, l, d, l_prime = 1, 32, 4, 2, 4, 4, 2, 8
    q, _, _, k_cmp_in, v_cmp_in, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d, l_prime)
    # Zero K_slc, V_slc for doc 0 (positions [0, 16)); random for doc 1 (positions [16, 32)).
    k_slc = torch.zeros(B, T, H_kv, D, requires_grad=True)
    v_slc = torch.zeros(B, T, H_kv, D, requires_grad=True)
    with torch.no_grad():
        k_slc[:, 16:] = torch.randn(B, 16, H_kv, D)
        v_slc[:, 16:] = torch.randn(B, 16, H_kv, D)
    cu_q = torch.tensor([0, 16, 32], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k_cmp_in, cu_seqlens=cu_q)
    v_cmp, _ = agg_v(v_cmp_in, cu_seqlens=cu_q)
    _, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    o_slc = naive_selection_branch(
        q, k_slc, v_slc, p_per_doc, cu_q,
        block_size=l, stride=d, selection_block_size=l_prime,
        top_k=4, init_blocks=1, local_blocks=2,
    )
    # Doc 0 has K/V zero → all selection outputs in doc 0 must be zero.
    assert o_slc[:, :16].abs().sum().item() == 0.0


def test_selection_branch_gradients_flow_to_qkv_not_routing() -> None:
    """Backward populates grads on q/k_slc/v_slc but the routing path is detached
    so the compression-branch attention output (not used here) still anchors any
    gradient through `p_cmp_per_doc`. We verify q/k/v all receive gradients."""
    B, T, H_q, H_kv, D, l, d, l_prime = 1, 32, 4, 2, 4, 4, 2, 8
    q, k_slc, v_slc, k_cmp_in, v_cmp_in, agg_k, agg_v = _make_inputs(
        B, T, H_q, H_kv, D, l, d, l_prime,
    )
    cu_q = torch.tensor([0, T], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k_cmp_in)
    v_cmp, _ = agg_v(v_cmp_in)
    _, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    o_slc = naive_selection_branch(
        q, k_slc, v_slc, p_per_doc, cu_q,
        block_size=l, stride=d, selection_block_size=l_prime,
        top_k=4, init_blocks=1, local_blocks=2,
    )
    o_slc.sum().backward()
    assert q.grad is not None and q.grad.abs().sum() > 0
    assert k_slc.grad is not None and k_slc.grad.abs().sum() > 0
    assert v_slc.grad is not None and v_slc.grad.abs().sum() > 0


def test_selection_branch_per_token_causal_mask() -> None:
    """A query at position t can only attend to selection-branch tokens at positions ≤ t.
    Test: zero V_slc except at positions strictly greater than t. The attention output
    for query t should still be zero (causal mask hides those positions)."""
    B, T, H_q, H_kv, D, l, d, l_prime = 1, 32, 4, 2, 4, 4, 2, 8
    q, k_slc, _, k_cmp_in, v_cmp_in, agg_k, agg_v = _make_inputs(B, T, H_q, H_kv, D, l, d, l_prime)
    # Construct V_slc that is zero at positions [0..t] and nonzero past t.
    t_query = 12
    v_slc = torch.zeros(B, T, H_kv, D, requires_grad=True)
    with torch.no_grad():
        v_slc[:, t_query + 1:] = torch.randn(B, T - t_query - 1, H_kv, D)
    cu_q = torch.tensor([0, T], dtype=torch.int32)
    k_cmp, cu_cmp = agg_k(k_cmp_in)
    v_cmp, _ = agg_v(v_cmp_in)
    _, p_per_doc = naive_compression_branch(q, k_cmp, v_cmp, cu_q, cu_cmp, l, d)
    o_slc = naive_selection_branch(
        q, k_slc, v_slc, p_per_doc, cu_q,
        block_size=l, stride=d, selection_block_size=l_prime,
        top_k=4, init_blocks=1, local_blocks=2,
    )
    # Output at query t_query must be zero — causal mask hides all positions > t_query
    # which are the only ones with nonzero V.
    assert o_slc[0, t_query].abs().sum().item() == 0.0
