"""Eq. 8 unit tests — compression-block scores → selection-block scores.

The spatial-overlap weighted sum (paper Yuan et al. 2025 Eq. 8) is an easy
off-by-one trap when `l ≠ d` or `l ≠ l'`; isolated as a pure-Python unit
test before it gets folded into the full naive selection branch (A4).
"""
from __future__ import annotations

import torch

from nsa.modeling.attention.naive_nsa import (
    CompressionAggregator,
    _eq8_weights,
    eq8_aggregate,
)


def test_eq8_weights_match_paper_config() -> None:
    """Our locked config (l=32, d=16, l'=64) ⇒ weights [1, 2, 2, 2, 1]."""
    assert _eq8_weights(l=32, d=16, l_prime=64) == [1, 2, 2, 2, 1]


def test_eq8_weights_paper_degenerate_l_eq_l_prime_eq_d() -> None:
    """When l = l' = d, Eq. 8 reduces to identity — single weight [1]."""
    assert _eq8_weights(l=32, d=32, l_prime=32) == [1]


def test_eq8_weights_asymmetric() -> None:
    """(l=32, d=8, l'=64) ⇒ weights [1, 2, 3, 4, 4, 4, 4, 4, 3, 2, 1].

    Total = l'/d × l/d = 8 × 4 = 32. Cross-checked against paper Eq. 8 by
    direct enumeration; a flat-top trapezoid shape because the inner range
    `[0, l'/d) = [0, 8)` is wider than the outer `[0, l/d) = [0, 4)`.
    """
    assert _eq8_weights(l=32, d=8, l_prime=64) == [1, 2, 3, 4, 4, 4, 4, 4, 3, 2, 1]


def test_eq8_aggregate_hand_computed() -> None:
    """Downscaled (l=4, d=2, l'=8) — same [1,2,2,2,1] weight pattern as our config.

    Synthetic p_cmp[c] = c with T_c=11, so the hand-computed selection-block
    scores are easy to verify against the formula:
        p_slc[j] = Σ_k w[k] · p_cmp[stride·j − k],  w = [1,2,2,2,1], stride = 4.

    j=0 sees only valid index 0 (others clipped) → p_slc[0] = 1·0 = 0.
    j=1 sees indices {4,3,2,1,0}              → p_slc[1] = 1·4 + 2·3 + 2·2 + 2·1 + 1·0 = 16.
    j=2 sees indices {8,7,6,5,4}              → p_slc[2] = 1·8 + 2·7 + 2·6 + 2·5 + 1·4 = 48.
    """
    l, d, l_prime = 4, 2, 8
    T_c = 11
    p_cmp = torch.arange(T_c, dtype=torch.float32).unsqueeze(0)  # (1, T_c)
    p_slc = eq8_aggregate(p_cmp, l, d, l_prime)
    expected = torch.tensor([[0.0, 16.0, 48.0]])
    torch.testing.assert_close(p_slc, expected)


def test_eq8_aggregate_paper_degenerate_is_identity() -> None:
    """l = l' = d ⇒ stride 1 and weights [1]. Output is element-wise equal to input."""
    l, d, l_prime = 32, 32, 32
    p_cmp = torch.randn(2, 4, 7)
    p_slc = eq8_aggregate(p_cmp, l, d, l_prime)
    torch.testing.assert_close(p_slc, p_cmp)


def test_eq8_aggregate_matches_naive_loop() -> None:
    """Cross-check the unfold-based impl against a naive nested loop.

    The unfold implementation is the one we'll keep (cheap, vectorizable);
    the nested loop is just an "oracle for the oracle" at small T_c.
    """
    torch.manual_seed(0)
    l, d, l_prime = 32, 16, 64
    T_c = 100
    p_cmp = torch.randn(2, 4, T_c)

    p_slc_unfold = eq8_aggregate(p_cmp, l, d, l_prime)

    weights = _eq8_weights(l, d, l_prime)
    K = len(weights)
    stride = l_prime // d
    T_s = p_slc_unfold.shape[-1]
    p_slc_naive = torch.zeros_like(p_slc_unfold)
    for j in range(T_s):
        for k in range(K):
            idx = stride * j - k
            if 0 <= idx < T_c:
                p_slc_naive[..., j] = p_slc_naive[..., j] + weights[k] * p_cmp[..., idx]

    torch.testing.assert_close(p_slc_unfold, p_slc_naive)


def test_eq8_aggregate_asymmetric_hand_computed() -> None:
    """(l=32, d=8, l'=64) hand-computed for selection block j=1, weights [1,2,3,4,4,4,4,4,3,2,1].

    With p_cmp[c] = c, T_c = 20, stride = l'/d = 8:
      j=1 walks comp indices {8, 7, 6, 5, 4, 3, 2, 1, 0, −1, −2}
      Valid (0 ≤ idx < T_c): {8..0}; invalid → 0 contribution.
      p_slc[1] = 1·8 + 2·7 + 3·6 + 4·5 + 4·4 + 4·3 + 4·2 + 4·1 + 3·0 + 0 + 0 = 100.
    """
    l, d, l_prime = 32, 8, 64
    T_c = 20
    p_cmp = torch.arange(T_c, dtype=torch.float32).unsqueeze(0)
    p_slc = eq8_aggregate(p_cmp, l, d, l_prime)
    # Hand-computed: j=0 → 1·0 = 0; j=1 → 100; j=2 → big sum below.
    # j=2 walks {16,15,...,6}, all valid:
    #   p_slc[2] = 1·16 + 2·15 + 3·14 + 4·13 + 4·12 + 4·11 + 4·10 + 4·9 + 3·8 + 2·7 + 1·6
    #            = 16 + 30 + 42 + 52 + 48 + 44 + 40 + 36 + 24 + 14 + 6 = 352.
    expected = torch.tensor([[0.0, 100.0, 352.0]])
    torch.testing.assert_close(p_slc, expected)


def test_eq8_aggregate_num_blocks_right_pads_for_partial_last_block() -> None:
    """When `T_doc` isn't a multiple of `l'`, the last selection block is partial.
    Passing `num_blocks=ceil(T_doc/l')` right-pads the source so that block exists.

    Concrete: T_c=11 has natural T_s=3 (sees indices [0,4], [4,8], [8,12 clipped]).
    Asking for num_blocks=4 should append an extra selection block whose comp
    contributions all fall past T_c → all zero.
    """
    l, d, l_prime = 4, 2, 8
    T_c = 11
    p_cmp = torch.arange(T_c, dtype=torch.float32).unsqueeze(0)
    p_slc_natural = eq8_aggregate(p_cmp, l, d, l_prime)
    p_slc_extra = eq8_aggregate(p_cmp, l, d, l_prime, num_blocks=4)
    assert p_slc_natural.shape[-1] == 3
    assert p_slc_extra.shape[-1] == 4
    torch.testing.assert_close(p_slc_extra[..., :3], p_slc_natural)
    # j=3 walks comp indices {12, 11, 10, 9, 8} — only 8, 9, 10 are valid (T_c=11).
    # p_slc[3] = w[2]*p_cmp[10] + w[3]*p_cmp[9] + w[4]*p_cmp[8] = 2*10 + 2*9 + 1*8 = 46.
    torch.testing.assert_close(p_slc_extra[..., 3], torch.tensor([46.0]))


# --- CompressionAggregator (A2) -------------------------------------------

def _make_aggregator(num_kv_heads=2, head_dim=4, block_size=4, stride=2, mlp_hidden=None):
    torch.manual_seed(0)
    return CompressionAggregator(
        num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=block_size, stride=stride,
        mlp_hidden=mlp_hidden,
    )


def test_aggregator_unpacked_shape() -> None:
    """Single doc per batch row: T_c per row = (T - l) // d + 1."""
    B, T, H_kv, D, l, d = 2, 12, 2, 4, 4, 2
    agg = _make_aggregator(num_kv_heads=H_kv, head_dim=D, block_size=l, stride=d)
    x = torch.randn(B, T, H_kv, D)
    x_cmp, cu_cmp = agg(x)
    expected_T_c_per_doc = (T - l) // d + 1                              # 5
    assert x_cmp.shape == (B * expected_T_c_per_doc, H_kv, D)
    expected_cu_cmp = torch.tensor([0, 5, 10], dtype=torch.int32)
    torch.testing.assert_close(cu_cmp, expected_cu_cmp)


def test_aggregator_packed_cu_seqlens() -> None:
    """Packed multi-doc input: each doc gets its own compressed length."""
    B, T, H_kv, D, l, d = 1, 16, 2, 4, 4, 2
    agg = _make_aggregator(num_kv_heads=H_kv, head_dim=D, block_size=l, stride=d)
    x = torch.randn(B, T, H_kv, D)
    # Three docs of lengths 8, 5, 3 in a 16-token packed row (8+5+3=16).
    cu = torch.tensor([0, 8, 13, 16], dtype=torch.int32)
    x_cmp, cu_cmp = agg(x, cu_seqlens=cu)
    # Expected per-doc T_c: (8-4)/2+1=3, (5-4)/2+1=1, (3-4)/2+1=0 (clamped).
    expected_cu_cmp = torch.tensor([0, 3, 4, 4], dtype=torch.int32)
    torch.testing.assert_close(cu_cmp, expected_cu_cmp)
    assert x_cmp.shape == (4, H_kv, D)


def test_aggregator_no_block_crosses_doc_boundary() -> None:
    """Verify by construction: the doc-boundary token's signature never appears
    in any compressed output. We zero all tokens except the boundary token,
    set proj_out to identity-friendly form, and check that no compressed
    output contains the boundary signal."""
    B, T, H_kv, D, l, d = 1, 16, 1, 4, 4, 2
    # Use the wide-hidden variant so the identity-bypass trick below fits;
    # the doc-boundary semantics this test validates are independent of
    # the MLP hidden dim.
    agg = _make_aggregator(num_kv_heads=H_kv, head_dim=D, block_size=l, stride=d, mlp_hidden=l * D)
    # Bypass the MLP: zero the intra-pos and replace projections with identity-like
    # so that the output of each compressed block is the mean of its tokens.
    with torch.no_grad():
        agg.intra_pos.zero_()
        # proj_in: (l*D) -> (l*D), set as identity scaled by 1/l so flatten+identity gives the mean.
        agg.proj_in.weight.copy_(torch.eye(l * D) / l)
        # proj_out: (l*D) -> D, set as a "block-mean" matrix that sums over the block dim.
        # For a flattened block (l*D), proj_out should produce the mean of l vectors.
        # That's W of shape (D, l*D) where W[i, j*D + i] = 1 (sum over j) — but mean
        # baked in via /l above. So summing here recovers the true mean.
        W = torch.zeros(D, l * D)
        for j in range(l):
            for i in range(D):
                W[i, j * D + i] = 1.0
        agg.proj_out.weight.copy_(W)

    # Distinctive value at the doc boundary; everything else zero.
    x = torch.zeros(B, T, H_kv, D)
    boundary_token = 7  # last token of doc 0
    sentinel = 999.0
    x[0, boundary_token, 0, 0] = sentinel
    cu = torch.tensor([0, 8, 16], dtype=torch.int32)  # docs of length 8 and 8

    x_cmp, cu_cmp = agg(x, cu_seqlens=cu)
    # Doc 0 has 3 compressed positions; only the LAST should contain the sentinel
    # (block covers tokens [4..7]). Doc 1 has 3 compressed positions; NONE should.
    assert cu_cmp.tolist() == [0, 3, 6]
    doc0_cmp = x_cmp[0:3, 0, 0]    # (3,)
    doc1_cmp = x_cmp[3:6, 0, 0]    # (3,) — must NOT see sentinel from doc 0
    assert doc0_cmp[2].item() == sentinel / l                # block covers 4..7 (mean of one nonzero)
    assert doc1_cmp.abs().max().item() == 0.0                # nothing leaked across boundary


def test_aggregator_short_doc_yields_no_blocks() -> None:
    """A doc shorter than block_size produces zero compressed positions."""
    B, T, H_kv, D, l, d = 1, 4, 2, 4, 8, 4
    agg = _make_aggregator(num_kv_heads=H_kv, head_dim=D, block_size=l, stride=d)
    x = torch.randn(B, T, H_kv, D)
    cu = torch.tensor([0, 4], dtype=torch.int32)  # one doc, length 4 < block_size 8
    x_cmp, cu_cmp = agg(x, cu_seqlens=cu)
    assert x_cmp.shape == (0, H_kv, D)
    assert cu_cmp.tolist() == [0, 0]


def test_aggregator_gradients_flow() -> None:
    """All learnable params receive non-zero gradient on a random input."""
    B, T, H_kv, D, l, d = 1, 12, 2, 4, 4, 2
    agg = _make_aggregator(num_kv_heads=H_kv, head_dim=D, block_size=l, stride=d)
    x = torch.randn(B, T, H_kv, D, requires_grad=True)
    x_cmp, _ = agg(x)
    x_cmp.sum().backward()
    assert agg.intra_pos.grad is not None and agg.intra_pos.grad.abs().sum() > 0
    assert agg.proj_in.weight.grad.abs().sum() > 0
    assert agg.proj_out.weight.grad.abs().sum() > 0
    assert x.grad is not None and x.grad.abs().sum() > 0
