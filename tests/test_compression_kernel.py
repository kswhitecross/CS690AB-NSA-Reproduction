"""Parity tests for the compression-attention Triton kernel (B-alpha)."""
from __future__ import annotations

import math

import pytest
import torch

from nsa.modeling.attention.kernels.compressed_attention import compressed_attention
from nsa.modeling.attention.naive_nsa import naive_compression_branch

_TOL = dict(atol=1e-2, rtol=1e-2)


def _make_inputs(
    B: int, T: int, H_q: int, H_kv: int, D: int,
    l: int, d: int,
    *,
    seed: int = 0,
    multi_doc: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Build packed (q, k_cmp, v_cmp, cu_seqlens_q, cu_seqlens_k).

    K and V are independently compressed sequences (we compute attention
    against them — the aggregator MLP itself isn't part of B-alpha). For
    multi-doc, batch row 0 is split into two random-length docs.
    """
    torch.manual_seed(seed)
    G = H_q // H_kv

    # Build cu_seqlens_q: token boundaries.
    if multi_doc and B == 1 and T >= 2 * l:
        split = max(l + 1, T // 3)
        cu_q = torch.tensor([0, split, T], dtype=torch.int32, device=device)
    else:
        cu_q = torch.arange(B + 1, device=device, dtype=torch.int32) * T

    # cu_seqlens_k follows from per-doc T_c = max(0, (T_doc - l) // d + 1).
    doc_lens = (cu_q[1:] - cu_q[:-1]).tolist()
    tc_per_doc = [max(0, (Td - l) // d + 1) for Td in doc_lens]
    cu_k = torch.tensor([0] + list(_cumsum(tc_per_doc)), dtype=torch.int32, device=device)
    T_c_total = cu_k[-1].item()

    q = torch.randn(B * T, H_q, D, dtype=dtype, device=device, requires_grad=True)
    k = torch.randn(T_c_total, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    v = torch.randn(T_c_total, H_kv, D, dtype=dtype, device=device, requires_grad=True)
    return q, k, v, cu_q, cu_k


def _cumsum(xs: list[int]) -> list[int]:
    out, acc = [], 0
    for x in xs:
        acc += x
        out.append(acc)
    return out


def _naive_reference_packed(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_q: torch.Tensor, cu_k: torch.Tensor,
    B: int, T: int, l: int, d: int,
):
    """Wrap naive_compression_branch with the (B, T, H, D) layout it expects.

    Returns o reshaped to (T_q_total, H_q, D_v) and discards p_cmp_per_doc."""
    q_b = q.view(B, T, q.shape[1], q.shape[2])
    o, p = naive_compression_branch(
        q_b, k, v, cu_q, cu_k, l, d,
    )
    o_flat = o.reshape(B * T, q.shape[1], q.shape[2])
    return o_flat, p


@pytest.mark.parametrize(
    "B,T,H_q,H_kv,D,l,d",
    [
        (1, 256, 4, 1, 64, 32, 16),
        (1, 256, 8, 2, 64, 32, 16),
        (2, 128, 4, 1, 64, 32, 16),
        (1, 384, 16, 4, 64, 32, 16),
    ],
)
def test_compressed_attention_fwd_parity_single_doc(B, T, H_q, H_kv, D, l, d):
    q, k, v, cu_q, cu_k = _make_inputs(B, T, H_q, H_kv, D, l, d)
    sm_scale = 1.0 / math.sqrt(D)
    max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    max_seqlen_k = int((cu_k[1:] - cu_k[:-1]).max().item())

    o_triton, _ = compressed_attention(
        q, k, v, cu_q, cu_k, max_seqlen_q, max_seqlen_k, l, d, sm_scale,
    )
    o_naive, _ = _naive_reference_packed(q, k, v, cu_q, cu_k, B, T, l, d)

    # The kernel zero-inits its output so the first (l-1) queries of each
    # doc (no visible compressed block) match the naive impl's zero output.
    diff = (o_triton.float() - o_naive.float()).abs()
    assert torch.allclose(o_triton.float(), o_naive.float(), **_TOL), (
        f"max diff {diff.max().item()}"
    )


@pytest.mark.parametrize(
    "B,T,H_q,H_kv,D,l,d",
    [
        (1, 256, 4, 1, 64, 32, 16),
        (1, 256, 8, 2, 64, 32, 16),
        (2, 128, 4, 1, 64, 32, 16),
    ],
)
def test_compressed_attention_bwd_parity(B, T, H_q, H_kv, D, l, d):
    # Two parallel inputs sharing values + grad_outputs, one for triton, one for naive.
    q, k, v, cu_q, cu_k = _make_inputs(B, T, H_q, H_kv, D, l, d, seed=7)
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    sm_scale = 1.0 / math.sqrt(D)
    max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    max_seqlen_k = int((cu_k[1:] - cu_k[:-1]).max().item())

    o_triton, _ = compressed_attention(
        q, k, v, cu_q, cu_k, max_seqlen_q, max_seqlen_k, l, d, sm_scale,
    )
    o_naive, _ = _naive_reference_packed(q2, k2, v2, cu_q, cu_k, B, T, l, d)

    # Make grad_output non-zero for queries that have visible blocks
    # (otherwise dQ for the first l-1 queries should be zero in both;
    # numerical noise in the kernel's masked rows shouldn't matter).
    grad_o = torch.randn_like(o_triton)
    o_triton.backward(grad_o)
    o_naive.backward(grad_o)

    # bf16 backward through three matmuls accumulates per-element noise
    # of order 1/256 ≈ 4e-3 *of the contribution magnitude*. Absolute diffs
    # on small entries can therefore exceed 1e-2 even when the kernel is
    # bit-equivalent in design. The meaningful parity check is "max abs
    # diff is small relative to the maximum gradient magnitude" — i.e.
    # the kernel and naive agree to within ~1% of the dynamic range.
    def _max_rel(gt, gn):
        diff = (gt.float() - gn.float()).abs().max().item()
        ref = gn.float().abs().max().item()
        return diff / max(ref, 1e-3)

    assert _max_rel(q.grad, q2.grad) < 1e-2, \
        f"dQ rel-to-max diff {_max_rel(q.grad, q2.grad):.4f}"
    assert _max_rel(k.grad, k2.grad) < 1e-2, \
        f"dK rel-to-max diff {_max_rel(k.grad, k2.grad):.4f}"
    assert _max_rel(v.grad, v2.grad) < 1e-2, \
        f"dV rel-to-max diff {_max_rel(v.grad, v2.grad):.4f}"


def test_compressed_attention_fwd_parity_multi_doc():
    B, T, H_q, H_kv, D, l, d = 1, 384, 16, 4, 64, 32, 16
    q, k, v, cu_q, cu_k = _make_inputs(
        B, T, H_q, H_kv, D, l, d, multi_doc=True,
    )
    sm_scale = 1.0 / math.sqrt(D)
    max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    max_seqlen_k = int((cu_k[1:] - cu_k[:-1]).max().item())
    o_triton, _ = compressed_attention(
        q, k, v, cu_q, cu_k, max_seqlen_q, max_seqlen_k, l, d, sm_scale,
    )
    o_naive, _ = _naive_reference_packed(q, k, v, cu_q, cu_k, B, T, l, d)
    assert torch.allclose(o_triton.float(), o_naive.float(), **_TOL)
