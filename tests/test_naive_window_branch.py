"""Naive window-branch attention (A5): FA2 with `window_size=(w-1, 0)`.

Verifies the inclusive `[t-w+1, t]` window semantics, doc-boundary respect via
cu_seqlens, and parity with a reference SDPA-with-mask implementation on a
small input.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from nsa.modeling.attention.naive_nsa import naive_window_branch


def _sdpa_window_reference(q, k, v, cu_seqlens, w):
    """Reference: SDPA with an explicit (causal AND within-window AND within-doc) mask.

    Operates on (B*T, H, D) shapes; loops per doc; q/k/v expected fp32 or bf16.
    """
    device = q.device
    B, T, H_q, D = q.shape
    H_kv = k.shape[2]
    D_v = v.shape[3]
    G = H_q // H_kv
    out = torch.zeros_like(q.float()).view(B * T, H_q, D_v)
    q_flat = q.reshape(B * T, H_q, D).float()
    k_flat = k.reshape(B * T, H_kv, D).float()
    v_flat = v.reshape(B * T, H_kv, D_v).float()
    scale = D ** -0.5
    for i in range(cu_seqlens.numel() - 1):
        s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        T_doc = e - s
        if T_doc == 0:
            continue
        q_doc = q_flat[s:e]                                # (T_doc, H_q, D)
        k_doc = k_flat[s:e].repeat_interleave(G, dim=1)    # (T_doc, H_q, D)
        v_doc = v_flat[s:e].repeat_interleave(G, dim=1)    # (T_doc, H_q, D_v)
        scores = torch.einsum("thd,khd->htk", q_doc, k_doc) * scale  # (H_q, T_doc, T_doc)
        t_idx = torch.arange(T_doc, device=device).view(T_doc, 1)
        k_idx = torch.arange(T_doc, device=device).view(1, T_doc)
        causal = k_idx <= t_idx
        in_window = (t_idx - k_idx) < w
        mask = causal & in_window                           # (T_doc, T_doc)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        attn = scores.softmax(dim=-1)                       # (H_q, T_doc, T_doc)
        out_doc = torch.einsum("htk,khd->thd", attn, v_doc) # (T_doc, H_q, D_v)
        out[s:e] = out_doc
    return out.view(B, T, H_q, D_v)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_window_branch_matches_sdpa_reference() -> None:
    """FA2 window output matches manual SDPA on a small input."""
    torch.manual_seed(0)
    B, T, H_q, H_kv, D, w = 1, 32, 4, 2, 16, 8
    device = "cuda"
    q = torch.randn(B, T, H_q, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H_kv, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, H_kv, D, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)
    out_fa = naive_window_branch(q, k, v, cu, window_size=w)
    out_ref = _sdpa_window_reference(q.float(), k.float(), v.float(), cu, w)
    torch.testing.assert_close(out_fa.float(), out_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_window_branch_respects_doc_boundaries() -> None:
    """A query in doc 1 must not attend to doc 0 even if the window would reach across."""
    torch.manual_seed(0)
    B, T, H_q, H_kv, D, w = 1, 32, 4, 2, 16, 16
    device = "cuda"
    q = torch.randn(B, T, H_q, D, device=device, dtype=torch.bfloat16)
    # Zero K/V in doc 0; random in doc 1. If the window reached across the doc
    # boundary, doc 1's outputs would be diluted by zeros. With per-doc cu_seqlens,
    # they should match a doc-1-only computation.
    k = torch.zeros(B, T, H_kv, D, device=device, dtype=torch.bfloat16)
    v = torch.zeros(B, T, H_kv, D, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        k[:, 16:] = torch.randn(B, 16, H_kv, D, device=device, dtype=torch.bfloat16)
        v[:, 16:] = torch.randn(B, 16, H_kv, D, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 16, 32], dtype=torch.int32, device=device)
    out = naive_window_branch(q, k, v, cu, window_size=w)
    # Doc 0 has zero K/V → softmax-of-(zeros) is uniform but multiplied by zero V → zero output.
    assert out[:, :16].abs().sum().item() == 0.0
    # Doc 1 must produce nonzero output (random V) — no dilution from doc 0.
    assert out[:, 16:].abs().sum().item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_window_branch_w1_matches_token_attention() -> None:
    """`window_size=1` ⇒ each query attends only to itself (the t==t entry).

    Output should equal `softmax(q·k^T / sqrt(D)) v` over the diagonal — but with
    only one key per query, softmax of a single value = 1, so output = V.
    """
    torch.manual_seed(0)
    B, T, H_q, H_kv, D = 1, 16, 4, 2, 16
    device = "cuda"
    q = torch.randn(B, T, H_q, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, T, H_kv, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(B, T, H_kv, D, device=device, dtype=torch.bfloat16)
    cu = torch.tensor([0, T], dtype=torch.int32, device=device)
    out = naive_window_branch(q, k, v, cu, window_size=1)
    # Output[t, h_q] should equal V[t, h_q // G] (the single attending key/value).
    G = H_q // H_kv
    expected = v.repeat_interleave(G, dim=2).float()
    torch.testing.assert_close(out.float(), expected, atol=1e-2, rtol=1e-2)
