"""Naive NSA: degenerate-hyperparameter parity vs FullAttention (A8).

With one of the three branches isolated via the gate (sigmoid bias driven to
±30) and that branch's hyperparameters set so the branch reduces to standard
causal attention, NaiveNSAttention as a whole must match a known-correct
reference (FullAttention for window/selection; an SDPA-based block-aligned
reference for compression, since the compression branch's compressed K/V
have no analogue in `FullAttention`).

This is the "the wiring is right" gate before we trust the naive impl as the
oracle for Phase B's Triton kernels.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import (
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
)

from nsa.modeling.attention.full import FullAttention
from nsa.modeling.attention.naive_nsa import (
    NaiveNSAttention,
    _build_compression_grid_positions,
)
from nsa.modeling.config import NSAConfig


def _build_pair(T: int, w: int, **cfg_kwargs):
    """Construct a NaiveNSAttention with degenerate window-only routing and a
    matching FullAttention with copied weights (shared Q, K_win, V_win, o_proj)."""
    cfg = NSAConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        vocab_size=128,
        max_position_embeddings=T * 2,
        nsa_compression_block_size=4,
        nsa_compression_stride=2,
        nsa_selection_block_size=8,
        nsa_selection_top_k=4,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        nsa_window_size=w,
        attn_impl="naive_nsa",
        **cfg_kwargs,
    )
    nsa = NaiveNSAttention(cfg)
    full = FullAttention(
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
    )
    return cfg, nsa, full


def _route_gates_to_branch(nsa: NaiveNSAttention, branch: str) -> None:
    """Drive gate_proj bias so sigmoid pins exactly one branch to ~1, others to ~0."""
    H_q = nsa.H_q
    big = 30.0
    with torch.no_grad():
        nsa.gate_proj.weight.zero_()
        bias = nsa.gate_proj.bias
        # Layout: [g_cmp(H_q) | g_slc(H_q) | g_win(H_q)].
        bias[: H_q].fill_(-big)
        bias[H_q : 2 * H_q].fill_(-big)
        bias[2 * H_q :].fill_(-big)
        if branch == "cmp":
            bias[: H_q].fill_(big)
        elif branch == "slc":
            bias[H_q : 2 * H_q].fill_(big)
        elif branch == "win":
            bias[2 * H_q :].fill_(big)
        else:
            raise ValueError(branch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_naive_nsa_window_branch_isolated_matches_full_attention() -> None:
    """Gates routed to window-only with `w=T` ⇒ NaiveNSAttention output matches a
    FullAttention with shared Q + window-branch K/V + o_proj weights.

    This validates the full module wiring end-to-end (RoPE, gate composition,
    o_proj application) against a known-correct attention impl.
    """
    torch.manual_seed(0)
    B, T, w = 1, 32, 32
    device = "cuda"
    dtype = torch.bfloat16

    cfg, nsa, full = _build_pair(T=T, w=w)
    nsa = nsa.to(device=device, dtype=dtype)
    full = full.to(device=device, dtype=dtype)
    _route_gates_to_branch(nsa, "win")
    # Copy the shared Q + window-branch K/V + o_proj weights into FullAttention.
    with torch.no_grad():
        full.q_proj.weight.copy_(nsa.q_proj.weight)
        full.k_proj.weight.copy_(nsa.k_proj_win.weight)
        full.v_proj.weight.copy_(nsa.v_proj_win.weight)
        full.o_proj.weight.copy_(nsa.o_proj.weight)

    rotary = LlamaRotaryEmbedding(config=cfg).to(device)
    hidden = torch.randn(B, T, cfg.hidden_size, device=device, dtype=dtype)
    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    cos, sin = rotary(hidden, pos_ids)
    pos_emb = (cos.to(dtype), sin.to(dtype))

    out_nsa = nsa(hidden, pos_emb)
    # FullAttention also wants causal full-window. With w=T it's effectively the same.
    out_full = full(hidden, pos_emb)

    torch.testing.assert_close(out_nsa.float(), out_full.float(), atol=2e-2, rtol=2e-2)


# --- A8 selection-branch isolation parity ---------------------------------

def _build_selection_isolation_pair(T: int):
    """NSA + Full pair where, with the gate routed to selection only, the
    selection branch reduces to standard causal attention.

    Trick: `l_prime=1, n=T, init=0, local=0` makes every token a selectable
    1-token block and forces top-`T` to pick all admissible positions. The
    per-token causal mask inside the gathered K/V then matches dense causal
    attention. `l=d=1` keeps the compression branch numerically well-defined
    (its output is gated to 0 anyway).
    """
    cfg = NSAConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        vocab_size=128,
        max_position_embeddings=T * 2,
        nsa_compression_block_size=1,
        nsa_compression_stride=1,
        nsa_selection_block_size=1,
        nsa_selection_top_k=T,
        nsa_init_blocks=0,
        nsa_local_blocks=0,
        nsa_window_size=1,
        attn_impl="naive_nsa",
    )
    nsa = NaiveNSAttention(cfg)
    full = FullAttention(
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
    )
    return cfg, nsa, full


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_naive_nsa_selection_branch_isolated_matches_full_attention() -> None:
    """Gates routed to selection-only with `l_prime=1, n=T, init=0, local=0`
    ⇒ the selection branch reduces to standard causal attention.

    This is the load-bearing A8 test: selection is the headline branch for
    Phase B and we cannot trust kernel parity tests against the naive impl
    until selection-branch wiring is independently verified.
    """
    torch.manual_seed(0)
    B, T = 1, 16
    device = "cuda"
    dtype = torch.bfloat16

    cfg, nsa, full = _build_selection_isolation_pair(T=T)
    nsa = nsa.to(device=device, dtype=dtype)
    full = full.to(device=device, dtype=dtype)
    _route_gates_to_branch(nsa, "slc")
    with torch.no_grad():
        full.q_proj.weight.copy_(nsa.q_proj.weight)
        full.k_proj.weight.copy_(nsa.k_proj_slc.weight)
        full.v_proj.weight.copy_(nsa.v_proj_slc.weight)
        full.o_proj.weight.copy_(nsa.o_proj.weight)

    rotary = LlamaRotaryEmbedding(config=cfg).to(device)
    hidden = torch.randn(B, T, cfg.hidden_size, device=device, dtype=dtype)
    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    cos, sin = rotary(hidden, pos_ids)
    pos_emb = (cos.to(dtype), sin.to(dtype))

    out_nsa = nsa(hidden, pos_emb)
    out_full = full(hidden, pos_emb)

    torch.testing.assert_close(out_nsa.float(), out_full.float(), atol=2e-2, rtol=2e-2)


# --- A8 compression-branch isolation parity -------------------------------

def _sdpa_compression_reference(
    nsa: NaiveNSAttention,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Independent compression-branch oracle using HF rotary + SDPA + manual mask.

    Reuses the NSA module's projections and aggregator (so we test wiring,
    not weights), but recomputes attention via a different code path:

      1. Project Q + K_cmp + V_cmp via the NSA module's own Linears.
      2. RoPE Q at token positions, RoPE compressed-K at block-grid positions
         `i*d` (matches `naive_nsa` rev 4 default).
      3. Compute attention via `F.scaled_dot_product_attention` with an
         additive block-aligned causal mask `(c*d + l - 1 ≤ t)`.
      4. Apply the NSA module's `o_proj` and return.

    Differences from `naive_compression_branch` that make this independent:
      * SDPA backend (cuDNN/efficient) vs an explicit einsum + softmax.
      * Mask materialized as additive `-inf` outside the function vs inline
        `masked_fill` inside the function.
      * No NaN-safe pre-zeroing; we substitute pre-l-1 query rows post-hoc.

    Returns a (B, T, hidden) tensor matching the gate-routed compression-only
    output of NSA.
    """
    B, T, _ = hidden.shape
    H_q, H_kv, D = nsa.H_q, nsa.H_kv, nsa.D
    G = H_q // H_kv
    l, d = nsa.l, nsa.d

    # Q + per-branch K/V via the SAME projections the NSA module uses.
    q = nsa.q_proj(hidden).view(B, T, H_q, D).transpose(1, 2)            # (B, H_q, T, D)
    k_cmp_in = nsa.k_proj_cmp(hidden).view(B, T, H_kv, D)
    v_cmp_in = nsa.v_proj_cmp(hidden).view(B, T, H_kv, D)
    q_rot, _ = apply_rotary_pos_emb(q, q, cos, sin)                       # (B, H_q, T, D)

    cu = torch.tensor([0, T], dtype=torch.int32, device=hidden.device)
    k_cmp_unrot, _ = nsa.k_compress(k_cmp_in, cu_seqlens=cu)              # (T_c, H_kv, D)
    v_cmp, _ = nsa.v_compress(v_cmp_in, cu_seqlens=cu)
    T_c = k_cmp_unrot.shape[0]

    # Block-grid RoPE on compressed K (independent of naive_nsa's inline copy).
    cmp_pos = _build_compression_grid_positions(cu, l, d)
    cos_flat = cos.reshape(B * T, D)
    sin_flat = sin.reshape(B * T, D)
    k_cmp_bhtd = k_cmp_unrot.transpose(0, 1).unsqueeze(0)                 # (1, H_kv, T_c, D)
    cos_cmp = cos_flat[cmp_pos].unsqueeze(0)                              # (1, T_c, D)
    sin_cmp = sin_flat[cmp_pos].unsqueeze(0)
    _, k_cmp_rot = apply_rotary_pos_emb(k_cmp_bhtd, k_cmp_bhtd, cos_cmp, sin_cmp)
    # GQA expand for SDPA which doesn't natively GQA along H without enable_gqa kwarg.
    k_cmp_q = k_cmp_rot.repeat_interleave(G, dim=1)                       # (1, H_q, T_c, D)
    v_cmp_q = v_cmp.transpose(0, 1).unsqueeze(0).repeat_interleave(G, dim=1)

    # Block-aligned additive causal mask.
    t_idx = torch.arange(T, device=hidden.device).unsqueeze(1)            # (T, 1)
    c_idx = torch.arange(T_c, device=hidden.device).unsqueeze(0)          # (1, T_c)
    valid = (c_idx * d + l - 1) <= t_idx                                  # (T, T_c)
    attn_mask = torch.zeros(T, T_c, device=hidden.device, dtype=q_rot.dtype)
    attn_mask = attn_mask.masked_fill(~valid, float("-inf"))              # (T, T_c)

    o = F.scaled_dot_product_attention(
        q_rot, k_cmp_q, v_cmp_q, attn_mask=attn_mask.unsqueeze(0).unsqueeze(0),
    )                                                                     # (1, H_q, T, D)
    # SDPA produces NaN where every key is masked (rows where `valid` is all-False
    # — early queries `t < l - 1`). Match `naive_compression_branch`'s NaN-safe
    # zeroing post-hoc.
    no_visible = ~valid.any(dim=-1)                                       # (T,) bool
    if no_visible.any():
        o = o.clone()
        o[..., no_visible, :] = 0.0

    o = o.transpose(1, 2).reshape(B, T, H_q * D)
    return nsa.o_proj(o)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_naive_nsa_compression_branch_isolated_matches_sdpa_reference() -> None:
    """Gates routed to compression-only ⇒ NaiveNSAttention output matches an
    SDPA-based reference that uses the same projections + aggregator but a
    different attention implementation (and different mask materialization).

    Catches: wrong projection wired to compression branch, wrong RoPE applied
    to compression K, wrong block-aligned causal mask formula, gate routing
    bug, o_proj wired to a stale tensor.
    """
    torch.manual_seed(0)
    B, T = 1, 32
    device = "cuda"
    dtype = torch.bfloat16

    cfg, nsa, _ = _build_pair(T=T, w=8)
    nsa = nsa.to(device=device, dtype=dtype)
    _route_gates_to_branch(nsa, "cmp")

    rotary = LlamaRotaryEmbedding(config=cfg).to(device)
    hidden = torch.randn(B, T, cfg.hidden_size, device=device, dtype=dtype)
    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    cos, sin = rotary(hidden, pos_ids)
    cos = cos.to(dtype)
    sin = sin.to(dtype)

    out_nsa = nsa(hidden, (cos, sin))
    out_ref = _sdpa_compression_reference(nsa, hidden, cos, sin)

    torch.testing.assert_close(out_nsa.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


# --- Routing-detachment numerical test -------------------------------------

def test_selection_topk_does_not_propagate_gradient_through_routing() -> None:
    """`_selection_topk` must run under `no_grad` so gradients cannot flow back
    through the topk indices into the compression-branch softmax weights.

    Direct test: pass a `requires_grad=True` p_cmp tensor, run the routing
    pipeline, and assert the returned indices carry NO autograd history
    (no grad_fn, requires_grad=False). top-k is non-differentiable so any
    autograd-live result would be a leak via the float `eq8_aggregate` /
    GQA-sum / softmax path that precedes the topk call.
    """
    from nsa.modeling.attention.naive_nsa import _selection_topk

    torch.manual_seed(0)
    H_q, H_kv = 4, 2
    T_doc = 32
    p_cmp_doc = torch.randn(H_q, T_doc, 7, requires_grad=True)
    top_idx = _selection_topk(
        p_cmp_doc, T_doc, H_kv,
        block_size=4, stride=2, selection_block_size=8,
        top_k=4, init_blocks=1, local_blocks=2,
    )
    assert top_idx.dtype == torch.int64
    assert not top_idx.requires_grad, "routing leaked autograd state into block_indices"
    assert top_idx.grad_fn is None, "routing produced a grad_fn — no_grad wrapping is broken"


def test_naive_selection_branch_does_not_leak_grad_through_routing() -> None:
    """Same property at the function-level boundary: gradient on `p_cmp_per_doc`
    coming from `naive_selection_branch` must be exactly zero (or None).

    The function consumes p_cmp only through `_selection_topk`, which is
    no_grad-wrapped. Q/K/V grads should still flow normally; only the routing
    path is detached.
    """
    from nsa.modeling.attention.naive_nsa import naive_selection_branch

    torch.manual_seed(0)
    B, T, H_q, H_kv, D = 1, 16, 4, 2, 4
    l, d, l_prime = 4, 2, 8
    q = torch.randn(B, T, H_q, D, requires_grad=True)
    k_slc = torch.randn(B, T, H_kv, D, requires_grad=True)
    v_slc = torch.randn(B, T, H_kv, D, requires_grad=True)
    p_cmp_doc = torch.randn(H_q, T, 7, requires_grad=True)
    cu_q = torch.tensor([0, T], dtype=torch.int32)

    o = naive_selection_branch(
        q, k_slc, v_slc, [p_cmp_doc], cu_q,
        l, d, l_prime, top_k=4, init_blocks=1, local_blocks=2,
    )
    o.sum().backward()
    # Q/K/V get gradients through the dense attention path.
    assert q.grad is not None and q.grad.abs().sum() > 0
    assert k_slc.grad is not None and k_slc.grad.abs().sum() > 0
    assert v_slc.grad is not None and v_slc.grad.abs().sum() > 0
    # p_cmp_doc only feeds routing, which is detached — no gradient should flow.
    assert p_cmp_doc.grad is None, (
        f"routing leaked grad into p_cmp_doc "
        f"(abs sum={p_cmp_doc.grad.abs().sum().item():.3e})"
    )
