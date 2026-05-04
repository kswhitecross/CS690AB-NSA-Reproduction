"""End-to-end parity: TritonNSAttention vs NaiveNSAttention with shared weights.

Same NSAConfig, same input, copy weights → outputs and gradients agree to
within bf16 noise. This is the integration gate that catches bugs the
per-kernel parity tests can't see (interactions between branches, gating,
end-to-end backward).
"""
from __future__ import annotations

import pytest
import torch
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from nsa.modeling.attention.naive_nsa import NaiveNSAttention
from nsa.modeling.attention.triton_nsa import TritonNSAttention
from nsa.modeling.config import NSAConfig


def _make_config(
    *,
    hidden_size: int = 256,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 1,
    head_dim: int = 64,
    cmp_l: int = 32,
    cmp_d: int = 16,
    sel_l: int = 64,
    sel_n: int = 4,
    win_w: int = 64,
) -> NSAConfig:
    return NSAConfig(
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=hidden_size * 2,
        vocab_size=1024,
        attn_impl="triton_nsa",
        nsa_compression_block_size=cmp_l,
        nsa_compression_stride=cmp_d,
        nsa_selection_block_size=sel_l,
        nsa_selection_top_k=sel_n,
        nsa_window_size=win_w,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        max_position_embeddings=4096,
    )


def _copy_weights_naive_to_triton(naive: NaiveNSAttention, triton_mod: TritonNSAttention) -> None:
    triton_mod.load_state_dict(naive.state_dict(), strict=True)


def _build_position_embeddings(
    config: NSAConfig, B: int, T: int, device: str, dtype: torch.dtype,
):
    rope = LlamaRotaryEmbedding(config=config).to(device)
    h_dummy = torch.zeros(B, T, config.hidden_size, device=device, dtype=dtype)
    pos_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    cos, sin = rope(h_dummy, pos_ids)
    return cos.to(dtype), sin.to(dtype)


@pytest.mark.parametrize("B,T", [(1, 256), (2, 128)])
def test_triton_nsa_matches_naive_forward(B, T):
    torch.manual_seed(101)
    device = "cuda"
    dtype = torch.bfloat16
    config = _make_config()

    naive = NaiveNSAttention(config).to(device).to(dtype)
    triton_mod = TritonNSAttention(config).to(device).to(dtype)
    _copy_weights_naive_to_triton(naive, triton_mod)

    h = torch.randn(B, T, config.hidden_size, dtype=dtype, device=device)
    cos, sin = _build_position_embeddings(config, B, T, device, dtype)

    with torch.no_grad():
        o_naive = naive(h, (cos, sin))
        o_triton = triton_mod(h, (cos, sin))

    diff = (o_naive.float() - o_triton.float()).abs()
    rel = diff.max().item() / max(o_naive.float().abs().max().item(), 1e-3)
    assert rel < 5e-2, f"forward end-to-end rel diff {rel:.4f}, max abs {diff.max().item():.4f}"


@pytest.mark.parametrize("B,T", [(1, 256)])
def test_triton_nsa_matches_naive_backward(B, T):
    torch.manual_seed(103)
    device = "cuda"
    dtype = torch.bfloat16
    config = _make_config()

    naive = NaiveNSAttention(config).to(device).to(dtype)
    triton_mod = TritonNSAttention(config).to(device).to(dtype)
    _copy_weights_naive_to_triton(naive, triton_mod)

    h = torch.randn(B, T, config.hidden_size, dtype=dtype, device=device, requires_grad=True)
    h2 = h.detach().clone().requires_grad_(True)
    cos, sin = _build_position_embeddings(config, B, T, device, dtype)

    o_naive = naive(h, (cos, sin))
    o_triton = triton_mod(h2, (cos, sin))
    g = torch.randn_like(o_naive)
    o_naive.backward(g)
    o_triton.backward(g)

    rel = (h.grad.float() - h2.grad.float()).abs().max().item() / max(
        h.grad.float().abs().max().item(), 1e-3,
    )
    assert rel < 1e-1, f"input-grad rel diff {rel:.4f}"

    # Compare q_proj weight grad as a representative parameter check.
    qg_n = naive.q_proj.weight.grad
    qg_t = triton_mod.q_proj.weight.grad
    rel_q = (qg_n.float() - qg_t.float()).abs().max().item() / max(
        qg_n.float().abs().max().item(), 1e-3,
    )
    assert rel_q < 1e-1, f"q_proj.weight.grad rel diff {rel_q:.4f}"


def test_triton_nsa_packed_cu_seqlens_parity():
    """Multi-doc packed input — kernels must respect per-doc boundaries."""
    torch.manual_seed(107)
    device = "cuda"
    dtype = torch.bfloat16
    config = _make_config()
    B, T = 1, 384

    naive = NaiveNSAttention(config).to(device).to(dtype)
    triton_mod = TritonNSAttention(config).to(device).to(dtype)
    _copy_weights_naive_to_triton(naive, triton_mod)

    cu_seqlens = torch.tensor([0, 128, 384], dtype=torch.int32, device=device)
    h = torch.randn(B, T, config.hidden_size, dtype=dtype, device=device)
    cos, sin = _build_position_embeddings(config, B, T, device, dtype)

    with torch.no_grad():
        o_naive = naive(h, (cos, sin), cu_seqlens=cu_seqlens)
        o_triton = triton_mod(h, (cos, sin), cu_seqlens=cu_seqlens)

    rel = (o_naive.float() - o_triton.float()).abs().max().item() / max(
        o_naive.float().abs().max().item(), 1e-3,
    )
    assert rel < 5e-2, f"packed forward rel diff {rel:.4f}"
