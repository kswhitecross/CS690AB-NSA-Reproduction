"""NaiveNSAttention module integration test (A6).

Construction, forward shape, gradient flow, RoPE breaks position symmetry.
End-to-end NSAModel parity is in `test_model.py` once A7 wiring lands.
"""
from __future__ import annotations

import pytest
import torch
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from nsa.modeling.attention.naive_nsa import NaiveNSAttention
from nsa.modeling.config import NSAConfig


def _tiny_config(**overrides):
    base = dict(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        vocab_size=128,
        max_position_embeddings=64,
        nsa_compression_block_size=4,
        nsa_compression_stride=2,
        nsa_selection_block_size=8,
        nsa_selection_top_k=4,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        nsa_window_size=8,
        attn_impl="naive_nsa",
    )
    base.update(overrides)
    return NSAConfig(**base)


def _make_module_and_inputs(B=1, T=32, device="cpu", dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    cfg = _tiny_config()
    mod = NaiveNSAttention(cfg).to(device=device, dtype=dtype)
    rotary = LlamaRotaryEmbedding(config=cfg).to(device=device)
    hidden = torch.randn(B, T, cfg.hidden_size, device=device, dtype=dtype, requires_grad=True)
    position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    cos, sin = rotary(hidden, position_ids)
    cos = cos.to(dtype)
    sin = sin.to(dtype)
    return mod, hidden, (cos, sin), cfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2 in window branch")
def test_naive_nsa_module_construction_and_forward_shape() -> None:
    mod, hidden, pos_emb, cfg = _make_module_and_inputs(device="cuda", dtype=torch.bfloat16)
    out = mod(hidden, pos_emb)
    assert out.shape == (1, 32, cfg.hidden_size)
    assert torch.isfinite(out).all().item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2 in window branch")
def test_naive_nsa_module_gradients_flow_to_all_params() -> None:
    mod, hidden, pos_emb, _ = _make_module_and_inputs(device="cuda", dtype=torch.bfloat16)
    out = mod(hidden, pos_emb)
    out.sum().backward()
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"{name} got no gradient"
        assert p.grad.abs().sum().item() > 0, f"{name} grad is zero"
    assert hidden.grad is not None and hidden.grad.abs().sum().item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2 in window branch")
def test_naive_nsa_module_rope_changes_output_under_position_shift() -> None:
    """Same hidden tensor with shifted position_ids must produce different output.

    Holding `hidden_states` fixed and changing only `position_embeddings` should
    change the output everywhere RoPE matters (Q, selection-K, window-K,
    compressed-K). This isolates RoPE from V-dependence: V is identical between
    the two runs, so any output difference is purely the RoPE wiring.
    """
    torch.manual_seed(0)
    B, T = 1, 32
    cfg = _tiny_config(max_position_embeddings=128)
    mod = NaiveNSAttention(cfg).to(device="cuda", dtype=torch.bfloat16)
    rotary = LlamaRotaryEmbedding(config=cfg).to(device="cuda")
    hidden = torch.randn(B, T, cfg.hidden_size, device="cuda", dtype=torch.bfloat16)

    pos_a = torch.arange(T, device="cuda").unsqueeze(0)
    pos_b = (pos_a + 8) % cfg.max_position_embeddings
    cos_a, sin_a = rotary(hidden, pos_a)
    cos_b, sin_b = rotary(hidden, pos_b)
    out_a = mod(hidden, (cos_a.to(torch.bfloat16), sin_a.to(torch.bfloat16)))
    out_b = mod(hidden, (cos_b.to(torch.bfloat16), sin_b.to(torch.bfloat16)))

    diff = (out_a - out_b).abs().sum().item()
    assert diff > 1e-2, f"RoPE position shift produced no output change (diff={diff})"
