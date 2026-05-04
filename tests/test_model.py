"""Model smoke tests: construction, forward, save/load roundtrip.

Tests the modeling code end-to-end at a tiny scale (the 366M config is too big
for unit tests). Asserts construction, parameter count math, tied embeddings,
finite forward pass under bf16, the cu_seqlens packed-sequence path, and
bit-exact `save_pretrained` -> `AutoModelForCausalLM.from_pretrained`
roundtrip — the last is what HELMET / lm-evaluation-harness rely on.
"""
from __future__ import annotations

import math
import tempfile

import pytest
import safetensors.torch
import torch
import yaml
from pathlib import Path

from nsa.modeling import NSAConfig, NSAForCausalLM, build_model
from transformers import AutoModelForCausalLM


MODEL_CONFIGS = Path(__file__).resolve().parent.parent / "model_configs"


def _tiny_config(**overrides) -> NSAConfig:
    """A small NSAConfig that runs in <1s on CPU/GPU."""
    base = dict(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        vocab_size=100,
        max_position_embeddings=64,
    )
    base.update(overrides)
    return NSAConfig(**base)


def test_full_attention_366m_yaml_param_count() -> None:
    """model_configs/full_attention_366m.yaml must construct a ~366M-param model."""
    with open(MODEL_CONFIGS / "full_attention_366m.yaml") as f:
        model_cfg = yaml.safe_load(f)["model"]
    model = build_model(model_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    target = 366e6
    diff_pct = abs(n_params - target) / target * 100
    assert diff_pct < 1.0, f"param count {n_params/1e6:.2f}M off target by {diff_pct:.1f}%"


def test_tied_embeddings() -> None:
    model = NSAForCausalLM(_tiny_config())
    assert (
        model.get_input_embeddings().weight.data_ptr()
        == model.get_output_embeddings().weight.data_ptr()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_bf16_forward_finite() -> None:
    """bf16 forward on GPU produces correct shape + finite loss near log(vocab)."""
    cfg = _tiny_config()
    model = NSAForCausalLM(cfg).cuda().to(torch.bfloat16)
    B, T = 2, 32
    input_ids = torch.randint(0, cfg.vocab_size, (B, T), device="cuda")
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=input_ids)
    assert out.logits.shape == (B, T, cfg.vocab_size)
    assert torch.isfinite(out.loss).item()
    # Untrained loss for a uniform LM ≈ log(vocab); allow generous slack.
    assert abs(out.loss.item() - math.log(cfg.vocab_size)) < 1.5


def test_derive_cu_seqlens_matches_hf_algorithm() -> None:
    """`_derive_cu_seqlens` must match HF's `prepare_fa_kwargs_from_position_ids`
    exactly: flatten position_ids, find indices where pos==0, append the total
    length. Catches future divergence from HF's reference implementation."""
    from nsa.modeling.model import _derive_cu_seqlens

    # (B=2, T=5) with 4 segments total: row 0 = [3, 2], row 1 = [2, 3].
    position_ids = torch.tensor([[0, 1, 2, 0, 1], [0, 1, 0, 1, 2]])
    expected = [0, 3, 5, 7, 10]  # boundaries at flat indices 0, 3, 5, 7; total = 10
    result = _derive_cu_seqlens(position_ids)
    assert result.tolist() == expected
    assert result.dtype == torch.int32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_packing_changes_attention_boundary() -> None:
    """Sanity check that the packing machinery actually constrains attention.

    Same input_ids, two position_id schemes:
      * unpacked: positions 0..63 (one continuous sequence)
      * packed:   positions [0..19, 0..43] (two sequences of length 20 and 44)

    The model derives cu_seqlens from position_ids inside its forward, so the
    only knob that changes between the two calls is sequence partitioning.
    Tokens past the boundary must attend to a different set of keys, so logits
    there must differ. This is what guards against a regression where the
    cu_seqlens derivation silently no-ops (e.g. position_ids == 0 isn't found,
    or cu_seqlens is dropped before FA2)."""
    cfg = _tiny_config(max_position_embeddings=64)
    model = NSAForCausalLM(cfg).cuda().to(torch.bfloat16)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 64), device="cuda")

    unpacked_pos = torch.arange(64, device="cuda").unsqueeze(0)
    packed_pos = torch.cat(
        [torch.arange(20, device="cuda"), torch.arange(44, device="cuda")]
    ).unsqueeze(0)

    with torch.no_grad():
        out_packed = model(input_ids=input_ids, position_ids=packed_pos)
        out_unpacked = model(input_ids=input_ids, position_ids=unpacked_pos)

    assert torch.isfinite(out_packed.logits).all().item()
    assert torch.isfinite(out_unpacked.logits).all().item()
    # Tokens past the boundary attend across the doc-boundary in the unpacked
    # variant but not in the packed one — logits there must differ.
    assert not torch.equal(out_packed.logits[:, 20:], out_unpacked.logits[:, 20:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2")
def test_explicit_cu_seqlens_matches_derived() -> None:
    """Passing cu_seqlens explicitly must give the same result as letting the
    model derive it from position_ids — keeps the override path honest."""
    cfg = _tiny_config(max_position_embeddings=64)
    model = NSAForCausalLM(cfg).cuda().to(torch.bfloat16)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 64), device="cuda")
    position_ids = torch.cat(
        [torch.arange(20, device="cuda"), torch.arange(44, device="cuda")]
    ).unsqueeze(0)
    cu_seqlens = torch.tensor([0, 20, 64], dtype=torch.int32, device="cuda")

    with torch.no_grad():
        out_explicit = model(input_ids=input_ids, position_ids=position_ids,
                             cu_seqlens=cu_seqlens)
        out_derived = model(input_ids=input_ids, position_ids=position_ids)

    assert torch.equal(out_explicit.logits, out_derived.logits)


def test_save_load_roundtrip_preserves_weights() -> None:
    """save_pretrained -> AutoModelForCausalLM.from_pretrained must be bit-exact in fp32.

    HELMET and lm-evaluation-harness load checkpoints this way; if the roundtrip
    silently re-randomizes weights, every downstream eval is meaningless. Tested
    at fp32 to remove bf16 numerical noise from the comparison.
    """
    model = NSAForCausalLM(_tiny_config())
    with tempfile.TemporaryDirectory() as td:
        model.save_pretrained(td)
        reloaded = AutoModelForCausalLM.from_pretrained(td)

        saved = safetensors.torch.load_file(f"{td}/model.safetensors")
        state = reloaded.state_dict()
        mismatches = [k for k, v in saved.items() if not torch.equal(v, state[k])]
        assert not mismatches, f"weight mismatches after reload: {mismatches[:3]}"

        # The mismatches loop iterates over saved keys; a param accidentally
        # dropped from save_pretrained (e.g., reclassified as a non-persistent
        # buffer) would silently slip past it. Verify the only key in the model
        # but not in the saved file is the tied LM head.
        assert set(state.keys()) - set(saved.keys()) == {"lm_head.weight"}, (
            f"unexpected unsaved params: {set(state.keys()) - set(saved.keys())}"
        )

        # Tied embeddings must remain tied after load
        assert (
            reloaded.get_input_embeddings().weight.data_ptr()
            == reloaded.get_output_embeddings().weight.data_ptr()
        )


def test_triton_nsa_attn_impl_constructs() -> None:
    """`attn_impl='triton_nsa'` wires up the production NSA module after Phase B landing."""
    model = NSAForCausalLM(_tiny_config(attn_impl="triton_nsa"))
    block = model.model.layers[0]
    assert hasattr(block.attn, "k_compress")
    assert hasattr(block.attn, "gate_proj")


def test_naive_nsa_attn_impl_constructs() -> None:
    """`attn_impl='naive_nsa'` constructs without error after Phase A landing."""
    model = NSAForCausalLM(_tiny_config(attn_impl="naive_nsa"))
    # Sanity: NSA-specific submodules exist on each transformer block.
    block = model.model.layers[0]
    assert hasattr(block.attn, "k_compress")
    assert hasattr(block.attn, "gate_proj")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2 in window branch")
def test_naive_nsa_end_to_end_forward_and_grad() -> None:
    """End-to-end forward + backward through `NSAForCausalLM(attn_impl='naive_nsa')`.

    Verifies (a) loss is finite + roughly near `log(vocab)` at init,
    (b) gradients flow to the NSA-specific parameters (compression MLPs,
    intra-block PEs, gate_proj, all three K/V projection sets).
    """
    cfg = _tiny_config(
        attn_impl="naive_nsa",
        nsa_compression_block_size=4,
        nsa_compression_stride=2,
        nsa_selection_block_size=8,
        nsa_selection_top_k=4,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        nsa_window_size=8,
    )
    model = NSAForCausalLM(cfg).cuda().to(torch.bfloat16)
    B, T = 2, 32
    input_ids = torch.randint(0, cfg.vocab_size, (B, T), device="cuda")
    out = model(input_ids=input_ids, labels=input_ids)
    assert out.logits.shape == (B, T, cfg.vocab_size)
    assert torch.isfinite(out.loss).item()
    assert abs(out.loss.item() - math.log(cfg.vocab_size)) < 1.5

    out.loss.backward()
    block_attn = model.model.layers[0].attn
    must_have_grad = [
        block_attn.q_proj.weight,
        block_attn.k_proj_cmp.weight,
        block_attn.v_proj_cmp.weight,
        block_attn.k_proj_slc.weight,
        block_attn.v_proj_slc.weight,
        block_attn.k_proj_win.weight,
        block_attn.v_proj_win.weight,
        block_attn.k_compress.proj_in.weight,
        block_attn.k_compress.proj_out.weight,
        block_attn.k_compress.intra_pos,
        block_attn.v_compress.proj_in.weight,
        block_attn.gate_proj.weight,
        block_attn.o_proj.weight,
    ]
    for p in must_have_grad:
        assert p.grad is not None and p.grad.abs().sum().item() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for FA2 in window branch")
def test_naive_nsa_packed_seq_respects_doc_boundaries() -> None:
    """Packed sequence with cu_seqlens: query in doc B must not see doc A.

    Sanity: forward two configurations of the same model on the same inputs:
    one with cu_seqlens splitting into 2 docs, one without (single doc). The
    last token of doc 0 should produce different logits between the two
    runs (since doc-1 K/V become unreachable when split)."""
    cfg = _tiny_config(
        attn_impl="naive_nsa",
        nsa_compression_block_size=4,
        nsa_compression_stride=2,
        nsa_selection_block_size=8,
        nsa_selection_top_k=4,
        nsa_init_blocks=1,
        nsa_local_blocks=2,
        nsa_window_size=8,
    )
    model = NSAForCausalLM(cfg).cuda().to(torch.bfloat16)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 32), device="cuda")
    pos_unpacked = torch.arange(32, device="cuda").unsqueeze(0)
    pos_packed = torch.cat(
        [torch.arange(16, device="cuda"), torch.arange(16, device="cuda")]
    ).unsqueeze(0)
    with torch.no_grad():
        out_unpacked = model(input_ids=input_ids, position_ids=pos_unpacked)
        out_packed = model(input_ids=input_ids, position_ids=pos_packed)
    # First token of doc 1 (flat position 16) must differ between runs: in
    # unpacked it sees the full prior context (0..16); in packed it sees only
    # position 16 (doc 0 is hidden by cu_seqlens).
    assert not torch.allclose(
        out_unpacked.logits[0, 16], out_packed.logits[0, 16], atol=1e-2
    )


def test_unknown_attn_impl_raises() -> None:
    with pytest.raises(ValueError, match="Unknown attn_impl"):
        NSAForCausalLM(_tiny_config(attn_impl="bogus"))


def test_yarn_rope_parameters_scale_inv_freq() -> None:
    """YaRN rope_parameters must plumb through to the model's rotary inv_freq.

    Sanity check (not a paper-faithful YaRN verification): with factor=4 and
    `original_max_position_embeddings=4096`, the YaRN ramp interpolates the
    low-frequency dims (high wavelength) by 1/factor while leaving the high-
    frequency dims unchanged. The unscaled and YaRN-scaled inv_freq buffers
    must therefore agree at the high-freq end and disagree at the low-freq end.
    """
    base_kwargs = dict(
        hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, intermediate_size=128,
        vocab_size=100, max_position_embeddings=16384,
    )
    default_model = NSAForCausalLM(NSAConfig(
        **base_kwargs,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    ))
    yarn_model = NSAForCausalLM(NSAConfig(
        **base_kwargs,
        rope_parameters={
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 4096,
            "rope_theta": 10000.0,
        },
    ))

    default_inv_freq = default_model.model.rotary_emb.inv_freq
    yarn_inv_freq = yarn_model.model.rotary_emb.inv_freq

    assert default_inv_freq.shape == yarn_inv_freq.shape
    # High-freq dims (small index → large inv_freq) survive YaRN unchanged.
    assert torch.allclose(default_inv_freq[:2], yarn_inv_freq[:2], rtol=1e-5)
    # Low-freq dims (large index → small inv_freq) are interpolated by 1/factor.
    assert torch.allclose(yarn_inv_freq[-1], default_inv_freq[-1] / 4.0, rtol=1e-5)
    assert not torch.allclose(default_inv_freq, yarn_inv_freq)
