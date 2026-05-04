"""Config class for NSA models.

`NSAConfig` mirrors the LlamaConfig fields read by the HF primitives we reuse
(LlamaMLP wants `hidden_act` / `mlp_bias`; LlamaRotaryEmbedding wants
`rope_parameters`), plus `attn_impl` to select the attention implementation
and the NSA branch hyperparameters.

The same `NSAConfig` class is shared across every (size x attn_impl) recipe in
`model_configs/`; the recipe YAMLs override field values, never the schema.
"""
from __future__ import annotations

from typing import Optional

from transformers import AutoConfig, PretrainedConfig


class NSAConfig(PretrainedConfig):
    """Config for NSAModel / NSAForCausalLM."""

    model_type = "nsa"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        # Transformer dims
        hidden_size: int = 1024,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        head_dim: int = 64,
        intermediate_size: int = 2816,
        vocab_size: int = 49152,
        tie_word_embeddings: bool = True,
        rms_norm_eps: float = 1e-5,
        initializer_range: float = 0.02,
        # MLP (LlamaMLP reads these off the config)
        hidden_act: str = "silu",
        mlp_bias: bool = False,
        # Position. v5 unifies RoPE config under a single `rope_parameters` dict;
        # legacy `rope_theta` / `rope_scaling` kwargs are still accepted and
        # auto-migrated by `RotaryEmbeddingConfigMixin.convert_rope_params_to_dict`.
        max_position_embeddings: int = 4096,
        rope_parameters: Optional[dict] = None,
        # Attention impl
        attn_impl: str = "full",  # "full" | "naive_nsa" | "triton_nsa"
        # NSA hyperparams (ignored when attn_impl == "full")
        nsa_compression_block_size: int = 32,
        nsa_compression_stride: int = 16,
        nsa_selection_block_size: int = 64,
        nsa_selection_top_k: int = 8,
        # Of the top_k selection slots, the first `init_blocks` are always the
        # initial blocks `[0, init_blocks)` and `local_blocks` more are always
        # `[block_of_t − local_blocks + 1, block_of_t]`. Paper §4.1 uses
        # `1 + 2 + 13 free = 16`; we scale to `1 + 2 + 5 free = 8`.
        nsa_init_blocks: int = 1,
        nsa_local_blocks: int = 2,
        nsa_window_size: int = 256,
        nsa_gate_per_head: bool = True,
        nsa_gate_init: float = 0.0,
        # HF plumbing
        pad_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        **kwargs,
    ) -> None:
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.hidden_act = hidden_act
        self.mlp_bias = mlp_bias
        self.max_position_embeddings = max_position_embeddings
        # rope_parameters must exist before super().__init__: PretrainedConfig's
        # __post_init__ calls `convert_rope_params_to_dict`, which standardizes
        # the dict (filling rope_type="default", rope_theta from default_theta)
        # and migrates any legacy kwargs.
        self.rope_parameters = rope_parameters
        self.attn_impl = attn_impl
        self.nsa_compression_block_size = nsa_compression_block_size
        self.nsa_compression_stride = nsa_compression_stride
        self.nsa_selection_block_size = nsa_selection_block_size
        self.nsa_selection_top_k = nsa_selection_top_k
        self.nsa_init_blocks = nsa_init_blocks
        self.nsa_local_blocks = nsa_local_blocks
        self.nsa_window_size = nsa_window_size
        self.nsa_gate_per_head = nsa_gate_per_head
        self.nsa_gate_init = nsa_gate_init

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )


AutoConfig.register("nsa", NSAConfig)
