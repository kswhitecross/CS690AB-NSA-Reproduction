"""Production NSAttention nn.Module.

Composes the three NSA branches and the gating MLP into a single layer that
drops into a Llama-style transformer block in place of standard attention.

Branch implementations (paper §3.3 / §3.4):
  * compression — block-aligned-causal attention via our B-alpha kernel
    (`compressed_attention`).
  * selection   — score recompute + Eq. 8 + GQA-sum + force-include + topk
    via the B-beta fused routing path (`select_topk_blocks_fused`), then the
    B-gamma sparse attention kernel (`selection_attention`).
  * window      — FA2 sliding-window via `flash_attn_varlen_func`.

Layout convention matches `FullAttention` / `NaiveNSAttention`: project to
`(B, T, H, D)`, transpose to `(B, H, T, D)` for HF's `apply_rotary_pos_emb`,
then transpose back to `(B, T, H, D)` for the branch implementations. The
transposes are stride-only (no copy); contiguity is forced by the reshape
inside each branch.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb


_NSA_DEBUG_NAN = os.environ.get("NSA_DEBUG_NAN", "0") == "1"


def _nan_trace(tag: str, t: Tensor, layer_id: int = -1) -> None:
    """If env NSA_DEBUG_NAN=1, raise on first NaN or +inf tensor.

    Note: -inf is *legitimate* in `lse_cmp` (compressed_attention sentinels
    queries with no visible compressed block as -inf so the routing recompute
    correctly skips them), so we don't trip on -inf. We only trip on NaN or
    +inf, both of which signal a real arithmetic error in the forward path.
    """
    if not _NSA_DEBUG_NAN:
        return
    if not torch.is_tensor(t) or t.numel() == 0:
        return
    has_nan = torch.isnan(t).any().item()
    # +inf only — -inf is a legitimate sentinel for masked-out positions.
    has_pos_inf = (t == float("inf")).any().item()
    if not has_nan and not has_pos_inf:
        return
    num_nan = torch.isnan(t).sum().item()
    num_pos_inf = (t == float("inf")).sum().item()
    msg = (
        f"[NSA_DEBUG_NAN] layer={layer_id} tag={tag} "
        f"shape={tuple(t.shape)} dtype={t.dtype} "
        f"nan={num_nan} +inf={num_pos_inf} total={t.numel()}"
    )
    raise FloatingPointError(msg)

from nsa.modeling.attention.base import AttentionMetadata, BaseAttention
from nsa.modeling.attention.kernels.compressed_attention import compressed_attention
from nsa.modeling.attention.kernels.scores import select_topk_blocks_fused
from nsa.modeling.attention.kernels.selection import selection_attention
from nsa.modeling.attention.naive_nsa import (
    CompressionAggregator,
    _compression_grid,
    naive_window_branch,
)
from nsa.modeling.config import NSAConfig


class TritonNSAttention(BaseAttention):
    """NSA attention with B-alpha compression, B-beta routing, and B-gamma selection kernels.

    Same parameter layout as `NaiveNSAttention` so weights can be loaded
    interchangeably for parity testing. The compression aggregator MLP, the
    intra-block PE, and the gate are all custom PyTorch (small, cheap; no
    Triton fusion).
    """

    def __init__(self, config: NSAConfig) -> None:
        super().__init__()
        H_q = config.num_attention_heads
        H_kv = config.num_key_value_heads
        D = config.head_dim
        if H_q % H_kv != 0:
            raise ValueError(f"H_q={H_q} not divisible by H_kv={H_kv}")
        if config.hidden_size != H_q * D:
            raise ValueError(
                f"hidden_size={config.hidden_size} must equal H_q * D = {H_q * D}"
            )

        self.hidden_size = config.hidden_size
        self.H_q = H_q
        self.H_kv = H_kv
        self.D = D
        self.G = H_q // H_kv
        self.l = config.nsa_compression_block_size
        self.d = config.nsa_compression_stride
        self.l_prime = config.nsa_selection_block_size
        self.n_select = config.nsa_selection_top_k
        self.w = config.nsa_window_size
        self.init_blocks = config.nsa_init_blocks
        self.local_blocks = config.nsa_local_blocks
        self.gate_per_head = config.nsa_gate_per_head

        kv_dim = H_kv * D

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj_cmp = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj_cmp = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.k_proj_slc = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj_slc = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.k_proj_win = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj_win = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.k_compress = CompressionAggregator(H_kv, D, self.l, self.d)
        self.v_compress = CompressionAggregator(H_kv, D, self.l, self.d)
        gate_dim = 3 * H_q if self.gate_per_head else 3
        self.gate_proj = nn.Linear(config.hidden_size, gate_dim, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, config.nsa_gate_init)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: Tensor | AttentionMetadata | None = None,
    ) -> Tensor:
        B, T, _ = hidden_states.shape
        cos, sin = position_embeddings
        device = hidden_states.device
        metadata = cu_seqlens if isinstance(cu_seqlens, AttentionMetadata) else None
        _layer_id = getattr(self, "_layer_id", -1)
        _nan_trace("hidden_states_in", hidden_states, _layer_id)

        if metadata is not None:
            cu_seqlens = metadata.cu_seqlens
            max_seqlen = metadata.max_seqlen
        elif cu_seqlens is None:
            cu_seqlens = torch.arange(B + 1, device=device, dtype=torch.int32) * T
            max_seqlen = T
        else:
            cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32)
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        # Project Q + per-branch K/V; HF Llama (B, H, T, D) layout for RoPE.
        q = self.q_proj(hidden_states).view(B, T, self.H_q, self.D).transpose(1, 2)
        kv_weight = torch.cat(
            [
                self.k_proj_cmp.weight,
                self.v_proj_cmp.weight,
                self.k_proj_slc.weight,
                self.v_proj_slc.weight,
                self.k_proj_win.weight,
                self.v_proj_win.weight,
            ],
            dim=0,
        )
        kv_all = F.linear(hidden_states, kv_weight)
        k_cmp_raw, v_cmp_raw, k_slc_raw, v_slc_raw, k_win_raw, v_win_raw = kv_all.split(
            self.H_kv * self.D, dim=-1,
        )
        k_cmp_in = k_cmp_raw.view(B, T, self.H_kv, self.D)
        v_cmp_in = v_cmp_raw.view(B, T, self.H_kv, self.D)
        k_slc = k_slc_raw.view(B, T, self.H_kv, self.D).transpose(1, 2)
        v_slc = v_slc_raw.view(B, T, self.H_kv, self.D)
        k_win = k_win_raw.view(B, T, self.H_kv, self.D).transpose(1, 2)
        v_win = v_win_raw.view(B, T, self.H_kv, self.D)

        _nan_trace("q_proj", q, _layer_id)
        _nan_trace("k_slc_proj", k_slc, _layer_id)
        _nan_trace("v_slc_proj", v_slc, _layer_id)
        _nan_trace("k_win_proj", k_win, _layer_id)
        _nan_trace("v_win_proj", v_win, _layer_id)
        _nan_trace("k_cmp_in", k_cmp_in, _layer_id)
        _nan_trace("v_cmp_in", v_cmp_in, _layer_id)

        q_rot, k_slc_rot = apply_rotary_pos_emb(q, k_slc, cos, sin)
        _, k_win_rot = apply_rotary_pos_emb(q, k_win, cos, sin)
        q_rot = q_rot.transpose(1, 2).contiguous()
        k_slc_rot = k_slc_rot.transpose(1, 2).contiguous()
        k_win_rot = k_win_rot.transpose(1, 2).contiguous()
        _nan_trace("q_rot", q_rot, _layer_id)
        _nan_trace("k_slc_rot", k_slc_rot, _layer_id)
        _nan_trace("k_win_rot", k_win_rot, _layer_id)

        # Compression aggregator on UNROTATED K/V, then block-grid RoPE on K_cmp.
        if metadata is not None and metadata.compression_block_starts is not None:
            cmp_pos = metadata.compression_block_starts
            cu_seqlens_cmp = metadata.cu_seqlens_cmp
            if cu_seqlens_cmp is None:
                raise ValueError("AttentionMetadata missing cu_seqlens_cmp")
        else:
            cmp_pos, cu_seqlens_cmp = _compression_grid(cu_seqlens, self.l, self.d)
        k_cmp_unrot, cu_seqlens_cmp = self.k_compress(
            k_cmp_in,
            cu_seqlens=cu_seqlens,
            block_starts=cmp_pos,
            cu_seqlens_cmp=cu_seqlens_cmp,
        )
        v_cmp, _ = self.v_compress(
            v_cmp_in,
            cu_seqlens=cu_seqlens,
            block_starts=cmp_pos,
            cu_seqlens_cmp=cu_seqlens_cmp,
        )
        _nan_trace("k_cmp_unrot", k_cmp_unrot, _layer_id)
        _nan_trace("v_cmp", v_cmp, _layer_id)
        if k_cmp_unrot.shape[0] > 0:
            cos_flat = cos.reshape(B * T, self.D)
            sin_flat = sin.reshape(B * T, self.D)
            cos_cmp = cos_flat[cmp_pos].unsqueeze(0)
            sin_cmp = sin_flat[cmp_pos].unsqueeze(0)
            k_cmp_bhtd = k_cmp_unrot.transpose(0, 1).unsqueeze(0)
            _, k_cmp_rot_bhtd = apply_rotary_pos_emb(k_cmp_bhtd, k_cmp_bhtd, cos_cmp, sin_cmp)
            k_cmp_rot = k_cmp_rot_bhtd.squeeze(0).transpose(0, 1).contiguous()
        else:
            k_cmp_rot = k_cmp_unrot
        _nan_trace("k_cmp_rot", k_cmp_rot, _layer_id)

        # Cast to FA2-compatible dtype if needed (RoPE may have widened to fp32 under autocast).
        target_dtype = v_cmp.dtype
        q_flat = q_rot.reshape(B * T, self.H_q, self.D).to(target_dtype)
        k_slc_flat = k_slc_rot.reshape(B * T, self.H_kv, self.D).to(target_dtype)
        k_win_flat = k_win_rot.reshape(B * T, self.H_kv, self.D).to(target_dtype)
        v_slc_flat = v_slc.reshape(B * T, self.H_kv, self.D)
        v_win_flat = v_win.reshape(B * T, self.H_kv, self.D)
        k_cmp_flat = k_cmp_rot.to(target_dtype)
        v_cmp_flat = v_cmp.to(target_dtype)

        if metadata is not None:
            max_seqlen_k_cmp = metadata.max_seqlen_cmp
        else:
            max_seqlen_k_cmp = int(
                (cu_seqlens_cmp[1:] - cu_seqlens_cmp[:-1]).max().item()
            ) if cu_seqlens_cmp.numel() > 1 else 0

        # Compression branch + LSE for routing recompute.
        if k_cmp_flat.shape[0] > 0:
            o_cmp, lse_cmp = compressed_attention(
                q_flat, k_cmp_flat, v_cmp_flat,
                cu_seqlens, cu_seqlens_cmp,
                max_seqlen, max_seqlen_k_cmp,
                self.l, self.d,
            )
            _nan_trace("o_cmp", o_cmp, _layer_id)
            _nan_trace("lse_cmp", lse_cmp, _layer_id)
        else:
            o_cmp = q_flat.new_zeros(B * T, self.H_q, self.D)
            lse_cmp = None

        # Selection branch: routing then sparse attention.
        if k_cmp_flat.shape[0] > 0:
            block_indices = select_topk_blocks_fused(
                q_flat, k_cmp_flat, lse_cmp,
                cu_seqlens, cu_seqlens_cmp,
                kernel_size=self.l, kernel_stride=self.d,
                selection_block_size=self.l_prime,
                top_k=self.n_select,
                init_blocks=self.init_blocks, local_blocks=self.local_blocks,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen_k_cmp,
                q_selection_blocks=metadata.q_selection_blocks if metadata is not None else None,
            )
        else:
            # No compression keys (every doc shorter than l). Force-include
            # init/local only.
            block_indices = self._fallback_block_indices(cu_seqlens, B, T)

        o_slc = selection_attention(
            q_flat, k_slc_flat, v_slc_flat, block_indices,
            cu_seqlens, max_seqlen,
            self.l_prime,
            q_doc_ids=metadata.q_doc_ids if metadata is not None else None,
            cu_seqblocks=metadata.cu_seqblocks if metadata is not None else None,
            total_seqblocks=metadata.total_seqblocks if metadata is not None else 0,
            max_blocks_per_doc=metadata.max_blocks_per_doc if metadata is not None else 0,
        )
        _nan_trace("o_slc", o_slc, _layer_id)

        # Window branch (FA2 varlen, identical to naive impl).
        o_win = naive_window_branch(
            q_flat.view(B, T, self.H_q, self.D),
            k_win_flat.view(B, T, self.H_kv, self.D),
            v_win_flat.view(B, T, self.H_kv, self.D),
            cu_seqlens, self.w,
        )
        o_win = o_win.reshape(B * T, self.H_q, self.D)
        _nan_trace("o_win", o_win, _layer_id)

        # Reshape branch outputs back to (B, T, H, D) for the gated sum.
        o_cmp = o_cmp.view(B, T, self.H_q, self.D)
        o_slc = o_slc.view(B, T, self.H_q, self.D)
        o_win = o_win.view(B, T, self.H_q, self.D)

        gates = torch.sigmoid(self.gate_proj(hidden_states))
        if self.gate_per_head:
            gates = gates.view(B, T, 3, self.H_q)
        else:
            gates = gates.view(B, T, 3, 1).expand(B, T, 3, self.H_q)
        g_cmp = gates[..., 0, :].unsqueeze(-1)
        g_slc = gates[..., 1, :].unsqueeze(-1)
        g_win = gates[..., 2, :].unsqueeze(-1)

        _nan_trace("gates", gates, _layer_id)
        out_dtype = q_rot.dtype
        o = (
            g_cmp * o_cmp.to(out_dtype)
            + g_slc * o_slc.to(out_dtype)
            + g_win * o_win.to(out_dtype)
        )
        _nan_trace("o_gated_sum", o, _layer_id)
        return self.o_proj(o.reshape(B, T, self.hidden_size))

    def _fallback_block_indices(self, cu_seqlens: Tensor, B: int, T: int) -> Tensor:
        """Build block_indices when no compression keys exist (very short docs).

        Force-include init [0, init_blocks) and local (block_of_t-local+1, block_of_t]
        intersected with the per-doc admissible range; pad with -1.
        """
        device = cu_seqlens.device
        out = torch.full((self.H_kv, B * T, self.n_select), -1, dtype=torch.int32, device=device)
        cu = cu_seqlens.tolist()
        for i in range(len(cu) - 1):
            q_start, q_end = cu[i], cu[i + 1]
            T_doc = q_end - q_start
            if T_doc == 0:
                continue
            for t in range(T_doc):
                block_of_t = t // self.l_prime
                forced = []
                for j in range(min(self.init_blocks, block_of_t + 1)):
                    forced.append(j)
                for j in range(max(0, block_of_t - self.local_blocks + 1), block_of_t + 1):
                    if j not in forced:
                        forced.append(j)
                forced = sorted(forced)[: self.n_select]
                row = forced + [-1] * (self.n_select - len(forced))
                out[:, q_start + t, :] = torch.tensor(row, dtype=torch.int32, device=device)
        return out
