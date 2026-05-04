"""Reference PyTorch implementation of Native Sparse Attention.

Correctness oracle for every Triton kernel parity test. Vectorized for
practical test-time speed but kept paper-faithful and readable; no fused ops,
no kernel tricks. Three branches with independent K/V projections + a learned
gate, end-to-end forward + backward in pure PyTorch.

Hyperparameter conventions (NSAConfig defaults — see Yuan et al. 2025
arXiv:2502.11089):
  l        compression block length         (32)
  d        compression sliding stride        (16)
  l_prime  selection block length            (64)
  n        selected blocks per query (top-n) (8 = 1 init + 2 local + 5 free)
  w        sliding-window size               (256)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from nsa.modeling.attention.base import BaseAttention
from nsa.modeling.config import NSAConfig

try:
    from flash_attn import flash_attn_varlen_func
except ImportError as e:                                          # pragma: no cover
    flash_attn_varlen_func = None
    _FA_IMPORT_ERR = e
else:
    _FA_IMPORT_ERR = None


# --- Eq. 8: compression-block scores → selection-block scores --------------

def _eq8_weights(l: int, d: int, l_prime: int) -> list[int]:
    """Multiplicities of compressed-block contributions per selection block.

    Paper Eq. 8 sums `p_cmp[(l'/d) j - m - n]` over `m ∈ [0, l'/d)` and
    `n ∈ [0, l/d)`. Each compressed-block index `(l'/d) j - k` thus appears
    with multiplicity `# {(m, n) : m + n = k}`. Equivalently: a histogram of
    `m + n` over the cartesian grid.
    """
    if l % d != 0 or l_prime % d != 0:
        raise ValueError(f"d={d} must divide l={l} and l_prime={l_prime}")
    n_max = l // d
    m_max = l_prime // d
    K = m_max + n_max - 1
    return [
        sum(1 for m in range(m_max) for n in range(n_max) if m + n == k)
        for k in range(K)
    ]


def eq8_aggregate(
    p_cmp: Tensor,
    l: int,
    d: int,
    l_prime: int,
    num_blocks: int | None = None,
) -> Tensor:
    """Spatial-overlap weighted aggregation, paper Eq. 8.

    Maps per-query compression-block softmax weights to per-query
    selection-block scores:

        p_slc[..., j] = Σ_{m ∈ [0, l'/d), n ∈ [0, l/d)}
                          p_cmp[..., (l'/d)·j − m − n]

    Out-of-range source indices contribute 0 (clipped via padding zeros).

    Args:
        p_cmp: (..., T_c) per-query softmax over compressed keys.
        l, d, l_prime: NSA block hyperparameters; `d` must divide both.
        num_blocks: optional explicit `T_s`. If `None`, `T_s` is the
            natural unfold-derived count from `T_c` alone, which equals
            `ceil(T_doc / l')` only when `T_doc` is a multiple of `l'`.
            Pass `ceil(T_doc / l')` per-document so the trailing partial
            selection block is included even when `T_doc % l' ≠ 0`.

    Returns:
        (..., T_s) selection-block scores.
    """
    weights = _eq8_weights(l, d, l_prime)
    K = len(weights)
    stride = l_prime // d

    # Left-pad K-1 zeros so windows[..., j, k=0] aligns with original index
    # `stride·j − (K−1)`. Right-pad if the caller wants more selection blocks
    # than the natural unfold count: comp indices past T_c contribute 0,
    # exactly the Eq. 8 "out-of-range → 0" semantic.
    right_pad = 0
    if num_blocks is not None:
        target_padded_len = (num_blocks - 1) * stride + K
        current_padded_len = p_cmp.shape[-1] + (K - 1)
        right_pad = max(0, target_padded_len - current_padded_len)

    p_padded = F.pad(p_cmp, (K - 1, right_pad))
    windows = p_padded.unfold(-1, K, stride)
    if num_blocks is not None:
        windows = windows[..., :num_blocks, :]

    # windows[..., j, K−1] = p_cmp at index `stride·j` (weight w[0]);
    # windows[..., j, 0]   = p_cmp at index `stride·j − (K−1)` (weight w[K−1]).
    w_rev = torch.tensor(weights, dtype=p_cmp.dtype, device=p_cmp.device).flip(0)
    return (windows * w_rev).sum(dim=-1)


# --- Compression aggregator (paper §3.3.1) ---------------------------------

def _resolve_cu_seqlens(cu_seqlens: Tensor | None, B: int, T: int, device, dtype=torch.int32) -> Tensor:
    """Return `cu_seqlens` as int32 on `device`, defaulting to one doc per batch row."""
    if cu_seqlens is None:
        return torch.arange(B + 1, device=device, dtype=dtype) * T
    return cu_seqlens.to(device=device, dtype=dtype)


def _compression_grid(
    cu_seqlens: Tensor, block_size: int, stride: int,
) -> tuple[Tensor, Tensor]:
    """Return flat compression-block starts and cumulative compressed lengths.

    The starts are ordered by document, then by block id within that document.
    This is the same layout as `CompressionAggregator`'s compressed output.
    """
    cu = cu_seqlens.to(torch.long)
    if cu.numel() < 2:
        empty = cu.new_empty(0, dtype=torch.long)
        return empty, torch.zeros(1, dtype=torch.int32, device=cu.device)

    doc_lens = cu[1:] - cu[:-1]
    T_c_per_doc = ((doc_lens - block_size) // stride + 1).clamp(min=0)
    cu_cmp = torch.zeros(T_c_per_doc.numel() + 1, dtype=torch.int32, device=cu.device)
    cu_cmp[1:] = T_c_per_doc.cumsum(0).to(torch.int32)

    max_T_c = int(T_c_per_doc.max().item()) if T_c_per_doc.numel() > 0 else 0
    if max_T_c == 0:
        return cu.new_empty(0, dtype=torch.long), cu_cmp

    doc_starts = cu[:-1].repeat_interleave(T_c_per_doc)
    block_ids = torch.arange(max_T_c, device=cu.device)
    block_grid = block_ids.unsqueeze(0).expand(T_c_per_doc.numel(), -1)
    j = block_grid[block_grid < T_c_per_doc.unsqueeze(1)]
    return doc_starts + j * stride, cu_cmp


class CompressionAggregator(nn.Module):
    """Per-head learnable block aggregator: tokens → compressed K (or V).

    Each block of `block_size` consecutive tokens at stride `stride` becomes
    one compressed vector via:

        block + intra_pos[h]           # per-head learnable intra-block PE
        → flatten (block_size · D)
        → Linear(mlp_hidden)           # shared across H_kv
        → SiLU
        → Linear(D)                    # shared across H_kv

    Per-document boundaries (`cu_seqlens`) are respected: no compressed block
    spans a doc boundary. The output is a varlen tensor over compressed
    positions, paired with `cu_seqlens_cmp`.

    The default `mlp_hidden = head_dim` gives a tight bottleneck MLP that
    matches the paper's "learnable MLP with intra-block position encoding"
    while keeping the param count in line with FA's backbone (per-layer
    compression overhead ~270K vs ~9M with `mlp_hidden = block_size*head_dim`).
    The wider hidden is exposed (via `mlp_hidden`) for comparison against
    the paper's wider compression formulation.
    """

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        stride: int,
        mlp_hidden: int | None = None,
    ) -> None:
        super().__init__()
        if block_size < stride:
            raise ValueError(f"block_size {block_size} must be >= stride {stride}")
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.stride = stride
        # Intra-block positional encoding (paper §3.3.1).
        self.intra_pos = nn.Parameter(torch.zeros(num_kv_heads, block_size, head_dim))
        d_in = block_size * head_dim
        h = mlp_hidden if mlp_hidden is not None else head_dim
        self.proj_in = nn.Linear(d_in, h, bias=False)
        self.proj_out = nn.Linear(h, head_dim, bias=False)

    def forward(
        self,
        x: Tensor,
        cu_seqlens: Tensor | None = None,
        *,
        block_starts: Tensor | None = None,
        cu_seqlens_cmp: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: (B, T, H_kv, D) token-level K or V.
            cu_seqlens: (num_docs + 1,) int32 in flat (B·T) coords; default
                = one doc per batch row.

        Returns:
            x_cmp: (T_c_total, H_kv, D) compressed K (or V), flat over all docs.
            cu_seqlens_cmp: (num_docs + 1,) int32 cumulative compressed counts.
        """
        if x.ndim != 4:
            raise ValueError(f"Expected x of shape (B, T, H_kv, D); got {tuple(x.shape)}")
        B, T, H_kv, D = x.shape
        if H_kv != self.num_kv_heads or D != self.head_dim:
            raise ValueError(
                f"Input has H_kv={H_kv}, D={D}; module configured for "
                f"H_kv={self.num_kv_heads}, D={self.head_dim}"
            )

        cu_seqlens = _resolve_cu_seqlens(cu_seqlens, B, T, x.device)
        x_flat = x.reshape(B * T, H_kv, D)

        if block_starts is None or cu_seqlens_cmp is None:
            block_starts, cu_seqlens_cmp = _compression_grid(
                cu_seqlens, self.block_size, self.stride,
            )
        block_starts = block_starts.to(device=x.device, dtype=torch.long)
        cu_seqlens_cmp = cu_seqlens_cmp.to(device=x.device, dtype=torch.int32)

        if block_starts.numel() == 0:
            x_cmp = x.new_zeros(0, H_kv, D)
            return x_cmp, cu_seqlens_cmp

        offsets = torch.arange(self.block_size, device=x.device, dtype=torch.long)
        block_idx = block_starts[:, None] + offsets[None, :]
        blocks = x_flat[block_idx]                                      # (T_c_total, block_size, H_kv, D)
        blocks = blocks.permute(0, 2, 1, 3).contiguous()                 # (T_c_total, H_kv, block_size, D)
        blocks = blocks + self.intra_pos
        blocks_flat = blocks.reshape(blocks.shape[0], H_kv, self.block_size * D)
        h = F.silu(self.proj_in(blocks_flat))
        x_cmp = self.proj_out(h)
        return x_cmp, cu_seqlens_cmp


# --- Compression branch: attention against compressed K/V (paper Eq. 7) ----

def naive_compression_branch(
    q: Tensor,
    k_cmp: Tensor,
    v_cmp: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_cmp: Tensor,
    block_size: int,
    stride: int,
) -> tuple[Tensor, list[Tensor]]:
    """Per-document compression-branch attention with block-aligned causal mask.

    For each document, query at local position `t` may attend to compressed
    block `c` iff `c · stride + block_size − 1 ≤ t` — the block must end at
    or before `t`. Queries with no visible blocks output zero; their p_cmp
    row is zero (they contribute nothing to selection scoring; the
    local-block force-include in the selection branch handles them).

    Args:
        q: (B, T, H_q, D_k) token-level queries.
        k_cmp, v_cmp: (T_c_total, H_kv, ·) compressed K/V from the aggregator
            (varlen flat over docs).
        cu_seqlens_q: (num_docs + 1,) flat (B·T) doc boundaries.
        cu_seqlens_cmp: (num_docs + 1,) cumulative compressed counts per doc.
        block_size, stride: NSA `l` and `d`.

    Returns:
        o_cmp: (B, T, H_q, D_v) compression-branch output.
        p_cmp_per_doc: list of `(H_q, T_doc, T_c_doc)` per-document softmax weights,
            consumed by the selection branch's Eq. 8 + GQA-sum + topk pipeline.
    """
    if q.ndim != 4 or k_cmp.ndim != 3 or v_cmp.ndim != 3:
        raise ValueError("Expected q (B,T,H_q,D_k); k_cmp/v_cmp (T_c,H_kv,·)")
    B, T, H_q, D_k = q.shape
    H_kv = k_cmp.shape[1]
    D_v = v_cmp.shape[2]
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    G = H_q // H_kv

    q_flat = q.reshape(B * T, H_q, D_k)
    o_flat = q.new_zeros(B * T, H_q, D_v)
    p_cmp_per_doc: list[Tensor] = []
    scale = D_k ** -0.5

    # One sync each, then index by python int — avoids .item() inside loop.
    cu_q_list = cu_seqlens_q.tolist()
    cu_c_list = cu_seqlens_cmp.tolist()

    for i in range(len(cu_q_list) - 1):
        q_start, q_end = cu_q_list[i], cu_q_list[i + 1]
        c_start, c_end = cu_c_list[i], cu_c_list[i + 1]
        T_doc = q_end - q_start
        T_c_doc = c_end - c_start

        if T_c_doc == 0:
            # Doc shorter than block_size — no compressed keys exist.
            p_cmp_per_doc.append(q.new_zeros(H_q, T_doc, 0))
            continue

        # Keep K/V in (T_c_doc, H_kv, D) and use a grouped einsum so we never
        # materialize an H_q-sized copy of the compressed K/V.
        q_doc = q_flat[q_start:q_end].view(T_doc, H_kv, G, D_k)         # (T_doc, H_kv, G, D_k)
        k_doc = k_cmp[c_start:c_end]                                     # (T_c_doc, H_kv, D_k)
        v_doc = v_cmp[c_start:c_end]                                     # (T_c_doc, H_kv, D_v)

        # (H_kv, G, T_doc, T_c_doc) per-q-head scores; reshape to (H_q, T_doc, T_c_doc) for downstream.
        scores = torch.einsum("thgd,chd->hgtc", q_doc, k_doc) * scale
        scores = scores.reshape(H_q, T_doc, T_c_doc)

        # Block-aligned causal mask. `c · stride + (block_size − 1)` is the last
        # token covered by compressed block c.
        t_idx = torch.arange(T_doc, device=q.device).unsqueeze(1)        # (T_doc, 1)
        c_idx = torch.arange(T_c_doc, device=q.device).unsqueeze(0)      # (1, T_c_doc)
        valid = (c_idx * stride + block_size - 1) <= t_idx               # (T_doc, T_c_doc)

        # NaN-safe softmax: queries with no visible blocks get all-(-inf) rows,
        # which would softmax to NaN. Use a precomputed boolean mask + torch.where
        # to keep the path autograd-clean (no in-place writes on a non-leaf).
        no_visible = (~valid.any(dim=-1)).view(1, T_doc, 1)              # (1, T_doc, 1) bool
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        scores_safe = torch.where(no_visible, torch.zeros_like(scores), scores)
        p_doc = scores_safe.softmax(dim=-1)
        p_doc = torch.where(no_visible, torch.zeros_like(p_doc), p_doc)
        p_cmp_per_doc.append(p_doc)

        # Output via the same grouped layout — avoids the H_q-broadcast V copy.
        p_grouped = p_doc.view(H_kv, G, T_doc, T_c_doc)
        out_doc = torch.einsum("hgtc,chd->thgd", p_grouped, v_doc)       # (T_doc, H_kv, G, D_v)
        o_flat[q_start:q_end] = out_doc.reshape(T_doc, H_q, D_v)

    return o_flat.reshape(B, T, H_q, D_v), p_cmp_per_doc


# --- Selection branch: Eq. 8 → topk routing → sparse dense attention ------

def _selection_topk(
    p_cmp_doc: Tensor,
    T_doc: int,
    H_kv: int,
    block_size: int,
    stride: int,
    selection_block_size: int,
    top_k: int,
    init_blocks: int,
    local_blocks: int,
) -> Tensor:
    """Per-doc routing: detached pipeline returning doc-local `block_indices`.

    Pipeline:
      Eq. 8 aggregate → GQA group-sum → causal mask (j ≤ t // l')
        → force-include [0, init_blocks) and (block_of_t − local + 1, block_of_t]
        → topk → `-1` padding for early queries with fewer than n valid blocks.

    Returns:
        (H_kv, T_doc, n) int64 doc-local block ids, with `-1` marking
        unused slots.
    """
    H_q = p_cmp_doc.shape[0]
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    G = H_q // H_kv

    with torch.no_grad():
        # Eq. 8 with explicit T_s = ceil(T_doc / l_prime) so the trailing partial
        # selection block is included.
        T_s_doc = (T_doc + selection_block_size - 1) // selection_block_size
        p_slc = eq8_aggregate(
            p_cmp_doc, block_size, stride, selection_block_size, num_blocks=T_s_doc,
        )                                                          # (H_q, T_doc, T_s_doc)

        # GQA group-sum: combine query heads within each group (paper Eq. 10).
        p_slc = p_slc.view(H_kv, G, T_doc, T_s_doc).sum(dim=1)     # (H_kv, T_doc, T_s_doc)

        device = p_slc.device
        t_idx = torch.arange(T_doc, device=device)
        block_of_t = (t_idx // selection_block_size).view(1, T_doc, 1)         # (1, T_doc, 1)
        j_idx = torch.arange(T_s_doc, device=device).view(1, 1, T_s_doc)       # (1, 1, T_s_doc)

        # Causal mask: block j is selectable iff its first token ≤ t,
        # i.e. j ≤ t // l'. (Per-token causal mask inside the gathered K/V
        # handles future-token leakage from the current block.)
        valid_block = j_idx <= block_of_t                                       # (1, T_doc, T_s_doc)
        p_slc = p_slc.masked_fill(~valid_block, float("-inf"))

        # Force-include init blocks [0, init_blocks) and local blocks
        # (block_of_t - local + 1, block_of_t]; intersected with valid_block.
        init_mask = j_idx < init_blocks
        local_mask = (j_idx > block_of_t - local_blocks) & (j_idx <= block_of_t) & (j_idx >= 0)
        force_mask = (init_mask | local_mask) & valid_block
        p_slc = torch.where(force_mask, torch.full_like(p_slc, float("inf")), p_slc)

        # Top-n. Pick min(top_k, T_s_doc) and pad with -1 if there are fewer
        # selection blocks than `top_k` total. Mark slots whose score is `-inf`
        # (no valid block was available for that slot) as `-1`.
        n_pick = min(top_k, T_s_doc)
        top_scores, top_idx = p_slc.topk(n_pick, dim=-1)                        # (H_kv, T_doc, n_pick)
        top_idx = top_idx.masked_fill(top_scores == float("-inf"), -1)

        if n_pick < top_k:
            pad = top_idx.new_full((H_kv, T_doc, top_k - n_pick), -1)
            top_idx = torch.cat([top_idx, pad], dim=-1)

        return top_idx                                                          # int64


def naive_selection_branch(
    q: Tensor,
    k_slc: Tensor,
    v_slc: Tensor,
    p_cmp_per_doc: list[Tensor],
    cu_seqlens_q: Tensor,
    block_size: int,
    stride: int,
    selection_block_size: int,
    top_k: int,
    init_blocks: int,
    local_blocks: int,
) -> Tensor:
    """Selection-branch attention: doc-local topk routing + sparse dense attend.

    Args:
        q: (B, T, H_q, D_k) RoPE-rotated token-level queries.
        k_slc: (B, T, H_kv, D_k) RoPE-rotated selection-branch keys.
        v_slc: (B, T, H_kv, D_v) selection-branch values.
        p_cmp_per_doc: list of `(H_q, T_doc, T_c_doc)` from `naive_compression_branch`.
        cu_seqlens_q: (num_docs + 1,) flat (B·T) doc boundaries.
        block_size, stride: NSA `l`, `d` (compression hyperparameters; needed
            by Eq. 8).
        selection_block_size: NSA `l'`.
        top_k: NSA `n` (total selected blocks per query, including init + local).
        init_blocks, local_blocks: counts of always-included blocks.

    Returns:
        (B, T, H_q, D_v) selection-branch output. Queries in too-short docs
        and queries whose selected blocks are all causally invalid produce
        zero output here (the local-block force-include normally avoids
        this except for very short docs).
    """
    if q.ndim != 4 or k_slc.ndim != 4 or v_slc.ndim != 4:
        raise ValueError("Expected q/k_slc/v_slc of shape (B, T, H, D)")
    B, T, H_q, D_k = q.shape
    H_kv = k_slc.shape[2]
    D_v = v_slc.shape[3]
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be divisible by H_kv={H_kv}")
    G = H_q // H_kv

    q_flat = q.reshape(B * T, H_q, D_k)
    k_flat = k_slc.reshape(B * T, H_kv, D_k)
    v_flat = v_slc.reshape(B * T, H_kv, D_v)
    o_flat = q.new_zeros(B * T, H_q, D_v)
    scale = D_k ** -0.5

    cu_q_list = cu_seqlens_q.tolist()

    for i, p_cmp_doc in enumerate(p_cmp_per_doc):
        q_start, q_end = cu_q_list[i], cu_q_list[i + 1]
        T_doc = q_end - q_start
        if T_doc == 0:
            continue
        if p_cmp_doc.shape[-1] == 0:
            # No compression keys ⇒ no Eq. 8 contributions ⇒ topk falls back to
            # init/local force-include only. For docs shorter than `l`, that
            # may still yield a valid `block 0` if the doc has at least one
            # token; the downstream gather + per-token causal mask handles
            # within-block visibility. Skip Eq. 8 and synthesize a zeroed
            # p_cmp_doc so _selection_topk's reshape works.
            p_cmp_doc = q.new_zeros(H_q, T_doc, 1)

        top_idx = _selection_topk(
            p_cmp_doc, T_doc, H_kv,
            block_size, stride, selection_block_size,
            top_k, init_blocks, local_blocks,
        )                                                                   # (H_kv, T_doc, n)

        q_doc = q_flat[q_start:q_end]                                        # (T_doc, H_q, D_k)
        k_doc = k_flat[q_start:q_end]                                        # (T_doc, H_kv, D_k)
        v_doc = v_flat[q_start:q_end]                                        # (T_doc, H_kv, D_v)

        # Gather selected token positions: (H_kv, T_doc, n, l_prime).
        offsets = torch.arange(selection_block_size, device=q.device)
        sel_pos = top_idx.unsqueeze(-1) * selection_block_size + offsets    # (H_kv, T_doc, n, l_prime)

        # Validity: in [0, T_doc), per-token causal (≤ t local).
        t_local = torch.arange(T_doc, device=q.device).view(1, T_doc, 1, 1)
        mask = (sel_pos >= 0) & (sel_pos < T_doc) & (sel_pos <= t_local)    # (H_kv, T_doc, n, l_prime)

        # Gather K/V along token dim, with safe (clamped) indices for invalid
        # entries; the mask zeroes them out in attention.
        sel_pos_safe = sel_pos.clamp(min=0, max=T_doc - 1)
        h_idx = torch.arange(H_kv, device=q.device).view(H_kv, 1, 1, 1).expand_as(sel_pos_safe)
        k_g = k_doc[sel_pos_safe, h_idx]                                     # (H_kv, T_doc, n, l_prime, D_k)
        v_g = v_doc[sel_pos_safe, h_idx]                                     # (H_kv, T_doc, n, l_prime, D_v)

        # Q in (H_kv, T_doc, G, D_k) layout to share KV per group.
        q_grouped = q_doc.view(T_doc, H_kv, G, D_k).permute(1, 0, 2, 3).contiguous()

        # Scores: (H_kv, T_doc, G, n, l_prime). Softmax over (n, l_prime) jointly.
        scores = torch.einsum("htgd,htnkd->htgnk", q_grouped, k_g) * scale
        scores = scores.masked_fill(~mask.unsqueeze(2), float("-inf"))

        flat_S = top_k * selection_block_size
        scores_flat = scores.view(H_kv, T_doc, G, flat_S)
        mask_any = mask.view(H_kv, T_doc, top_k * selection_block_size).any(dim=-1)  # (H_kv, T_doc)
        # NaN-safe softmax: zero pre-softmax for queries with no admissible
        # tokens, then zero post-softmax so they output 0.
        no_visible = (~mask_any).view(H_kv, T_doc, 1, 1)
        scores_for_sm = torch.where(no_visible, torch.zeros_like(scores_flat), scores_flat)
        attn = scores_for_sm.softmax(dim=-1)
        attn = torch.where(no_visible, torch.zeros_like(attn), attn)

        v_flat_KV = v_g.view(H_kv, T_doc, flat_S, D_v)
        out = torch.einsum("htgs,htsd->htgd", attn, v_flat_KV)               # (H_kv, T_doc, G, D_v)
        out = out.permute(1, 0, 2, 3).reshape(T_doc, H_q, D_v)
        o_flat[q_start:q_end] = out

    return o_flat.reshape(B, T, H_q, D_v)


# --- Sliding-window branch (FA2 with window_size = (w-1, 0)) ---------------

def naive_window_branch(
    q: Tensor,
    k_win: Tensor,
    v_win: Tensor,
    cu_seqlens_q: Tensor,
    window_size: int,
) -> Tensor:
    """Sliding-window causal attention via `flash_attn_varlen_func`.

    For query at position `t`, attends to tokens in the inclusive range
    `[max(doc_start, t − w + 1), t]`. FA2 enforces both the causal mask and
    the per-document boundary via `cu_seqlens` + `window_size=(w-1, 0)`.

    Args:
        q: (B, T, H_q, D_k) RoPE-rotated queries.
        k_win, v_win: (B, T, H_kv, ·) RoPE-rotated K and V for the window branch.
        cu_seqlens_q: (num_docs + 1,) int32 in flat (B·T) coords.
        window_size: NSA `w`.

    Returns:
        (B, T, H_q, D_v) window-branch output.
    """
    if flash_attn_varlen_func is None:
        raise ImportError(
            "naive_window_branch requires flash-attn"
        ) from _FA_IMPORT_ERR
    B, T, H_q, D_k = q.shape
    H_kv = k_win.shape[2]
    D_v = v_win.shape[3]
    q_flat = q.reshape(B * T, H_q, D_k).to(v_win.dtype)
    k_flat = k_win.reshape(B * T, H_kv, D_k).to(v_win.dtype)
    v_flat = v_win.reshape(B * T, H_kv, D_v)
    max_seqlen = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    out = flash_attn_varlen_func(
        q_flat, k_flat, v_flat,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_q,
        max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
        causal=True,
        window_size=(window_size - 1, 0),
    )
    return out.view(B, T, H_q, D_v)


# --- NaiveNSAttention module: three branches + sigmoid gate ----------------


def _build_compression_grid_positions(
    cu_seqlens: Tensor, block_size: int, stride: int,
) -> Tensor:
    """Flat-token positions of the START of each compression block, doc-aware.

    For doc D spanning `[cu_seqlens[D], cu_seqlens[D+1])` with length T_doc,
    compression block i (i ∈ [0, T_c_doc)) starts at flat position
    `cu_seqlens[D] + i · stride`. Returns a 1-D tensor over all docs in
    docs-then-block order, matching the layout of the aggregator output.

    Vectorized: builds the (doc_start, j*stride) cartesian product per doc
    via repeat_interleave + per-doc arange, no Python-level loops over blocks.
    """
    starts, _ = _compression_grid(cu_seqlens, block_size, stride)
    return starts


class NaiveNSAttention(BaseAttention):
    """Pure-PyTorch NSA layer composing compression + selection + window via gated sum.

    Owns its own Q/K/V projections per branch (paper §3.3.3 — three K/V
    projection sets), the compression aggregator MLPs, the gate MLP, and the
    output projection. RoPE is applied inside `forward()` per the rev 4 plan:

      * Q (token positions) — shared across branches.
      * Selection-K, window-K — token positions.
      * Compression-K — block-grid positions `i · d` (see plan rev 4 +
        pitfall 6/15).

    The compression aggregator runs on UNROTATED token-level K/V (paper
    §3.3.1: intra-block PE inside the MLP is the only positional info added
    pre-aggregation).

    Layout convention (matches `FullAttention`): project to (B, T, H, D),
    transpose to (B, H, T, D) for RoPE via HF's `apply_rotary_pos_emb`, then
    transpose back to (B, T, H, D) for the branch implementations. Transposes
    are stride-only (no copy); the reshape inside each branch forces contiguity.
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

        # Shared Q projection.
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        # Per-branch K and V projections.
        self.k_proj_cmp = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj_cmp = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.k_proj_slc = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj_slc = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.k_proj_win = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.v_proj_win = nn.Linear(config.hidden_size, kv_dim, bias=False)
        # Compression aggregators (separate K/V per paper §3.3.1).
        self.k_compress = CompressionAggregator(H_kv, D, self.l, self.d)
        self.v_compress = CompressionAggregator(H_kv, D, self.l, self.d)
        # Gate: per-head (3·H_q outputs, paper-faithful) or scalar (3 outputs,
        # broadcast over heads). Bias init = `nsa_gate_init` so sigmoid(bias)
        # is the initial gate value for every (branch, head); 0.0 → 0.5.
        gate_dim = 3 * H_q if self.gate_per_head else 3
        self.gate_proj = nn.Linear(config.hidden_size, gate_dim, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, config.nsa_gate_init)
        # Output projection.
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        cu_seqlens: Tensor | None = None,
    ) -> Tensor:
        B, T, _ = hidden_states.shape
        cos, sin = position_embeddings  # each (B, T, D)
        device = hidden_states.device

        # Default cu_seqlens treats each batch row as one document.
        if cu_seqlens is None:
            cu_seqlens = torch.arange(B + 1, device=device, dtype=torch.int32) * T
        else:
            cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32)

        # Project Q + per-branch K/V, then transpose to HF Llama's (B, H, T, D)
        # for RoPE. `apply_rotary_pos_emb`'s default `unsqueeze_dim=1` expects
        # this layout. Compression-branch K/V stay in (B, T, H_kv, D) — they
        # feed an unrotated aggregator that operates on the token dim directly.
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

        # RoPE on Q + token-level K. apply_rotary_pos_emb processes a (q, k)
        # pair; we call it twice with the same Q so q is rotated identically
        # in both calls (the cost is one scalar multiply per dim, negligible).
        q_rot, k_slc_rot = apply_rotary_pos_emb(q, k_slc, cos, sin)
        _, k_win_rot = apply_rotary_pos_emb(q, k_win, cos, sin)

        # Branches consume (B, T, H, D); transpose back. The downstream reshape
        # to (B*T, H, D) inside each branch forces contiguity at that point.
        q_rot = q_rot.transpose(1, 2)
        k_slc_rot = k_slc_rot.transpose(1, 2)
        k_win_rot = k_win_rot.transpose(1, 2)

        # Compression aggregator on UNROTATED K/V.
        k_cmp_unrot, cu_seqlens_cmp = self.k_compress(k_cmp_in, cu_seqlens=cu_seqlens)
        v_cmp, _ = self.v_compress(v_cmp_in, cu_seqlens=cu_seqlens)

        # Block-grid RoPE on compressed K: rotate at flat-token positions
        # `cu_seqlens[d] + i*d` for each block i in doc d. Treat the
        # varlen tensor as a 1-row batch in (1, H_kv, T_c_total, D) layout so
        # we can reuse HF's `apply_rotary_pos_emb`.
        if k_cmp_unrot.shape[0] > 0:
            cmp_pos = _build_compression_grid_positions(cu_seqlens, self.l, self.d)
            cos_flat = cos.reshape(B * T, self.D)
            sin_flat = sin.reshape(B * T, self.D)
            cos_cmp = cos_flat[cmp_pos].unsqueeze(0)                  # (1, T_c_total, D)
            sin_cmp = sin_flat[cmp_pos].unsqueeze(0)
            k_cmp_bhtd = k_cmp_unrot.transpose(0, 1).unsqueeze(0)     # (1, H_kv, T_c_total, D)
            # apply_rotary_pos_emb processes a (q, k) pair; pass k twice and discard one output.
            _, k_cmp_rot_bhtd = apply_rotary_pos_emb(k_cmp_bhtd, k_cmp_bhtd, cos_cmp, sin_cmp)
            k_cmp_rot = k_cmp_rot_bhtd.squeeze(0).transpose(0, 1)    # (T_c_total, H_kv, D)
        else:
            k_cmp_rot = k_cmp_unrot

        # Three branches.
        o_cmp, p_cmp_per_doc = naive_compression_branch(
            q_rot, k_cmp_rot, v_cmp, cu_seqlens, cu_seqlens_cmp, self.l, self.d,
        )
        o_slc = naive_selection_branch(
            q_rot, k_slc_rot, v_slc, p_cmp_per_doc, cu_seqlens,
            self.l, self.d, self.l_prime,
            self.n_select, self.init_blocks, self.local_blocks,
        )
        o_win = naive_window_branch(q_rot, k_win_rot, v_win, cu_seqlens, self.w)

        # Gates: (B, T, gate_dim) → (B, T, 3, H_q) by either splitting per-head
        # outputs or broadcasting a scalar 3-dim across heads.
        gates = torch.sigmoid(self.gate_proj(hidden_states))
        if self.gate_per_head:
            gates = gates.view(B, T, 3, self.H_q)
        else:
            gates = gates.view(B, T, 3, 1).expand(B, T, 3, self.H_q)
        g_cmp = gates[..., 0, :].unsqueeze(-1)                        # (B, T, H_q, 1)
        g_slc = gates[..., 1, :].unsqueeze(-1)
        g_win = gates[..., 2, :].unsqueeze(-1)

        # Cast branch outputs to a common dtype before the gated sum
        # (FA2 may have returned bf16 while naive branches stay in q's dtype).
        o = (
            g_cmp * o_cmp.to(q_rot.dtype)
            + g_slc * o_slc.to(q_rot.dtype)
            + g_win * o_win.to(q_rot.dtype)
        )
        return self.o_proj(o.reshape(B, T, self.hidden_size))
