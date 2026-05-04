"""Selection-block routing pipeline (B-beta).

Two paths share the same signature; both return doc-local
`block_indices: (H_kv, T_q_total, top_k) int32` with `-1` padding for slots
whose corresponding selection block is past the query's causal frontier or
out of range.

* **Fused Triton path (`select_topk_blocks_fused`)** — production. Three
  components:
    1. `_score_kernel`: recomputes per-(kv-head, query, k_cmp) scores as
       `sum_g exp(q[g] @ k_cmp[c] * scale - lse[g])` using saved LSE from
       the B-alpha forward (no second softmax); paper Eq. 10 GQA-sum is
       done inline.
    2. `_transform_topk_kernel`: weighted aggregation onto the selection-block
       grid (paper Eq. 8), init/local force-include, causal masking, and top-k
       selection directly to `block_indices`.

* **PyTorch fallback (`select_topk_blocks_pytorch`)** — kept as the
  correctness oracle for the fused kernels (same set-equal contract).
  The triton_nsa module switched to the fused path 2026-04-29; the
  fallback is no longer on the production path.

Both paths are wrapped in `torch.no_grad()` — top-n is non-differentiable
and gradients flow through the compression branch's *attention output*
(B-alpha), not through routing.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

from nsa.modeling.attention.naive_nsa import eq8_aggregate


def _resolve_sm_scale(D: int, sm_scale: float | None) -> float:
    return 1.0 / math.sqrt(D) if sm_scale is None else sm_scale


# ---------------------------------------------------------------------------
# Fused Triton path
# ---------------------------------------------------------------------------


def _score_configs() -> list[triton.Config]:
    configs: list[triton.Config] = []
    for bq in (32, 64, 128):
        for bk in (32, 64, 128):
            for warps in (4, 8):
                for stages in (2, 3):
                    configs.append(
                        triton.Config(
                            {"BLOCK_Q": bq, "BLOCK_K": bk},
                            num_warps=warps,
                            num_stages=stages,
                        )
                    )
    return configs


@triton.autotune(configs=_score_configs(), key=["HEAD_DIM", "GQA"])
@triton.jit
def _score_kernel(
    Q,            # (T_q_total, H_q, D)
    K_CMP,        # (T_c_total, H_kv, D)
    LSE,          # (H_q, T_q_total) fp32 log2 base
    S,            # (H_kv, T_q_total, T_c_max) fp32 — output
    CU_Q,         # (B+1,) int32
    CU_K,         # (B+1,) int32
    sm_scale,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_STRIDE: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_lh, stride_ln,
    stride_sh, stride_sn, stride_sk,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_qk = tl.program_id(2)

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    k_start = tl.load(CU_K + pid_b)
    k_len = tl.load(CU_K + pid_b + 1) - k_start

    # Flatten (q_tile, k_tile) into one dim so we have a 3D grid.
    num_k_tiles = (k_len + BLOCK_K - 1) // BLOCK_K
    pid_q = pid_qk // num_k_tiles
    pid_k = pid_qk % num_k_tiles

    if pid_q * BLOCK_Q >= q_len or pid_k * BLOCK_K >= k_len:
        return

    qk_scale = sm_scale * 1.44269504  # log2(e)

    off_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    off_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    off_d = tl.arange(0, BLOCK_D)
    q_in_range = off_q < q_len
    k_in_range = off_k < k_len
    d_in_range = off_d < HEAD_DIM

    k_pos = off_k * KERNEL_STRIDE + (KERNEL_SIZE - 1)
    causal = (off_q[:, None] >= k_pos[None, :]) & q_in_range[:, None] & k_in_range[None, :]

    # Load K once: (BLOCK_K, BLOCK_D)
    k = tl.load(
        K_CMP + (k_start + off_k)[:, None] * stride_kn + pid_kh * stride_kh + off_d[None, :] * stride_kd,
        mask=k_in_range[:, None] & d_in_range[None, :],
        other=0.0,
    )

    s_acc = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
    qh_base = pid_kh * GQA

    for g in tl.static_range(GQA):
        q = tl.load(
            Q + (q_start + off_q)[:, None] * stride_qn + (qh_base + g) * stride_qh + off_d[None, :] * stride_qd,
            mask=q_in_range[:, None] & d_in_range[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale

        lse = tl.load(
            LSE + (qh_base + g) * stride_lh + (q_start + off_q) * stride_ln,
            mask=q_in_range, other=0.0,
        )
        valid_q = q_in_range & (lse != float("-inf"))
        lse_safe = tl.where(valid_q, lse, 0.0)

        p = tl.exp2(qk - lse_safe[:, None])
        p = tl.where(causal & valid_q[:, None], p, 0.0)
        s_acc += p

    s_ptrs = S + pid_kh * stride_sh + (q_start + off_q)[:, None] * stride_sn + off_k[None, :] * stride_sk
    tl.store(s_ptrs, s_acc, mask=q_in_range[:, None] & k_in_range[None, :])


def _transform_configs() -> list[triton.Config]:
    configs: list[triton.Config] = []
    for bq in (16, 32, 64):
        for bj in (16, 32, 64):
            for warps in (4, 8):
                configs.append(
                    triton.Config(
                        {"BLOCK_Q": bq, "BLOCK_J": bj},
                        num_warps=warps,
                        num_stages=2,
                    )
                )
    return configs


def _transform_topk_configs() -> list[triton.Config]:
    configs: list[triton.Config] = []
    for bq in (8, 16, 32):
        for warps in (4, 8):
            configs.append(
                triton.Config({"BLOCK_Q": bq}, num_warps=warps, num_stages=2)
            )
    return configs


@triton.autotune(configs=_transform_configs(), key=["NUM_OFFS", "BLOCK_STRIDE"])
@triton.jit
def _transform_score_kernel(
    S,            # (H_kv, T_q_total, T_c_max) fp32
    BS,           # (H_kv, T_q_total, T_s_max) fp32 — output
    WEIGHTS,      # (NUM_OFFS,) fp32 — Eq. 8 weights, w[k] = #{(m, n): m+n=k}
    CU_Q,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    SELECT_BLOCK: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,        # l' / d
    NUM_OFFS: tl.constexpr,
    T_C_MAX: tl.constexpr,
    T_S_MAX: tl.constexpr,
    stride_sh, stride_sn, stride_sk,
    stride_bsh, stride_bsn, stride_bsk,
    BLOCK_Q: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_OFFS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_qj = tl.program_id(2)

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start

    num_j_tiles = (T_S_MAX + BLOCK_J - 1) // BLOCK_J
    pid_q = pid_qj // num_j_tiles
    pid_j = pid_qj % num_j_tiles

    if pid_q * BLOCK_Q >= q_len or pid_j * BLOCK_J >= T_S_MAX:
        return

    off_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    off_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    off_o = tl.arange(0, BLOCK_OFFS)
    q_in_range = off_q < q_len

    # Eq. 8: for each j, p_slc[j] = sum_{k=0..K-1} w[k] * p_cmp[stride*j - (K-1) + k]
    # so c_idx = stride*j - (K-1) + k; for off_j tiles, c_idx = stride*j[None, :] - (K-1) + k[:, None]
    c_base = off_j * BLOCK_STRIDE - (NUM_OFFS - 1)  # (BLOCK_J,) leftmost contributing c per j
    c_idx = c_base[None, :] + off_o[:, None]        # (BLOCK_OFFS, BLOCK_J)
    c_in_range = (c_idx >= 0) & (c_idx < T_C_MAX) & (off_o[:, None] < NUM_OFFS)

    weights = tl.load(WEIGHTS + off_o, mask=off_o < NUM_OFFS, other=0.0)

    # Load score: (BLOCK_Q, BLOCK_OFFS, BLOCK_J)
    s_ptrs = (
        S + pid_kh * stride_sh
        + (q_start + off_q)[:, None, None] * stride_sn
        + c_idx[None, :, :] * stride_sk
    )
    s_mask = q_in_range[:, None, None] & c_in_range[None, :, :]
    s = tl.load(s_ptrs, mask=s_mask, other=0.0)

    # Weighted sum over BLOCK_OFFS dim
    bs = tl.sum(s * weights[None, :, None], axis=1)  # (BLOCK_Q, BLOCK_J)

    # Force-include init [0, INIT_BLOCKS) and local (block_of_t - LOCAL+1, block_of_t]
    block_of_q = off_q // SELECT_BLOCK
    init_mask = off_j[None, :] < INIT_BLOCKS
    local_mask = (
        (off_j[None, :] > block_of_q[:, None] - LOCAL_BLOCKS)
        & (off_j[None, :] <= block_of_q[:, None])
    )
    force = init_mask | local_mask
    bs = tl.where(force, float("inf"), bs)

    # Store
    bs_ptrs = (
        BS + pid_kh * stride_bsh
        + (q_start + off_q)[:, None] * stride_bsn
        + off_j[None, :] * stride_bsk
    )
    tl.store(bs_ptrs, bs, mask=q_in_range[:, None] & (off_j[None, :] < T_S_MAX))


@triton.autotune(configs=_transform_topk_configs(), key=["NUM_OFFS", "BLOCK_STRIDE", "TOPK"])
@triton.jit
def _transform_topk_kernel(
    S,            # (H_kv, T_q_total, T_c_max) fp32
    IDX,          # (H_kv, T_q_total, TOPK) int32 — output
    WEIGHTS,      # (NUM_OFFS,) fp32 — Eq. 8 weights
    CU_Q,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
    SELECT_BLOCK: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    NUM_OFFS: tl.constexpr,
    T_C_MAX: tl.constexpr,
    T_S_MAX: tl.constexpr,
    TOPK: tl.constexpr,
    stride_sh, stride_sn, stride_sk,
    stride_ih, stride_in, stride_ik,
    BLOCK_Q: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_OFFS: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_q = tl.program_id(2)

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    if pid_q * BLOCK_Q >= q_len:
        return

    off_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    off_j = tl.arange(0, BLOCK_J)
    off_o = tl.arange(0, BLOCK_OFFS)
    off_top = tl.arange(0, BLOCK_TOPK)

    q_in_range = off_q < q_len
    n_blocks_doc = (q_len + SELECT_BLOCK - 1) // SELECT_BLOCK
    j_in_doc = off_j < n_blocks_doc

    c_base = off_j * BLOCK_STRIDE - (NUM_OFFS - 1)
    c_idx = c_base[None, :] + off_o[:, None]
    c_in_range = (c_idx >= 0) & (c_idx < T_C_MAX) & (off_o[:, None] < NUM_OFFS)
    weights = tl.load(WEIGHTS + off_o, mask=off_o < NUM_OFFS, other=0.0)

    s_ptrs = (
        S + pid_kh * stride_sh
        + (q_start + off_q)[:, None, None] * stride_sn
        + c_idx[None, :, :] * stride_sk
    )
    s_mask = q_in_range[:, None, None] & c_in_range[None, :, :]
    s = tl.load(s_ptrs, mask=s_mask, other=0.0)
    bs = tl.sum(s * weights[None, :, None], axis=1)  # (BLOCK_Q, BLOCK_J)

    block_of_q = off_q // SELECT_BLOCK
    causal = off_j[None, :] <= block_of_q[:, None]
    init_mask = off_j[None, :] < INIT_BLOCKS
    local_mask = (
        (off_j[None, :] > block_of_q[:, None] - LOCAL_BLOCKS)
        & (off_j[None, :] <= block_of_q[:, None])
    )
    force = (init_mask | local_mask) & causal
    valid = q_in_range[:, None] & j_in_doc[None, :] & causal
    bs = tl.where(valid, bs, float("-inf"))
    bs = tl.where(force, float("inf"), bs)

    picked = tl.full((BLOCK_Q, BLOCK_TOPK), -1, dtype=tl.int32)
    work = bs
    j_i32 = off_j.to(tl.int32)
    large = tl.full((BLOCK_Q, BLOCK_J), 2147483647, dtype=tl.int32)

    for r in tl.static_range(TOPK):
        best = tl.max(work, axis=1)
        is_best = work == best[:, None]
        candidates = tl.where(is_best, j_i32[None, :], large)
        best_idx = tl.min(candidates, axis=1)
        has_best = best != float("-inf")
        best_idx = tl.where(has_best, best_idx, -1)
        picked = tl.where(off_top[None, :] == r, best_idx[:, None], picked)
        work = tl.where(off_j[None, :] == best_idx[:, None], float("-inf"), work)

    idx_ptrs = (
        IDX + pid_kh * stride_ih
        + (q_start + off_q)[:, None] * stride_in
        + off_top[None, :] * stride_ik
    )
    tl.store(
        idx_ptrs,
        picked,
        mask=q_in_range[:, None] & (off_top[None, :] < TOPK),
    )


def _eq8_weights_tensor(l: int, d: int, l_prime: int, device, dtype=torch.float32) -> Tensor:
    """Histogram weights for Eq.8: w[k] = #{(m, n) in [0, l'/d) x [0, l/d) : m + n = k}."""
    n_max = l // d
    m_max = l_prime // d
    K = m_max + n_max - 1
    w = [
        sum(1 for m in range(m_max) for n in range(n_max) if m + n == k)
        for k in range(K)
    ]
    return torch.tensor(w, device=device, dtype=dtype)


@torch.no_grad()
def select_topk_blocks_fused(
    q: Tensor,                       # (T_q_total, H_q, D)
    k_cmp: Tensor,                   # (T_c_total, H_kv, D)
    lse: Tensor,                     # (H_q, T_q_total) fp32 log2 base, from compressed_attention
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    *,
    kernel_size: int,
    kernel_stride: int,
    selection_block_size: int,
    top_k: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: float | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    q_selection_blocks: Tensor | None = None,
) -> Tensor:
    """B-beta-2 fused-kernel routing path.

    Returns:
        block_indices: (H_kv, T_q_total, top_k) int32 with `-1` padding.
    """
    if q.ndim != 3 or k_cmp.ndim != 3:
        raise ValueError(
            f"q expected (T, H_q, D); k_cmp expected (T_c, H_kv, D). "
            f"Got {tuple(q.shape)} and {tuple(k_cmp.shape)}"
        )
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise ValueError("cu_seqlens must be int32")
    T_q, H_q, D = q.shape
    T_c, H_kv, D2 = k_cmp.shape
    if D != D2:
        raise ValueError(f"head_dim mismatch: q={D}, k_cmp={D2}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} not divisible by H_kv={H_kv}")
    GQA = H_q // H_kv
    B = cu_seqlens_q.numel() - 1
    sm_scale = _resolve_sm_scale(D, sm_scale)

    BLOCK_D = triton.next_power_of_2(D)

    # T_c_max for the score buffer; per-doc lengths can be smaller.
    if max_seqlen_q is not None and max_seqlen_k is not None:
        max_seqlen_q = int(max_seqlen_q)
        max_seqlen_k = int(max_seqlen_k)
    elif B > 1:
        max_seqlen_k = int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max().item())
        max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max().item())
    else:
        max_seqlen_k = T_c
        max_seqlen_q = T_q
    # Pad T_c_max and T_s_max to the next power of 2 so the kernel constexprs
    # (and BLOCK_J) collapse to a small set of buckets ({1, 2, 4, ..., 256, ...})
    # instead of every distinct integer triggering a fresh compile + autotune
    # sweep. The score kernel's writes are masked by per-doc `k_in_range`, so
    # padded positions stay at the `torch.zeros(...)` init value and the
    # transform kernel reads zero from them — Eq.8 contribution is 0. Correct
    # under any pad >= the true t_c_max / t_s_max.
    T_c_max = triton.next_power_of_2(max_seqlen_k) if max_seqlen_k > 0 else 1
    T_s_max = triton.next_power_of_2(
        (max_seqlen_q + selection_block_size - 1) // selection_block_size
    ) if max_seqlen_q > 0 else 1

    # Score buffer (sized to padded T_c_max so the transform's reads at
    # padded c_idx land on zero-init memory, not OOB).
    score = torch.zeros((H_kv, T_q, T_c_max), dtype=torch.float32, device=q.device)

    def score_grid(meta):
        nq = (max_seqlen_q + meta["BLOCK_Q"] - 1) // meta["BLOCK_Q"]
        nk = (T_c_max + meta["BLOCK_K"] - 1) // meta["BLOCK_K"]
        return (B, H_kv, nq * nk)

    _score_kernel[score_grid](
        q, k_cmp, lse, score, cu_seqlens_q, cu_seqlens_k,
        sm_scale,
        kernel_size, kernel_stride, GQA, D, BLOCK_D,
        q.stride(0), q.stride(1), q.stride(2),
        k_cmp.stride(0), k_cmp.stride(1), k_cmp.stride(2),
        lse.stride(0), lse.stride(1),
        score.stride(0), score.stride(1), score.stride(2),
    )

    # Eq.8 transform + causal top-k directly to block indices.
    weights = _eq8_weights_tensor(kernel_size, kernel_stride, selection_block_size, q.device)
    NUM_OFFS = weights.numel()
    BLOCK_OFFS = triton.next_power_of_2(NUM_OFFS)
    BLOCK_STRIDE = selection_block_size // kernel_stride
    BLOCK_J = T_s_max  # already next_power_of_2
    BLOCK_TOPK = triton.next_power_of_2(top_k)
    block_indices = torch.empty((H_kv, T_q, top_k), dtype=torch.int32, device=q.device)

    def transform_topk_grid(meta):
        nq = (max_seqlen_q + meta["BLOCK_Q"] - 1) // meta["BLOCK_Q"]
        return (B, H_kv, nq)

    _transform_topk_kernel[transform_topk_grid](
        score, block_indices, weights, cu_seqlens_q,
        init_blocks, local_blocks,
        selection_block_size, BLOCK_STRIDE, NUM_OFFS,
        T_c_max, T_s_max, top_k,
        score.stride(0), score.stride(1), score.stride(2),
        block_indices.stride(0), block_indices.stride(1), block_indices.stride(2),
        BLOCK_J=BLOCK_J,
        BLOCK_OFFS=BLOCK_OFFS,
        BLOCK_TOPK=BLOCK_TOPK,
    )

    return block_indices


# ---------------------------------------------------------------------------
# PyTorch reference path (kept as the correctness oracle for B-beta-2)
# ---------------------------------------------------------------------------


@torch.no_grad()
def select_topk_blocks_pytorch(
    q: Tensor,                      # (T_q_total, H_q, D)
    k_cmp: Tensor,                  # (T_c_total, H_kv, D)
    cu_seqlens_q: Tensor,           # (B+1,) int32
    cu_seqlens_k: Tensor,           # (B+1,) int32
    *,
    kernel_size: int,               # l
    kernel_stride: int,             # d
    selection_block_size: int,      # l'
    top_k: int,                     # n
    init_blocks: int,
    local_blocks: int,
    sm_scale: float | None = None,
) -> Tensor:
    """PyTorch reference for B-beta routing — set-equal contract with the fused path."""
    if q.ndim != 3 or k_cmp.ndim != 3:
        raise ValueError(
            f"q expected (T_q_total, H_q, D); k_cmp expected (T_c_total, H_kv, D). "
            f"Got {tuple(q.shape)} and {tuple(k_cmp.shape)}"
        )
    T_q, H_q, D = q.shape
    T_c, H_kv, D2 = k_cmp.shape
    if D2 != D:
        raise ValueError(f"head_dim mismatch: q D={D}, k_cmp D={D2}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} not divisible by H_kv={H_kv}")
    G = H_q // H_kv

    sm_scale = _resolve_sm_scale(D, sm_scale)
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    block_indices = q.new_full(
        (H_kv, T_q, top_k), fill_value=-1, dtype=torch.int32,
    )

    for i in range(len(cu_q) - 1):
        q_start, q_end = cu_q[i], cu_q[i + 1]
        c_start, c_end = cu_k[i], cu_k[i + 1]
        T_doc = q_end - q_start
        T_c_doc = c_end - c_start

        if T_doc == 0:
            continue

        T_s_doc = (T_doc + selection_block_size - 1) // selection_block_size
        n_pick_max = min(top_k, T_s_doc)

        if T_c_doc > 0:
            q_doc = q[q_start:q_end].view(T_doc, H_kv, G, D).float()
            k_doc = k_cmp[c_start:c_end].float()
            scores = torch.einsum("thgd,chd->hgtc", q_doc, k_doc) * sm_scale
            scores = scores.reshape(H_q, T_doc, T_c_doc)

            t_idx = torch.arange(T_doc, device=q.device).unsqueeze(1)
            c_idx = torch.arange(T_c_doc, device=q.device).unsqueeze(0)
            valid_c = (c_idx * kernel_stride + kernel_size - 1) <= t_idx
            no_visible = (~valid_c.any(dim=-1)).view(1, T_doc, 1)
            scores = scores.masked_fill(~valid_c.unsqueeze(0), float("-inf"))
            scores = torch.where(no_visible, torch.zeros_like(scores), scores)
            p_cmp = scores.softmax(dim=-1)
            p_cmp = torch.where(no_visible, torch.zeros_like(p_cmp), p_cmp)

            p_slc = eq8_aggregate(
                p_cmp,
                kernel_size, kernel_stride, selection_block_size,
                num_blocks=T_s_doc,
            )
        else:
            p_slc = q.new_zeros(H_q, T_doc, T_s_doc, dtype=torch.float32)

        p_slc = p_slc.view(H_kv, G, T_doc, T_s_doc).sum(dim=1)

        device = p_slc.device
        t_idx = torch.arange(T_doc, device=device).view(1, T_doc, 1)
        j_idx = torch.arange(T_s_doc, device=device).view(1, 1, T_s_doc)
        block_of_t = t_idx // selection_block_size

        valid_block = j_idx <= block_of_t
        p_slc = p_slc.masked_fill(~valid_block, float("-inf"))

        init_mask = j_idx < init_blocks
        local_mask = (j_idx > block_of_t - local_blocks) & (j_idx <= block_of_t) & (j_idx >= 0)
        force_mask = (init_mask | local_mask) & valid_block
        p_slc = torch.where(force_mask, torch.full_like(p_slc, float("inf")), p_slc)

        top_scores, top_idx = p_slc.topk(n_pick_max, dim=-1)
        top_idx = top_idx.masked_fill(top_scores == float("-inf"), -1).to(torch.int32)

        block_indices[:, q_start:q_end, :n_pick_max] = top_idx

    return block_indices
