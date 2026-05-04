"""Memory-bounded routing for the report's efficiency benchmark.

The production routing path (`scores.select_topk_blocks_fused`) materializes
a `(H_kv, T, T_c_max)` fp32 score tensor — at T=64k, l=32, d=16 that is
~4.3 GiB, which dominates the layer's peak memory. This file implements a
*chunked* routing wrapper that processes Q in tiles of `chunk_size`
queries at a time, materializing only `(H_kv, chunk_size, T_c_max)` fp32
scores per chunk. With chunk_size=2048 the buffer is ~128 MiB at T=64k.

This is **bench-only** code:
* The kernels below are independent copies of `_score_kernel` and
  `_transform_topk_kernel` from `scores.py`, with one extra `Q_OFFSET`
  constexpr that adds the chunk's start position to (a) Q / LSE / IDX
  addresses and (b) causal / init / local masks. The S buffer is
  chunk-local so its reads/writes use chunk-local `off_q` only.
* The Python wrapper `select_topk_blocks_chunked` constructs the same
  block_indices tensor as `select_topk_blocks_fused` would, but never
  allocates the full-size score buffer. It is the drop-in replacement
  used by `TritonNSAttentionChunkedRouting`.

This file does NOT touch production code:
* `scores.py`, `triton_nsa.py`, and the production training path stay
  byte-identical — verified by snapshot+diff at the end of the
  benchmark task.
* The chunked kernels are *new* triton.jit functions with their own
  autotune caches; importing this module cannot affect the choice of
  config for the production `_score_kernel` / `_transform_topk_kernel`.

The `_eq8_weights_tensor` helper and the `_resolve_sm_scale` helper are
imported from the production module to avoid duplication.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from nsa.modeling.attention.kernels.scores import (
    _eq8_weights_tensor,
    _resolve_sm_scale,
)


# --------------------------------------------------------------------------- #
# Chunked score kernel — copy of `_score_kernel` with Q_OFFSET threading.

def _chunked_score_configs() -> list[triton.Config]:
    """Same sweep as production `_score_configs`. Filtered to
    BLOCK_Q*BLOCK_K >= 8192 to avoid the gridDim.z overflow at long T
    that the production kernel also hits."""
    configs: list[triton.Config] = []
    for bq in (32, 64, 128):
        for bk in (32, 64, 128):
            if bq * bk < 8192:
                continue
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


@triton.autotune(configs=_chunked_score_configs(), key=["HEAD_DIM", "GQA"])
@triton.jit
def _score_kernel_chunked(
    Q,            # (T_q_total_full, H_q, D) — production-sized Q tensor
    K_CMP,        # (T_c_total, H_kv, D)
    LSE,          # (H_q, T_q_total_full) fp32 log2 base
    S,            # (H_kv, CHUNK_LEN, T_c_max) fp32 — chunk-local output
    CU_K,         # (B+1,) int32 — production K boundaries
    sm_scale,
    Q_OFFSET,           # int — chunk start within the (single) doc
    CHUNK_LEN,          # int — number of queries in this chunk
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
    """B=1 single-doc chunked variant of `_score_kernel`.

    Differences vs production kernel:
    * No `CU_Q` — single-doc assumption simplifies addressing.
    * `q_len = CHUNK_LEN` (passed as runtime int).
    * Causal compares `(off_q + Q_OFFSET)` (absolute) to `k_pos`.
    * Q / LSE reads add `Q_OFFSET` to land at the right slice of the
      production-sized Q / LSE tensors.
    * S writes use `off_q` only — S is chunk-local sized.
    """
    pid_b = tl.program_id(0)            # always 0 in our chunked case
    pid_kh = tl.program_id(1)
    pid_qk = tl.program_id(2)

    k_start = tl.load(CU_K + pid_b)
    k_len = tl.load(CU_K + pid_b + 1) - k_start

    num_k_tiles = (k_len + BLOCK_K - 1) // BLOCK_K
    pid_q = pid_qk // num_k_tiles
    pid_k = pid_qk % num_k_tiles

    if pid_q * BLOCK_Q >= CHUNK_LEN or pid_k * BLOCK_K >= k_len:
        return

    qk_scale = sm_scale * 1.44269504  # log2(e)

    off_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    off_q_abs = off_q + Q_OFFSET                       # absolute position in doc
    off_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    off_d = tl.arange(0, BLOCK_D)
    q_in_range = off_q < CHUNK_LEN
    k_in_range = off_k < k_len
    d_in_range = off_d < HEAD_DIM

    k_pos = off_k * KERNEL_STRIDE + (KERNEL_SIZE - 1)
    causal = (
        (off_q_abs[:, None] >= k_pos[None, :])
        & q_in_range[:, None] & k_in_range[None, :]
    )

    # Load K once per (pid_b, pid_kh, pid_k).
    k = tl.load(
        K_CMP + (k_start + off_k)[:, None] * stride_kn
              + pid_kh * stride_kh
              + off_d[None, :] * stride_kd,
        mask=k_in_range[:, None] & d_in_range[None, :],
        other=0.0,
    )

    s_acc = tl.zeros((BLOCK_Q, BLOCK_K), dtype=tl.float32)
    qh_base = pid_kh * GQA

    for g in tl.static_range(GQA):
        # Q is the production-sized tensor; read at the absolute position.
        q = tl.load(
            Q + off_q_abs[:, None] * stride_qn
              + (qh_base + g) * stride_qh
              + off_d[None, :] * stride_qd,
            mask=q_in_range[:, None] & d_in_range[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * qk_scale

        lse = tl.load(
            LSE + (qh_base + g) * stride_lh + off_q_abs * stride_ln,
            mask=q_in_range, other=0.0,
        )
        valid_q = q_in_range & (lse != float("-inf"))
        lse_safe = tl.where(valid_q, lse, 0.0)

        p = tl.exp2(qk - lse_safe[:, None])
        p = tl.where(causal & valid_q[:, None], p, 0.0)
        s_acc += p

    # Write to chunk-local S (no Q_OFFSET, no q_start).
    s_ptrs = (
        S + pid_kh * stride_sh
          + off_q[:, None] * stride_sn
          + off_k[None, :] * stride_sk
    )
    tl.store(s_ptrs, s_acc, mask=q_in_range[:, None] & k_in_range[None, :])


# --------------------------------------------------------------------------- #
# Chunked transform-topk kernel.

def _chunked_transform_topk_configs() -> list[triton.Config]:
    """Same sweep as production `_transform_topk_configs`."""
    configs: list[triton.Config] = []
    for bq in (8, 16, 32):
        for warps in (4, 8):
            configs.append(
                triton.Config({"BLOCK_Q": bq}, num_warps=warps, num_stages=2)
            )
    return configs


@triton.autotune(
    configs=_chunked_transform_topk_configs(),
    key=["NUM_OFFS", "BLOCK_STRIDE", "TOPK"],
)
@triton.jit
def _transform_topk_kernel_chunked(
    S,            # (H_kv, CHUNK_LEN, T_c_max) fp32 — chunk-local input
    IDX,          # (H_kv, T_q_total_full, TOPK) int32 — full output
    WEIGHTS,      # (NUM_OFFS,) fp32 — Eq.8 weights
    sm_scale,
    Q_OFFSET,     # int — chunk start within the (single) doc
    CHUNK_LEN,    # int — chunk size in queries
    DOC_LEN,      # int — full doc length, for n_blocks_doc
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
    """B=1 single-doc chunked variant of `_transform_topk_kernel`.

    Differences vs production kernel:
    * S is chunk-local; reads use chunk-local `off_q` only.
    * `n_blocks_doc` based on `DOC_LEN` (full doc), not `CHUNK_LEN`.
    * Causal / init / local masks based on absolute `(off_q + Q_OFFSET)`.
    * IDX writes at absolute `(off_q + Q_OFFSET)` into the full IDX tensor.
    """
    pid_b = tl.program_id(0)            # always 0 in our chunked case
    pid_kh = tl.program_id(1)
    pid_q = tl.program_id(2)

    if pid_q * BLOCK_Q >= CHUNK_LEN:
        return

    off_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    off_q_abs = off_q + Q_OFFSET
    off_j = tl.arange(0, BLOCK_J)
    off_o = tl.arange(0, BLOCK_OFFS)
    off_top = tl.arange(0, BLOCK_TOPK)

    q_in_range = off_q < CHUNK_LEN
    n_blocks_doc = (DOC_LEN + SELECT_BLOCK - 1) // SELECT_BLOCK
    j_in_doc = off_j < n_blocks_doc

    c_base = off_j * BLOCK_STRIDE - (NUM_OFFS - 1)
    c_idx = c_base[None, :] + off_o[:, None]
    c_in_range = (c_idx >= 0) & (c_idx < T_C_MAX) & (off_o[:, None] < NUM_OFFS)
    weights = tl.load(WEIGHTS + off_o, mask=off_o < NUM_OFFS, other=0.0)

    # Read from chunk-local S using chunk-local off_q.
    s_ptrs = (
        S + pid_kh * stride_sh
          + off_q[:, None, None] * stride_sn
          + c_idx[None, :, :] * stride_sk
    )
    s_mask = q_in_range[:, None, None] & c_in_range[None, :, :]
    s = tl.load(s_ptrs, mask=s_mask, other=0.0)
    bs = tl.sum(s * weights[None, :, None], axis=1)  # (BLOCK_Q, BLOCK_J)

    # Causal / init / local based on absolute query position.
    block_of_q = off_q_abs // SELECT_BLOCK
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

    # Write IDX at absolute (off_q + Q_OFFSET).
    idx_ptrs = (
        IDX + pid_kh * stride_ih
            + off_q_abs[:, None] * stride_in
            + off_top[None, :] * stride_ik
    )
    tl.store(
        idx_ptrs, picked,
        mask=q_in_range[:, None] & (off_top[None, :] < TOPK),
    )


# --------------------------------------------------------------------------- #
# Python wrapper: chunked routing.

@torch.no_grad()
def select_topk_blocks_chunked(
    q: Tensor,                       # (T, H_q, D) — single doc, B=1
    k_cmp: Tensor,                   # (T_c, H_kv, D)
    lse: Tensor,                     # (H_q, T) fp32 log2 base
    cu_seqlens_q: Tensor,            # (B+1,) int32 — must have B=1
    cu_seqlens_k: Tensor,            # (B+1,) int32
    *,
    kernel_size: int,
    kernel_stride: int,
    selection_block_size: int,
    top_k: int,
    init_blocks: int,
    local_blocks: int,
    sm_scale: float | None = None,
    chunk_size: int = 2048,
) -> Tensor:
    """Drop-in replacement for `select_topk_blocks_fused` (B=1 only).

    Memory: `(H_kv, chunk_size, T_c_max)` fp32 per chunk instead of the
    production `(H_kv, T, T_c_max)`. At T=64k, chunk_size=2048: 128 MiB
    instead of 4.3 GiB.

    Returns block_indices of shape `(H_kv, T, top_k)` int32, identical
    semantics to the production wrapper (same set-equal contract for the
    top-k blocks per query).
    """
    if q.ndim != 3 or k_cmp.ndim != 3:
        raise ValueError(
            f"q expected (T, H_q, D); k_cmp expected (T_c, H_kv, D). "
            f"Got {tuple(q.shape)} and {tuple(k_cmp.shape)}"
        )
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise ValueError("cu_seqlens must be int32")
    if cu_seqlens_q.numel() != 2:
        raise ValueError(
            f"chunked routing supports B=1 only; got cu_seqlens_q with "
            f"{cu_seqlens_q.numel() - 1} docs"
        )

    T_q, H_q, D = q.shape
    T_c, H_kv, D2 = k_cmp.shape
    if D != D2:
        raise ValueError(f"head_dim mismatch: q={D}, k_cmp={D2}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} not divisible by H_kv={H_kv}")
    GQA = H_q // H_kv
    sm_scale = _resolve_sm_scale(D, sm_scale)
    BLOCK_D = triton.next_power_of_2(D)

    # Pad T_c_max / T_s_max identically to production so kernel constexprs
    # collapse into the same buckets.
    T_c_max = triton.next_power_of_2(T_c) if T_c > 0 else 1
    T_s_max = triton.next_power_of_2(
        (T_q + selection_block_size - 1) // selection_block_size
    ) if T_q > 0 else 1

    weights = _eq8_weights_tensor(
        kernel_size, kernel_stride, selection_block_size, q.device,
    )
    NUM_OFFS = weights.numel()
    BLOCK_OFFS = triton.next_power_of_2(NUM_OFFS)
    BLOCK_STRIDE = selection_block_size // kernel_stride
    BLOCK_J = T_s_max
    BLOCK_TOPK = triton.next_power_of_2(top_k)

    block_indices = torch.empty(
        (H_kv, T_q, top_k), dtype=torch.int32, device=q.device,
    )

    # Reuse one chunk-sized score buffer across iterations.
    chunk_size = min(chunk_size, T_q)
    score_chunk = torch.zeros(
        (H_kv, chunk_size, T_c_max), dtype=torch.float32, device=q.device,
    )

    for q_offset in range(0, T_q, chunk_size):
        cur_chunk = min(chunk_size, T_q - q_offset)
        # Reset only the slice we'll write into so masked positions stay
        # at zero (transform_topk's masked reads land on these).
        if cur_chunk < chunk_size:
            score_chunk.zero_()
        else:
            # Full-chunk: kernel writes mask-respecting; reset for safety.
            # Cheap (128 MiB at default chunk size).
            score_chunk.zero_()

        def score_grid(meta):
            nq = (cur_chunk + meta["BLOCK_Q"] - 1) // meta["BLOCK_Q"]
            nk = (T_c_max + meta["BLOCK_K"] - 1) // meta["BLOCK_K"]
            return (1, H_kv, nq * nk)

        _score_kernel_chunked[score_grid](
            q, k_cmp, lse, score_chunk, cu_seqlens_k,
            sm_scale,
            q_offset, cur_chunk,
            kernel_size, kernel_stride, GQA, D, BLOCK_D,
            q.stride(0), q.stride(1), q.stride(2),
            k_cmp.stride(0), k_cmp.stride(1), k_cmp.stride(2),
            lse.stride(0), lse.stride(1),
            score_chunk.stride(0), score_chunk.stride(1), score_chunk.stride(2),
        )

        def transform_topk_grid(meta):
            nq = (cur_chunk + meta["BLOCK_Q"] - 1) // meta["BLOCK_Q"]
            return (1, H_kv, nq)

        _transform_topk_kernel_chunked[transform_topk_grid](
            score_chunk, block_indices, weights,
            sm_scale,
            q_offset, cur_chunk, T_q,
            init_blocks, local_blocks,
            selection_block_size, BLOCK_STRIDE, NUM_OFFS,
            T_c_max, T_s_max, top_k,
            score_chunk.stride(0), score_chunk.stride(1), score_chunk.stride(2),
            block_indices.stride(0), block_indices.stride(1), block_indices.stride(2),
            BLOCK_J=BLOCK_J,
            BLOCK_OFFS=BLOCK_OFFS,
            BLOCK_TOPK=BLOCK_TOPK,
        )

    return block_indices
