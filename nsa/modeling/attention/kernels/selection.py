"""Selection sparse attention (B-gamma) — the headline NSA kernel.

Group-centric forward (paper §3.4 + Fig. 3): for each (batch, kv-head, query
position), load all `H_q / H_kv` query heads of the GQA group together, then
loop over the `n` selected blocks of size `l'` (gathered from the per-(kv-head,
query) `block_indices` table) using FlashAttention's online-softmax pattern.
Sparse data-dependent K/V access — `block_indices` is doc-local and
`-1`-padded; each `block_id` translates to flat token range
`[doc_start + block_id*l', doc_start + (block_id+1)*l')` and the kernel
applies per-token causal (`pos <= q_pos`) and within-doc bounds masks.

Backward groups contributors per `(kv_head, doc_block)` (the
`_build_contributor_lists` pre-pass) so each `dKdV` program writes one
`(BLOCK_L, D)` tile of `dK`/`dV` deterministically — no atomics. `dQ` is
dense (one program per `(b, kv_head, q_pos)`) and computed inline;
`delta = sum(o * do)` is a small separate kernel.

`BLOCK_H` for `dKdV` is sized to `next_pow2(GQA)` (no padded-head waste);
the `(BLOCK_QC, BLOCK_H, D)` Q-tile is flattened to `(BLOCK_QC*BLOCK_H, D)`
for the matmul, so the tensor-core leading-dim minimum is met via
`BLOCK_QC` instead. `dQ` keeps `BLOCK_H = max(16, next_pow2(GQA))`
because its matmul leading dim is just `BLOCK_H`.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Forward kernel
# ---------------------------------------------------------------------------


def _fwd_configs() -> list[triton.Config]:
    """Sweep Q_PER_PROG so autotune can amortize program scheduling overhead.

    Each program processes Q_PER_PROG consecutive queries with independent
    online-softmax state per query (no shared K loads, just amortized launch
    + idx_base + register/scheduling state). Reduces program count from
    `B*H_kv*max_seqlen` to `B*H_kv*cdiv(max_seqlen, Q_PER_PROG)`.
    """
    configs: list[triton.Config] = []
    for q_per in (1, 2, 4, 8):
        for warps in (2, 4):
            for stages in (2, 3):
                configs.append(
                    triton.Config(
                        {"Q_PER_PROG": q_per},
                        num_warps=warps,
                        num_stages=stages,
                    )
                )
    return configs


@triton.autotune(configs=_fwd_configs(), key=["HEAD_DIM", "GQA", "BLOCK_L"])
@triton.jit
def _selection_fwd_kernel(
    Q,           # (T_q_total, H_q, D)
    K,           # (T_q_total, H_kv, D) — token-level selection-branch K
    V,           # (T_q_total, H_kv, D)
    IDX,         # (H_kv, T_q_total, n) int32 doc-local; -1 = pad
    O,           # (T_q_total, H_q, D)
    LSE,         # (H_q, T_q_total) fp32 log2 base
    CU_Q,        # (B+1,) int32
    sm_scale,
    SELECT_BLOCK: tl.constexpr,    # l_prime
    TOPK: tl.constexpr,            # n
    GQA: tl.constexpr,             # H_q / H_kv
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_vn, stride_vh, stride_vd,
    stride_in, stride_ih, stride_ik,
    stride_on, stride_oh, stride_od,
    stride_lh, stride_ln,
    Q_PER_PROG: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_chunk = tl.program_id(2)        # chunk of Q_PER_PROG consecutive queries

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    chunk_base = pid_chunk * Q_PER_PROG
    if chunk_base >= q_len:
        return

    qh_base = pid_kh * GQA              # first q-head in group

    off_h = tl.arange(0, BLOCK_H)
    off_d = tl.arange(0, BLOCK_D)
    off_l = tl.arange(0, BLOCK_L)

    h_in_range = off_h < GQA
    d_in_range = off_d < HEAD_DIM
    l_in_range = off_l < SELECT_BLOCK
    q_mask = h_in_range[:, None] & d_in_range[None, :]

    qk_scale = sm_scale * 1.44269504

    # Outer loop: Q_PER_PROG queries per program. State (m_i, l_i, acc) is
    # per-query; resets each iteration so we don't carry over.
    for j in tl.static_range(Q_PER_PROG):
        pid_q = chunk_base + j
        if pid_q < q_len:
            q_pos = q_start + pid_q

            # Load Q[q_pos, qh_base:qh_base+GQA, :] as (BLOCK_H, BLOCK_D).
            q_ptrs = (
                Q + q_pos * stride_qn
                + (qh_base + off_h)[:, None] * stride_qh
                + off_d[None, :] * stride_qd
            )
            q = tl.load(q_ptrs, mask=q_mask, other=0.0)

            m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
            l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

            idx_base = IDX + pid_kh * stride_ih + q_pos * stride_in

            for i in range(TOPK):
                block_id = tl.load(idx_base + i * stride_ik)
                if block_id >= 0:
                    block_start_flat = q_start + block_id * SELECT_BLOCK
                    kv_pos_flat = block_start_flat + off_l
                    valid_kv = (
                        l_in_range
                        & (kv_pos_flat <= q_pos)
                        & (kv_pos_flat < q_start + q_len)
                    )
                    # Safe fallback index for masked-out lanes; we mask the
                    # qk before softmax so the loaded value is irrelevant.
                    kv_idx_safe = tl.where(valid_kv, kv_pos_flat, q_start)

                    k_ptrs = (
                        K + kv_idx_safe[:, None] * stride_kn
                        + pid_kh * stride_kh
                        + off_d[None, :] * stride_kd
                    )
                    v_ptrs = (
                        V + kv_idx_safe[:, None] * stride_vn
                        + pid_kh * stride_vh
                        + off_d[None, :] * stride_vd
                    )
                    kv_mask = valid_kv[:, None] & d_in_range[None, :]
                    k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                    v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                    qk = tl.dot(q, tl.trans(k)) * qk_scale
                    qk = tl.where(valid_kv[None, :], qk, float("-inf"))

                    m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
                    m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
                    p = tl.exp2(qk - m_ij_safe[:, None])
                    # Correct scale even when m_i is -inf:
                    #   exp2(-inf - m_ij_safe) = exp2(-inf) = 0 (no old contribution).
                    # The previous `where(m_i == -inf, 0, m_i)` "safe" path was a
                    # bug: when m_ij_safe is very negative (e.g. an init block where
                    # the query is anti-aligned with that block's K — qk_log2 max
                    # of order -100), `0 - m_ij_safe` becomes large positive and
                    # `exp2(large_positive)` is ~1e33, which combined with subsequent
                    # iterations' tl.dot accumulator state poisons acc with NaN.
                    scale = tl.exp2(m_i - m_ij_safe)
                    l_ij = tl.sum(p, axis=1)

                    acc = acc * scale[:, None] + tl.dot(p.to(v.dtype), v)
                    l_i = l_i * scale + l_ij
                    m_i = m_ij

            inv_l = tl.where(l_i > 0, 1.0 / l_i, 0.0)
            acc = acc * inv_l[:, None]
            lse_out = tl.where(l_i > 0, m_i + tl.math.log2(l_i), float("-inf"))

            o_ptrs = (
                O + q_pos * stride_on
                + (qh_base + off_h)[:, None] * stride_oh
                + off_d[None, :] * stride_od
            )
            tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=q_mask)

            lse_ptrs = LSE + (qh_base + off_h) * stride_lh + q_pos * stride_ln
            tl.store(lse_ptrs, lse_out, mask=h_in_range)


# ---------------------------------------------------------------------------
# Backward kernels
# ---------------------------------------------------------------------------


@triton.jit
def _selection_bwd_delta_kernel(
    O,           # (T_q_total, H_q, D)
    DO,
    Delta,       # (H_q, T_q_total) fp32
    T_q,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_on, stride_oh, stride_od,
    stride_don, stride_doh, stride_dod,
    stride_dh, stride_dn,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    off_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    off_d = tl.arange(0, BLOCK_D)
    mask = (off_n[:, None] < T_q) & (off_d[None, :] < HEAD_DIM)
    o = tl.load(
        O + off_n[:, None] * stride_on + pid_h * stride_oh + off_d[None, :] * stride_od,
        mask=mask, other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + off_n[:, None] * stride_don + pid_h * stride_doh + off_d[None, :] * stride_dod,
        mask=mask, other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(
        Delta + pid_h * stride_dh + off_n * stride_dn,
        delta,
        mask=off_n < T_q,
    )


def _bwd_dq_configs() -> list[triton.Config]:
    """dQ benefits from the same multi-query coalescing as the forward kernel."""
    configs: list[triton.Config] = []
    for q_per in (1, 2, 4, 8):
        for warps in (2, 4):
            for stages in (2, 3):
                configs.append(
                    triton.Config(
                        {"Q_PER_PROG": q_per},
                        num_warps=warps,
                        num_stages=stages,
                    )
                )
    return configs


def _bwd_dkdv_configs() -> list[triton.Config]:
    """dKdV configs sweep BLOCK_QC because its right value depends on BLOCK_H.

    With our 366M GQA=4 we use BLOCK_H = next_pow2(GQA) = 4 (no padded-head
    waste). The flattened-matmul leading dim is BLOCK_QC * BLOCK_H, so BLOCK_QC
    is what controls register pressure / occupancy at fixed BLOCK_H. Empirical
    sweep on A100 at T=4k–8k: small BLOCK_QC (8–16) wins decisively over the
    previous BLOCK_QC=64 default — large tiles spill registers and serialize.
    """
    configs: list[triton.Config] = []
    for bqc in (8, 16, 32):
        for warps in (2, 4, 8):
            for stages in (2, 3):
                configs.append(triton.Config({"BLOCK_QC": bqc}, num_warps=warps, num_stages=stages))
    return configs


@triton.autotune(configs=_bwd_dq_configs(), key=["HEAD_DIM", "GQA", "BLOCK_L"])
@triton.jit
def _selection_bwd_dq_kernel(
    Q, K, V,
    IDX,
    LSE, Delta, DO,
    DQ,           # (T_q_total, H_q, D) — one program owns Q_PER_PROG (q_pos, kv_head's q-heads), no contention
    CU_Q,
    sm_scale,
    SELECT_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_vn, stride_vh, stride_vd,
    stride_in, stride_ih, stride_ik,
    stride_lh, stride_ln,
    stride_dn, stride_dh,
    stride_don, stride_doh, stride_dod,
    stride_dqn, stride_dqh, stride_dqd,
    Q_PER_PROG: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_chunk = tl.program_id(2)        # chunk of Q_PER_PROG consecutive queries

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    chunk_base = pid_chunk * Q_PER_PROG
    if chunk_base >= q_len:
        return

    qh_base = pid_kh * GQA

    off_h = tl.arange(0, BLOCK_H)
    off_d = tl.arange(0, BLOCK_D)
    off_l = tl.arange(0, BLOCK_L)
    h_in_range = off_h < GQA
    d_in_range = off_d < HEAD_DIM
    l_in_range = off_l < SELECT_BLOCK
    q_mask = h_in_range[:, None] & d_in_range[None, :]
    qk_scale = sm_scale * 1.44269504

    # Outer loop: Q_PER_PROG queries per program. Each query has its own dQ
    # accumulator and per-query state (q, do, lse, delta).
    for j in tl.static_range(Q_PER_PROG):
        pid_q = chunk_base + j
        if pid_q < q_len:
            q_pos = q_start + pid_q

            q_ptrs = (
                Q + q_pos * stride_qn
                + (qh_base + off_h)[:, None] * stride_qh
                + off_d[None, :] * stride_qd
            )
            do_ptrs = (
                DO + q_pos * stride_don
                + (qh_base + off_h)[:, None] * stride_doh
                + off_d[None, :] * stride_dod
            )
            q = tl.load(q_ptrs, mask=q_mask, other=0.0)
            do = tl.load(do_ptrs, mask=q_mask, other=0.0)

            lse_ptrs = LSE + (qh_base + off_h) * stride_lh + q_pos * stride_ln
            delta_ptrs = Delta + (qh_base + off_h) * stride_dh + q_pos * stride_dn
            lse = tl.load(lse_ptrs, mask=h_in_range, other=0.0)
            delta = tl.load(delta_ptrs, mask=h_in_range, other=0.0)
            valid_q = h_in_range & (lse != float("-inf"))
            lse_safe = tl.where(valid_q, lse, 0.0)

            dq_acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
            idx_base = IDX + pid_kh * stride_ih + q_pos * stride_in

            for i in range(TOPK):
                block_id = tl.load(idx_base + i * stride_ik)
                if block_id >= 0:
                    block_start_flat = q_start + block_id * SELECT_BLOCK
                    kv_pos_flat = block_start_flat + off_l
                    valid_kv = (
                        l_in_range
                        & (kv_pos_flat <= q_pos)
                        & (kv_pos_flat < q_start + q_len)
                    )
                    kv_idx_safe = tl.where(valid_kv, kv_pos_flat, q_start)

                    k = tl.load(
                        K + kv_idx_safe[:, None] * stride_kn
                        + pid_kh * stride_kh
                        + off_d[None, :] * stride_kd,
                        mask=valid_kv[:, None] & d_in_range[None, :], other=0.0,
                    )
                    v = tl.load(
                        V + kv_idx_safe[:, None] * stride_vn
                        + pid_kh * stride_vh
                        + off_d[None, :] * stride_vd,
                        mask=valid_kv[:, None] & d_in_range[None, :], other=0.0,
                    )

                    qk = tl.dot(q, tl.trans(k)) * qk_scale
                    mask_kv = valid_kv[None, :] & valid_q[:, None]
                    qk = tl.where(mask_kv, qk, float("-inf"))
                    p = tl.exp2(qk - lse_safe[:, None])
                    p = tl.where(mask_kv, p, 0.0)

                    dp = tl.dot(do, tl.trans(v))
                    ds = sm_scale * p * (dp - delta[:, None])
                    ds = tl.where(mask_kv, ds, 0.0)

                    dq_acc += tl.dot(ds.to(k.dtype), k)

            dq_ptrs = (
                DQ + q_pos * stride_dqn
                + (qh_base + off_h)[:, None] * stride_dqh
                + off_d[None, :] * stride_dqd
            )
            tl.store(dq_ptrs, dq_acc.to(DQ.dtype.element_ty), mask=q_mask)


@triton.autotune(configs=_bwd_dkdv_configs(), key=["HEAD_DIM", "GQA", "BLOCK_L"])
@triton.jit
def _selection_bwd_dkdv_kernel(
    Q, K, V,
    LSE, Delta, DO,
    Q_PER_BLOCK,        # (M,) int32 — flat list of contributor q_pos's, sorted by (h_kv, doc_block_global)
    CU_COUNT,           # (H_kv, total_blocks_global + 1) int32 — cumulative offsets into Q_PER_BLOCK
    CU_SEQBLOCKS,       # (B+1,) int32 — cumulative number of selection blocks per doc
    CU_Q,
    DK,                 # (T_q_total, H_kv, D) — written directly, model dtype, no atomics
    DV,
    sm_scale,
    SELECT_BLOCK: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_vn, stride_vh, stride_vd,
    stride_lh, stride_ln,
    stride_deltan, stride_deltah,
    stride_don, stride_doh, stride_dod,
    stride_qpb,
    stride_cch, stride_ccb,
    stride_dkn, stride_dkh, stride_dkd,
    stride_dvn, stride_dvh, stride_dvd,
    BLOCK_QC: tl.constexpr,    # autotune-injected — contributor queries per inner-loop iter
):
    pid_b = tl.program_id(0)
    pid_kh = tl.program_id(1)
    pid_block = tl.program_id(2)             # selection block index, doc-local

    q_start = tl.load(CU_Q + pid_b)
    q_end = tl.load(CU_Q + pid_b + 1)
    q_len = q_end - q_start

    sb_start = tl.load(CU_SEQBLOCKS + pid_b)
    sb_end = tl.load(CU_SEQBLOCKS + pid_b + 1)
    n_blocks_doc = sb_end - sb_start
    if pid_block >= n_blocks_doc:
        return

    block_global = sb_start + pid_block
    contributor_lo = tl.load(CU_COUNT + pid_kh * stride_cch + block_global * stride_ccb)
    contributor_hi = tl.load(CU_COUNT + pid_kh * stride_cch + (block_global + 1) * stride_ccb)
    num_contrib = contributor_hi - contributor_lo
    if num_contrib == 0:
        return

    off_l = tl.arange(0, BLOCK_L)
    off_d = tl.arange(0, BLOCK_D)
    off_qc = tl.arange(0, BLOCK_QC)
    off_h = tl.arange(0, BLOCK_H)
    l_in_range = off_l < SELECT_BLOCK
    d_in_range = off_d < HEAD_DIM
    h_in_range = off_h < GQA

    # Block's K/V positions: [doc_start + block_local*l', ... + l').
    block_start_flat = q_start + pid_block * SELECT_BLOCK
    kv_pos_flat = block_start_flat + off_l
    in_doc = (kv_pos_flat < q_end) & l_in_range

    kv_idx_safe = tl.where(in_doc, kv_pos_flat, q_start)
    k = tl.load(
        K + kv_idx_safe[:, None] * stride_kn
        + pid_kh * stride_kh
        + off_d[None, :] * stride_kd,
        mask=in_doc[:, None] & d_in_range[None, :], other=0.0,
    )
    v = tl.load(
        V + kv_idx_safe[:, None] * stride_vn
        + pid_kh * stride_vh
        + off_d[None, :] * stride_vd,
        mask=in_doc[:, None] & d_in_range[None, :], other=0.0,
    )

    dk_acc = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)
    dv_acc = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504
    qh_base = pid_kh * GQA

    # Loop over contributor queries in tiles; each tile loads BLOCK_QC q_pos's
    # and computes the per-tile dK/dV contribution which we accumulate locally.
    qpb_base = Q_PER_BLOCK + contributor_lo * stride_qpb
    for c_lo in range(0, num_contrib, BLOCK_QC):
        qc_in_range = off_qc < (num_contrib - c_lo)
        q_idx = tl.load(
            qpb_base + (c_lo + off_qc) * stride_qpb,
            mask=qc_in_range, other=q_start,
        ).to(tl.int32)

        # For each contributor: load Q (BLOCK_QC, BLOCK_H, BLOCK_D), dO (...) and lse, delta.
        # Flatten heads: shape (BLOCK_QC*BLOCK_H, BLOCK_D) for matmul friendliness.
        # Indexing trick: Q[q_idx[i], qh_base + h, d] for i in qc, h in BLOCK_H.
        qh = (qh_base + off_h)[None, :]                              # (1, BLOCK_H)

        # Load Q: (BLOCK_QC, BLOCK_H, BLOCK_D). Use 3D pointer arithmetic.
        q_ptrs_3d = (
            Q + q_idx[:, None, None] * stride_qn
            + qh[:, :, None] * stride_qh
            + off_d[None, None, :] * stride_qd
        )
        q_mask_3d = qc_in_range[:, None, None] & h_in_range[None, :, None] & d_in_range[None, None, :]
        q_tile = tl.load(q_ptrs_3d, mask=q_mask_3d, other=0.0)    # (BLOCK_QC, BLOCK_H, BLOCK_D)

        do_ptrs_3d = (
            DO + q_idx[:, None, None] * stride_don
            + qh[:, :, None] * stride_doh
            + off_d[None, None, :] * stride_dod
        )
        do_tile = tl.load(do_ptrs_3d, mask=q_mask_3d, other=0.0)

        # Load lse, delta: (BLOCK_QC, BLOCK_H)
        lse_ptrs = LSE + qh * stride_lh + q_idx[:, None] * stride_ln
        lse_tile = tl.load(
            lse_ptrs,
            mask=qc_in_range[:, None] & h_in_range[None, :], other=0.0,
        )
        delta_ptrs = Delta + qh * stride_deltah + q_idx[:, None] * stride_deltan
        delta_tile = tl.load(
            delta_ptrs,
            mask=qc_in_range[:, None] & h_in_range[None, :], other=0.0,
        )
        valid_qh = (
            qc_in_range[:, None] & h_in_range[None, :]
            & (lse_tile != float("-inf"))
        )
        lse_safe = tl.where(valid_qh, lse_tile, 0.0)

        # Flatten contributor + head dims: (BLOCK_QC*BLOCK_H, BLOCK_D).
        q_flat = tl.reshape(q_tile, (BLOCK_QC * BLOCK_H, BLOCK_D))
        do_flat = tl.reshape(do_tile, (BLOCK_QC * BLOCK_H, BLOCK_D))

        # qk = q_flat @ k^T -> (BLOCK_QC*BLOCK_H, BLOCK_L)
        qk = tl.dot(q_flat, tl.trans(k)) * qk_scale
        # Per-token causal mask: kv_pos_flat[:, None] <= q_idx[i]. Need q_idx broadcast across BLOCK_H.
        q_idx_per_row = tl.reshape(
            tl.broadcast_to(q_idx[:, None], (BLOCK_QC, BLOCK_H)),
            (BLOCK_QC * BLOCK_H,),
        )
        causal = (kv_pos_flat[None, :] <= q_idx_per_row[:, None]) & in_doc[None, :]
        valid_qh_flat = tl.reshape(valid_qh, (BLOCK_QC * BLOCK_H,))
        valid_kvqh = causal & valid_qh_flat[:, None]

        lse_flat = tl.reshape(lse_safe, (BLOCK_QC * BLOCK_H,))
        delta_flat = tl.reshape(
            tl.where(valid_qh, delta_tile, 0.0),
            (BLOCK_QC * BLOCK_H,),
        )
        qk = tl.where(valid_kvqh, qk, float("-inf"))
        p = tl.exp2(qk - lse_flat[:, None])
        p = tl.where(valid_kvqh, p, 0.0)               # (BLOCK_QC*BLOCK_H, BLOCK_L)

        # dV += p^T @ do_flat -> (BLOCK_L, BLOCK_D)
        dv_acc += tl.dot(tl.trans(p.to(do_flat.dtype)), do_flat)

        # dP = do_flat @ v^T -> (BLOCK_QC*BLOCK_H, BLOCK_L)
        dp = tl.dot(do_flat, tl.trans(v))
        ds = sm_scale * p * (dp - delta_flat[:, None])
        ds = tl.where(valid_kvqh, ds, 0.0)

        # dK += ds^T @ q_flat -> (BLOCK_L, BLOCK_D)
        dk_acc += tl.dot(tl.trans(ds.to(q_flat.dtype)), q_flat)

    # Store dK, dV directly (model dtype). One write per (BLOCK_L, BLOCK_D) tile, no atomics.
    dk_ptrs = (
        DK + kv_idx_safe[:, None] * stride_dkn
        + pid_kh * stride_dkh
        + off_d[None, :] * stride_dkd
    )
    dv_ptrs = (
        DV + kv_idx_safe[:, None] * stride_dvn
        + pid_kh * stride_dvh
        + off_d[None, :] * stride_dvd
    )
    store_mask = in_doc[:, None] & d_in_range[None, :]
    tl.store(dk_ptrs, dk_acc.to(DK.dtype.element_ty), mask=store_mask)
    tl.store(dv_ptrs, dv_acc.to(DV.dtype.element_ty), mask=store_mask)


# ---------------------------------------------------------------------------
# Python wrappers + autograd Function
# ---------------------------------------------------------------------------


def _check_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"selection_attention requires bf16/fp16; got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q/k/v must share dtype")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"q/k/v must be (T, H, D); got {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}"
        )


def _selection_attention_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    block_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    selection_block_size: int,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_inputs(q, k, v)
    if cu_seqlens_q.dtype != torch.int32:
        raise ValueError("cu_seqlens_q must be int32")
    if block_indices.dtype != torch.int32:
        raise ValueError("block_indices must be int32")
    T_q, H_q, D = q.shape
    T_k, H_kv, _ = k.shape
    if T_k != T_q:
        raise ValueError(f"selection K must have same length as Q; got {T_k} vs {T_q}")
    H_kv_i, T_q_i, n = block_indices.shape
    if H_kv_i != H_kv or T_q_i != T_q:
        raise ValueError(
            f"block_indices shape {tuple(block_indices.shape)} mismatched with H_kv={H_kv}, T_q={T_q}"
        )
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} not divisible by H_kv={H_kv}")
    GQA = H_q // H_kv
    B = cu_seqlens_q.numel() - 1

    o = torch.empty_like(q)
    lse = torch.full((H_q, T_q), float("-inf"), dtype=torch.float32, device=q.device)

    BLOCK_H = max(16, triton.next_power_of_2(GQA))
    BLOCK_L = triton.next_power_of_2(selection_block_size)
    BLOCK_D = triton.next_power_of_2(D)

    def grid(meta):
        return (B, H_kv, triton.cdiv(max_seqlen_q, meta["Q_PER_PROG"]))

    _selection_fwd_kernel[grid](
        q, k, v, block_indices, o, lse, cu_seqlens_q,
        sm_scale,
        selection_block_size, n, GQA, D,
        BLOCK_H, BLOCK_L, BLOCK_D,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        block_indices.stride(1), block_indices.stride(0), block_indices.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        lse.stride(0), lse.stride(1),
    )
    return o, lse


@torch.no_grad()
def _build_contributor_lists(
    block_indices: torch.Tensor,        # (H_kv, T_q, n) int32, doc-local; -1 = pad
    cu_seqlens_q: torch.Tensor,         # (B+1,) int32
    selection_block_size: int,
    *,
    q_doc_ids: torch.Tensor | None = None,
    cu_seqblocks: torch.Tensor | None = None,
    total_blocks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group queries by the (kv_head, doc_block) they selected so the dKdV
    kernel can read a deterministic contributor list per program (no atomics).

    Returns:
        q_per_block:    (M,) int32 — flat list of contributor q_pos's, sorted
                        primarily by `kv_head` and secondarily by
                        `doc_block_global = cu_seqblocks[doc] + block_local`.
        cu_count:       (H_kv, total_blocks_global + 1) int32 — cumulative
                        offsets so contributors for `(h_kv, block_global)`
                        live in `q_per_block[cu_count[h_kv, block_global]:
                                              cu_count[h_kv, block_global+1]]`.
        cu_seqblocks:   (B+1,) int32 — cumulative number of selection blocks
                        per doc (so the kernel can convert
                        `(pid_b, pid_block_local) -> block_global`).
    """
    H_kv, T_q, n = block_indices.shape
    device = block_indices.device

    if cu_seqblocks is None:
        seqlens = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
        seqblocks = (seqlens + selection_block_size - 1) // selection_block_size
        cu_seqblocks = torch.zeros(seqblocks.numel() + 1, dtype=torch.int32, device=device)
        cu_seqblocks[1:] = seqblocks.cumsum(0).to(torch.int32)
    else:
        cu_seqblocks = cu_seqblocks.to(device=device, dtype=torch.int32)
    if total_blocks is None:
        total_blocks = int(cu_seqblocks[-1].item())

    # doc id per flat q position, used to compute block_global = cu_seqblocks[doc] + block_local.
    if q_doc_ids is None:
        q_pos = torch.arange(T_q, dtype=torch.int64, device=device)
        cu_q = cu_seqlens_q.to(torch.int64)
        doc_id = torch.searchsorted(cu_q[1:], q_pos, right=True)
    else:
        doc_id = q_doc_ids.to(device=device, dtype=torch.int64)

    # block_global: (H_kv, T_q, n) int64 — only valid where block_indices >= 0.
    block_local = block_indices.long()
    block_global = cu_seqblocks.long()[doc_id].view(1, T_q, 1) + block_local
    valid = block_local >= 0

    h_idx = (
        torch.arange(H_kv, device=device, dtype=torch.int64)
        .view(H_kv, 1, 1).expand(H_kv, T_q, n)
    )
    q_idx = (
        torch.arange(T_q, device=device, dtype=torch.int64)
        .view(1, T_q, 1).expand(H_kv, T_q, n)
    )

    flat_h = h_idx[valid]
    flat_b = block_global[valid]
    flat_q = q_idx[valid]

    # Sort contributors by (h_kv, block_global) so each (h, b) range is contiguous.
    sort_key = flat_h * total_blocks + flat_b
    sort_idx = sort_key.argsort()
    sorted_q = flat_q[sort_idx].to(torch.int32)

    # Per-(h, block_global) histogram. `sort_key` orders contributors first by
    # h_kv then by block_global, so `sorted_q` is a single flat list where
    # contributors for h=1 begin AFTER all contributors for h=0. The cumulative
    # offset table that the dKdV kernel reads must therefore index globally
    # (sum across both h_kv and block dims), NOT per-row inside each h_kv.
    # Per-row cumsum would set cu_count[h, 0] = 0 for every h, pointing the
    # kernel at h=0's contributors when it is processing h>0 — silently mixing
    # routing tables across heads.
    counts_2d = torch.bincount(
        sort_key.gather(0, sort_idx),
        minlength=H_kv * total_blocks,
    ).to(torch.int32).view(H_kv, total_blocks)
    flat_cum = counts_2d.view(-1).cumsum(0).to(torch.int32)
    cu_count = torch.zeros((H_kv, total_blocks + 1), dtype=torch.int32, device=device)
    # Within-row entries [1, total_blocks] = global cumsum positions.
    cu_count[:, 1:] = flat_cum.view(H_kv, total_blocks)
    # Row-start entries [0]: 0 for h=0, end-of-previous-row otherwise.
    cu_count[1:, 0] = cu_count[:-1, total_blocks]

    return sorted_q, cu_count, cu_seqblocks


def _selection_attention_bwd(
    do: torch.Tensor,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    block_indices: torch.Tensor,
    o: torch.Tensor, lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    selection_block_size: int,
    sm_scale: float,
    q_doc_ids: torch.Tensor | None = None,
    cu_seqblocks: torch.Tensor | None = None,
    total_seqblocks: int | None = None,
    max_blocks_per_doc: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T_q, H_q, D = q.shape
    T_k, H_kv, _ = k.shape
    GQA = H_q // H_kv
    B = cu_seqlens_q.numel() - 1
    n = block_indices.shape[-1]

    # dQ keeps the 16-pad: it loads one tile per query position and the matmul
    # leading dim is just BLOCK_H — must be ≥ 16 for tensor cores on Ampere+.
    BLOCK_H_DQ = max(16, triton.next_power_of_2(GQA))
    # dKdV flattens (BLOCK_QC, BLOCK_H, D) → (BLOCK_QC*BLOCK_H, D), so the
    # leading-dim minimum is met via BLOCK_QC instead — no point padding heads.
    # With our GQA=4, this drops the matmul from (BLOCK_QC*16, D) to
    # (BLOCK_QC*4, D) rows and is the dominant dKdV speed lever.
    BLOCK_H_DKDV = triton.next_power_of_2(GQA)
    BLOCK_L = triton.next_power_of_2(selection_block_size)
    BLOCK_D = triton.next_power_of_2(D)

    # Delta = sum(o * do) per (q-head, q-pos).
    delta = torch.empty((H_q, T_q), dtype=torch.float32, device=q.device)
    BLOCK_N = 128
    delta_grid = (triton.cdiv(T_q, BLOCK_N), H_q)
    _selection_bwd_delta_kernel[delta_grid](
        o, do, delta, T_q, D, BLOCK_D,
        o.stride(0), o.stride(1), o.stride(2),
        do.stride(0), do.stride(1), do.stride(2),
        delta.stride(0), delta.stride(1),
        BLOCK_N=BLOCK_N,
    )

    # Group contributors per (kv_head, doc_block) so dKdV is contention-free.
    q_per_block, cu_count, cu_seqblocks = _build_contributor_lists(
        block_indices, cu_seqlens_q, selection_block_size,
        q_doc_ids=q_doc_ids,
        cu_seqblocks=cu_seqblocks,
        total_blocks=total_seqblocks,
    )
    if max_blocks_per_doc is None:
        max_blocks_per_doc = int(
            (cu_seqblocks[1:] - cu_seqblocks[:-1]).max().item()
        ) if cu_seqblocks.numel() > 1 else 0

    dk = torch.zeros((T_k, H_kv, D), dtype=q.dtype, device=q.device)
    dv = torch.zeros((T_k, H_kv, D), dtype=q.dtype, device=q.device)

    if max_blocks_per_doc > 0:
        grid_dkdv = (B, H_kv, max_blocks_per_doc)
        _selection_bwd_dkdv_kernel[grid_dkdv](
            q, k, v,
            lse, delta, do,
            q_per_block, cu_count, cu_seqblocks,
            cu_seqlens_q,
            dk, dv,
            sm_scale,
            selection_block_size, GQA, D,
            BLOCK_H_DKDV, BLOCK_L, BLOCK_D,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            lse.stride(0), lse.stride(1),
            delta.stride(1), delta.stride(0),
            do.stride(0), do.stride(1), do.stride(2),
            q_per_block.stride(0),
            cu_count.stride(0), cu_count.stride(1),
            dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2),
        )

    dq = torch.zeros_like(q)

    def grid_dq(meta):
        return (B, H_kv, triton.cdiv(max_seqlen_q, meta["Q_PER_PROG"]))

    _selection_bwd_dq_kernel[grid_dq](
        q, k, v, block_indices,
        lse, delta, do,
        dq,
        cu_seqlens_q,
        sm_scale,
        selection_block_size, n, GQA, D,
        BLOCK_H_DQ, BLOCK_L, BLOCK_D,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        block_indices.stride(1), block_indices.stride(0), block_indices.stride(2),
        lse.stride(0), lse.stride(1),
        delta.stride(1), delta.stride(0),
        do.stride(0), do.stride(1), do.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
    )
    return dq, dk, dv


class _SelectionAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        block_indices: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        selection_block_size: int,
        sm_scale: float,
        q_doc_ids: torch.Tensor | None = None,
        cu_seqblocks: torch.Tensor | None = None,
        total_seqblocks: int = 0,
        max_blocks_per_doc: int = 0,
    ) -> torch.Tensor:
        o, lse = _selection_attention_fwd(
            q, k, v, block_indices, cu_seqlens_q,
            max_seqlen_q, selection_block_size, sm_scale,
        )
        saved = [q, k, v, block_indices, o, lse, cu_seqlens_q]
        if q_doc_ids is not None:
            saved.append(q_doc_ids)
        if cu_seqblocks is not None:
            saved.append(cu_seqblocks)
        ctx.save_for_backward(*saved)
        ctx.has_q_doc_ids = q_doc_ids is not None
        ctx.has_cu_seqblocks = cu_seqblocks is not None
        ctx.max_seqlen_q = max_seqlen_q
        ctx.selection_block_size = selection_block_size
        ctx.sm_scale = sm_scale
        ctx.total_seqblocks = total_seqblocks if total_seqblocks > 0 else None
        ctx.max_blocks_per_doc = max_blocks_per_doc if max_blocks_per_doc > 0 else None
        return o

    @staticmethod
    def backward(ctx, do: torch.Tensor, *_unused: Any):
        tensors = ctx.saved_tensors
        q, k, v, block_indices, o, lse, cu_seqlens_q = tensors[:7]
        cursor = 7
        q_doc_ids = tensors[cursor] if ctx.has_q_doc_ids else None
        cursor += 1 if ctx.has_q_doc_ids else 0
        cu_seqblocks = tensors[cursor] if ctx.has_cu_seqblocks else None
        dq, dk, dv = _selection_attention_bwd(
            do.contiguous(), q, k, v, block_indices, o, lse, cu_seqlens_q,
            ctx.max_seqlen_q, ctx.selection_block_size, ctx.sm_scale,
            q_doc_ids=q_doc_ids,
            cu_seqblocks=cu_seqblocks,
            total_seqblocks=ctx.total_seqblocks,
            max_blocks_per_doc=ctx.max_blocks_per_doc,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def selection_attention(
    q: torch.Tensor,                # (T_q_total, H_q, D)
    k: torch.Tensor,                # (T_q_total, H_kv, D) — token-level RoPE'd K
    v: torch.Tensor,                # (T_q_total, H_kv, D)
    block_indices: torch.Tensor,    # (H_kv, T_q_total, n) int32 doc-local
    cu_seqlens_q: torch.Tensor,     # (B+1,) int32
    max_seqlen_q: int,
    selection_block_size: int,
    sm_scale: float | None = None,
    q_doc_ids: torch.Tensor | None = None,
    cu_seqblocks: torch.Tensor | None = None,
    total_seqblocks: int = 0,
    max_blocks_per_doc: int = 0,
) -> torch.Tensor:
    """Sparse-block attention against doc-local `block_indices` (B-gamma)."""
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return _SelectionAttention.apply(
        q, k, v, block_indices, cu_seqlens_q,
        max_seqlen_q, selection_block_size, sm_scale,
        q_doc_ids, cu_seqblocks, total_seqblocks, max_blocks_per_doc,
    )
