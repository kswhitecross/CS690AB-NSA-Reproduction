"""Triton kernels for the NSA compression branch (B-alpha).

Computes flash-attention-style softmax attention from token-level queries
against compressed (block-aggregated) keys/values, with a *block-aligned*
causal mask: query at local position `q_pos` may attend to compressed key
`c` iff `c * d + l - 1 <= q_pos` (the compressed block must end at or before
the query position).

The kernel is varlen-aware via separate `cu_seqlens_q` (token boundaries)
and `cu_seqlens_k` (compressed-token boundaries). Both were computed in the
NSA aggregator step. Each program handles one (batch, q-head, q-tile) and
loops over compressed K/V tiles using the standard FA online-softmax pattern.

Saved-for-backward: O (token-level), V-LSE (per-q-head, in log2 base — matches
FlashAttention's internal convention; the backward consumes log2 LSE so the
score recompute is `exp2(qk*qk_scale - lse)`). The backward fans out into
three sub-kernels (delta = sum(o*do); dK_cmp/dV_cmp; dQ) following the
FlashAttention-2 backward layout.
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
    configs: list[triton.Config] = []
    for bq in (32, 64, 128):
        for bk in (32, 64, 128):
            for warps in (4, 8):
                for stages in (2, 3, 4):
                    configs.append(
                        triton.Config(
                            {"BLOCK_Q": bq, "BLOCK_K": bk},
                            num_warps=warps,
                            num_stages=stages,
                        )
                    )
    return configs


@triton.autotune(configs=_fwd_configs(), key=["HEAD_DIM", "GQA"])
@triton.jit
def _compressed_attn_fwd_kernel(
    Q,       # (T_q_total, H_q, D)
    K,       # (T_c_total, H_kv, D)
    V,       # (T_c_total, H_kv, D)
    O,       # (T_q_total, H_q, D)
    LSE,     # (H_q, T_q_total) fp32 in log2 base
    CU_Q,    # (B+1,) int32
    CU_K,    # (B+1,) int32
    sm_scale,
    KERNEL_SIZE: tl.constexpr,    # l
    KERNEL_STRIDE: tl.constexpr,  # d
    GQA: tl.constexpr,            # H_q / H_kv
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_vn, stride_vh, stride_vd,
    stride_on, stride_oh, stride_od,
    stride_lh, stride_ln,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)         # q-head
    pid_q = tl.program_id(2)         # q-tile within doc
    pid_kh = pid_h // GQA

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    k_start = tl.load(CU_K + pid_b)
    k_len = tl.load(CU_K + pid_b + 1) - k_start

    # First (KERNEL_SIZE - 1) queries see no compressed block -> skip.
    q_offset = pid_q * BLOCK_Q + (KERNEL_SIZE - 1)
    if q_offset >= q_len or k_len == 0:
        return

    off_q = q_offset + tl.arange(0, BLOCK_Q)
    off_d = tl.arange(0, BLOCK_D)
    q_mask = (off_q[:, None] < q_len) & (off_d[None, :] < HEAD_DIM)

    qkv_h_off = pid_h * stride_qh
    Q_ptrs = Q + (q_start + off_q)[:, None] * stride_qn + qkv_h_off + off_d[None, :] * stride_qd
    q = tl.load(Q_ptrs, mask=q_mask, other=0.0)

    qk_scale = sm_scale * 1.44269504  # log2(e)

    # Bound the K loop: largest c with c*d + l - 1 <= last_q_in_tile.
    last_q_in_tile = q_offset + BLOCK_Q - 1
    if last_q_in_tile >= q_len:
        last_q_in_tile = q_len - 1
    hi = (last_q_in_tile - (KERNEL_SIZE - 1)) // KERNEL_STRIDE + 1
    if hi > k_len:
        hi = k_len

    m_i = tl.full((BLOCK_Q,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

    K_base = K + k_start * stride_kn + pid_kh * stride_kh
    V_base = V + k_start * stride_vn + pid_kh * stride_vh

    for k_tile in range(0, hi, BLOCK_K):
        off_k = k_tile + tl.arange(0, BLOCK_K)
        k_pos = off_k * KERNEL_STRIDE + (KERNEL_SIZE - 1)  # last token of each compressed block
        k_in_range = off_k < k_len

        # K transposed (D, BLOCK_K) for matmul.
        k = tl.load(
            K_base + off_k[None, :] * stride_kn + off_d[:, None] * stride_kd,
            mask=k_in_range[None, :] & (off_d[:, None] < HEAD_DIM),
            other=0.0,
        )
        v = tl.load(
            V_base + off_k[:, None] * stride_vn + off_d[None, :] * stride_vd,
            mask=k_in_range[:, None] & (off_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, k) * qk_scale
        causal = (off_q[:, None] >= k_pos[None, :]) & k_in_range[None, :]
        qk = tl.where(causal, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        # Avoid NaN when an entire row is -inf (queries past q_len in this
        # tile, or queries earlier than the first visible block when k_tile=0
        # but the loop bound guarantees at least one column is valid for every
        # in-range query). Replace -inf max with 0 so exp2 evaluates cleanly;
        # rows that genuinely have no contribution have l_i == 0 and stay
        # zero in the final divide.
        m_ij_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.exp2(qk - m_ij_safe[:, None])
        # Correct scale even when m_i is -inf: exp2(-inf - finite) = 0, which
        # correctly discards the empty old accumulator. Replacing m_i with 0
        # via a `where` is a bug — when m_ij_safe is very negative, `0 -
        # (-large) = +large` and exp2 of that is ~1e33, which combined with
        # subsequent tl.dot iterations poisons the accumulator with NaN.
        scale = tl.exp2(m_i - m_ij_safe)
        l_ij = tl.sum(p, axis=1)

        acc = acc * scale[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * scale + l_ij
        m_i = m_ij

    # Final normalize. Queries with l_i == 0 (no visible block) get zero output.
    inv_l = tl.where(l_i > 0, 1.0 / l_i, 0.0)
    acc = acc * inv_l[:, None]

    # log2 LSE (FA convention). Rows with l_i == 0 store -inf so backward
    # masking can detect them via `tl.where(lse == -inf, 0, exp2(qk - lse))`.
    lse_safe = tl.where(
        l_i > 0,
        m_i + tl.math.log2(l_i),
        float("-inf"),
    )

    O_ptrs = O + (q_start + off_q)[:, None] * stride_on + pid_h * stride_oh + off_d[None, :] * stride_od
    tl.store(O_ptrs, acc.to(O.dtype.element_ty), mask=q_mask)

    LSE_ptrs = LSE + pid_h * stride_lh + (q_start + off_q) * stride_ln
    tl.store(LSE_ptrs, lse_safe, mask=off_q < q_len)


# ---------------------------------------------------------------------------
# Backward kernels (FA2 layout)
# ---------------------------------------------------------------------------

@triton.jit
def _bwd_delta_kernel(
    O,       # (T_q_total, H_q, D)
    DO,      # (T_q_total, H_q, D)
    Delta,   # (H_q, T_q_total) fp32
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


def _bwd_dkdv_configs() -> list[triton.Config]:
    configs: list[triton.Config] = []
    for bq in (32, 64, 128):
        for bk in (32, 64, 128):
            for warps in (4, 8):
                for stages in (2, 3, 4):
                    configs.append(
                        triton.Config(
                            {"BLOCK_Q": bq, "BLOCK_K": bk},
                            num_warps=warps,
                            num_stages=stages,
                        )
                    )
    return configs


@triton.autotune(configs=_bwd_dkdv_configs(), key=["HEAD_DIM", "GQA"])
@triton.jit
def _compressed_attn_bwd_dkdv_kernel(
    Q, K, V, LSE, Delta, DO,
    DK,      # (GQA, T_c_total, H_kv, D) — accumulated per q-head-in-group, summed at the end
    DV,      # same shape as DK
    CU_Q, CU_K,
    sm_scale,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_STRIDE: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_vn, stride_vh, stride_vd,
    stride_lh, stride_ln,
    stride_dn, stride_dh,
    stride_don, stride_doh, stride_dod,
    stride_dks, stride_dkn, stride_dkh, stride_dkd,
    stride_dvs, stride_dvn, stride_dvh, stride_dvd,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)         # q-head
    pid_k = tl.program_id(2)         # k-tile
    pid_kh = pid_h // GQA
    pid_sh = pid_h % GQA             # q-head-within-group, used for the DK/DV partition dim

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    k_start = tl.load(CU_K + pid_b)
    k_len = tl.load(CU_K + pid_b + 1) - k_start
    if pid_k * BLOCK_K >= k_len:
        return

    off_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    off_d = tl.arange(0, BLOCK_D)
    k_in_range = off_k < k_len
    k_mask = k_in_range[:, None] & (off_d[None, :] < HEAD_DIM)
    k_pos = off_k * KERNEL_STRIDE + (KERNEL_SIZE - 1)  # last-token of compressed block

    K_ptr = K + (k_start + off_k)[:, None] * stride_kn + pid_kh * stride_kh + off_d[None, :] * stride_kd
    V_ptr = V + (k_start + off_k)[:, None] * stride_vn + pid_kh * stride_vh + off_d[None, :] * stride_vd
    k = tl.load(K_ptr, mask=k_mask, other=0.0)   # (BLOCK_K, D)
    v = tl.load(V_ptr, mask=k_mask, other=0.0)

    # First Q that can attend to *any* of these K positions: smallest k_pos >= first valid Q.
    q_lo = pid_k * BLOCK_K * KERNEL_STRIDE + (KERNEL_SIZE - 1)
    if q_lo >= q_len:
        return

    dk = tl.zeros((BLOCK_K, BLOCK_D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_K, BLOCK_D), dtype=tl.float32)

    qk_scale = sm_scale * 1.44269504

    Q_base = Q + q_start * stride_qn + pid_h * stride_qh
    DO_base = DO + q_start * stride_don + pid_h * stride_doh
    LSE_base = LSE + pid_h * stride_lh + q_start * stride_ln
    Delta_base = Delta + pid_h * stride_dh + q_start * stride_dn

    for q_tile in range(q_lo, q_len, BLOCK_Q):
        off_q = q_tile + tl.arange(0, BLOCK_Q)
        q_in_range = off_q < q_len
        q_mask = q_in_range[:, None] & (off_d[None, :] < HEAD_DIM)
        q = tl.load(
            Q_base + off_q[:, None] * stride_qn + off_d[None, :] * stride_qd,
            mask=q_mask, other=0.0,
        )
        do = tl.load(
            DO_base + off_q[:, None] * stride_don + off_d[None, :] * stride_dod,
            mask=q_mask, other=0.0,
        )
        lse = tl.load(LSE_base + off_q * stride_ln, mask=q_in_range, other=0.0)
        delta = tl.load(Delta_base + off_q * stride_dn, mask=q_in_range, other=0.0)

        qk = tl.dot(k, tl.trans(q)) * qk_scale  # (BLOCK_K, BLOCK_Q)
        causal = (off_q[None, :] >= k_pos[:, None]) & k_in_range[:, None] & q_in_range[None, :]
        # Rows whose lse == -inf had no visible blocks; mask their contribution to 0.
        valid_q = (lse != float("-inf")) & q_in_range
        qk = tl.where(causal & valid_q[None, :], qk, float("-inf"))

        # Replace -inf with 0 inside exp2 to dodge NaN; the row-wise causal mask
        # zeroes those entries through the multiply that follows.
        lse_safe = tl.where(valid_q, lse, 0.0)
        p = tl.exp2(qk - lse_safe[None, :])
        # Force fully-masked rows to zero p (in case lse was -inf and qk all -inf -> 0/0 risk).
        p = tl.where(causal & valid_q[None, :], p, 0.0)

        # dV += p^T @ do
        dv = tl.dot(p.to(do.dtype), do, dv)

        # dP = do @ v^T -> (BLOCK_K, BLOCK_Q)
        dp = tl.dot(v, tl.trans(do))   # uses (BLOCK_K, D) @ (D, BLOCK_Q)
        ds = sm_scale * p * (dp - delta[None, :])
        ds = tl.where(causal & valid_q[None, :], ds, 0.0)

        # dK += ds @ q
        dk = tl.dot(ds.to(q.dtype), q, dk)

    DK_ptr = DK + pid_sh * stride_dks + (k_start + off_k)[:, None] * stride_dkn + pid_kh * stride_dkh + off_d[None, :] * stride_dkd
    DV_ptr = DV + pid_sh * stride_dvs + (k_start + off_k)[:, None] * stride_dvn + pid_kh * stride_dvh + off_d[None, :] * stride_dvd
    tl.store(DK_ptr, dk.to(DK.dtype.element_ty), mask=k_mask)
    tl.store(DV_ptr, dv.to(DV.dtype.element_ty), mask=k_mask)


def _bwd_dq_configs() -> list[triton.Config]:
    configs: list[triton.Config] = []
    for bq in (32, 64, 128):
        for bk in (32, 64, 128):
            for warps in (4, 8):
                for stages in (2, 3, 4):
                    configs.append(
                        triton.Config(
                            {"BLOCK_Q": bq, "BLOCK_K": bk},
                            num_warps=warps,
                            num_stages=stages,
                        )
                    )
    return configs


@triton.autotune(configs=_bwd_dq_configs(), key=["HEAD_DIM", "GQA"])
@triton.jit
def _compressed_attn_bwd_dq_kernel(
    Q, K, V, LSE, Delta, DO,
    DQ,
    CU_Q, CU_K,
    sm_scale,
    KERNEL_SIZE: tl.constexpr,
    KERNEL_STRIDE: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    stride_qn, stride_qh, stride_qd,
    stride_kn, stride_kh, stride_kd,
    stride_vn, stride_vh, stride_vd,
    stride_lh, stride_ln,
    stride_dn, stride_dh,
    stride_don, stride_doh, stride_dod,
    stride_dqn, stride_dqh, stride_dqd,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_q = tl.program_id(2)
    pid_kh = pid_h // GQA

    q_start = tl.load(CU_Q + pid_b)
    q_len = tl.load(CU_Q + pid_b + 1) - q_start
    k_start = tl.load(CU_K + pid_b)
    k_len = tl.load(CU_K + pid_b + 1) - k_start

    q_offset = pid_q * BLOCK_Q + (KERNEL_SIZE - 1)
    if q_offset >= q_len or k_len == 0:
        return

    off_q = q_offset + tl.arange(0, BLOCK_Q)
    off_d = tl.arange(0, BLOCK_D)
    q_in_range = off_q < q_len
    q_mask = q_in_range[:, None] & (off_d[None, :] < HEAD_DIM)

    Q_ptrs = Q + (q_start + off_q)[:, None] * stride_qn + pid_h * stride_qh + off_d[None, :] * stride_qd
    DO_ptrs = DO + (q_start + off_q)[:, None] * stride_don + pid_h * stride_doh + off_d[None, :] * stride_dod
    q = tl.load(Q_ptrs, mask=q_mask, other=0.0)
    do = tl.load(DO_ptrs, mask=q_mask, other=0.0)
    lse = tl.load(
        LSE + pid_h * stride_lh + (q_start + off_q) * stride_ln,
        mask=q_in_range, other=0.0,
    )
    delta = tl.load(
        Delta + pid_h * stride_dh + (q_start + off_q) * stride_dn,
        mask=q_in_range, other=0.0,
    )
    valid_q = (lse != float("-inf")) & q_in_range
    lse_safe = tl.where(valid_q, lse, 0.0)

    # K-loop bound: same as forward.
    last_q_in_tile = q_offset + BLOCK_Q - 1
    if last_q_in_tile >= q_len:
        last_q_in_tile = q_len - 1
    hi = (last_q_in_tile - (KERNEL_SIZE - 1)) // KERNEL_STRIDE + 1
    if hi > k_len:
        hi = k_len

    qk_scale = sm_scale * 1.44269504

    dq = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
    K_base = K + k_start * stride_kn + pid_kh * stride_kh
    V_base = V + k_start * stride_vn + pid_kh * stride_vh

    for k_tile in range(0, hi, BLOCK_K):
        off_k = k_tile + tl.arange(0, BLOCK_K)
        k_pos = off_k * KERNEL_STRIDE + (KERNEL_SIZE - 1)
        k_in_range = off_k < k_len

        k = tl.load(
            K_base + off_k[:, None] * stride_kn + off_d[None, :] * stride_kd,
            mask=k_in_range[:, None] & (off_d[None, :] < HEAD_DIM),
            other=0.0,
        )
        v = tl.load(
            V_base + off_k[:, None] * stride_vn + off_d[None, :] * stride_vd,
            mask=k_in_range[:, None] & (off_d[None, :] < HEAD_DIM),
            other=0.0,
        )

        qk = tl.dot(q, tl.trans(k)) * qk_scale
        causal = (off_q[:, None] >= k_pos[None, :]) & k_in_range[None, :] & valid_q[:, None]
        qk = tl.where(causal, qk, float("-inf"))

        p = tl.exp2(qk - lse_safe[:, None])
        p = tl.where(causal, p, 0.0)

        # dP = do @ v^T -> (BLOCK_Q, BLOCK_K)
        dp = tl.dot(do, tl.trans(v))
        ds = sm_scale * p * (dp - delta[:, None])
        ds = tl.where(causal, ds, 0.0)

        dq = tl.dot(ds.to(k.dtype), k, dq)

    tl.store(
        DQ + (q_start + off_q)[:, None] * stride_dqn + pid_h * stride_dqh + off_d[None, :] * stride_dqd,
        dq.to(DQ.dtype.element_ty),
        mask=q_mask,
    )


# ---------------------------------------------------------------------------
# Python wrappers + autograd Function
# ---------------------------------------------------------------------------

def _check_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"compressed_attention requires bf16/fp16; got q.dtype={q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q/k/v must share dtype")
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"q/k/v must be (T, H, D); got {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}"
        )


def _compressed_attention_fwd(
    q: torch.Tensor,           # (T_q_total, H_q, D)
    k: torch.Tensor,           # (T_c_total, H_kv, D)
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    kernel_size: int,
    kernel_stride: int,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_inputs(q, k, v)
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise ValueError("cu_seqlens must be int32")
    T_q, H_q, D = q.shape
    T_c, H_kv, D2 = k.shape
    if D2 != D:
        raise ValueError(f"head_dim mismatch: q D={D}, k D={D2}")
    if H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} not divisible by H_kv={H_kv}")
    GQA = H_q // H_kv
    B = cu_seqlens_q.numel() - 1

    # zero-init: the first (kernel_size - 1) queries of each doc have no
    # visible compressed block and the kernel skips writing them. They must
    # carry the naive impl's "no-visible -> zero output" semantic.
    o = torch.zeros_like(q)
    lse = torch.full((H_q, T_q), float("-inf"), dtype=torch.float32, device=q.device)

    BLOCK_D = triton.next_power_of_2(D)

    def grid(meta):
        return (B, H_q, triton.cdiv(max_seqlen_q, meta["BLOCK_Q"]))

    _compressed_attn_fwd_kernel[grid](
        q, k, v, o, lse,
        cu_seqlens_q, cu_seqlens_k,
        sm_scale,
        kernel_size, kernel_stride, GQA, D, BLOCK_D,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        lse.stride(0), lse.stride(1),
    )
    return o, lse


def _compressed_attention_bwd(
    do: torch.Tensor,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    o: torch.Tensor, lse: torch.Tensor,
    cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
    kernel_size: int, kernel_stride: int,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T_q, H_q, D = q.shape
    T_c, H_kv, _ = k.shape
    GQA = H_q // H_kv
    B = cu_seqlens_q.numel() - 1
    BLOCK_D = triton.next_power_of_2(D)

    # Delta = sum(o * do) per (q-head, q-position).
    delta = torch.empty((H_q, T_q), dtype=torch.float32, device=q.device)
    BLOCK_N = 128
    grid = (triton.cdiv(T_q, BLOCK_N), H_q)
    _bwd_delta_kernel[grid](
        o, do, delta, T_q, D, BLOCK_D,
        o.stride(0), o.stride(1), o.stride(2),
        do.stride(0), do.stride(1), do.stride(2),
        delta.stride(0), delta.stride(1),
        BLOCK_N=BLOCK_N,
    )

    # dK / dV via per-q-head accumulation (one slot per head-in-group, summed at the end).
    dk = torch.zeros((GQA, T_c, H_kv, D), dtype=q.dtype, device=q.device)
    dv = torch.zeros((GQA, T_c, H_kv, D), dtype=q.dtype, device=q.device)

    def dkdv_grid(meta):
        return (B, H_q, triton.cdiv(max_seqlen_k, meta["BLOCK_K"]))

    _compressed_attn_bwd_dkdv_kernel[dkdv_grid](
        q, k, v, lse, delta, do,
        dk, dv,
        cu_seqlens_q, cu_seqlens_k,
        sm_scale,
        kernel_size, kernel_stride, GQA, D, BLOCK_D,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        lse.stride(0), lse.stride(1),
        delta.stride(1), delta.stride(0),
        do.stride(0), do.stride(1), do.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
        dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
    )
    dk = dk.sum(0)
    dv = dv.sum(0)

    # dQ
    dq = torch.zeros_like(q)

    def dq_grid(meta):
        return (B, H_q, triton.cdiv(max_seqlen_q, meta["BLOCK_Q"]))

    _compressed_attn_bwd_dq_kernel[dq_grid](
        q, k, v, lse, delta, do,
        dq,
        cu_seqlens_q, cu_seqlens_k,
        sm_scale,
        kernel_size, kernel_stride, GQA, D, BLOCK_D,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        lse.stride(0), lse.stride(1),
        delta.stride(1), delta.stride(0),
        do.stride(0), do.stride(1), do.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
    )
    return dq, dk, dv


class _CompressedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int, max_seqlen_k: int,
        kernel_size: int, kernel_stride: int,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o, lse = _compressed_attention_fwd(
            q, k, v, cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q, kernel_size, kernel_stride, sm_scale,
        )
        ctx.save_for_backward(q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k)
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.kernel_size = kernel_size
        ctx.kernel_stride = kernel_stride
        ctx.sm_scale = sm_scale
        return o, lse

    @staticmethod
    def backward(ctx, do: torch.Tensor, *_unused: Any):
        q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        dq, dk, dv = _compressed_attention_bwd(
            do.contiguous(), q, k, v, o, lse,
            cu_seqlens_q, cu_seqlens_k,
            ctx.max_seqlen_q, ctx.max_seqlen_k,
            ctx.kernel_size, ctx.kernel_stride, ctx.sm_scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def compressed_attention(
    q: torch.Tensor,           # (T_q_total, H_q, D)
    k: torch.Tensor,           # (T_c_total, H_kv, D)
    v: torch.Tensor,           # (T_c_total, H_kv, D)
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    kernel_size: int,
    kernel_stride: int,
    sm_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-aligned-causal attention over compressed K/V (B-alpha).

    Returns:
        o: (T_q_total, H_q, D) — same dtype as q.
        lse: (H_q, T_q_total) fp32 in log2 base. Rows whose query has no
            visible compressed block carry -inf.
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    return _CompressedAttention.apply(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k,
        kernel_size, kernel_stride, sm_scale,
    )
