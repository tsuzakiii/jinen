from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def tanh_norm(h: torch.Tensor) -> torch.Tensor:
    """
    Singularity-free TanhNorm from 'Screening Is Enough' (Nakanishi, arXiv:2604.01178):
        TanhNorm(h) = (tanh(||h||_2) / ||h||_2) * h
    Uses 2nd-order Taylor expansion `1 - ||h||^2 / 3` near ||h|| -> 0 so empty selection (h == 0)
    has exact zero output and smooth C^2 gradients without 0/0 NaNs.
    """
    norm = torch.linalg.vector_norm(h.float(), dim=-1, keepdim=True)
    scale = torch.where(
        norm > 1e-3,
        torch.tanh(norm) / norm.clamp_min(1e-6),
        1.0 - (norm * norm) / 3.0,
    )
    return (h.float() * scale).to(dtype=h.dtype)


def screening_attention_ref(
    q_unit: torch.Tensor,
    k_unit: torch.Tensor,
    v_norm: torch.Tensor,
    slope_r: torch.Tensor,
) -> torch.Tensor:
    """
    Exact PyTorch reference for causal Screening Attention (used on CPU / non-Triton builds & gradcheck).
      q_unit:  (B, H_q, T, D) unit-length normalized & RoPE-rotated queries
      k_unit:  (B, H_kv, T, D) unit-length normalized & RoPE-rotated keys
      v_norm:  (B, H_kv, T, D) normalized values
      slope_r: (H_q,) positive screening slope r > 0
    Returns pre-TanhNorm aggregated h: (B, H_q, T, D).
    """
    bsz, h_q, seq_len, _ = q_unit.shape
    h_kv = k_unit.shape[1]
    if h_q != h_kv:
        g = h_q // h_kv
        k_exp = k_unit.repeat_interleave(g, dim=1)
        v_exp = v_unit = v_norm.repeat_interleave(g, dim=1)
    else:
        k_exp = k_unit
        v_unit = v_norm

    sim = torch.matmul(q_unit.float(), k_exp.float().transpose(-2, -1))  # (B, H_q, T, T)
    r = slope_r.float().view(1, h_q, 1, 1)
    u = 1.0 - r * (1.0 - sim)
    causal = torch.tril(torch.ones((seq_len, seq_len), device=q_unit.device, dtype=torch.bool))
    m = F.relu(u).masked_fill(~causal, 0.0)
    alpha = m * m
    out = torch.matmul(alpha, v_unit.float())
    return out.to(dtype=q_unit.dtype)


if HAS_TRITON:
    @triton.jit
    def _screening_fwd_kernel(
        Q, K, V, R, Out,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        SEQ_LEN,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = hq_idx // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)

        q_ptrs = Q + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=offs_m[:, None] < SEQ_LEN, other=0.0)

        r_val = tl.load(R + hq_idx).to(tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        max_n = tl.minimum(SEQ_LEN, (pid_m + 1) * BLOCK_M)
        for start_n in range(0, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < SEQ_LEN

            k_ptrs = K + b_idx * stride_kb + hkv_idx * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = V + b_idx * stride_vb + hkv_idx * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            sim = tl.dot(q, tl.trans(k)).to(tl.float32)
            u = 1.0 - r_val * (1.0 - sim)
            m = tl.maximum(u, 0.0)
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < SEQ_LEN) & n_mask[None, :]
            m = tl.where(causal_mask, m, 0.0)
            alpha = (m * m).to(v.dtype)

            acc += tl.dot(alpha, v)

        o_ptrs = Out + b_idx * stride_ob + hq_idx * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < SEQ_LEN)

    @triton.jit
    def _screening_bwd_dq_dr_kernel(
        Q, K, V, R, dO, dQ, dR_part,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_drb, stride_drh, stride_drm,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        SEQ_LEN,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = hq_idx // GROUP_SIZE

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_valid = offs_m < SEQ_LEN

        q_ptrs = Q + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        do_ptrs = dO + b_idx * stride_dob + hq_idx * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod

        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=m_valid[:, None], other=0.0)
        r_val = tl.load(R + hq_idx).to(tl.float32)

        dq_acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        dr_acc = 0.0

        max_n = tl.minimum(SEQ_LEN, (pid_m + 1) * BLOCK_M)
        for start_n in range(0, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < SEQ_LEN

            k_ptrs = K + b_idx * stride_kb + hkv_idx * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = V + b_idx * stride_vb + hkv_idx * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

            k = tl.load(k_ptrs, mask=n_valid[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)

            sim = tl.dot(q, tl.trans(k)).to(tl.float32)
            u = 1.0 - r_val * (1.0 - sim)
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_valid[:, None] & n_valid[None, :]
            m = tl.where(causal_mask, tl.maximum(u, 0.0), 0.0)

            d_alpha = tl.dot(do, tl.trans(v)).to(tl.float32)
            du = 2.0 * m * d_alpha
            dr_acc += tl.sum(du * (sim - 1.0))

            ds = (r_val * du).to(k.dtype)
            dq_acc += tl.dot(ds, k)

        dq_ptrs = dQ + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        tl.store(dq_ptrs, dq_acc.to(dQ.dtype.element_ty), mask=m_valid[:, None])
        tl.store(dR_part + b_idx * stride_drb + hq_idx * stride_drh + pid_m * stride_drm, dr_acc)

    @triton.jit
    def _screening_bwd_dkv_kernel(
        Q, K, V, R, dO, dK_exp, dV_exp,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_dkb, stride_dkh, stride_dkn, stride_dkd,
        H_Q: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        SEQ_LEN,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = hq_idx // GROUP_SIZE

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        n_valid = offs_n < SEQ_LEN

        k_ptrs = K + b_idx * stride_kb + hkv_idx * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V + b_idx * stride_vb + hkv_idx * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

        k = tl.load(k_ptrs, mask=n_valid[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_valid[:, None], other=0.0)
        r_val = tl.load(R + hq_idx).to(tl.float32)

        dk_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        start_m_base = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
        for start_m in range(start_m_base, SEQ_LEN, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_valid = offs_m < SEQ_LEN

            q_ptrs = Q + b_idx * stride_qb + hq_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
            do_ptrs = dO + b_idx * stride_dob + hq_idx * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod

            q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)
            do = tl.load(do_ptrs, mask=m_valid[:, None], other=0.0)

            sim = tl.dot(q, tl.trans(k)).to(tl.float32)
            u = 1.0 - r_val * (1.0 - sim)
            causal_mask = (offs_m[:, None] >= offs_n[None, :]) & m_valid[:, None] & n_valid[None, :]
            m = tl.where(causal_mask, tl.maximum(u, 0.0), 0.0)
            alpha = (m * m).to(do.dtype)

            dv_acc += tl.dot(tl.trans(alpha), do)

            d_alpha = tl.dot(do, tl.trans(v)).to(tl.float32)
            du = 2.0 * m * d_alpha
            ds = (r_val * du).to(q.dtype)
            dk_acc += tl.dot(tl.trans(ds), q)

        dk_ptrs = dK_exp + b_idx * stride_dkb + hq_idx * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd
        dv_ptrs = dV_exp + b_idx * stride_dkb + hq_idx * stride_dkh + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd
        tl.store(dk_ptrs, dk_acc.to(dK_exp.dtype.element_ty), mask=n_valid[:, None])
        tl.store(dv_ptrs, dv_acc.to(dV_exp.dtype.element_ty), mask=n_valid[:, None])


class _TritonScreeningAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        r_f = r.contiguous().float()

        bsz, h_q, seq_len, head_dim = q.shape
        h_kv = k.shape[1]
        group_size = h_q // h_kv
        block_m = 64
        block_n = 64

        out = torch.empty_like(q)
        grid = (triton.cdiv(seq_len, block_m), bsz * h_q)
        _screening_fwd_kernel[grid](
            q, k, v, r_f, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            H_Q=h_q,
            GROUP_SIZE=group_size,
            SEQ_LEN=seq_len,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )
        ctx.save_for_backward(q, k, v, r_f)
        ctx.block_m = block_m
        ctx.block_n = block_n
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, r_f = ctx.saved_tensors
        do = do.contiguous()
        bsz, h_q, seq_len, head_dim = q.shape
        h_kv = k.shape[1]
        group_size = h_q // h_kv
        block_m = ctx.block_m
        block_n = ctx.block_n

        num_m_blocks = triton.cdiv(seq_len, block_m)
        num_n_blocks = triton.cdiv(seq_len, block_n)

        dq = torch.empty_like(q)
        dr_part = torch.empty((bsz, h_q, num_m_blocks), device=q.device, dtype=torch.float32)

        _screening_bwd_dq_dr_kernel[(num_m_blocks, bsz * h_q)](
            q, k, v, r_f, do, dq, dr_part,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            dr_part.stride(0), dr_part.stride(1), dr_part.stride(2),
            H_Q=h_q,
            GROUP_SIZE=group_size,
            SEQ_LEN=seq_len,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )

        dk_exp = torch.empty_like(q)
        dv_exp = torch.empty_like(q)
        _screening_bwd_dkv_kernel[(num_n_blocks, bsz * h_q)](
            q, k, v, r_f, do, dk_exp, dv_exp,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            dk_exp.stride(0), dk_exp.stride(1), dk_exp.stride(2), dk_exp.stride(3),
            H_Q=h_q,
            GROUP_SIZE=group_size,
            SEQ_LEN=seq_len,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
        )

        if group_size > 1:
            dk = dk_exp.view(bsz, h_kv, group_size, seq_len, head_dim).sum(dim=2).to(dtype=k.dtype)
            dv = dv_exp.view(bsz, h_kv, group_size, seq_len, head_dim).sum(dim=2).to(dtype=v.dtype)
        else:
            dk = dk_exp.to(dtype=k.dtype)
            dv = dv_exp.to(dtype=v.dtype)

        dr = dr_part.sum(dim=(0, 2)).to(dtype=r_f.dtype)
        return dq, dk, dv, dr


def screening_attention(
    q_unit: torch.Tensor,
    k_unit: torch.Tensor,
    v_norm: torch.Tensor,
    slope_r: torch.Tensor,
    prefer_triton: bool = True,
    apply_tanh_norm: bool = True,
) -> torch.Tensor:
    head_dim = q_unit.shape[-1]
    can_use_triton = (
        prefer_triton
        and HAS_TRITON
        and q_unit.is_cuda
        and head_dim in {16, 32, 64, 128}
        and q_unit.dtype in {torch.float16, torch.bfloat16}
    )
    if can_use_triton:
        h = _TritonScreeningAttnFn.apply(q_unit, k_unit, v_norm, slope_r)
    else:
        h = screening_attention_ref(q_unit, k_unit, v_norm, slope_r)
    return tanh_norm(h) if apply_tanh_norm else h
