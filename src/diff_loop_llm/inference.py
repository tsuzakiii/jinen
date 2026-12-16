from __future__ import annotations

import gc
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .attention import RotaryEmbedding, UnifiedDiffAttention
from .ffn_moe import DenseFFN
from .model import DiffLoopBlock, DiffLoopLM
from .moe import SharedExpertTiedMoEFFN
from .residuals import CumulativeRDDiffMHARRouter, DepthResidualRouter

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _gqa_fox_decode_splitk_kernel(
        Q,
        K_cache,
        V_cache,
        C_cache,
        C_curr,
        Alpha_curr,
        Pos_ptr,
        Key_start_ptr,
        Part_M,
        Part_L,
        Part_Acc,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_kh,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_cb,
        stride_ch,
        stride_pm_bh,
        stride_pm_s,
        stride_pa_bh,
        stride_pa_s,
        HAS_FOX: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        Q_PER_KV: tl.constexpr,
        BLOCK_G: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
    ):
        """
        Grouped-GQA Tensor-Core Split-K Flash-Decoding with FoX dynamic tile pruning.
        Grid: `(B * H_KV, NUM_SPLITS)` — loads each `(K, V)` cache tile ONCE per KV head
        and computes all `Q_PER_KV` query heads simultaneously via BF16 Tensor Cores (`tl.dot`).
        Inactive splits (`tile_start >= tile_end` at short contexts) return immediately with zero HBM traffic.
        """
        pid_bkv = tl.program_id(0)
        pid_s = tl.program_id(1)

        seq_len = tl.load(Pos_ptr).to(tl.int32) + 1
        total_tiles = tl.cdiv(seq_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        tile_start = pid_s * tiles_per_split
        tile_end = tl.minimum(total_tiles, tile_start + tiles_per_split)
        if tile_start >= tile_end:
            return

        b_idx = pid_bkv // H_KV
        kv_idx = pid_bkv % H_KV
        key_start_b = tl.load(Key_start_ptr + b_idx).to(tl.int32)

        offs_g = tl.arange(0, BLOCK_G)
        mask_g = offs_g < Q_PER_KV
        h_offs = kv_idx * Q_PER_KV + offs_g
        offs_d = tl.arange(0, HEAD_DIM)

        m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
        acc = tl.zeros([BLOCK_G, HEAD_DIM], dtype=tl.float32)

        q_ptrs = Q + b_idx * stride_qb + h_offs[:, None] * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_g[:, None], other=0.0).to(tl.bfloat16)
        if HAS_FOX:
            c_i = tl.load(C_curr + b_idx * H_Q + h_offs, mask=mask_g, other=0.0).to(tl.float32)
            if HAS_ROW_ALPHA:
                alpha_i = tl.load(Alpha_curr + b_idx * H_Q + h_offs, mask=mask_g, other=1.0).to(tl.float32)
        else:
            c_i = tl.zeros([BLOCK_G], dtype=tl.float32)

        for t_idx in range(tile_start, tile_end):
            start_n = t_idx * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            valid_n = (offs_n >= key_start_b) & (offs_n < seq_len)
            valid_gn = mask_g[:, None] & valid_n[None, :]

            skip_tile = False
            if HAS_FOX:
                c_j = tl.load(
                    C_cache + b_idx * stride_cb + h_offs[:, None] * stride_ch + offs_n[None, :],
                    mask=valid_gn,
                    other=float("inf"),
                ).to(tl.float32)
                if HAS_ROW_ALPHA:
                    decay = alpha_i[:, None] * (c_i[:, None] - c_j)
                else:
                    decay = c_i[:, None] - c_j
                max_decay = tl.max(tl.where(valid_gn, decay, -float("inf")))
                skip_tile = max_decay < PRUNE_THRESH
            else:
                decay = tl.zeros([BLOCK_G, BLOCK_N], dtype=tl.float32)

            if not skip_tile:
                k_ptrs = (
                    K_cache
                    + b_idx * stride_kb
                    + offs_n[:, None] * stride_kt
                    + kv_idx * stride_kh
                    + offs_d[None, :]
                )
                k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0).to(tl.bfloat16)
                scores = tl.dot(q, tl.trans(k)) + decay
                scores = tl.where(valid_gn, scores, -float("inf"))

                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                m_prev_safe = tl.where(m_i == -float("inf"), 0.0, m_i)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_prev_safe - m_safe))
                p = tl.exp(scores - m_safe[:, None])

                v_ptrs = (
                    V_cache
                    + b_idx * stride_vb
                    + offs_n[:, None] * stride_vt
                    + kv_idx * stride_vh
                    + offs_d[None, :]
                )
                v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0).to(tl.bfloat16)

                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new

        bh_offs = b_idx * H_Q + h_offs
        tl.store(Part_M + bh_offs * stride_pm_bh + pid_s * stride_pm_s, m_i, mask=mask_g)
        tl.store(Part_L + bh_offs * stride_pm_bh + pid_s * stride_pm_s, l_i, mask=mask_g)
        pa_ptrs = Part_Acc + bh_offs[:, None] * stride_pa_bh + pid_s * stride_pa_s + offs_d[None, :]
        tl.store(pa_ptrs, acc, mask=mask_g[:, None])

    @triton.jit
    def _gqa_merge_splitk_kernel(
        Part_M,
        Part_L,
        Part_Acc,
        Pos_ptr,
        Out_Acc,
        stride_pm_bh,
        stride_pm_s,
        stride_pa_bh,
        stride_pa_s,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_SPLITS: tl.constexpr,
    ):
        """
        Adaptive Split-K reduction for GQA decoding (`grid = (B * H_Q,)`).
        Loops ONLY over `0 .. active_splits` (where `active_splits = cdiv(total_tiles, tiles_per_split)`)
        and skips any split whose tiles were 100% FoX-pruned (`m_val == -inf`).
        """
        bh_idx = tl.program_id(0)
        seq_len = tl.load(Pos_ptr).to(tl.int32) + 1
        total_tiles = tl.cdiv(seq_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        active_splits = tl.cdiv(total_tiles, tiles_per_split)

        offs_s = tl.arange(0, BLOCK_SPLITS)
        valid_s = offs_s < active_splits
        m_vec = tl.load(Part_M + bh_idx * stride_pm_bh + offs_s * stride_pm_s, mask=valid_s, other=-float("inf"))
        l_vec = tl.load(Part_L + bh_idx * stride_pm_bh + offs_s * stride_pm_s, mask=valid_s, other=0.0)

        m_max = tl.max(m_vec, axis=0)
        m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
        scales = tl.where(valid_s & (m_vec > -float("inf")), tl.exp(m_vec - m_safe), 0.0)
        inv_denom = 1.0 / tl.maximum(tl.sum(l_vec * scales, axis=0), 1.0e-20)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM
        acc_out = tl.zeros([BLOCK_D], dtype=tl.float32)
        pa_base = Part_Acc + bh_idx * stride_pa_bh

        for s in range(0, active_splits):
            m_val = tl.load(Part_M + bh_idx * stride_pm_bh + s * stride_pm_s)
            if m_val > -float("inf"):
                w_s = tl.exp(m_val - m_safe) * inv_denom
                a_vec = tl.load(pa_base + s * stride_pa_s + offs_d, mask=mask_d, other=0.0)
                acc_out += w_s * a_vec

        tl.store(Out_Acc + bh_idx * HEAD_DIM + offs_d, acc_out.to(tl.bfloat16), mask=mask_d)

    @triton.jit
    def _tala_mla_fox_decode_splitk_kernel(
        Q_base,
        Q_stage,
        Q_pe,
        C_base_cache,
        S_stage_cache,
        S_stage_v_cache,
        K_pe_cache,
        CumC_cache,
        C_curr,
        Alpha_curr,
        Pos_ptr,
        Key_start_ptr,
        Part_M,
        Part_L,
        Part_Base,
        Part_Stage,
        stride_qbb,
        stride_qbh,
        stride_qsb,
        stride_qsh,
        stride_qpb,
        stride_qph,
        stride_cbb,
        stride_cbt,
        stride_ssb,
        stride_sst,
        stride_kpb,
        stride_kpt,
        stride_ccb,
        stride_cch,
        stride_pm_bh,
        stride_pm_s,
        stride_pb_bh,
        stride_pb_s,
        stride_ps_bh,
        stride_ps_s,
        HAS_FOX: tl.constexpr,
        HAS_ROW_ALPHA: tl.constexpr,
        HAS_SEPARATE_SV: tl.constexpr,
        HAS_PE: tl.constexpr,
        H_Q: tl.constexpr,
        BLOCK_H: tl.constexpr,
        D_BASE: tl.constexpr,
        NUM_BASE_CHUNKS: tl.constexpr,
        D_STAGE: tl.constexpr,
        BLOCK_STAGE: tl.constexpr,
        D_PE: tl.constexpr,
        BLOCK_PE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        PRUNE_THRESH: tl.constexpr,
    ):
        """
        FlashMLA-style Grouped-Head Tensor-Core Split-K Decoding for `Looped TALA-MLA + FoX`.
        Grid: `(B, NUM_SPLITS)` — loads shared `c_base`, per-stage `s_stage`, and 1-head `k_pe`
        latents ONCE per batch item across all `H_Q` query heads. Inactive splits return immediately.
        """
        b_idx = tl.program_id(0)
        pid_s = tl.program_id(1)
        key_start_b = tl.load(Key_start_ptr + b_idx).to(tl.int32)

        seq_len = tl.load(Pos_ptr).to(tl.int32) + 1
        total_tiles = tl.cdiv(seq_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        tile_start = pid_s * tiles_per_split
        tile_end = tl.minimum(total_tiles, tile_start + tiles_per_split)
        if tile_start >= tile_end:
            return

        offs_h = tl.arange(0, BLOCK_H)
        mask_h = offs_h < H_Q

        offs_b0 = tl.arange(0, 64)
        mask_b0 = offs_b0 < D_BASE
        acc_b0 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

        if NUM_BASE_CHUNKS >= 2:
            offs_b1 = 64 + tl.arange(0, 64)
            mask_b1 = offs_b1 < D_BASE
            acc_b1 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        if NUM_BASE_CHUNKS >= 3:
            offs_b2 = 128 + tl.arange(0, 64)
            mask_b2 = offs_b2 < D_BASE
            acc_b2 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        if NUM_BASE_CHUNKS >= 4:
            offs_b3 = 192 + tl.arange(0, 64)
            mask_b3 = offs_b3 < D_BASE
            acc_b3 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        if NUM_BASE_CHUNKS >= 5:
            offs_b4 = 256 + tl.arange(0, 64)
            mask_b4 = offs_b4 < D_BASE
            acc_b4 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)
        if NUM_BASE_CHUNKS >= 6:
            offs_b5 = 320 + tl.arange(0, 64)
            mask_b5 = offs_b5 < D_BASE
            acc_b5 = tl.zeros([BLOCK_H, 64], dtype=tl.float32)

        offs_st = tl.arange(0, BLOCK_STAGE)
        mask_st = offs_st < D_STAGE
        acc_st = tl.zeros([BLOCK_H, BLOCK_STAGE], dtype=tl.float32)

        m_i = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)

        qb_base_ptr = Q_base + b_idx * stride_qbb + offs_h[:, None] * stride_qbh
        qb0 = tl.load(qb_base_ptr + offs_b0[None, :], mask=mask_h[:, None] & mask_b0[None, :], other=0.0).to(
            tl.bfloat16
        )
        if NUM_BASE_CHUNKS >= 2:
            qb1 = tl.load(qb_base_ptr + offs_b1[None, :], mask=mask_h[:, None] & mask_b1[None, :], other=0.0).to(
                tl.bfloat16
            )
        if NUM_BASE_CHUNKS >= 3:
            qb2 = tl.load(qb_base_ptr + offs_b2[None, :], mask=mask_h[:, None] & mask_b2[None, :], other=0.0).to(
                tl.bfloat16
            )
        if NUM_BASE_CHUNKS >= 4:
            qb3 = tl.load(qb_base_ptr + offs_b3[None, :], mask=mask_h[:, None] & mask_b3[None, :], other=0.0).to(
                tl.bfloat16
            )
        if NUM_BASE_CHUNKS >= 5:
            qb4 = tl.load(qb_base_ptr + offs_b4[None, :], mask=mask_h[:, None] & mask_b4[None, :], other=0.0).to(
                tl.bfloat16
            )
        if NUM_BASE_CHUNKS >= 6:
            qb5 = tl.load(qb_base_ptr + offs_b5[None, :], mask=mask_h[:, None] & mask_b5[None, :], other=0.0).to(
                tl.bfloat16
            )

        qs = tl.load(
            Q_stage + b_idx * stride_qsb + offs_h[:, None] * stride_qsh + offs_st[None, :],
            mask=mask_h[:, None] & mask_st[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        if HAS_PE:
            offs_pe = tl.arange(0, BLOCK_PE)
            mask_pe = offs_pe < D_PE
            qp = tl.load(
                Q_pe + b_idx * stride_qpb + offs_h[:, None] * stride_qph + offs_pe[None, :],
                mask=mask_h[:, None] & mask_pe[None, :],
                other=0.0,
            ).to(tl.bfloat16)

        if HAS_FOX:
            c_i = tl.load(C_curr + b_idx * H_Q + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            if HAS_ROW_ALPHA:
                alpha_i = tl.load(Alpha_curr + b_idx * H_Q + offs_h, mask=mask_h, other=1.0).to(tl.float32)
        else:
            c_i = tl.zeros([BLOCK_H], dtype=tl.float32)

        for t_idx in range(tile_start, tile_end):
            start_n = t_idx * BLOCK_N
            offs_n = start_n + tl.arange(0, BLOCK_N)
            valid_n = (offs_n >= key_start_b) & (offs_n < seq_len)
            valid_hn = mask_h[:, None] & valid_n[None, :]

            skip_tile = False
            if HAS_FOX:
                c_j = tl.load(
                    CumC_cache + b_idx * stride_ccb + offs_h[:, None] * stride_cch + offs_n[None, :],
                    mask=valid_hn,
                    other=float("inf"),
                ).to(tl.float32)
                if HAS_ROW_ALPHA:
                    decay = alpha_i[:, None] * (c_i[:, None] - c_j)
                else:
                    decay = c_i[:, None] - c_j
                max_decay = tl.max(tl.where(valid_hn, decay, -float("inf")))
                skip_tile = max_decay < PRUNE_THRESH
            else:
                decay = tl.zeros([BLOCK_H, BLOCK_N], dtype=tl.float32)

            if not skip_tile:
                cb_row_ptr = C_base_cache + b_idx * stride_cbb + offs_n[:, None] * stride_cbt
                cb0 = tl.load(cb_row_ptr + offs_b0[None, :], mask=valid_n[:, None] & mask_b0[None, :], other=0.0).to(
                    tl.bfloat16
                )
                scores = tl.dot(qb0, tl.trans(cb0)) + decay

                if NUM_BASE_CHUNKS >= 2:
                    cb1 = tl.load(
                        cb_row_ptr + offs_b1[None, :], mask=valid_n[:, None] & mask_b1[None, :], other=0.0
                    ).to(tl.bfloat16)
                    scores = scores + tl.dot(qb1, tl.trans(cb1))
                if NUM_BASE_CHUNKS >= 3:
                    cb2 = tl.load(
                        cb_row_ptr + offs_b2[None, :], mask=valid_n[:, None] & mask_b2[None, :], other=0.0
                    ).to(tl.bfloat16)
                    scores = scores + tl.dot(qb2, tl.trans(cb2))
                if NUM_BASE_CHUNKS >= 4:
                    cb3 = tl.load(
                        cb_row_ptr + offs_b3[None, :], mask=valid_n[:, None] & mask_b3[None, :], other=0.0
                    ).to(tl.bfloat16)
                    scores = scores + tl.dot(qb3, tl.trans(cb3))
                if NUM_BASE_CHUNKS >= 5:
                    cb4 = tl.load(
                        cb_row_ptr + offs_b4[None, :], mask=valid_n[:, None] & mask_b4[None, :], other=0.0
                    ).to(tl.bfloat16)
                    scores = scores + tl.dot(qb4, tl.trans(cb4))
                if NUM_BASE_CHUNKS >= 6:
                    cb5 = tl.load(
                        cb_row_ptr + offs_b5[None, :], mask=valid_n[:, None] & mask_b5[None, :], other=0.0
                    ).to(tl.bfloat16)
                    scores = scores + tl.dot(qb5, tl.trans(cb5))

                ss = tl.load(
                    S_stage_cache + b_idx * stride_ssb + offs_n[:, None] * stride_sst + offs_st[None, :],
                    mask=valid_n[:, None] & mask_st[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
                scores = scores + tl.dot(qs, tl.trans(ss))

                if HAS_PE:
                    kp = tl.load(
                        K_pe_cache + b_idx * stride_kpb + offs_n[:, None] * stride_kpt + offs_pe[None, :],
                        mask=valid_n[:, None] & mask_pe[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    scores = scores + tl.dot(qp, tl.trans(kp))

                scores = tl.where(valid_hn, scores, -float("inf"))
                tile_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, tile_max)
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                m_prev_safe = tl.where(m_i == -float("inf"), 0.0, m_i)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_prev_safe - m_safe))
                p = tl.exp(scores - m_safe[:, None])
                p_bf16 = p.to(tl.bfloat16)

                acc_b0 = acc_b0 * alpha[:, None] + tl.dot(p_bf16, cb0)
                if NUM_BASE_CHUNKS >= 2:
                    acc_b1 = acc_b1 * alpha[:, None] + tl.dot(p_bf16, cb1)
                if NUM_BASE_CHUNKS >= 3:
                    acc_b2 = acc_b2 * alpha[:, None] + tl.dot(p_bf16, cb2)
                if NUM_BASE_CHUNKS >= 4:
                    acc_b3 = acc_b3 * alpha[:, None] + tl.dot(p_bf16, cb3)
                if NUM_BASE_CHUNKS >= 5:
                    acc_b4 = acc_b4 * alpha[:, None] + tl.dot(p_bf16, cb4)
                if NUM_BASE_CHUNKS >= 6:
                    acc_b5 = acc_b5 * alpha[:, None] + tl.dot(p_bf16, cb5)
                if HAS_SEPARATE_SV:
                    ss_v = tl.load(
                        S_stage_v_cache + b_idx * stride_ssb + offs_n[:, None] * stride_sst + offs_st[None, :],
                        mask=valid_n[:, None] & mask_st[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    acc_st = acc_st * alpha[:, None] + tl.dot(p_bf16, ss_v)
                else:
                    acc_st = acc_st * alpha[:, None] + tl.dot(p_bf16, ss)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new

        bh_offs = b_idx * H_Q + offs_h
        tl.store(Part_M + bh_offs * stride_pm_bh + pid_s * stride_pm_s, m_i, mask=mask_h)
        tl.store(Part_L + bh_offs * stride_pm_bh + pid_s * stride_pm_s, l_i, mask=mask_h)

        pb_base_ptr = Part_Base + bh_offs[:, None] * stride_pb_bh + pid_s * stride_pb_s
        tl.store(pb_base_ptr + offs_b0[None, :], acc_b0, mask=mask_h[:, None] & mask_b0[None, :])
        if NUM_BASE_CHUNKS >= 2:
            tl.store(pb_base_ptr + offs_b1[None, :], acc_b1, mask=mask_h[:, None] & mask_b1[None, :])
        if NUM_BASE_CHUNKS >= 3:
            tl.store(pb_base_ptr + offs_b2[None, :], acc_b2, mask=mask_h[:, None] & mask_b2[None, :])
        if NUM_BASE_CHUNKS >= 4:
            tl.store(pb_base_ptr + offs_b3[None, :], acc_b3, mask=mask_h[:, None] & mask_b3[None, :])
        if NUM_BASE_CHUNKS >= 5:
            tl.store(pb_base_ptr + offs_b4[None, :], acc_b4, mask=mask_h[:, None] & mask_b4[None, :])
        if NUM_BASE_CHUNKS >= 6:
            tl.store(pb_base_ptr + offs_b5[None, :], acc_b5, mask=mask_h[:, None] & mask_b5[None, :])

        ps_ptr = Part_Stage + bh_offs[:, None] * stride_ps_bh + pid_s * stride_ps_s + offs_st[None, :]
        tl.store(ps_ptr, acc_st, mask=mask_h[:, None] & mask_st[None, :])

    @triton.jit
    def _tala_mla_merge_splitk_kernel(
        Part_M,
        Part_L,
        Part_Base,
        Part_Stage,
        Pos_ptr,
        Out_BS,
        stride_pm_bh,
        stride_pm_s,
        stride_pb_bh,
        stride_pb_s,
        stride_ps_bh,
        stride_ps_s,
        D_BASE: tl.constexpr,
        BLOCK_BASE: tl.constexpr,
        D_STAGE: tl.constexpr,
        BLOCK_STAGE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_SPLITS: tl.constexpr,
    ):
        """
        Adaptive Split-K reduction for TALA-MLA decoding (`grid = (B * H_Q,)`).
        Reduces ONLY `0 .. active_splits` (`active_splits = cdiv(total_tiles, tiles_per_split)`),
        skips FoX-pruned empty splits (`m_val == -inf`), and writes concatenated `[bar_b, bar_s]`
        directly into `Out_BS` `(B * H_Q, D_BASE + D_STAGE)` in BF16 for a single downstream `matmul`.
        """
        bh_idx = tl.program_id(0)
        seq_len = tl.load(Pos_ptr).to(tl.int32) + 1
        total_tiles = tl.cdiv(seq_len, BLOCK_N)
        tiles_per_split = tl.cdiv(total_tiles, NUM_SPLITS)
        active_splits = tl.cdiv(total_tiles, tiles_per_split)

        offs_s = tl.arange(0, BLOCK_SPLITS)
        valid_s = offs_s < active_splits
        m_vec = tl.load(Part_M + bh_idx * stride_pm_bh + offs_s * stride_pm_s, mask=valid_s, other=-float("inf"))
        l_vec = tl.load(Part_L + bh_idx * stride_pm_bh + offs_s * stride_pm_s, mask=valid_s, other=0.0)

        m_max = tl.max(m_vec, axis=0)
        m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
        scales = tl.where(valid_s & (m_vec > -float("inf")), tl.exp(m_vec - m_safe), 0.0)
        inv_denom = 1.0 / tl.maximum(tl.sum(l_vec * scales, axis=0), 1.0e-20)

        offs_b = tl.arange(0, BLOCK_BASE)
        mask_b = offs_b < D_BASE
        offs_st = tl.arange(0, BLOCK_STAGE)
        mask_st = offs_st < D_STAGE

        acc_b = tl.zeros([BLOCK_BASE], dtype=tl.float32)
        acc_st = tl.zeros([BLOCK_STAGE], dtype=tl.float32)
        pb_base = Part_Base + bh_idx * stride_pb_bh
        ps_base = Part_Stage + bh_idx * stride_ps_bh

        for s in range(0, active_splits):
            m_val = tl.load(Part_M + bh_idx * stride_pm_bh + s * stride_pm_s)
            if m_val > -float("inf"):
                w_s = tl.exp(m_val - m_safe) * inv_denom
                b_vec = tl.load(pb_base + s * stride_pb_s + offs_b, mask=mask_b, other=0.0)
                st_vec = tl.load(ps_base + s * stride_ps_s + offs_st, mask=mask_st, other=0.0)
                acc_b += w_s * b_vec
                acc_st += w_s * st_vec

        out_row = Out_BS + bh_idx * (D_BASE + D_STAGE)
        tl.store(out_row + offs_b, acc_b.to(tl.bfloat16), mask=mask_b)
        tl.store(out_row + D_BASE + offs_st, acc_st.to(tl.bfloat16), mask=mask_st)

    @triton.jit
    def _tala_mla_decode_prep_kernel(
        Fused_in,
        Token_ids,
        Pos_ptr,
        Cos_ptr,
        Sin_ptr,
        W_qn,
        W_qp,
        W_stage_norm,
        W_kpe_norm,
        Forget_bias,
        Q_nope_out,
        Q_pe_out,
        S_stage_cache,
        K_pe_cache,
        Running_c,
        CumC_cache,
        stride_fb,
        stride_tb,
        stride_ssb,
        stride_sst,
        stride_kpb,
        stride_kpt,
        stride_ccb,
        stride_cch,
        H_Q: tl.constexpr,
        BLOCK_HQ: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        NOPE_DIM: tl.constexpr,
        BLOCK_NOPE: tl.constexpr,
        PE_DIM: tl.constexpr,
        HALF_PE: tl.constexpr,
        BLOCK_HALF_PE: tl.constexpr,
        D_STAGE: tl.constexpr,
        BLOCK_STAGE: tl.constexpr,
        STAGE_OFFSET: tl.constexpr,
        KPE_OFFSET: tl.constexpr,
        FORGET_OFFSET: tl.constexpr,
        Q_NOPE_EPS: tl.constexpr,
        Q_PE_EPS: tl.constexpr,
        STAGE_EPS: tl.constexpr,
        KPE_EPS: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        DO_WRITE_KV: tl.constexpr,
        HAS_FOX: tl.constexpr,
        HAS_EOS_JUMP: tl.constexpr,
        EOS_ID: tl.constexpr,
        EOS_JUMP: tl.constexpr,
    ):
        """
        Fuses 33 separate decode prep kernels per layer into 1 single GPU kernel:
          - `pid_row in [0, H_Q)`: `q_nope` RMSNorm + `inv_sqrt_d` scaling AND `q_pe` RMSNorm + RoPE + `inv_sqrt_d`
          - `pid_row == H_Q` (when `DO_WRITE_KV`): `s_stage` RMSNorm -> `S_stage_cache[pos]` AND `k_pe` RMSNorm + RoPE -> `K_pe_cache[pos]`
          - `pid_row == H_Q + 1` (when `HAS_FOX and DO_WRITE_KV`): `logsigmoid` + `<EOS>` jump + `Running_c` update -> `CumC_cache[pos]`
        """
        b_idx = tl.program_id(0)
        pid_row = tl.program_id(1)
        pos = tl.load(Pos_ptr).to(tl.int64)

        if pid_row < H_Q:
            in_row = Fused_in + b_idx * stride_fb + pid_row * HEAD_DIM
            offs_n = tl.arange(0, BLOCK_NOPE)
            mask_n = offs_n < NOPE_DIM
            qn_x = tl.load(in_row + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            qn_rrms = tl.rsqrt(tl.sum(qn_x * qn_x, axis=0) * (1.0 / NOPE_DIM) + Q_NOPE_EPS)
            qn_w = tl.load(W_qn + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            qn_normed = (qn_x * qn_rrms * qn_w).to(tl.bfloat16)
            qn_scaled = (qn_normed.to(tl.float32) * INV_SQRT_D).to(tl.bfloat16)
            tl.store(Q_nope_out + (b_idx * H_Q + pid_row) * NOPE_DIM + offs_n, qn_scaled, mask=mask_n)

            offs_hp = tl.arange(0, BLOCK_HALF_PE)
            mask_hp = offs_hp < HALF_PE
            pe_base = in_row + NOPE_DIM
            qp1 = tl.load(pe_base + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
            qp2 = tl.load(pe_base + HALF_PE + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
            qp_rrms = tl.rsqrt(
                (tl.sum(qp1 * qp1, axis=0) + tl.sum(qp2 * qp2, axis=0)) * (1.0 / PE_DIM) + Q_PE_EPS
            )
            wp1 = tl.load(W_qp + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
            wp2 = tl.load(W_qp + HALF_PE + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
            np1 = (qp1 * qp_rrms * wp1).to(tl.bfloat16).to(tl.float32)
            np2 = (qp2 * qp_rrms * wp2).to(tl.bfloat16).to(tl.float32)

            cos_h = tl.load(Cos_ptr + pos * PE_DIM + offs_hp, mask=mask_hp, other=1.0).to(tl.bfloat16).to(tl.float32)
            sin_h = tl.load(Sin_ptr + pos * PE_DIM + offs_hp, mask=mask_hp, other=0.0).to(tl.bfloat16).to(tl.float32)
            rp1 = ((np1 * cos_h - np2 * sin_h).to(tl.bfloat16).to(tl.float32) * INV_SQRT_D).to(tl.bfloat16)
            rp2 = ((np2 * cos_h + np1 * sin_h).to(tl.bfloat16).to(tl.float32) * INV_SQRT_D).to(tl.bfloat16)

            qp_out_base = Q_pe_out + (b_idx * H_Q + pid_row) * PE_DIM
            tl.store(qp_out_base + offs_hp, rp1, mask=mask_hp)
            tl.store(qp_out_base + HALF_PE + offs_hp, rp2, mask=mask_hp)

        elif pid_row == H_Q:
            if DO_WRITE_KV:
                in_b = Fused_in + b_idx * stride_fb
                offs_s = tl.arange(0, BLOCK_STAGE)
                mask_s = offs_s < D_STAGE
                sx = tl.load(in_b + STAGE_OFFSET + offs_s, mask=mask_s, other=0.0).to(tl.float32)
                srrms = tl.rsqrt(tl.sum(sx * sx, axis=0) * (1.0 / D_STAGE) + STAGE_EPS)
                sw = tl.load(W_stage_norm + offs_s, mask=mask_s, other=0.0).to(tl.float32)
                sn = (sx * srrms * sw).to(tl.bfloat16)
                tl.store(S_stage_cache + b_idx * stride_ssb + pos * stride_sst + offs_s, sn, mask=mask_s)

                offs_hp = tl.arange(0, BLOCK_HALF_PE)
                mask_hp = offs_hp < HALF_PE
                kp1 = tl.load(in_b + KPE_OFFSET + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
                kp2 = tl.load(in_b + KPE_OFFSET + HALF_PE + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
                kp_rrms = tl.rsqrt(
                    (tl.sum(kp1 * kp1, axis=0) + tl.sum(kp2 * kp2, axis=0)) * (1.0 / PE_DIM) + KPE_EPS
                )
                wkp1 = tl.load(W_kpe_norm + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
                wkp2 = tl.load(W_kpe_norm + HALF_PE + offs_hp, mask=mask_hp, other=0.0).to(tl.float32)
                nkp1 = (kp1 * kp_rrms * wkp1).to(tl.bfloat16).to(tl.float32)
                nkp2 = (kp2 * kp_rrms * wkp2).to(tl.bfloat16).to(tl.float32)

                cos_h = tl.load(Cos_ptr + pos * PE_DIM + offs_hp, mask=mask_hp, other=1.0).to(tl.bfloat16).to(tl.float32)
                sin_h = tl.load(Sin_ptr + pos * PE_DIM + offs_hp, mask=mask_hp, other=0.0).to(tl.bfloat16).to(tl.float32)
                rkp1 = (nkp1 * cos_h - nkp2 * sin_h).to(tl.bfloat16)
                rkp2 = (nkp2 * cos_h + nkp1 * sin_h).to(tl.bfloat16)

                kp_cache_base = K_pe_cache + b_idx * stride_kpb + pos * stride_kpt
                tl.store(kp_cache_base + offs_hp, rkp1, mask=mask_hp)
                tl.store(kp_cache_base + HALF_PE + offs_hp, rkp2, mask=mask_hp)

        else:
            if HAS_FOX and DO_WRITE_KV:
                offs_h = tl.arange(0, BLOCK_HQ)
                mask_h = offs_h < H_Q
                f_raw = tl.load(
                    Fused_in + b_idx * stride_fb + FORGET_OFFSET + offs_h, mask=mask_h, other=0.0
                ).to(tl.float32)
                f_bias = tl.load(Forget_bias + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                fx = f_raw + f_bias
                log_f = tl.minimum(0.0, fx) - tl.log(1.0 + tl.exp(-tl.abs(fx)))
                if HAS_EOS_JUMP:
                    tok_val = tl.load(Token_ids + b_idx * stride_tb)
                    log_f = log_f + tl.where(tok_val == EOS_ID, EOS_JUMP, 0.0)
                rc = tl.load(Running_c + b_idx * H_Q + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                c_new = rc + log_f
                tl.store(Running_c + b_idx * H_Q + offs_h, c_new, mask=mask_h)
                tl.store(CumC_cache + b_idx * stride_ccb + offs_h * stride_cch + pos, c_new, mask=mask_h)

    @triton.jit
    def _asym_diff_subnorm_gate_kernel(
        Attn_out,
        Lam_src,
        Lam_bias,
        Sub_weight,
        Gate_src,
        Gate_bias,
        Out_merged,
        stride_lb,
        stride_gb,
        LAM_OFFSET: tl.constexpr,
        GATE_OFFSET: tl.constexpr,
        N_HEADS: tl.constexpr,
        N_KV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        Q_PER_KV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SUB_EPS: tl.constexpr,
        IS_ASYM: tl.constexpr,
        GATE_MODE: tl.constexpr,
    ):
        """
        Fused Differential Attention Epilogue (`grid = (B * N_HEADS,)`):
          `diff = out_sig - sigmoid(lam_raw + lam_bias) * out_cm`
          `normed = RMSNorm(diff, weight=Sub_weight, eps=SUB_EPS)`
          `merged = normed * sigmoid(gate_raw + gate_bias)` (when `GATE_MODE in {1, 2}`)
        Replaces 11 eager kernels per layer with 1 register-resident Triton kernel.
        """
        pid = tl.program_id(0)
        b_idx = pid // N_HEADS
        h_idx = pid % N_HEADS
        offs_d = tl.arange(0, HEAD_DIM)

        if IS_ASYM:
            kv_idx = h_idx // GROUP_SIZE
            g_idx = h_idx % GROUP_SIZE
            sig_row = (b_idx * N_KV + kv_idx) * Q_PER_KV + g_idx
            cm_row = (b_idx * N_KV + kv_idx) * Q_PER_KV + GROUP_SIZE
        else:
            sig_row = (b_idx * N_HEADS + h_idx) * 2
            cm_row = sig_row + 1

        out_sig = tl.load(Attn_out + sig_row * HEAD_DIM + offs_d).to(tl.float32)
        out_cm = tl.load(Attn_out + cm_row * HEAD_DIM + offs_d).to(tl.float32)

        lam_raw = tl.load(Lam_src + b_idx * stride_lb + LAM_OFFSET + h_idx).to(tl.float32)
        lam_b = tl.load(Lam_bias + h_idx).to(tl.float32)
        lam_bf = tl.sigmoid(lam_raw + lam_b).to(tl.bfloat16).to(tl.float32)

        diff = (out_sig - lam_bf * out_cm).to(tl.bfloat16).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(diff * diff, axis=0) * (1.0 / HEAD_DIM) + SUB_EPS)
        w_sub = tl.load(Sub_weight + offs_d).to(tl.float32)
        normed = (diff * rrms * w_sub).to(tl.bfloat16)

        if GATE_MODE == 1:
            g_raw = tl.load(Gate_src + b_idx * stride_gb + GATE_OFFSET + h_idx * HEAD_DIM + offs_d).to(tl.float32)
            g_b = tl.load(Gate_bias + h_idx * HEAD_DIM + offs_d).to(tl.float32)
            gate = tl.sigmoid(g_raw + g_b).to(tl.bfloat16)
            out_v = normed * gate
        elif GATE_MODE == 2:
            g_raw = tl.load(Gate_src + b_idx * stride_gb + GATE_OFFSET + h_idx).to(tl.float32)
            g_b = tl.load(Gate_bias + h_idx).to(tl.float32)
            gate = tl.sigmoid(g_raw + g_b).to(tl.bfloat16)
            out_v = normed * gate
        else:
            out_v = normed

        tl.store(Out_merged + pid * HEAD_DIM + offs_d, out_v)

    @triton.jit
    def _swiglu_decode_kernel(
        Proj,
        Out,
        HIDDEN_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        b_idx = tl.program_id(0)
        offs_h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < HIDDEN_DIM
        base_in = Proj + b_idx * (2 * HIDDEN_DIM)
        val = tl.load(base_in + offs_h, mask=mask_h, other=0.0).to(tl.bfloat16)
        gate_f = tl.load(base_in + HIDDEN_DIM + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        silu_g = (gate_f * tl.sigmoid(gate_f)).to(tl.bfloat16)
        tl.store(Out + b_idx * HIDDEN_DIM + offs_h, val * silu_g, mask=mask_h)


def _choose_num_splits(grid_0: int, max_seq_len: int, block_n: int = 64) -> int:
    num_tiles = max(1, (max_seq_len + block_n - 1) // block_n)
    if num_tiles <= 1 or grid_0 >= 256:
        return 1
    ideal = (256 + max(1, grid_0) - 1) // max(1, grid_0)
    return min(num_tiles, max(1, min(64, ideal)))


def _merge_splitk(part_m: torch.Tensor, part_l: torch.Tensor, *part_accs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    # Retained for backward-compatible Python reference calls when active_splits == part_m.shape[1]
    if part_m.shape[1] == 1:
        denom1 = part_l.clamp_min(1e-20)
        return tuple(acc.squeeze(1) / denom1 for acc in part_accs)

    m_max = part_m.max(dim=1, keepdim=True).values
    m_safe = torch.where(torch.isinf(m_max), torch.zeros_like(m_max), m_max)
    scales = torch.exp(part_m - m_safe)
    denom = (part_l * scales).sum(dim=1, keepdim=True).clamp_min(1e-20)
    outs = []
    for acc in part_accs:
        merged = (acc * scales.unsqueeze(-1)).sum(dim=1) / denom
        outs.append(merged)
    return tuple(outs)


class IncrementalDecodeSession:
    """
    Incremental KV-Cache & FoX-State Decode Engine for `DiffLoopLM` with:
      1. FlashMLA-style Grouped-Head BF16 Tensor-Core (`tl.dot`) Split-K Triton kernels
         with early inactive-split exit + adaptive `active_splits` fused Merge kernel.
      2. Fused Multi-Projection Input GEMV (`[W_q; W_stage; W_kpe; W_forget; W_lambda; W_gate]`),
         Fused Prep (`RMSNorm + RoPE + FoX + Cache Write`), Fused `AsymDiff + SubNorm + Gate` Epilogue,
         Fused SwiGLU activation, and pre-allocated bank buffers (`read_buffer_inference`).
      3. Automatic `torch.cuda.CUDAGraph` capture & replay (`use_cuda_graph=True`) and zero-VRAM
         CPU-pinned `CausalEngram` prefetch into a static GPU staging buffer.
    """

    def __init__(
        self,
        model: DiffLoopLM,
        batch_size: int,
        max_seq_len: int,
        active_loops: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        enable_fox_pruning: bool = True,
        use_cuda_graph: bool = True,
        offload_engram_to_cpu: bool = False,
        enable_ase: bool = False,
    ) -> None:
        self.model = model
        self.cfg = model.config
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.loops = self.cfg.num_loops if active_loops is None else active_loops
        self.dtype = dtype
        req_dev = torch.device(device)
        if req_dev.type == "cuda" and req_dev.index is None and torch.cuda.is_available():
            req_dev = torch.device("cuda", torch.cuda.current_device())
        self.device = req_dev
        self.prune_thresh = -24.0 if enable_fox_pruning else -1.0e30
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")

        self._pos = 0
        self.pos_tensor = torch.zeros((1,), device=self.device, dtype=torch.int64)
        self.key_start_pos = torch.zeros((batch_size,), device=self.device, dtype=torch.int32)
        self._has_left_pad = False

        if self.cfg.is_sublayer_delta_residual or isinstance(model.residuals, CumulativeRDDiffMHARRouter):
            raise ValueError("IncrementalDecodeSession targets the locked 1G Cumulative Diff-AttnRes / Standard backbone")
        if self.cfg.tala_base_dim > 384 and self.cfg.kv_mode == "tala_mla":
            raise ValueError("Grouped-Head TALA-MLA Triton kernel supports tala_base_dim <= 384 (6 x 64 chunks)")

        # Pre-warm RoPE cos/sin caches in float32 up to max_seq_len + 64 so direct slicing is static & CUDA-Graph safe
        # while preserving the caller's existing `inv_freq` tensor when already on `self.device`.
        def _ensure_rope_fp32(rope_mod: RotaryEmbedding) -> None:
            if rope_mod.inv_freq.dtype != torch.float32 or rope_mod.inv_freq.device != self.device:
                inv_f = 1.0 / (
                    rope_mod.theta
                    ** (torch.arange(0, rope_mod.head_dim, 2, device=self.device, dtype=torch.float32) / rope_mod.head_dim)
                )
                rope_mod.register_buffer("inv_freq", inv_f, persistent=False)
                rope_mod._cos_cached = None
                rope_mod._sin_cached = None
            if (
                rope_mod._cos_cached is None
                or rope_mod._seq_len_cached < max_seq_len + 64
                or rope_mod._cos_cached.device != self.device
                or rope_mod._cos_cached.dtype != torch.float32
                or rope_mod._sin_cached is None
                or rope_mod._sin_cached.device != self.device
                or rope_mod._sin_cached.dtype != torch.float32
            ):
                rope_mod._build_cache(max(rope_mod._seq_len_cached, max_seq_len + 64, 128), self.device)

        _ensure_rope_fp32(model.rope)

        # Enumerate effective execution schedule: list of (block, slot_id, read_site_idx, add_loop_emb, recurloop_tr_idx)
        self.exec_plan: list[tuple[DiffLoopBlock, int, int | None, torch.Tensor | None, int | None]] = []
        self.middle_block_idx: list[int | None] = []
        self.kv_cache_slot: list[int] = []
        self.writes_kv: list[bool] = []
        next_cache_slot = 0
        mid_loop0_cache_slot: dict[int, int] = {}

        site_idx = 0
        for blk in model.begin:
            self.exec_plan.append((blk, 0, site_idx, None, None))
            self.middle_block_idx.append(None)
            self.kv_cache_slot.append(next_cache_slot)
            self.writes_kv.append(True)
            next_cache_slot += 1
            site_idx += 1

        has_bridge = (model.recurloop_bridge is not None) or (model.xtoken_bridge is not None)
        for loop_id in range(self.loops):
            l_emb = (
                model.loop_embedding[loop_id].detach().to(device=self.device, dtype=self.dtype).view(1, 1, -1)
                if self.cfg.num_loops > 1
                else None
            )
            for m_idx, blk in enumerate(model.middle):
                tr_idx = (
                    (loop_id - 1)
                    if (m_idx == 0 and loop_id >= 1 and has_bridge)
                    else None
                )
                self.exec_plan.append((blk, loop_id, site_idx, l_emb if m_idx == 0 else None, tr_idx))
                self.middle_block_idx.append(m_idx)
                if self.cfg.use_loop_shared_mla and loop_id >= 1:
                    self.kv_cache_slot.append(mid_loop0_cache_slot[m_idx])
                    self.writes_kv.append(False)
                else:
                    if loop_id == 0:
                        mid_loop0_cache_slot[m_idx] = next_cache_slot
                    self.kv_cache_slot.append(next_cache_slot)
                    self.writes_kv.append(True)
                    next_cache_slot += 1
                site_idx += 1

        end_site_base = self.cfg.begin_layers + self.cfg.middle_layers * self.cfg.num_loops
        is_trunc = self.loops < self.cfg.num_loops
        tail_per_exit = self.cfg.end_layers + 1
        exit_tail_base = end_site_base + self.loops * tail_per_exit

        for e_idx, blk in enumerate(model.end):
            if self.cfg.multi_exit_residuals:
                e_site: int | None = exit_tail_base + e_idx
            elif is_trunc:
                e_site = None
            else:
                e_site = end_site_base + e_idx
            self.exec_plan.append((blk, 0, e_site, None, None))
            self.middle_block_idx.append(None)
            self.kv_cache_slot.append(next_cache_slot)
            self.writes_kv.append(True)
            next_cache_slot += 1

        if self.cfg.multi_exit_residuals:
            self.final_read_site: int | None = exit_tail_base + self.cfg.end_layers
        elif is_trunc:
            self.final_read_site = None
        else:
            self.final_read_site = model.num_read_sites - 1

        for blk, _, _, _, _ in self.exec_plan:
            pe_r = blk.attn.pe_rope
            if pe_r is not None:
                _ensure_rope_fp32(pe_r)

        self.num_eff_layers = len(self.exec_plan)
        self.num_kv_slots = next_cache_slot
        self.is_absorbed_mla = self.cfg.kv_mode == "tala_mla"
        self.has_canon_qk = bool(self.cfg.use_canon_qk)
        self._ase_enabled = bool(enable_ase and self.loops >= 1 and self.cfg.middle_layers >= 1)
        self.enable_ase = self._ase_enabled
        self._ase_post_middle_eff_idx = (
            self.cfg.begin_layers + self.loops * self.cfg.middle_layers - 1
            if (self.loops >= 1 and self.cfg.middle_layers >= 1)
            else -1
        )
        self._ase_unit_buf: torch.Tensor | None = (
            torch.zeros((batch_size, 1, self.cfg.dim), device=self.device, dtype=torch.float32)
            if self._ase_enabled
            else None
        )
        self._ase_scale_buf: torch.Tensor | None = (
            torch.zeros((batch_size, 1, 1), device=self.device, dtype=torch.float32)
            if self._ase_enabled
            else None
        )

        # Static pre-allocated residual state bank buffers for zero-stack, zero-allocation decode readout
        self._decode_v_buf = torch.empty(
            (self.num_eff_layers + 1, batch_size, self.cfg.dim), device=self.device, dtype=self.dtype
        )
        self._decode_k_buf = torch.empty(
            (self.num_eff_layers + 1, batch_size, self.cfg.dim), device=self.device, dtype=self.dtype
        )

        # Allocate KV / Latent + FoX caches (`num_kv_slots` == 8 for all R={1,2,3} when `use_loop_shared_mla=True`!)
        if self.is_absorbed_mla:
            self.c_base_cache: torch.Tensor | None = torch.empty(
                (batch_size, max_seq_len, self.cfg.tala_base_dim), device=self.device, dtype=self.dtype
            )
            self.s_stage_caches = [
                torch.empty((batch_size, max_seq_len, self.cfg.tala_stage_dim), device=self.device, dtype=self.dtype)
                for _ in range(self.num_kv_slots)
            ]
            self.s_stage_v_caches = (
                [
                    torch.empty((batch_size, max_seq_len, self.cfg.tala_stage_dim), device=self.device, dtype=self.dtype)
                    for _ in range(self.num_kv_slots)
                ]
                if self.has_canon_qk
                else []
            )
            self.k_pe_caches = (
                [
                    torch.empty((batch_size, max_seq_len, self.cfg.tala_rope_dim), device=self.device, dtype=self.dtype)
                    for _ in range(self.num_kv_slots)
                ]
                if self.cfg.tala_rope_dim > 0
                else []
            )
            self.k_caches: list[torch.Tensor] = []
            self.v_caches: list[torch.Tensor] = []
        else:
            self.c_base_cache = None
            self.s_stage_caches = []
            self.s_stage_v_caches = []
            self.k_pe_caches = []
            self.k_caches = [
                torch.empty(
                    (batch_size, max_seq_len, self.cfg.n_kv_heads, self.cfg.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.num_kv_slots)
            ]
            self.v_caches = [
                torch.empty(
                    (batch_size, max_seq_len, self.cfg.n_kv_heads, self.cfg.head_dim),
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.num_kv_slots)
            ]

        first_attn = self.exec_plan[0][0].attn
        self.total_q_heads = first_attn.total_q_heads
        self.has_fox = self.cfg.use_fox and first_attn.forget_proj is not None
        self.has_row_fox = bool(self.cfg.use_row_fox_temp and self.has_fox)
        if self.has_fox:
            self.cum_c_caches = [
                torch.empty((batch_size, self.total_q_heads, max_seq_len), device=self.device, dtype=torch.float32)
                for _ in range(self.num_kv_slots)
            ]
            self.running_c = [
                torch.zeros((batch_size, self.total_q_heads), device=self.device, dtype=torch.float32)
                for _ in range(self.num_kv_slots)
            ]
        else:
            self.cum_c_caches = []
            self.running_c = []
        self._dummy_c = torch.zeros((1,), device=self.device, dtype=torch.float32)
        if self.cfg.use_eos_doc_reset:
            self._eos_fox_jump = -80.0
        elif self.cfg.use_hard_doc_mask:
            self._eos_fox_jump = -32.0
        else:
            self._eos_fox_jump = 0.0
        self.prev_loop_exits = (
            [
                torch.zeros((batch_size, 1, self.cfg.dim), device=self.device, dtype=self.dtype)
                for _ in range(max(0, self.loops - 1))
            ]
            if has_bridge
            else []
        )
        self.canon_qk_prev1 = (
            [
                torch.zeros((batch_size, 1, self.cfg.dim), device=self.device, dtype=self.dtype)
                for _ in range(self.num_eff_layers)
            ]
            if self.has_canon_qk
            else []
        )
        self.canon_qk_prev2 = (
            [
                torch.zeros((batch_size, 1, self.cfg.dim), device=self.device, dtype=self.dtype)
                for _ in range(self.num_eff_layers)
            ]
            if self.has_canon_qk
            else []
        )

        # Pre-allocate Split-K & Merge workspace buffers (reused across all layers & CUDA-Graph safe!)
        bh = batch_size * self.total_q_heads
        grid_0 = batch_size if self.is_absorbed_mla else (batch_size * self.cfg.n_kv_heads)
        self.num_splits = _choose_num_splits(grid_0, max_seq_len, block_n=64)
        self.part_m = torch.empty((bh, self.num_splits), device=self.device, dtype=torch.float32)
        self.part_l = torch.empty((bh, self.num_splits), device=self.device, dtype=torch.float32)
        if self.is_absorbed_mla:
            self.part_b: torch.Tensor | None = torch.empty(
                (bh, self.num_splits, self.cfg.tala_base_dim), device=self.device, dtype=torch.float32
            )
            self.part_s: torch.Tensor | None = torch.empty(
                (bh, self.num_splits, self.cfg.tala_stage_dim), device=self.device, dtype=torch.float32
            )
            self.part_acc: torch.Tensor | None = None
            self._bar_bs_buf: torch.Tensor | None = torch.empty(
                (bh, self.cfg.tala_base_dim + self.cfg.tala_stage_dim), device=self.device, dtype=self.dtype
            )
            self._merged_gqa_buf: torch.Tensor | None = None
        else:
            self.part_b = None
            self.part_s = None
            self.part_acc = torch.empty(
                (bh, self.num_splits, self.cfg.head_dim), device=self.device, dtype=torch.float32
            )
            self._bar_bs_buf = None
            self._merged_gqa_buf = torch.empty(
                (bh, self.cfg.head_dim), device=self.device, dtype=self.dtype
            )

        self._q_nope_buf = (
            torch.empty((batch_size, self.total_q_heads, first_attn.nope_dim), device=self.device, dtype=self.dtype)
            if self.is_absorbed_mla
            else None
        )
        self._q_pe_buf = (
            torch.empty((batch_size, self.total_q_heads, max(1, first_attn.pe_dim)), device=self.device, dtype=self.dtype)
            if (self.is_absorbed_mla and first_attn.pe_dim > 0)
            else None
        )
        self._merged_epilogue_buf = torch.empty(
            (batch_size, self.cfg.n_heads * self.cfg.head_dim), device=self.device, dtype=self.dtype
        )
        self._swiglu_out_buf = torch.empty(
            (batch_size, 1, self.cfg.mlp_hidden_dim), device=self.device, dtype=self.dtype
        )

        # Pre-cache per-pass scale vectors in `self.dtype` so `.to(self.dtype)` isn't re-launched every token
        self._attn_out_scales: list[torch.Tensor] = []
        self._ffn_out_scales: list[torch.Tensor] = []
        for blk, slot_id, _, _, _ in self.exec_plan:
            s = slot_id % blk.num_slots
            self._attn_out_scales.append(blk.attn_out_scale[s].detach().to(device=self.device, dtype=self.dtype).view(1, 1, -1))
            self._ffn_out_scales.append(blk.ffn_out_scale[s].detach().to(device=self.device, dtype=self.dtype).view(1, 1, -1))

        # Pre-extract absorbed linear weights `(W_k_base, W_v_base, W_k_stage, W_v_stage)` AND pre-concatenated
        # `(wk_bs_4d, wv_bs_4d)` `(1, n_kv, ...)` for single-matmul Query Absorption & Value Reconstruction!
        self.absorbed_weights: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.absorbed_wk_bs_4d: list[torch.Tensor] = []
        self.absorbed_wv_bs_4d: list[torch.Tensor] = []
        if self.is_absorbed_mla:
            for blk, slot_id, _, _, _ in self.exec_plan:
                attn = blk.attn
                slot = slot_id % blk.num_slots
                n_kv = attn.n_kv_heads
                d_nope = attn.nope_dim
                d_h = attn.head_dim
                wb_eff, ws_eff = attn.effective_tala_mla_kv_weights(slot=slot)
                wb = wb_eff.detach().to(device=self.device, dtype=self.dtype)
                ws = ws_eff.detach().to(device=self.device, dtype=self.dtype)
                wk_b = wb[: n_kv * d_nope, :].view(n_kv, d_nope, self.cfg.tala_base_dim).contiguous()
                wv_b = wb[n_kv * d_nope :, :].view(n_kv, d_h, self.cfg.tala_base_dim).contiguous()
                wk_s = ws[: n_kv * d_nope, :].view(n_kv, d_nope, self.cfg.tala_stage_dim).contiguous()
                wv_s = ws[n_kv * d_nope :, :].view(n_kv, d_h, self.cfg.tala_stage_dim).contiguous()
                self.absorbed_weights.append((wk_b, wv_b, wk_s, wv_s))
                self.absorbed_wk_bs_4d.append(torch.cat((wk_b, wk_s), dim=-1).contiguous().unsqueeze(0))
                self.absorbed_wv_bs_4d.append(torch.cat((wv_b, wv_s), dim=-1).transpose(1, 2).contiguous().unsqueeze(0))

        # Pre-concatenate Fused Input GEMV weights `[W_q; W_stage?; W_kpe?; W_forget?; W_lambda?; W_gate?]`
        # (deduplicated across shared `(block, slot, do_write_kv)` keys) when `is_absorbed_mla and not has_canon_qk`!
        self.can_fuse_decode_in = bool(
            self.is_absorbed_mla
            and (not self.has_canon_qk)
            and first_attn.attn_mode in {"gqa", "asym_diff", "sym_diff_v2"}
        )
        self.can_fuse_mla_prep = bool(
            self.can_fuse_decode_in
            and self.cfg.use_qk_norm
            and first_attn.pe_dim > 0
            and (first_attn.pe_dim % 2 == 0)
            and first_attn.pe_dim <= 128
            and first_attn.nope_dim <= 256
            and self.cfg.tala_stage_dim <= 256
        )
        self.can_fuse_diff_epilogue = bool(
            first_attn.attn_mode in {"asym_diff", "sym_diff_v2"}
            and isinstance(first_attn.sub_norm, nn.RMSNorm)
            and self.cfg.attn_output_gate in {"none", "elem_sigmoid", "headwise_sigmoid"}
            and ((self.cfg.head_dim & (self.cfg.head_dim - 1)) == 0)
        )
        if self.cfg.attn_output_gate == "elem_sigmoid":
            self._epilogue_gate_mode = 1
        elif self.cfg.attn_output_gate == "headwise_sigmoid":
            self._epilogue_gate_mode = 2
        else:
            self._epilogue_gate_mode = 0

        self._fused_in_weights: list[torch.Tensor | None] = [None] * self.num_eff_layers
        self._fused_in_offsets: list[dict[str, int]] = [{} for _ in range(self.num_eff_layers)]
        if self.can_fuse_decode_in:
            dedup_cache: dict[tuple[int, int, bool], tuple[torch.Tensor, dict[str, int]]] = {}
            for eff_idx, (blk, slot_id, _, _, _) in enumerate(self.exec_plan):
                attn = blk.attn
                slot = slot_id % blk.num_slots
                do_write_kv = self.writes_kv[eff_idx]
                key = (id(blk), slot, do_write_kv)
                if key not in dedup_cache:
                    w_slot = 0 if attn.is_loop_shared_mla else slot
                    w_parts: list[torch.Tensor] = []
                    offs: dict[str, int] = {}
                    cur = 0

                    q_dim = attn.total_q_heads * attn.head_dim
                    offs["q_off"] = cur
                    offs["q_end"] = cur + q_dim
                    w_parts.append(attn.q_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                    cur += q_dim

                    if do_write_kv:
                        assert attn.tala_stage_projs is not None
                        offs["stage_off"] = cur
                        offs["stage_end"] = cur + self.cfg.tala_stage_dim
                        w_parts.append(attn.tala_stage_projs[w_slot].weight.detach().to(device=self.device, dtype=self.dtype))
                        cur += self.cfg.tala_stage_dim
                        if attn.pe_dim > 0:
                            assert attn.k_pe_projs is not None
                            offs["kpe_off"] = cur
                            offs["kpe_end"] = cur + attn.pe_dim
                            w_parts.append(attn.k_pe_projs[w_slot].weight.detach().to(device=self.device, dtype=self.dtype))
                            cur += attn.pe_dim
                    else:
                        offs["stage_off"] = 0
                        offs["stage_end"] = 0
                        offs["kpe_off"] = 0
                        offs["kpe_end"] = 0

                    if self.has_fox and do_write_kv:
                        assert attn.forget_proj is not None
                        offs["forget_off"] = cur
                        offs["forget_end"] = cur + attn.total_q_heads
                        w_parts.append(attn.forget_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                        cur += attn.total_q_heads
                    else:
                        offs["forget_off"] = 0
                        offs["forget_end"] = 0

                    if attn.lambda_proj is not None:
                        offs["lam_off"] = cur
                        offs["lam_end"] = cur + attn.n_heads
                        w_parts.append(attn.lambda_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                        cur += attn.n_heads
                    else:
                        offs["lam_off"] = 0
                        offs["lam_end"] = 0

                    if attn.out_gate_proj is not None:
                        g_dim = attn.out_gate_proj.out_features
                        offs["gate_off"] = cur
                        offs["gate_end"] = cur + g_dim
                        w_parts.append(attn.out_gate_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                        cur += g_dim
                    else:
                        offs["gate_off"] = 0
                        offs["gate_end"] = 0

                    w_cat = torch.cat(w_parts, dim=0).contiguous()
                    dedup_cache[key] = (w_cat, offs)
                w_c, o_c = dedup_cache[key]
                self._fused_in_weights[eff_idx] = w_c
                self._fused_in_offsets[eff_idx] = o_c

        # CUDA Graph state
        self._cuda_graph: torch.cuda.CUDAGraph | None = None
        self._graph_token_buf = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        self._graph_logits_out: torch.Tensor | None = None

        # CausalEngram rolling N-gram context + zero-VRAM CPU-pinned table offload state
        self.engram_eff_indices: list[int] = [
            idx for idx, (blk, _, _, _, _) in enumerate(self.exec_plan) if blk.engram is not None
        ]
        self.has_engram = len(self.engram_eff_indices) > 0
        self.offload_engram_to_cpu = bool(offload_engram_to_cpu and self.has_engram)
        self.engram_ctx_window = max(
            (
                self.exec_plan[idx][0].engram.context_window
                for idx in self.engram_eff_indices
                if self.exec_plan[idx][0].engram is not None
            ),
            default=0,
        )
        self._engram_cpu_pinned_bufs: dict[int, torch.Tensor] = {}
        self._engram_staged_bufs: dict[int, torch.Tensor] = {}
        self._engram_prev_ids_cpu: torch.Tensor | None = None
        self._engram_ext_ids_cpu: torch.Tensor | None = None
        self._engram_shifted_cpu: torch.Tensor | None = None
        self._engram_tok_cpu_buf: torch.Tensor | None = None
        self._engram_b1_idx_buf: torch.Tensor | None = None
        self._engram_b1_specs: dict[
            int, tuple[int, int, int, bool, bool, float, list[tuple[int, tuple[int, ...], tuple[int, ...]]]]
        ] = {}
        self._engram_prev_ids_dev: torch.Tensor | None = None
        self._engram_copy_stream: torch.cuda.Stream | None = None

        if self.has_engram:
            if self.offload_engram_to_cpu:
                moved_from_cuda = False
                max_ord = 1
                max_heads = 1
                for eff_idx in self.engram_eff_indices:
                    eng = self.exec_plan[eff_idx][0].engram
                    assert eng is not None
                    max_ord = max(max_ord, eng.max_order)
                    max_heads = max(max_heads, eng.total_heads)
                    head_specs: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
                    p_list = eng._prime_mat_cpu.tolist()
                    o_list = eng._offset_mat_cpu.tolist()
                    col_i = 0
                    for ord_v in eng.orders:
                        for _ in range(eng.num_hashes):
                            p_t = tuple(int(p_list[lag_i][col_i]) for lag_i in range(ord_v))
                            o_t = tuple(int(o_list[lag_i][col_i]) for lag_i in range(ord_v))
                            head_specs.append((int(ord_v), p_t, o_t))
                            col_i += 1
                    self._engram_b1_specs[eff_idx] = (
                        int(eng.config.vocab_size + 17),
                        int(eng.table_size),
                        int(eng.config.eos_token_id),
                        bool(eng.use_eos_mask),
                        bool(eng.v2_init),
                        float(eng.agg_scale),
                        head_specs,
                    )
                    tbl_w = eng.memory_table.weight
                    is_engram_tbl = bool(getattr(tbl_w, "_is_engram_table", False))
                    if tbl_w.is_cuda:
                        moved_from_cuda = True
                    need_move = (
                        tbl_w.device.type != "cpu"
                        or tbl_w.dtype != self.dtype
                        or (self.device.type == "cuda" and not tbl_w.is_pinned())
                    )
                    if need_move:
                        cpu_w = tbl_w.detach().to(device="cpu", dtype=self.dtype)
                        if self.device.type == "cuda":
                            cpu_w = cpu_w.pin_memory()
                        new_param = nn.Parameter(cpu_w, requires_grad=False)
                        new_param._no_muon = True  # type: ignore[attr-defined]
                        if is_engram_tbl:
                            new_param._is_engram_table = True  # type: ignore[attr-defined]
                        eng.memory_table.weight = new_param
                        del tbl_w

                    cpu_buf = torch.zeros((batch_size, 1, eng.engram_dim), device="cpu", dtype=self.dtype)
                    if self.device.type == "cuda":
                        cpu_buf = cpu_buf.pin_memory()
                    self._engram_cpu_pinned_bufs[eff_idx] = cpu_buf
                    self._engram_staged_bufs[eff_idx] = torch.zeros(
                        (batch_size, 1, eng.engram_dim), device=self.device, dtype=self.dtype
                    )

                self._engram_prev_ids_cpu = torch.full(
                    (batch_size, self.engram_ctx_window), -1, device="cpu", dtype=torch.int64
                )
                self._engram_ext_ids_cpu = torch.full(
                    (batch_size, self.engram_ctx_window + 1), -1, device="cpu", dtype=torch.int64
                )
                self._engram_shifted_cpu = torch.empty((batch_size, max_ord), device="cpu", dtype=torch.int64)
                self._engram_b1_idx_buf = torch.empty((max_heads,), device="cpu", dtype=torch.int64)
                tok_c = torch.zeros((batch_size, 1), device="cpu", dtype=torch.int64)
                if self.device.type == "cuda":
                    tok_c = tok_c.pin_memory()
                self._engram_tok_cpu_buf = tok_c
                if self.device.type == "cuda":
                    self._engram_copy_stream = torch.cuda.Stream(device=self.device)
                    if moved_from_cuda:
                        gc.collect()
                        torch.cuda.empty_cache()
            else:
                for eff_idx in self.engram_eff_indices:
                    eng = self.exec_plan[eff_idx][0].engram
                    assert eng is not None
                    tbl_w = eng.memory_table.weight
                    if tbl_w.device != self.device or tbl_w.dtype != self.dtype:
                        is_engram_tbl = bool(getattr(tbl_w, "_is_engram_table", False))
                        dev_w = nn.Parameter(tbl_w.detach().to(device=self.device, dtype=self.dtype), requires_grad=False)
                        dev_w._no_muon = True  # type: ignore[attr-defined]
                        if is_engram_tbl:
                            dev_w._is_engram_table = True  # type: ignore[attr-defined]
                        eng.memory_table.weight = dev_w
                self._engram_prev_ids_dev = torch.full(
                    (batch_size, self.engram_ctx_window), -1, device=self.device, dtype=torch.int64
                )

    @property
    def pos(self) -> int:
        return self._pos

    @pos.setter
    def pos(self, value: int) -> None:
        self._pos = int(value)
        self.pos_tensor.fill_(int(value))

    def cache_bytes(self) -> dict[str, int]:
        kv_bytes = 0
        if self.c_base_cache is not None:
            kv_bytes += self.c_base_cache.numel() * self.c_base_cache.element_size()
        for t in (*self.s_stage_caches, *self.s_stage_v_caches, *self.k_pe_caches, *self.k_caches, *self.v_caches):
            kv_bytes += t.numel() * t.element_size()
        fox_bytes = sum(t.numel() * t.element_size() for t in self.cum_c_caches)
        denom_toks = max(1, self.batch_size * self.max_seq_len)
        return {
            "kv_cache_bytes_total": kv_bytes,
            "fox_decay_bytes_total": fox_bytes,
            "total_cache_bytes": kv_bytes + fox_bytes,
            "kv_bytes_per_token": kv_bytes // denom_toks,
            "total_bytes_per_token": (kv_bytes + fox_bytes) // denom_toks,
        }

    def reset(self) -> None:
        self.pos = 0
        self.key_start_pos.zero_()
        self._has_left_pad = False
        for rc in self.running_c:
            rc.zero_()
        for ple in self.prev_loop_exits:
            ple.zero_()
        for p1 in self.canon_qk_prev1:
            p1.zero_()
        for p2 in self.canon_qk_prev2:
            p2.zero_()
        if self._engram_prev_ids_cpu is not None:
            self._engram_prev_ids_cpu.fill_(-1)
        if self._engram_ext_ids_cpu is not None:
            self._engram_ext_ids_cpu.fill_(-1)
        if self._engram_prev_ids_dev is not None:
            self._engram_prev_ids_dev.fill_(-1)
        for s_buf in self._engram_staged_bufs.values():
            s_buf.zero_()

    @torch.no_grad()
    def refresh_weights_inplace(self) -> None:
        """
        Refreshes pre-absorbed MLA weights, fused decode input projections, loop embeddings, and output scales
        IN-PLACE after external parameter updates (e.g. RLVR steps), keeping captured CUDA Graphs valid.
        """
        for eff_idx, (blk, slot_id, _, l_emb, _) in enumerate(self.exec_plan):
            slot = slot_id % blk.num_slots
            self._attn_out_scales[eff_idx].copy_(
                blk.attn_out_scale[slot].detach().to(device=self.device, dtype=self.dtype).view(1, 1, -1)
            )
            self._ffn_out_scales[eff_idx].copy_(
                blk.ffn_out_scale[slot].detach().to(device=self.device, dtype=self.dtype).view(1, 1, -1)
            )
            if l_emb is not None and self.cfg.num_loops > 1:
                l_emb.copy_(
                    self.model.loop_embedding[slot_id].detach().to(device=self.device, dtype=self.dtype).view(1, 1, -1)
                )

            attn = blk.attn
            if self.is_absorbed_mla:
                n_kv = attn.n_kv_heads
                d_nope = attn.nope_dim
                d_h = attn.head_dim
                wb_eff, ws_eff = attn.effective_tala_mla_kv_weights(slot=slot)
                wb = wb_eff.detach().to(device=self.device, dtype=self.dtype)
                ws = ws_eff.detach().to(device=self.device, dtype=self.dtype)
                wk_b = wb[: n_kv * d_nope, :].view(n_kv, d_nope, self.cfg.tala_base_dim)
                wv_b = wb[n_kv * d_nope :, :].view(n_kv, d_h, self.cfg.tala_base_dim)
                wk_s = ws[: n_kv * d_nope, :].view(n_kv, d_nope, self.cfg.tala_stage_dim)
                wv_s = ws[n_kv * d_nope :, :].view(n_kv, d_h, self.cfg.tala_stage_dim)
                dst_wkb, dst_wvb, dst_wks, dst_wvs = self.absorbed_weights[eff_idx]
                dst_wkb.copy_(wk_b)
                dst_wvb.copy_(wv_b)
                dst_wks.copy_(wk_s)
                dst_wvs.copy_(wv_s)
                self.absorbed_wk_bs_4d[eff_idx].copy_(torch.cat((wk_b, wk_s), dim=-1).unsqueeze(0))
                self.absorbed_wv_bs_4d[eff_idx].copy_(torch.cat((wv_b, wv_s), dim=-1).transpose(1, 2).unsqueeze(0))

        if self.can_fuse_decode_in:
            seen_keys: set[tuple[int, int, bool]] = set()
            for eff_idx, (blk, slot_id, _, _, _) in enumerate(self.exec_plan):
                attn = blk.attn
                slot = slot_id % blk.num_slots
                do_write_kv = self.writes_kv[eff_idx]
                key = (id(blk), slot, do_write_kv)
                dst_wcat = self._fused_in_weights[eff_idx]
                if key in seen_keys or dst_wcat is None:
                    continue
                seen_keys.add(key)
                w_slot = 0 if attn.is_loop_shared_mla else slot
                w_parts: list[torch.Tensor] = [attn.q_proj.weight.detach().to(device=self.device, dtype=self.dtype)]
                if do_write_kv:
                    assert attn.tala_stage_projs is not None
                    w_parts.append(attn.tala_stage_projs[w_slot].weight.detach().to(device=self.device, dtype=self.dtype))
                    if attn.pe_dim > 0:
                        assert attn.k_pe_projs is not None
                        w_parts.append(attn.k_pe_projs[w_slot].weight.detach().to(device=self.device, dtype=self.dtype))
                if self.has_fox and do_write_kv:
                    assert attn.forget_proj is not None
                    w_parts.append(attn.forget_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                if attn.lambda_proj is not None:
                    w_parts.append(attn.lambda_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                if attn.out_gate_proj is not None:
                    w_parts.append(attn.out_gate_proj.weight.detach().to(device=self.device, dtype=self.dtype))
                dst_wcat.copy_(torch.cat(w_parts, dim=0))

    def _stage_offloaded_engram_decode_step(
        self,
        token_ids: torch.Tensor,
        *,
        advance_prev: bool = True,
        on_current_stream: bool = False,
        sync_current_stream: bool = False,
    ) -> None:
        assert (
            self.offload_engram_to_cpu
            and self._engram_prev_ids_cpu is not None
            and self._engram_ext_ids_cpu is not None
            and self._engram_shifted_cpu is not None
            and self._engram_tok_cpu_buf is not None
        )
        bsz = self.batch_size
        k_win = self.engram_ctx_window
        if token_ids.device.type == "cpu" and token_ids.dtype == torch.int64:
            tok_cpu = token_ids
        else:
            self._engram_tok_cpu_buf.copy_(token_ids.detach())
            tok_cpu = self._engram_tok_cpu_buf

        if bsz == 1 and self._engram_b1_idx_buf is not None:
            t0 = int(tok_cpu[0, 0])
            prev_row = self._engram_prev_ids_cpu[0].tolist() if k_win > 0 else []
            idx_buf = self._engram_b1_idx_buf

            for eff_idx in self.engram_eff_indices:
                eng = self.exec_plan[eff_idx][0].engram
                assert eng is not None
                base_sentinel, tbl_sz, eos_id, use_eos, is_v2, agg_sc, h_specs = self._engram_b1_specs[eff_idx]
                s_vals = [t0 + 1]
                for lag in range(1, eng.max_order):
                    raw_l = prev_row[k_win - lag]
                    s_vals.append((base_sentinel + lag) if raw_l < 0 else (raw_l + 1))

                n_valid = 0
                for ord_v, p_t, o_t in h_specs:
                    if use_eos:
                        if t0 == eos_id:
                            continue
                        crossed = False
                        for lag in range(1, ord_v - 1):
                            if prev_row[k_win - lag] == eos_id:
                                crossed = True
                                break
                        if crossed:
                            continue
                    acc_i = s_vals[0] * p_t[0]
                    for lag in range(1, ord_v):
                        acc_i ^= s_vals[lag] * p_t[lag] + o_t[lag]
                    acc_i ^= acc_i >> 16
                    if acc_i < 0:
                        acc_i = -acc_i
                    idx_buf[n_valid] = acc_i % tbl_sz
                    n_valid += 1

                dst_pin = self._engram_cpu_pinned_bufs[eff_idx]
                if n_valid == 0:
                    dst_pin.zero_()
                else:
                    rows = eng.memory_table.weight.index_select(0, idx_buf[:n_valid])
                    if eng.has_overlay():
                        ov_rows = eng.lookup_overlay(
                            idx_buf[:n_valid], out_dtype=rows.dtype, target_device=rows.device
                        )
                        if ov_rows is not None:
                            rows = rows + ov_rows
                    if is_v2:
                        vec = (rows.float().sum(dim=0) * agg_sc).to(dtype=self.dtype)
                    else:
                        vec = (rows.sum(dim=0) / float(eng.total_heads)).to(dtype=self.dtype)
                    dst_pin.view(-1).copy_(vec)

            if advance_prev and k_win > 0:
                for j_p in range(k_win - 1):
                    self._engram_prev_ids_cpu[0, j_p] = prev_row[j_p + 1]
                self._engram_prev_ids_cpu[0, k_win - 1] = t0
        else:
            ext = self._engram_ext_ids_cpu
            if k_win > 0:
                ext[:, :k_win].copy_(self._engram_prev_ids_cpu)
            ext[:, k_win : k_win + 1].copy_(tok_cpu)

            for eff_idx in self.engram_eff_indices:
                eng = self.exec_plan[eff_idx][0].engram
                assert eng is not None
                base_sentinel = eng.config.vocab_size + 17
                sh = self._engram_shifted_cpu[:, : eng.max_order]
                sh[:, 0] = ext[:, k_win] + 1
                for lag in range(1, eng.max_order):
                    raw_l = ext[:, k_win - lag]
                    sh[:, lag] = torch.where(raw_l < 0, base_sentinel + lag, raw_l + 1)

                p_mat = eng._prime_mat_cpu
                o_mat = eng._offset_mat_cpu
                acc = sh[:, 0:1] * p_mat[0]  # (B, M)
                for lag in range(1, eng.max_order):
                    acc.bitwise_xor_(sh[:, lag : lag + 1] * p_mat[lag] + o_mat[lag])
                acc.bitwise_xor_(acc >> 16)
                acc.abs_()
                indices = acc.remainder_(int(eng.table_size))  # (B, M)

                if eng.use_eos_mask:
                    eos_id = int(eng.config.eos_token_id)
                    not_eos = ext != eos_id  # (B, K + 1)
                    ord_masks: list[torch.Tensor] = []
                    for order in eng.orders:
                        ord_valid = not_eos[:, k_win]
                        for lag in range(1, order - 1):
                            ord_valid = ord_valid & not_eos[:, k_win - lag]
                        ord_masks.append(ord_valid.unsqueeze(-1).expand(bsz, eng.num_hashes))
                    valid_m = torch.cat(ord_masks, dim=-1)  # (B, M)
                    safe_idx = torch.where(valid_m, indices, 0)
                    mem_vecs = F.embedding(safe_idx, eng.memory_table.weight)  # (B, M, D)
                    if eng.has_overlay():
                        ov_vecs = eng.lookup_overlay(
                            safe_idx, out_dtype=mem_vecs.dtype, target_device=mem_vecs.device
                        )
                        if ov_vecs is not None:
                            mem_vecs = mem_vecs + ov_vecs
                    if eng.v2_init:
                        masked_f = mem_vecs.float() * valid_m.unsqueeze(-1).to(dtype=torch.float32)
                        ret_cpu = (masked_f.sum(dim=1, keepdim=True) * eng.agg_scale).to(dtype=self.dtype)
                    else:
                        ret_cpu = (mem_vecs * valid_m.unsqueeze(-1).to(dtype=mem_vecs.dtype)).mean(dim=1, keepdim=True).to(dtype=self.dtype)
                else:
                    mem_vecs = F.embedding(indices, eng.memory_table.weight)
                    if eng.has_overlay():
                        ov_vecs = eng.lookup_overlay(
                            indices, out_dtype=mem_vecs.dtype, target_device=mem_vecs.device
                        )
                        if ov_vecs is not None:
                            mem_vecs = mem_vecs + ov_vecs
                    if eng.v2_init:
                        ret_cpu = (mem_vecs.float().sum(dim=1, keepdim=True) * eng.agg_scale).to(dtype=self.dtype)
                    else:
                        ret_cpu = mem_vecs.mean(dim=1, keepdim=True).to(dtype=self.dtype)

                self._engram_cpu_pinned_bufs[eff_idx].copy_(ret_cpu)

            if advance_prev and k_win > 0:
                self._engram_prev_ids_cpu.copy_(ext[:, 1 : k_win + 1])

        if on_current_stream or self._engram_copy_stream is None:
            for eff_idx in self.engram_eff_indices:
                self._engram_staged_bufs[eff_idx].copy_(
                    self._engram_cpu_pinned_bufs[eff_idx], non_blocking=(self.device.type == "cuda")
                )
        else:
            cur_stream = torch.cuda.current_stream(device=self.device)
            self._engram_copy_stream.wait_stream(cur_stream)
            with torch.cuda.stream(self._engram_copy_stream):
                for eff_idx in self.engram_eff_indices:
                    self._engram_staged_bufs[eff_idx].copy_(self._engram_cpu_pinned_bufs[eff_idx], non_blocking=True)
            if sync_current_stream:
                cur_stream.wait_stream(self._engram_copy_stream)

    def _advance_device_engram_prev_ids(self, token_ids: torch.Tensor) -> None:
        if self._engram_prev_ids_dev is None or self.engram_ctx_window <= 0:
            return
        tok_i64 = token_ids.to(torch.int64)
        if self.engram_ctx_window == 1:
            self._engram_prev_ids_dev.copy_(tok_i64)
        else:
            next_prev = torch.cat((self._engram_prev_ids_dev[:, 1:], tok_i64), dim=1)
            self._engram_prev_ids_dev.copy_(next_prev)

    def _apply_rope_at_pos(self, rope: RotaryEmbedding, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, 1, D) — 100% static-shape & CUDA-Graph safe via GPU index_select!
        assert rope._cos_cached is not None and rope._sin_cached is not None
        cos = rope._cos_cached.index_select(2, self.pos_tensor).float()
        sin = rope._sin_cached.index_select(2, self.pos_tensor).float()
        half = x.shape[-1] // 2
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)
        return (xf * cos + rotated * sin).to(dtype=x.dtype)

    def _post_sdpa(
        self,
        attn: UnifiedDiffAttention,
        attn_out: torch.Tensor,
        x_in: torch.Tensor,
        slot: int,
        *,
        lam_proj_out: torch.Tensor | None = None,
        gate_proj_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, _, seq_len, _ = attn_out.shape
        if attn.attn_mode == "gqa":
            merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, attn.n_heads * attn.head_dim)
            merged = attn.apply_output_gate(merged, x_in, slot, collect_stats=False, gate_proj_out=gate_proj_out)
            return attn.o_proj(merged)

        lam_raw = attn.lambda_proj(x_in) if lam_proj_out is None else lam_proj_out  # type: ignore[misc]
        lam = torch.sigmoid(
            lam_raw.float() + attn.lambda_slot_bias[slot].float().view(1, 1, attn.n_heads)  # type: ignore[index]
        )
        if attn.attn_mode == "asym_diff":
            grouped = attn_out.view(bsz, attn.n_kv_heads, attn.q_per_kv, seq_len, attn.head_dim)
            out_sig = grouped[:, :, : attn.group_size, :, :]
            out_cm = grouped[:, :, attn.group_size :, :, :]
            lam_g = lam.permute(0, 2, 1).view(bsz, attn.n_kv_heads, attn.q_per_kv - 1, seq_len, 1)
            diff = (out_sig - lam_g.to(dtype=out_sig.dtype) * out_cm).view(
                bsz, attn.n_heads, seq_len, attn.head_dim
            ).transpose(1, 2)
        else:
            paired = attn_out.view(bsz, attn.n_heads, 2, seq_len, attn.head_dim)
            out_sig = paired[:, :, 0, :, :]
            out_cm = paired[:, :, 1, :, :]
            lam_h = lam.permute(0, 2, 1).unsqueeze(-1)
            diff = (out_sig - lam_h.to(dtype=out_sig.dtype) * out_cm).transpose(1, 2)

        normed = attn.sub_norm(diff).to(dtype=attn_out.dtype)  # type: ignore[misc]
        merged = normed.reshape(bsz, seq_len, attn.n_heads * attn.head_dim)
        merged = attn.apply_output_gate(merged, x_in, slot, collect_stats=False, gate_proj_out=gate_proj_out)
        return attn.o_proj(merged)

    def _prefill_slice(
        self,
        chunk_ids: torch.Tensor,
        b0: int,
        b1: int,
        *,
        last_token_only: bool,
        left_pad_chunk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = int(chunk_ids.shape[1])
        sp_dev = left_pad_chunk.to(device=self.device, dtype=torch.int64) if left_pad_chunk is not None else None
        sp_cpu = sp_dev.cpu() if sp_dev is not None else None
        pos_t = torch.arange(seq_len, device=self.device, dtype=torch.int64).unsqueeze(0) if sp_dev is not None else None
        is_real = (pos_t >= sp_dev.unsqueeze(1)) if (pos_t is not None and sp_dev is not None) else None

        prefill_engram_staged: dict[int, torch.Tensor] = {}
        if self.offload_engram_to_cpu:
            chunk_ids_cpu = chunk_ids.detach().to(device="cpu", dtype=torch.int64)
            cpu_rets: dict[int, torch.Tensor] = {}
            for eff_idx in self.engram_eff_indices:
                eng = self.exec_plan[eff_idx][0].engram
                assert eng is not None
                ret_c = eng.retrieve_embeddings(
                    chunk_ids_cpu,
                    out_dtype=self.dtype,
                    target_device=torch.device("cpu"),
                    start_positions=sp_cpu,
                )
                if self.device.type == "cuda":
                    ret_c = ret_c.pin_memory()
                cpu_rets[eff_idx] = ret_c
                prefill_engram_staged[eff_idx] = torch.empty(
                    ret_c.shape, device=self.device, dtype=self.dtype
                )
            if self._engram_copy_stream is not None:
                cur_s = torch.cuda.current_stream(device=self.device)
                self._engram_copy_stream.wait_stream(cur_s)
                with torch.cuda.stream(self._engram_copy_stream):
                    for eff_idx, ret_c in cpu_rets.items():
                        prefill_engram_staged[eff_idx].copy_(ret_c, non_blocking=True)
            else:
                for eff_idx, ret_c in cpu_rets.items():
                    prefill_engram_staged[eff_idx].copy_(ret_c)

        if is_real is not None:
            if self.cfg.use_hard_doc_mask:
                base_doc = torch.cumsum((chunk_ids == self.cfg.eos_token_id).to(torch.int32), dim=-1) + 1
                doc_ids: torch.Tensor | None = torch.where(is_real, base_doc, torch.zeros_like(base_doc)).contiguous()
            else:
                doc_ids = is_real.to(torch.int32).contiguous()
        else:
            doc_ids = (
                torch.cumsum((chunk_ids == self.cfg.eos_token_id).to(torch.int32), dim=-1).contiguous()
                if self.cfg.use_hard_doc_mask
                else None
            )

        doc_jump = (
            self._eos_fox_jump
            * torch.cumsum((chunk_ids == self.cfg.eos_token_id).to(torch.float32), dim=-1).unsqueeze(1)
            if (self._eos_fox_jump != 0.0 and self.has_fox)
            else None
        )
        h0 = self.model.token_embedding(chunk_ids).to(dtype=self.dtype)
        if self.model.tala_base_proj is not None and self.model.tala_base_norm is not None:
            tala_base = self.model.tala_base_norm(self.model.tala_base_proj(h0)).to(dtype=self.dtype)
            if self.c_base_cache is not None:
                self.c_base_cache[b0:b1, :seq_len, :].copy_(tala_base)
        else:
            tala_base = None

        assert isinstance(self.model.residuals, DepthResidualRouter)
        router = self.model.residuals
        prefill_ws = router.create_workspace(max_states=self.num_eff_layers + 1, h0=h0)
        bank = prefill_ws.v_list
        keys = prefill_ws.k_list
        mid_shared_mla: list[Any] = [None] * self.cfg.middle_layers
        mid_prev_xins: list[torch.Tensor | None] = [None] * self.cfg.middle_layers

        for eff_idx, (blk, slot_id, r_site, l_emb, tr_idx) in enumerate(self.exec_plan):
            slot = slot_id % blk.num_slots
            c_slot = self.kv_cache_slot[eff_idx]
            do_write_kv = self.writes_kv[eff_idx]
            m_idx = self.middle_block_idx[eff_idx]

            x_in = (
                bank[-1]
                if r_site is None
                else router.read(bank, keys, r_site, collect_stats=False, workspace=prefill_ws)[0]
            )
            if l_emb is not None:
                x_in = x_in + l_emb
            if tr_idx is not None:
                if self.model.recurloop_bridge is not None:
                    h_stem = bank[self.cfg.begin_layers]
                    h_loop_prev = bank[-1]
                    h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                    if pos_t is not None and sp_dev is not None:
                        h_prev_tok = h_prev_tok * (pos_t > sp_dev.unsqueeze(1)).unsqueeze(-1).to(dtype=h_prev_tok.dtype)
                    x_in, _ = self.model.recurloop_bridge.apply_transition(
                        x_in, h_stem, h_prev_tok, tr_idx=tr_idx, collect_stats=False
                    )
                    self.prev_loop_exits[tr_idx][b0:b1].copy_(h_loop_prev[:, -1:, :])
                elif self.model.xtoken_bridge is not None:
                    h_loop_prev = bank[-1]
                    h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                    if pos_t is not None and sp_dev is not None:
                        h_prev_tok = h_prev_tok * (pos_t > sp_dev.unsqueeze(1)).unsqueeze(-1).to(dtype=h_prev_tok.dtype)
                    x_in, _ = self.model.xtoken_bridge.apply_transition(
                        x_in, h_prev_tok, chunk_ids, tr_idx=tr_idx, collect_stats=False
                    )
                    self.prev_loop_exits[tr_idx][b0:b1].copy_(h_loop_prev[:, -1:, :])

            if blk.engram is not None:
                if self.offload_engram_to_cpu:
                    if self._engram_copy_stream is not None:
                        torch.cuda.current_stream(device=self.device).wait_stream(self._engram_copy_stream)
                    x_in, _ = blk.engram.forward_with_retrieved(
                        x_in, prefill_engram_staged[eff_idx], collect_stats=False
                    )
                else:
                    x_in, _ = blk.engram(x_in, chunk_ids, start_positions=sp_dev, collect_stats=False)

            attn_in = blk.attn_norms[slot](x_in).to(dtype=self.dtype)
            attn = blk.attn
            if attn.canon_qk is not None:
                x_qk_pref, _ = attn.canon_qk(attn_in, chunk_ids, slot=slot, collect_stats=False, start_positions=sp_dev)
                p1_t, p2_t = attn.canon_qk.extract_tail_rolling_state(attn_in, chunk_ids, start_positions=sp_dev)
                self.canon_qk_prev1[eff_idx][b0:b1].copy_(p1_t)
                self.canon_qk_prev2[eff_idx][b0:b1].copy_(p2_t)
            else:
                x_qk_pref = None

            if do_write_kv:
                if self.is_absorbed_mla:
                    assert (
                        tala_base is not None
                        and attn.tala_stage_projs is not None
                        and attn.tala_stage_norms is not None
                    )
                    w_slot = 0 if attn.is_loop_shared_mla else slot
                    x_k_src = attn_in if x_qk_pref is None else x_qk_pref
                    s_k_norm = attn.tala_stage_norms[w_slot](attn.tala_stage_projs[w_slot](x_k_src)).to(dtype=self.dtype)
                    self.s_stage_caches[c_slot][b0:b1, :seq_len, :].copy_(s_k_norm)
                    if self.has_canon_qk:
                        s_v_norm = attn.tala_stage_norms[w_slot](attn.tala_stage_projs[w_slot](attn_in)).to(dtype=self.dtype)
                        self.s_stage_v_caches[c_slot][b0:b1, :seq_len, :].copy_(s_v_norm)
                    if attn.pe_dim > 0:
                        assert attn.k_pe_projs is not None and attn.k_pe_norms is not None and attn.pe_rope is not None
                        k_pe_1h = attn.k_pe_norms[w_slot](attn.k_pe_projs[w_slot](x_k_src)).to(dtype=self.dtype)
                        k_pe_rot = attn.pe_rope.apply(k_pe_1h.unsqueeze(1), start_pos=0).squeeze(1)
                        self.k_pe_caches[c_slot][b0:b1, :seq_len, :].copy_(k_pe_rot)
                else:
                    k_raw, v_raw, _ = attn._compute_kv(attn_in, chunk_ids, tala_base, slot, x_qk=x_qk_pref)
                    k_n = self.model.rope.apply(attn.k_norm(k_raw).to(dtype=self.dtype), start_pos=0)
                    self.k_caches[c_slot][b0:b1, :seq_len, :, :].copy_(k_n.transpose(1, 2))
                    self.v_caches[c_slot][b0:b1, :seq_len, :, :].copy_(v_raw.to(dtype=self.dtype).transpose(1, 2))

                if self.has_fox:
                    assert attn.forget_proj is not None and attn.forget_slot_bias is not None
                    f_slot = 0 if attn.is_loop_shared_mla else slot
                    log_f = F.logsigmoid(
                        attn.forget_proj(attn_in).float() + attn.forget_slot_bias[f_slot].float().view(1, 1, -1)
                    )
                    cum_c = torch.cumsum(log_f.transpose(1, 2), dim=-1)
                    if doc_jump is not None:
                        cum_c = cum_c + doc_jump
                    self.cum_c_caches[c_slot][b0:b1, :, :seq_len].copy_(cum_c)
                    self.running_c[c_slot][b0:b1].copy_(cum_c[:, :, -1])

            sh_in = (
                mid_shared_mla[m_idx]
                if (self.cfg.use_loop_shared_mla and m_idx is not None and slot >= 1)
                else None
            )
            prev_xin_in = (
                mid_prev_xins[m_idx]
                if (self.has_row_fox and m_idx is not None and slot >= 1)
                else None
            )
            attn_delta, new_sh_mla, _ = attn(
                attn_in,
                rope=self.model.rope,
                input_ids=chunk_ids,
                slot_id=slot,
                tala_base=tala_base,
                doc_ids=doc_ids,
                shared_mla_cache=sh_in,
                prev_loop_xin=prev_xin_in,
                cur_block_xin=x_in,
                start_positions=sp_dev,
            )
            if self.cfg.use_loop_shared_mla and m_idx is not None and slot == 0:
                mid_shared_mla[m_idx] = new_sh_mla
            if self.has_row_fox and m_idx is not None:
                mid_prev_xins[m_idx] = x_in.detach()
            x_mid = torch.addcmul(x_in, attn_delta.to(dtype=self.dtype), self._attn_out_scales[eff_idx])

            ffn_in = blk.ffn_norms[slot](x_mid).to(dtype=self.dtype)
            if isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                ffn_delta, _, _ = blk.ffn(ffn_in, slot_id=slot, collect_stats=False)
            else:
                ffn_delta, _, _ = blk.ffn(ffn_in, slot_id=slot)
            h_next = torch.addcmul(x_mid, ffn_delta.to(dtype=self.dtype), self._ffn_out_scales[eff_idx])

            prefill_ws.append(h_next, router.make_key(h_next))

        final_h = (
            bank[-1]
            if self.final_read_site is None
            else router.read(bank, keys, self.final_read_site, collect_stats=False, workspace=prefill_ws)[0]
        )
        h_head_in = final_h[:, -1:, :] if last_token_only else final_h
        return self.model.lm_head(self.model.final_norm(h_head_in))

    def _update_engram_tail(
        self,
        input_ids: torch.Tensor,
        *,
        row_end: int,
        left_pad_t: torch.Tensor | None = None,
    ) -> None:
        if not (self.has_engram and self.engram_ctx_window > 0):
            return
        k_w = self.engram_ctx_window
        seq_len = int(input_ids.shape[1])
        tail_start = max(0, seq_len - k_w)
        tail_w = seq_len - tail_start
        if self.offload_engram_to_cpu and self._engram_prev_ids_cpu is not None:
            tail_cpu = input_ids[:, tail_start:].detach().to(device="cpu", dtype=torch.int64)
            if left_pad_t is not None:
                lp_c = left_pad_t.detach().to(device="cpu", dtype=torch.int64).unsqueeze(1)
                pos_c = torch.arange(tail_start, seq_len, device="cpu", dtype=torch.int64).unsqueeze(0)
                tail_cpu = torch.where(pos_c >= lp_c, tail_cpu, torch.full_like(tail_cpu, -1))
            self._engram_prev_ids_cpu[:row_end].fill_(-1)
            self._engram_prev_ids_cpu[:row_end, k_w - tail_w :].copy_(tail_cpu)
        elif self._engram_prev_ids_dev is not None:
            tail_dev = input_ids[:, tail_start:].detach().to(device=self.device, dtype=torch.int64)
            if left_pad_t is not None:
                lp_d = left_pad_t.detach().to(device=self.device, dtype=torch.int64).unsqueeze(1)
                pos_d = torch.arange(tail_start, seq_len, device=self.device, dtype=torch.int64).unsqueeze(0)
                tail_dev = torch.where(pos_d >= lp_d, tail_dev, torch.full_like(tail_dev, -1))
            self._engram_prev_ids_dev[:row_end].fill_(-1)
            self._engram_prev_ids_dev[:row_end, k_w - tail_w :].copy_(tail_dev)

    def _broadcast_cache_row(self, src_row: int, d0: int, d1: int, seq_len: int) -> None:
        def _cp(t: torch.Tensor) -> None:
            if d0 == src_row:
                if d1 > d0 + 1:
                    t[d0 + 1 : d1].copy_(t[src_row : src_row + 1].expand(d1 - d0 - 1, *t.shape[1:]))
            else:
                t[d0:d1].copy_(t[src_row : src_row + 1].expand(d1 - d0, *t.shape[1:]))

        if self.c_base_cache is not None:
            _cp(self.c_base_cache[:, :seq_len, :])
        for t in self.s_stage_caches:
            _cp(t[:, :seq_len, :])
        for t in self.s_stage_v_caches:
            _cp(t[:, :seq_len, :])
        for t in self.k_pe_caches:
            _cp(t[:, :seq_len, :])
        for t in self.k_caches:
            _cp(t[:, :seq_len, :, :])
        for t in self.v_caches:
            _cp(t[:, :seq_len, :, :])
        for t in self.cum_c_caches:
            _cp(t[:, :, :seq_len])
        for t in self.running_c:
            _cp(t)
        for t in self.prev_loop_exits:
            _cp(t)
        for t in self.canon_qk_prev1:
            _cp(t)
        for t in self.canon_qk_prev2:
            _cp(t)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        *,
        last_token_only: bool = False,
        batch_chunk_size: int | None = None,
        left_pad_lens: torch.Tensor | list[int] | tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """
        Runs parallel prefill over `input_ids` `(B, T_p)` and populates the incremental cache for `[0 : T_p]`.
        Optionally accepts per-row `left_pad_lens` `(B,)` so heterogeneous sequence lengths can be batched cleanly
        with zero causal attention, FoX, Engram, or bridge leakage into left-padding tokens.
        """
        self.reset()
        bsz, seq_len = input_ids.shape
        if bsz != self.batch_size or seq_len > self.max_seq_len:
            raise ValueError(f"Invalid prefill shape {tuple(input_ids.shape)} for cache ({self.batch_size}, {self.max_seq_len})")

        lp_dev: torch.Tensor | None = None
        if left_pad_lens is not None:
            lp_dev = torch.as_tensor(left_pad_lens, device=self.device, dtype=torch.int32).reshape(-1)
            if lp_dev.shape != (bsz,):
                raise ValueError(f"Expected left_pad_lens shape ({bsz},), got {tuple(lp_dev.shape)}")
            self._has_left_pad = bool((lp_dev > 0).any().item())
            if self._has_left_pad:
                if (lp_dev < 0).any() or (lp_dev >= seq_len).any():
                    raise ValueError(f"left_pad_lens must lie in [0, {seq_len}), got {lp_dev.tolist()}")
                self.key_start_pos.copy_(lp_dev)
            else:
                lp_dev = None

        if batch_chunk_size is not None:
            eff_chunk_b = max(1, min(bsz, int(batch_chunk_size)))
        elif last_token_only and (bsz * seq_len > 16_384):
            eff_chunk_b = max(1, min(bsz, 16_384 // max(1, seq_len)))
        else:
            eff_chunk_b = bsz

        amp_enabled = self.device.type == "cuda" and self.dtype == torch.bfloat16
        logit_chunks: list[torch.Tensor] = []
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            for b0 in range(0, bsz, eff_chunk_b):
                b1 = min(bsz, b0 + eff_chunk_b)
                lp_c = lp_dev[b0:b1] if lp_dev is not None else None
                logit_chunks.append(
                    self._prefill_slice(
                        input_ids[b0:b1],
                        b0,
                        b1,
                        last_token_only=last_token_only,
                        left_pad_chunk=lp_c,
                    )
                )

        self._update_engram_tail(input_ids, row_end=bsz, left_pad_t=lp_dev)
        self.pos = seq_len
        return logit_chunks[0] if len(logit_chunks) == 1 else torch.cat(logit_chunks, dim=0)

    @torch.no_grad()
    def prefill_single_and_broadcast(
        self,
        prompt_ids: torch.Tensor,
        *,
        last_token_only: bool = True,
    ) -> torch.Tensor:
        """
        Prefills a single prompt `(T_p,)` or `(1, T_p)` ONCE (`B=1` compute!) and broadcasts all KV/FoX/Engram/bridge
        state across `self.batch_size` slots cleanly.
        """
        self.reset()
        p_2d = prompt_ids.unsqueeze(0) if prompt_ids.ndim == 1 else prompt_ids
        if p_2d.ndim != 2 or p_2d.shape[0] != 1:
            raise ValueError(f"Expected (T_p,) or (1, T_p) prompt_ids, got {tuple(prompt_ids.shape)}")
        seq_len = int(p_2d.shape[1])
        if seq_len > self.max_seq_len:
            raise ValueError(f"Prompt length {seq_len} exceeds max_seq_len={self.max_seq_len}")

        amp_enabled = self.device.type == "cuda" and self.dtype == torch.bfloat16
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits_1 = self._prefill_slice(p_2d, 0, 1, last_token_only=last_token_only, left_pad_chunk=None)

        if self.batch_size > 1:
            self._broadcast_cache_row(0, 0, self.batch_size, seq_len)

        self._update_engram_tail(p_2d.expand(self.batch_size, -1), row_end=self.batch_size, left_pad_t=None)
        self.pos = seq_len
        return logits_1.expand(self.batch_size, -1, -1).contiguous()

    @torch.no_grad()
    def prefill_groups_and_broadcast(
        self,
        prompt_ids_list: list[list[int]] | tuple[list[int], ...],
        group_size: int,
        *,
        pad_id: int = 9,
        last_token_only: bool = True,
    ) -> torch.Tensor:
        """
        Prefills `K = len(prompt_ids_list)` unique prompts (left-padded to max length) ONCE (`K` rows instead of
        `K * group_size` rows!), broadcasts each group `k` across `[k*group_size : (k+1)*group_size]`, and returns
        `(self.batch_size, 1 or max_len, V)` logits ready for batched `decode_step`.
        """
        num_groups = len(prompt_ids_list)
        if num_groups == 0 or num_groups * group_size > self.batch_size:
            raise ValueError(
                f"Cannot fit {num_groups} x {group_size} = {num_groups * group_size} into batch_size={self.batch_size}"
            )
        if num_groups == 1 and group_size == self.batch_size:
            p_t = torch.tensor(prompt_ids_list[0], device=self.device, dtype=torch.long)
            return self.prefill_single_and_broadcast(p_t, last_token_only=last_token_only)

        max_len = max(len(p) for p in prompt_ids_list)
        if max_len > self.max_seq_len:
            raise ValueError(f"Max prompt length {max_len} exceeds max_seq_len={self.max_seq_len}")

        self.reset()
        lp_groups = [max_len - len(p) for p in prompt_ids_list]
        uniq_ids = torch.full((num_groups, max_len), int(pad_id), device=self.device, dtype=torch.long)
        for k_i, p_seq in enumerate(prompt_ids_list):
            uniq_ids[k_i, lp_groups[k_i] :] = torch.tensor(p_seq, device=self.device, dtype=torch.long)

        lp_g_dev = torch.tensor(lp_groups, device=self.device, dtype=torch.int32)
        has_pad = any(x > 0 for x in lp_groups)
        self._has_left_pad = has_pad

        amp_enabled = self.device.type == "cuda" and self.dtype == torch.bfloat16
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits_g = self._prefill_slice(
                uniq_ids,
                0,
                num_groups,
                last_token_only=last_token_only,
                left_pad_chunk=(lp_g_dev if has_pad else None),
            )

        # Descending copy guarantees `k*G >= k` never overwrites an unread source row!
        for k_i in range(num_groups - 1, -1, -1):
            self._broadcast_cache_row(k_i, k_i * group_size, (k_i + 1) * group_size, max_len)

        active_b = num_groups * group_size
        lp_rep = lp_g_dev.repeat_interleave(group_size)
        if has_pad:
            self.key_start_pos[:active_b].copy_(lp_rep)
        rep_ids = uniq_ids.repeat_interleave(group_size, dim=0)
        self._update_engram_tail(rep_ids, row_end=active_b, left_pad_t=(lp_rep if has_pad else None))

        self.pos = max_len
        out_logits = logits_g.repeat_interleave(group_size, dim=0)
        if active_b < self.batch_size:
            pad_l = out_logits.new_zeros((self.batch_size - active_b, out_logits.shape[1], out_logits.shape[2]))
            out_logits = torch.cat((out_logits, pad_l), dim=0)
        return out_logits

    def _decode_step_triton_body(
        self,
        token_ids: torch.Tensor,
        *,
        inside_cuda_graph: bool = False,
    ) -> torch.Tensor:
        """
        Pure GPU-tensor decode step body (zero Python `int` slicing, zero `.item()` syncs,
        zero per-step workspace allocations) — runs both eagerly and inside `torch.cuda.CUDAGraph`.
        """
        bsz = self.batch_size
        amp_enabled = self.device.type == "cuda" and self.dtype == torch.bfloat16
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            eos_step_jump = (
                self._eos_fox_jump * (token_ids == self.cfg.eos_token_id).to(torch.float32)
                if (self._eos_fox_jump != 0.0 and self.has_fox and (not self.can_fuse_mla_prep))
                else None
            )
            h0 = self.model.token_embedding(token_ids).to(dtype=self.dtype)
            if self.model.tala_base_proj is not None and self.model.tala_base_norm is not None:
                tala_base = self.model.tala_base_norm(self.model.tala_base_proj(h0)).to(dtype=self.dtype)
                if self.c_base_cache is not None:
                    self.c_base_cache.index_copy_(1, self.pos_tensor, tala_base)
            else:
                tala_base = None

            assert isinstance(self.model.residuals, DepthResidualRouter)
            router = self.model.residuals
            self._decode_v_buf[0].copy_(h0.squeeze(1))
            if router.mode != "standard":
                self._decode_k_buf[0].copy_(router.make_key(h0).squeeze(1))
            num_bank_states = 1
            mid_prev_xins: list[torch.Tensor | None] = [None] * self.cfg.middle_layers

            block_h = max(16, triton.next_power_of_2(self.total_q_heads))
            block_splits = max(16, triton.next_power_of_2(self.num_splits))

            for eff_idx, (blk, slot_id, r_site, l_emb, tr_idx) in enumerate(self.exec_plan):
                slot = slot_id % blk.num_slots
                c_slot = self.kv_cache_slot[eff_idx]
                do_write_kv = self.writes_kv[eff_idx]
                m_idx = self.middle_block_idx[eff_idx]

                if r_site is None:
                    x_in = self._decode_v_buf[num_bank_states - 1].unsqueeze(1)
                else:
                    x_in = router.read_buffer_inference(
                        self._decode_v_buf, self._decode_k_buf, num_bank_states, r_site
                    ).unsqueeze(1)
                if l_emb is not None:
                    x_in = x_in + l_emb
                if tr_idx is not None:
                    if self.model.recurloop_bridge is not None:
                        h_stem = self._decode_v_buf[self.cfg.begin_layers].unsqueeze(1)
                        h_loop_prev = self._decode_v_buf[num_bank_states - 1].unsqueeze(1)
                        x_in, _ = self.model.recurloop_bridge.apply_transition(
                            x_in, h_stem, self.prev_loop_exits[tr_idx], tr_idx=tr_idx, collect_stats=False
                        )
                        self.prev_loop_exits[tr_idx].copy_(h_loop_prev)
                    elif self.model.xtoken_bridge is not None:
                        h_loop_prev = self._decode_v_buf[num_bank_states - 1].unsqueeze(1)
                        x_in, _ = self.model.xtoken_bridge.apply_transition(
                            x_in, self.prev_loop_exits[tr_idx], token_ids, tr_idx=tr_idx, collect_stats=False
                        )
                        self.prev_loop_exits[tr_idx].copy_(h_loop_prev)

                if blk.engram is not None:
                    if self.offload_engram_to_cpu:
                        if not inside_cuda_graph and self._engram_copy_stream is not None:
                            torch.cuda.current_stream(device=self.device).wait_stream(self._engram_copy_stream)
                        x_in, _ = blk.engram.forward_with_retrieved(
                            x_in, self._engram_staged_bufs[eff_idx], collect_stats=False
                        )
                    else:
                        x_in, _ = blk.engram(
                            x_in,
                            token_ids,
                            prev_input_ids=self._engram_prev_ids_dev,
                            collect_stats=False,
                        )

                attn_in = blk.attn_norms[slot](x_in).to(dtype=self.dtype)
                attn = blk.attn
                inv_sqrt_d = 1.0 / math.sqrt(attn.head_dim)

                has_alpha_step = bool(
                    self.has_row_fox and m_idx is not None and slot >= 1 and attn.row_fox_bias is not None
                )
                if has_alpha_step:
                    assert m_idx is not None
                    prev_x_step = mid_prev_xins[m_idx]
                    assert prev_x_step is not None
                    alpha_curr = attn.compute_row_fox_alpha(x_in, prev_x_step, slot=slot).squeeze(-1).contiguous()
                else:
                    alpha_curr = self._dummy_c
                if self.has_row_fox and m_idx is not None:
                    mid_prev_xins[m_idx] = x_in

                if self.can_fuse_decode_in:
                    assert (
                        self.c_base_cache is not None
                        and self.part_b is not None
                        and self.part_s is not None
                        and self._bar_bs_buf is not None
                        and attn.tala_stage_norms is not None
                        and attn.q_nope_norm is not None
                    )
                    w_cat = self._fused_in_weights[eff_idx]
                    offs = self._fused_in_offsets[eff_idx]
                    assert w_cat is not None
                    fused_2d = F.linear(attn_in.squeeze(1), w_cat)  # (B, D_fused)
                    w_slot = 0 if attn.is_loop_shared_mla else slot
                    f_slot = 0 if attn.is_loop_shared_mla else slot

                    if self.can_fuse_mla_prep:
                        assert (
                            self._q_nope_buf is not None
                            and self._q_pe_buf is not None
                            and attn.q_pe_norm is not None
                            and attn.k_pe_norms is not None
                            and attn.pe_rope is not None
                            and attn.pe_rope._cos_cached is not None
                            and attn.pe_rope._sin_cached is not None
                        )
                        prep_rows = (
                            attn.total_q_heads
                            if (not do_write_kv)
                            else (attn.total_q_heads + 2 if self.has_fox else attn.total_q_heads + 1)
                        )
                        ss_k_cache = self.s_stage_caches[c_slot]
                        kp_cache = self.k_pe_caches[c_slot]
                        cc_cache = self.cum_c_caches[c_slot] if self.has_fox else self.part_m
                        rc_buf = self.running_c[c_slot] if self.has_fox else self._dummy_c
                        f_bias = (
                            attn.forget_slot_bias[f_slot]
                            if (self.has_fox and attn.forget_slot_bias is not None)
                            else self._dummy_c
                        )
                        _tala_mla_decode_prep_kernel[(bsz, prep_rows)](
                            fused_2d,
                            token_ids,
                            self.pos_tensor,
                            attn.pe_rope._cos_cached,
                            attn.pe_rope._sin_cached,
                            attn.q_nope_norm.weight,  # type: ignore[union-attr]
                            attn.q_pe_norm.weight,  # type: ignore[union-attr]
                            attn.tala_stage_norms[w_slot].weight,
                            attn.k_pe_norms[w_slot].weight,
                            f_bias,
                            self._q_nope_buf,
                            self._q_pe_buf,
                            ss_k_cache,
                            kp_cache,
                            rc_buf,
                            cc_cache,
                            fused_2d.stride(0),
                            token_ids.stride(0),
                            ss_k_cache.stride(0),
                            ss_k_cache.stride(1),
                            kp_cache.stride(0),
                            kp_cache.stride(1),
                            cc_cache.stride(0) if self.has_fox else 0,
                            cc_cache.stride(1) if self.has_fox else 0,
                            H_Q=attn.total_q_heads,
                            BLOCK_HQ=block_h,
                            HEAD_DIM=attn.head_dim,
                            NOPE_DIM=attn.nope_dim,
                            BLOCK_NOPE=max(16, triton.next_power_of_2(attn.nope_dim)),
                            PE_DIM=attn.pe_dim,
                            HALF_PE=attn.pe_dim // 2,
                            BLOCK_HALF_PE=max(16, triton.next_power_of_2(attn.pe_dim // 2)),
                            D_STAGE=self.cfg.tala_stage_dim,
                            BLOCK_STAGE=max(16, triton.next_power_of_2(self.cfg.tala_stage_dim)),
                            STAGE_OFFSET=offs["stage_off"],
                            KPE_OFFSET=offs["kpe_off"],
                            FORGET_OFFSET=offs["forget_off"],
                            Q_NOPE_EPS=float(attn.q_nope_norm.eps),  # type: ignore[union-attr]
                            Q_PE_EPS=float(attn.q_pe_norm.eps),  # type: ignore[union-attr]
                            STAGE_EPS=float(attn.tala_stage_norms[w_slot].eps),
                            KPE_EPS=float(attn.k_pe_norms[w_slot].eps),
                            INV_SQRT_D=inv_sqrt_d,
                            DO_WRITE_KV=do_write_kv,
                            HAS_FOX=self.has_fox,
                            HAS_EOS_JUMP=(self._eos_fox_jump != 0.0),
                            EOS_ID=int(self.cfg.eos_token_id),
                            EOS_JUMP=float(self._eos_fox_jump),
                            num_warps=2,
                        )
                        qn_g = self._q_nope_buf.view(bsz, attn.n_kv_heads, attn.q_per_kv, attn.nope_dim)
                        q_pe = self._q_pe_buf
                        c_curr = self.running_c[c_slot] if self.has_fox else self._dummy_c
                    else:
                        if self.has_fox:
                            if do_write_kv:
                                assert attn.forget_slot_bias is not None
                                f_raw = fused_2d[:, offs["forget_off"] : offs["forget_end"]].unsqueeze(1)
                                log_f = F.logsigmoid(
                                    f_raw.float() + attn.forget_slot_bias[f_slot].float().view(1, 1, -1)
                                ).squeeze(1)
                                if eos_step_jump is not None:
                                    log_f = log_f + eos_step_jump
                                c_curr = self.running_c[c_slot] + log_f
                                self.running_c[c_slot].copy_(c_curr)
                                self.cum_c_caches[c_slot].index_copy_(2, self.pos_tensor, c_curr.unsqueeze(-1))
                            else:
                                c_curr = self.running_c[c_slot]
                        else:
                            c_curr = self._dummy_c

                        q_raw = fused_2d[:, : offs["q_end"]].view(bsz, attn.total_q_heads, 1, attn.head_dim)
                        if do_write_kv:
                            s_raw = fused_2d[:, offs["stage_off"] : offs["stage_end"]].unsqueeze(1)
                            s_k_new = attn.tala_stage_norms[w_slot](s_raw).to(dtype=self.dtype)
                            self.s_stage_caches[c_slot].index_copy_(1, self.pos_tensor, s_k_new)

                        if attn.pe_dim > 0:
                            assert attn.k_pe_norms is not None and attn.pe_rope is not None and attn.q_pe_norm is not None
                            if do_write_kv:
                                kpe_raw = fused_2d[:, offs["kpe_off"] : offs["kpe_end"]].unsqueeze(1)
                                k_pe_1 = attn.k_pe_norms[w_slot](kpe_raw).to(dtype=self.dtype)
                                k_pe_rot = self._apply_rope_at_pos(attn.pe_rope, k_pe_1.unsqueeze(1)).squeeze(1)
                                self.k_pe_caches[c_slot].index_copy_(1, self.pos_tensor, k_pe_rot)
                            q_nope_raw, q_pe_raw = q_raw.split([attn.nope_dim, attn.pe_dim], dim=-1)
                            q_nope = attn.q_nope_norm(q_nope_raw).to(dtype=self.dtype)
                            q_pe = (
                                self._apply_rope_at_pos(attn.pe_rope, attn.q_pe_norm(q_pe_raw).to(dtype=self.dtype))
                                .squeeze(2)
                                * inv_sqrt_d
                            ).contiguous()
                        else:
                            q_nope = attn.q_nope_norm(q_raw).to(dtype=self.dtype)
                            q_pe = self.s_stage_caches[c_slot][:, :1, :]
                        qn_g = q_nope.squeeze(2).view(bsz, attn.n_kv_heads, attn.q_per_kv, attn.nope_dim) * inv_sqrt_d

                    # Single-Matmul Query Absorption `[q_base, q_stage]`
                    q_bs = torch.matmul(qn_g, self.absorbed_wk_bs_4d[eff_idx]).view(
                        bsz, attn.total_q_heads, self.cfg.tala_base_dim + self.cfg.tala_stage_dim
                    )
                    q_base = q_bs[:, :, : self.cfg.tala_base_dim]
                    q_stage = q_bs[:, :, self.cfg.tala_base_dim :]

                    num_base_chunks = (self.cfg.tala_base_dim + 63) // 64
                    block_base = max(16, triton.next_power_of_2(self.cfg.tala_base_dim))
                    block_stage = max(16, triton.next_power_of_2(self.cfg.tala_stage_dim))
                    block_pe = max(16, triton.next_power_of_2(max(1, attn.pe_dim)))
                    ss_k_cache = self.s_stage_caches[c_slot]
                    kp_cache = self.k_pe_caches[c_slot] if attn.pe_dim > 0 else ss_k_cache
                    cc_cache = self.cum_c_caches[c_slot] if self.has_fox else self.part_m

                    _tala_mla_fox_decode_splitk_kernel[(bsz, self.num_splits)](
                        q_base,
                        q_stage,
                        q_pe,
                        self.c_base_cache,
                        ss_k_cache,
                        ss_k_cache,
                        kp_cache,
                        cc_cache,
                        c_curr,
                        alpha_curr,
                        self.pos_tensor,
                        self.key_start_pos,
                        self.part_m,
                        self.part_l,
                        self.part_b,
                        self.part_s,
                        q_base.stride(0),
                        q_base.stride(1),
                        q_stage.stride(0),
                        q_stage.stride(1),
                        q_pe.stride(0),
                        q_pe.stride(1),
                        self.c_base_cache.stride(0),
                        self.c_base_cache.stride(1),
                        ss_k_cache.stride(0),
                        ss_k_cache.stride(1),
                        kp_cache.stride(0),
                        kp_cache.stride(1),
                        cc_cache.stride(0) if self.has_fox else 0,
                        cc_cache.stride(1) if self.has_fox else 0,
                        self.part_m.stride(0),
                        self.part_m.stride(1),
                        self.part_b.stride(0),
                        self.part_b.stride(1),
                        self.part_s.stride(0),
                        self.part_s.stride(1),
                        HAS_FOX=self.has_fox,
                        HAS_ROW_ALPHA=has_alpha_step,
                        HAS_SEPARATE_SV=False,
                        HAS_PE=(attn.pe_dim > 0),
                        H_Q=attn.total_q_heads,
                        BLOCK_H=block_h,
                        D_BASE=self.cfg.tala_base_dim,
                        NUM_BASE_CHUNKS=num_base_chunks,
                        D_STAGE=self.cfg.tala_stage_dim,
                        BLOCK_STAGE=block_stage,
                        D_PE=max(1, attn.pe_dim),
                        BLOCK_PE=block_pe,
                        BLOCK_N=64,
                        NUM_SPLITS=self.num_splits,
                        PRUNE_THRESH=self.prune_thresh,
                        num_warps=4,
                    )
                    _tala_mla_merge_splitk_kernel[(bsz * attn.total_q_heads,)](
                        self.part_m,
                        self.part_l,
                        self.part_b,
                        self.part_s,
                        self.pos_tensor,
                        self._bar_bs_buf,
                        self.part_m.stride(0),
                        self.part_m.stride(1),
                        self.part_b.stride(0),
                        self.part_b.stride(1),
                        self.part_s.stride(0),
                        self.part_s.stride(1),
                        D_BASE=self.cfg.tala_base_dim,
                        BLOCK_BASE=block_base,
                        D_STAGE=self.cfg.tala_stage_dim,
                        BLOCK_STAGE=block_stage,
                        BLOCK_N=64,
                        NUM_SPLITS=self.num_splits,
                        BLOCK_SPLITS=block_splits,
                        num_warps=4,
                    )
                    bar_bs_4d = self._bar_bs_buf.view(
                        bsz, attn.n_kv_heads, attn.q_per_kv, self.cfg.tala_base_dim + self.cfg.tala_stage_dim
                    )
                    attn_out_grouped = torch.matmul(bar_bs_4d, self.absorbed_wv_bs_4d[eff_idx])  # (B, n_kv, q_per_kv, D_h)

                    if self.can_fuse_diff_epilogue:
                        assert (
                            attn.lambda_slot_bias is not None
                            and isinstance(attn.sub_norm, nn.RMSNorm)
                        )
                        g_bias = (
                            attn.out_gate_slot_bias[slot]
                            if (self._epilogue_gate_mode != 0 and attn.out_gate_slot_bias is not None)
                            else self._dummy_c
                        )
                        _asym_diff_subnorm_gate_kernel[(bsz * attn.n_heads,)](
                            attn_out_grouped,
                            fused_2d,
                            attn.lambda_slot_bias[slot],
                            attn.sub_norm.weight,
                            fused_2d,
                            g_bias,
                            self._merged_epilogue_buf,
                            fused_2d.stride(0),
                            fused_2d.stride(0),
                            LAM_OFFSET=offs["lam_off"],
                            GATE_OFFSET=offs["gate_off"],
                            N_HEADS=attn.n_heads,
                            N_KV=attn.n_kv_heads,
                            GROUP_SIZE=attn.group_size,
                            Q_PER_KV=attn.q_per_kv,
                            HEAD_DIM=attn.head_dim,
                            SUB_EPS=float(attn.sub_norm.eps),
                            IS_ASYM=(attn.attn_mode == "asym_diff"),
                            GATE_MODE=self._epilogue_gate_mode,
                            num_warps=4 if attn.head_dim >= 128 else 2,
                        )
                        attn_delta = attn.o_proj(self._merged_epilogue_buf.unsqueeze(1))
                    else:
                        lam_slice = (
                            fused_2d[:, offs["lam_off"] : offs["lam_end"]].unsqueeze(1)
                            if attn.lambda_proj is not None
                            else None
                        )
                        gate_slice = (
                            fused_2d[:, offs["gate_off"] : offs["gate_end"]].unsqueeze(1)
                            if attn.out_gate_proj is not None
                            else None
                        )
                        attn_delta = self._post_sdpa(
                            attn,
                            attn_out_grouped.view(bsz, attn.total_q_heads, 1, attn.head_dim),
                            attn_in,
                            slot,
                            lam_proj_out=lam_slice,
                            gate_proj_out=gate_slice,
                        )

                else:
                    # General path (`Canon-QK` or `Standard GQA` / `TALA`)
                    if attn.canon_qk is not None:
                        x_qk = attn.canon_qk.step_decode(
                            attn_in,
                            token_ids,
                            self.canon_qk_prev1[eff_idx],
                            self.canon_qk_prev2[eff_idx],
                            slot=slot,
                        )
                    else:
                        x_qk = attn_in

                    if self.has_fox:
                        if do_write_kv:
                            assert attn.forget_proj is not None and attn.forget_slot_bias is not None
                            f_slot = 0 if attn.is_loop_shared_mla else slot
                            log_f = F.logsigmoid(
                                attn.forget_proj(attn_in).float() + attn.forget_slot_bias[f_slot].float().view(1, 1, -1)
                            ).squeeze(1)
                            if eos_step_jump is not None:
                                log_f = log_f + eos_step_jump
                            c_curr = self.running_c[c_slot] + log_f
                            self.running_c[c_slot].copy_(c_curr)
                            self.cum_c_caches[c_slot].index_copy_(2, self.pos_tensor, c_curr.unsqueeze(-1))
                        else:
                            c_curr = self.running_c[c_slot]
                    else:
                        c_curr = self._dummy_c

                    q_raw = attn.q_proj(x_qk).view(bsz, attn.total_q_heads, 1, attn.head_dim)

                    if self.is_absorbed_mla:
                        assert (
                            self.c_base_cache is not None
                            and self.part_b is not None
                            and self.part_s is not None
                            and self._bar_bs_buf is not None
                            and attn.tala_stage_projs is not None
                            and attn.tala_stage_norms is not None
                            and attn.q_nope_norm is not None
                        )
                        w_slot = 0 if attn.is_loop_shared_mla else slot
                        if do_write_kv:
                            s_k_new = attn.tala_stage_norms[w_slot](attn.tala_stage_projs[w_slot](x_qk)).to(dtype=self.dtype)
                            self.s_stage_caches[c_slot].index_copy_(1, self.pos_tensor, s_k_new)
                            if self.has_canon_qk:
                                s_v_new = attn.tala_stage_norms[w_slot](attn.tala_stage_projs[w_slot](attn_in)).to(dtype=self.dtype)
                                self.s_stage_v_caches[c_slot].index_copy_(1, self.pos_tensor, s_v_new)

                        if attn.pe_dim > 0:
                            assert (
                                attn.k_pe_projs is not None
                                and attn.k_pe_norms is not None
                                and attn.pe_rope is not None
                                and attn.q_pe_norm is not None
                            )
                            if do_write_kv:
                                k_pe_1 = attn.k_pe_norms[w_slot](attn.k_pe_projs[w_slot](x_qk)).to(dtype=self.dtype)
                                k_pe_rot = self._apply_rope_at_pos(attn.pe_rope, k_pe_1.unsqueeze(1)).squeeze(1)
                                self.k_pe_caches[c_slot].index_copy_(1, self.pos_tensor, k_pe_rot)

                            q_nope_raw, q_pe_raw = q_raw.split([attn.nope_dim, attn.pe_dim], dim=-1)
                            q_nope = attn.q_nope_norm(q_nope_raw).to(dtype=self.dtype)
                            q_pe = (
                                self._apply_rope_at_pos(attn.pe_rope, attn.q_pe_norm(q_pe_raw).to(dtype=self.dtype))
                                .squeeze(2)
                                * inv_sqrt_d
                            ).contiguous()
                        else:
                            q_nope = attn.q_nope_norm(q_raw).to(dtype=self.dtype)
                            q_pe = self.s_stage_caches[c_slot][:, :1, :]

                        qn_g = q_nope.squeeze(2).view(bsz, attn.n_kv_heads, attn.q_per_kv, attn.nope_dim) * inv_sqrt_d
                        q_bs = torch.matmul(qn_g, self.absorbed_wk_bs_4d[eff_idx]).view(
                            bsz, attn.total_q_heads, self.cfg.tala_base_dim + self.cfg.tala_stage_dim
                        )
                        q_base = q_bs[:, :, : self.cfg.tala_base_dim]
                        q_stage = q_bs[:, :, self.cfg.tala_base_dim :]

                        num_base_chunks = (self.cfg.tala_base_dim + 63) // 64
                        block_base = max(16, triton.next_power_of_2(self.cfg.tala_base_dim))
                        block_stage = max(16, triton.next_power_of_2(self.cfg.tala_stage_dim))
                        block_pe = max(16, triton.next_power_of_2(max(1, attn.pe_dim)))
                        ss_k_cache = self.s_stage_caches[c_slot]
                        ss_v_cache = self.s_stage_v_caches[c_slot] if self.has_canon_qk else ss_k_cache
                        kp_cache = self.k_pe_caches[c_slot] if attn.pe_dim > 0 else ss_k_cache
                        cc_cache = self.cum_c_caches[c_slot] if self.has_fox else self.part_m

                        _tala_mla_fox_decode_splitk_kernel[(bsz, self.num_splits)](
                            q_base,
                            q_stage,
                            q_pe,
                            self.c_base_cache,
                            ss_k_cache,
                            ss_v_cache,
                            kp_cache,
                            cc_cache,
                            c_curr,
                            alpha_curr,
                            self.pos_tensor,
                            self.key_start_pos,
                            self.part_m,
                            self.part_l,
                            self.part_b,
                            self.part_s,
                            q_base.stride(0),
                            q_base.stride(1),
                            q_stage.stride(0),
                            q_stage.stride(1),
                            q_pe.stride(0),
                            q_pe.stride(1),
                            self.c_base_cache.stride(0),
                            self.c_base_cache.stride(1),
                            ss_k_cache.stride(0),
                            ss_k_cache.stride(1),
                            kp_cache.stride(0),
                            kp_cache.stride(1),
                            cc_cache.stride(0) if self.has_fox else 0,
                            cc_cache.stride(1) if self.has_fox else 0,
                            self.part_m.stride(0),
                            self.part_m.stride(1),
                            self.part_b.stride(0),
                            self.part_b.stride(1),
                            self.part_s.stride(0),
                            self.part_s.stride(1),
                            HAS_FOX=self.has_fox,
                            HAS_ROW_ALPHA=has_alpha_step,
                            HAS_SEPARATE_SV=self.has_canon_qk,
                            HAS_PE=(attn.pe_dim > 0),
                            H_Q=attn.total_q_heads,
                            BLOCK_H=block_h,
                            D_BASE=self.cfg.tala_base_dim,
                            NUM_BASE_CHUNKS=num_base_chunks,
                            D_STAGE=self.cfg.tala_stage_dim,
                            BLOCK_STAGE=block_stage,
                            D_PE=max(1, attn.pe_dim),
                            BLOCK_PE=block_pe,
                            BLOCK_N=64,
                            NUM_SPLITS=self.num_splits,
                            PRUNE_THRESH=self.prune_thresh,
                            num_warps=4,
                        )
                        _tala_mla_merge_splitk_kernel[(bsz * attn.total_q_heads,)](
                            self.part_m,
                            self.part_l,
                            self.part_b,
                            self.part_s,
                            self.pos_tensor,
                            self._bar_bs_buf,
                            self.part_m.stride(0),
                            self.part_m.stride(1),
                            self.part_b.stride(0),
                            self.part_b.stride(1),
                            self.part_s.stride(0),
                            self.part_s.stride(1),
                            D_BASE=self.cfg.tala_base_dim,
                            BLOCK_BASE=block_base,
                            D_STAGE=self.cfg.tala_stage_dim,
                            BLOCK_STAGE=block_stage,
                            BLOCK_N=64,
                            NUM_SPLITS=self.num_splits,
                            BLOCK_SPLITS=block_splits,
                            num_warps=4,
                        )
                        bar_bs_4d = self._bar_bs_buf.view(
                            bsz, attn.n_kv_heads, attn.q_per_kv, self.cfg.tala_base_dim + self.cfg.tala_stage_dim
                        )
                        attn_out = torch.matmul(bar_bs_4d, self.absorbed_wv_bs_4d[eff_idx]).view(
                            bsz, attn.total_q_heads, 1, attn.head_dim
                        )
                    else:
                        assert self.part_acc is not None and self._merged_gqa_buf is not None
                        k_new, v_new, _ = attn._compute_kv(
                            attn_in,
                            token_ids,
                            tala_base,
                            slot,
                            x_qk=(x_qk if self.has_canon_qk else None),
                        )
                        q_rot = self._apply_rope_at_pos(self.model.rope, attn.q_norm(q_raw).to(dtype=self.dtype))
                        if do_write_kv:
                            k_rot = self._apply_rope_at_pos(self.model.rope, attn.k_norm(k_new).to(dtype=self.dtype))
                            self.k_caches[c_slot].index_copy_(1, self.pos_tensor, k_rot.transpose(1, 2))
                            self.v_caches[c_slot].index_copy_(1, self.pos_tensor, v_new.to(dtype=self.dtype).transpose(1, 2))
                        q_scaled = (q_rot.squeeze(2) * inv_sqrt_d).contiguous()

                        block_g = max(16, triton.next_power_of_2(attn.q_per_kv))
                        block_d = max(16, triton.next_power_of_2(attn.head_dim))
                        cc_cache = self.cum_c_caches[c_slot] if self.has_fox else self.part_m
                        _gqa_fox_decode_splitk_kernel[(bsz * attn.n_kv_heads, self.num_splits)](
                            q_scaled,
                            self.k_caches[c_slot],
                            self.v_caches[c_slot],
                            cc_cache,
                            c_curr,
                            alpha_curr,
                            self.pos_tensor,
                            self.key_start_pos,
                            self.part_m,
                            self.part_l,
                            self.part_acc,
                            q_scaled.stride(0),
                            q_scaled.stride(1),
                            self.k_caches[c_slot].stride(0),
                            self.k_caches[c_slot].stride(1),
                            self.k_caches[c_slot].stride(2),
                            self.v_caches[c_slot].stride(0),
                            self.v_caches[c_slot].stride(1),
                            self.v_caches[c_slot].stride(2),
                            cc_cache.stride(0) if self.has_fox else 0,
                            cc_cache.stride(1) if self.has_fox else 0,
                            self.part_m.stride(0),
                            self.part_m.stride(1),
                            self.part_acc.stride(0),
                            self.part_acc.stride(1),
                            HAS_FOX=self.has_fox,
                            HAS_ROW_ALPHA=has_alpha_step,
                            H_Q=attn.total_q_heads,
                            H_KV=attn.n_kv_heads,
                            Q_PER_KV=attn.q_per_kv,
                            BLOCK_G=block_g,
                            HEAD_DIM=attn.head_dim,
                            BLOCK_N=64,
                            NUM_SPLITS=self.num_splits,
                            PRUNE_THRESH=self.prune_thresh,
                            num_warps=4,
                        )
                        _gqa_merge_splitk_kernel[(bsz * attn.total_q_heads,)](
                            self.part_m,
                            self.part_l,
                            self.part_acc,
                            self.pos_tensor,
                            self._merged_gqa_buf,
                            self.part_m.stride(0),
                            self.part_m.stride(1),
                            self.part_acc.stride(0),
                            self.part_acc.stride(1),
                            HEAD_DIM=attn.head_dim,
                            BLOCK_D=block_d,
                            BLOCK_N=64,
                            NUM_SPLITS=self.num_splits,
                            BLOCK_SPLITS=block_splits,
                            num_warps=4 if attn.head_dim >= 128 else 2,
                        )
                        attn_out = self._merged_gqa_buf.view(bsz, attn.total_q_heads, 1, attn.head_dim)

                    attn_delta = self._post_sdpa(attn, attn_out, attn_in, slot)

                x_mid = torch.addcmul(x_in, attn_delta.to(dtype=self.dtype), self._attn_out_scales[eff_idx])

                ffn_in = blk.ffn_norms[slot](x_mid).to(dtype=self.dtype)
                if isinstance(blk.ffn, DenseFFN) and blk.ffn.activation == "swiglu" and blk.ffn.sub_norms is None:
                    ffn_proj = blk.ffn.in_proj(ffn_in)
                    h_ffn = self.cfg.mlp_hidden_dim
                    _swiglu_decode_kernel[(bsz, triton.cdiv(h_ffn, 256))](
                        ffn_proj,
                        self._swiglu_out_buf,
                        HIDDEN_DIM=h_ffn,
                        BLOCK_H=256,
                        num_warps=4,
                    )
                    ffn_delta = blk.ffn.out_proj(self._swiglu_out_buf)
                else:
                    if isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                        ffn_delta, _, _ = blk.ffn(ffn_in, slot_id=slot, collect_stats=False)
                    else:
                        ffn_delta, _, _ = blk.ffn(ffn_in, slot_id=slot)
                h_next = torch.addcmul(x_mid, ffn_delta.to(dtype=self.dtype), self._ffn_out_scales[eff_idx])
                if self._ase_enabled and eff_idx == self._ase_post_middle_eff_idx:
                    assert self._ase_unit_buf is not None and self._ase_scale_buf is not None
                    h_norm = h_next.float().norm(dim=-1, keepdim=True)
                    h_next = h_next + (self._ase_scale_buf * h_norm * self._ase_unit_buf).to(dtype=h_next.dtype)

                self._decode_v_buf[num_bank_states].copy_(h_next.squeeze(1))
                if router.mode != "standard":
                    self._decode_k_buf[num_bank_states].copy_(router.make_key(h_next).squeeze(1))
                num_bank_states += 1

            if self.final_read_site is None:
                final_h = self._decode_v_buf[num_bank_states - 1].unsqueeze(1)
            else:
                final_h = router.read_buffer_inference(
                    self._decode_v_buf, self._decode_k_buf, num_bank_states, self.final_read_site
                ).unsqueeze(1)
            logits = self.model.lm_head(self.model.final_norm(final_h))

        if self.has_engram and not self.offload_engram_to_cpu:
            self._advance_device_engram_prev_ids(token_ids)
        self.pos_tensor.add_(1)
        return logits

    def _decode_step_reference_fallback(self, token_ids: torch.Tensor) -> torch.Tensor:
        """CPU / FP32 fallback path when Triton BF16 Tensor-Core path is unavailable."""
        bsz = self.batch_size
        cur_pos = self._pos
        seq_len = cur_pos + 1
        if self.offload_engram_to_cpu:
            self._stage_offloaded_engram_decode_step(token_ids, advance_prev=True, sync_current_stream=True)
        eos_step_jump = (
            self._eos_fox_jump * (token_ids == self.cfg.eos_token_id).to(torch.float32)
            if (self._eos_fox_jump != 0.0 and self.has_fox)
            else None
        )
        h0 = self.model.token_embedding(token_ids).to(dtype=self.dtype)
        if self.model.tala_base_proj is not None and self.model.tala_base_norm is not None:
            tala_base = self.model.tala_base_norm(self.model.tala_base_proj(h0)).to(dtype=self.dtype)
            if self.c_base_cache is not None:
                self.c_base_cache[:, cur_pos : cur_pos + 1, :].copy_(tala_base)
        else:
            tala_base = None

        assert isinstance(self.model.residuals, DepthResidualRouter)
        router = self.model.residuals
        bank: list[torch.Tensor] = [h0]
        keys: list[torch.Tensor] = [router.make_key(h0)]
        mid_prev_xins: list[torch.Tensor | None] = [None] * self.cfg.middle_layers

        for eff_idx, (blk, slot_id, r_site, l_emb, tr_idx) in enumerate(self.exec_plan):
            slot = slot_id % blk.num_slots
            c_slot = self.kv_cache_slot[eff_idx]
            do_write_kv = self.writes_kv[eff_idx]
            m_idx = self.middle_block_idx[eff_idx]

            x_in = bank[-1] if r_site is None else router.read(bank, keys, r_site, collect_stats=False)[0]
            if l_emb is not None:
                x_in = x_in + l_emb
            if tr_idx is not None:
                if self.model.recurloop_bridge is not None:
                    h_stem = bank[self.cfg.begin_layers]
                    h_loop_prev = bank[-1]
                    x_in, _ = self.model.recurloop_bridge.apply_transition(
                        x_in, h_stem, self.prev_loop_exits[tr_idx], tr_idx=tr_idx, collect_stats=False
                    )
                    self.prev_loop_exits[tr_idx].copy_(h_loop_prev)
                elif self.model.xtoken_bridge is not None:
                    h_loop_prev = bank[-1]
                    x_in, _ = self.model.xtoken_bridge.apply_transition(
                        x_in, self.prev_loop_exits[tr_idx], token_ids, tr_idx=tr_idx, collect_stats=False
                    )
                    self.prev_loop_exits[tr_idx].copy_(h_loop_prev)

            if blk.engram is not None:
                if self.offload_engram_to_cpu:
                    x_in, _ = blk.engram.forward_with_retrieved(
                        x_in, self._engram_staged_bufs[eff_idx], collect_stats=False
                    )
                else:
                    x_in, _ = blk.engram(
                        x_in,
                        token_ids,
                        prev_input_ids=self._engram_prev_ids_dev,
                        collect_stats=False,
                    )

            attn_in = blk.attn_norms[slot](x_in).to(dtype=self.dtype)
            attn = blk.attn
            inv_sqrt_d = 1.0 / math.sqrt(attn.head_dim)

            if attn.canon_qk is not None:
                x_qk = attn.canon_qk.step_decode(
                    attn_in,
                    token_ids,
                    self.canon_qk_prev1[eff_idx],
                    self.canon_qk_prev2[eff_idx],
                    slot=slot,
                )
            else:
                x_qk = attn_in

            if self.has_fox:
                if do_write_kv:
                    assert attn.forget_proj is not None and attn.forget_slot_bias is not None
                    f_slot = 0 if attn.is_loop_shared_mla else slot
                    log_f = F.logsigmoid(
                        attn.forget_proj(attn_in).float() + attn.forget_slot_bias[f_slot].float().view(1, 1, -1)
                    ).squeeze(1)
                    if eos_step_jump is not None:
                        log_f = log_f + eos_step_jump
                    c_curr = self.running_c[c_slot] + log_f
                    self.running_c[c_slot].copy_(c_curr)
                    self.cum_c_caches[c_slot][:, :, cur_pos].copy_(c_curr)
                else:
                    c_curr = self.running_c[c_slot]
            else:
                c_curr = self._dummy_c

            has_alpha_step = bool(
                self.has_row_fox and m_idx is not None and slot >= 1 and attn.row_fox_bias is not None
            )
            if has_alpha_step:
                assert m_idx is not None
                prev_x_step = mid_prev_xins[m_idx]
                assert prev_x_step is not None
                alpha_curr: torch.Tensor | None = attn.compute_row_fox_alpha(x_in, prev_x_step, slot=slot).squeeze(-1)
            else:
                alpha_curr = None
            if self.has_row_fox and m_idx is not None:
                mid_prev_xins[m_idx] = x_in

            q_raw = attn.q_proj(x_qk).view(bsz, 1, attn.total_q_heads, attn.head_dim).transpose(1, 2)
            if self.is_absorbed_mla:
                assert (
                    self.c_base_cache is not None
                    and attn.tala_stage_projs is not None
                    and attn.tala_stage_norms is not None
                    and attn.q_nope_norm is not None
                )
                w_slot = 0 if attn.is_loop_shared_mla else slot
                if do_write_kv:
                    s_k_new = attn.tala_stage_norms[w_slot](attn.tala_stage_projs[w_slot](x_qk)).to(dtype=self.dtype)
                    self.s_stage_caches[c_slot][:, cur_pos : cur_pos + 1, :].copy_(s_k_new)
                    if self.has_canon_qk:
                        s_v_new = attn.tala_stage_norms[w_slot](attn.tala_stage_projs[w_slot](attn_in)).to(dtype=self.dtype)
                        self.s_stage_v_caches[c_slot][:, cur_pos : cur_pos + 1, :].copy_(s_v_new)
                if attn.pe_dim > 0:
                    assert (
                        attn.k_pe_projs is not None
                        and attn.k_pe_norms is not None
                        and attn.pe_rope is not None
                        and attn.q_pe_norm is not None
                    )
                    if do_write_kv:
                        k_pe_1 = attn.k_pe_norms[w_slot](attn.k_pe_projs[w_slot](x_qk)).to(dtype=self.dtype)
                        k_pe_rot = attn.pe_rope.apply(k_pe_1.unsqueeze(1), start_pos=cur_pos).squeeze(1)
                        self.k_pe_caches[c_slot][:, cur_pos : cur_pos + 1, :].copy_(k_pe_rot)
                    q_nope_raw, q_pe_raw = q_raw.split([attn.nope_dim, attn.pe_dim], dim=-1)
                    q_nope = attn.q_nope_norm(q_nope_raw).to(dtype=self.dtype)
                    q_pe = (
                        attn.pe_rope.apply(attn.q_pe_norm(q_pe_raw).to(dtype=self.dtype), start_pos=cur_pos).squeeze(2)
                        * inv_sqrt_d
                    )
                else:
                    q_nope = attn.q_nope_norm(q_raw).to(dtype=self.dtype)
                    q_pe = self.s_stage_caches[c_slot][:, :1, :]
                wk_b, wv_b, wk_s, wv_s = self.absorbed_weights[eff_idx]
                qn_g = q_nope.squeeze(2).view(bsz, attn.n_kv_heads, attn.q_per_kv, attn.nope_dim) * inv_sqrt_d
                q_base = torch.einsum("bgrd,gdm->bgrm", qn_g, wk_b).reshape(bsz, attn.total_q_heads, self.cfg.tala_base_dim)
                q_stage = torch.einsum("bgrd,gdm->bgrm", qn_g, wk_s).reshape(bsz, attn.total_q_heads, self.cfg.tala_stage_dim)
                cb_slice = self.c_base_cache[:, :seq_len, :]
                ss_k_slice = self.s_stage_caches[c_slot][:, :seq_len, :]
                ss_v_slice = self.s_stage_v_caches[c_slot][:, :seq_len, :] if self.has_canon_qk else ss_k_slice
                scores = torch.einsum("bhm,btm->bht", q_base.float(), cb_slice.float()) + torch.einsum(
                    "bhm,btm->bht", q_stage.float(), ss_k_slice.float()
                )
                if attn.pe_dim > 0:
                    kp_slice = self.k_pe_caches[c_slot][:, :seq_len, :]
                    scores = scores + torch.einsum("bhm,btm->bht", q_pe.float(), kp_slice.float())
                if self.has_fox:
                    decay_ref = c_curr.unsqueeze(-1) - self.cum_c_caches[c_slot][:, :, :seq_len]
                    if alpha_curr is not None:
                        decay_ref = alpha_curr.unsqueeze(-1) * decay_ref
                    scores = scores + decay_ref
                if self._has_left_pad:
                    valid_ref = torch.arange(seq_len, device=self.device).unsqueeze(0) >= self.key_start_pos.unsqueeze(1)
                    scores = scores.masked_fill(~valid_ref.unsqueeze(1), -float("inf"))
                probs = F.softmax(scores, dim=-1).to(dtype=self.dtype)
                bar_bg = torch.einsum("bht,btm->bhm", probs, cb_slice).view(
                    bsz, attn.n_kv_heads, attn.q_per_kv, self.cfg.tala_base_dim
                )
                bar_sg = torch.einsum("bht,btm->bhm", probs, ss_v_slice).view(
                    bsz, attn.n_kv_heads, attn.q_per_kv, self.cfg.tala_stage_dim
                )
                attn_out = (
                    torch.einsum("bgrm,gdm->bgrd", bar_bg, wv_b) + torch.einsum("bgrm,gdm->bgrd", bar_sg, wv_s)
                ).reshape(bsz, attn.total_q_heads, 1, attn.head_dim)
            else:
                k_new, v_new, _ = attn._compute_kv(
                    attn_in,
                    token_ids,
                    tala_base,
                    slot,
                    x_qk=(x_qk if self.has_canon_qk else None),
                )
                q_rot = self.model.rope.apply(attn.q_norm(q_raw).to(dtype=self.dtype), start_pos=cur_pos)
                if do_write_kv:
                    k_rot = self.model.rope.apply(attn.k_norm(k_new).to(dtype=self.dtype), start_pos=cur_pos)
                    self.k_caches[c_slot][:, cur_pos : cur_pos + 1, :, :].copy_(k_rot.transpose(1, 2))
                    self.v_caches[c_slot][:, cur_pos : cur_pos + 1, :, :].copy_(v_new.to(dtype=self.dtype).transpose(1, 2))
                q_scaled = q_rot.squeeze(2) * inv_sqrt_d
                k_sl = self.k_caches[c_slot][:, :seq_len, :, :].permute(0, 2, 1, 3).repeat_interleave(attn.q_per_kv, dim=1)
                v_sl = self.v_caches[c_slot][:, :seq_len, :, :].permute(0, 2, 1, 3).repeat_interleave(attn.q_per_kv, dim=1)
                scores = torch.einsum("bhd,bhtd->bht", q_scaled.float(), k_sl.float())
                if self.has_fox:
                    decay_ref = c_curr.unsqueeze(-1) - self.cum_c_caches[c_slot][:, :, :seq_len]
                    if alpha_curr is not None:
                        decay_ref = alpha_curr.unsqueeze(-1) * decay_ref
                    scores = scores + decay_ref
                if self._has_left_pad:
                    valid_ref = torch.arange(seq_len, device=self.device).unsqueeze(0) >= self.key_start_pos.unsqueeze(1)
                    scores = scores.masked_fill(~valid_ref.unsqueeze(1), -float("inf"))
                probs = F.softmax(scores, dim=-1).to(dtype=self.dtype)
                attn_out = torch.einsum("bht,bhtd->bhd", probs, v_sl).unsqueeze(2)

            attn_delta = self._post_sdpa(attn, attn_out, attn_in, slot)
            x_mid = x_in + attn_delta.to(dtype=self.dtype) * blk.attn_out_scale[slot].to(dtype=self.dtype).view(1, 1, -1)
            if isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                ffn_delta, _, _ = blk.ffn(blk.ffn_norms[slot](x_mid).to(dtype=self.dtype), slot_id=slot, collect_stats=False)
            else:
                ffn_delta, _, _ = blk.ffn(blk.ffn_norms[slot](x_mid).to(dtype=self.dtype), slot_id=slot)
            h_next = x_mid + ffn_delta.to(dtype=self.dtype) * blk.ffn_out_scale[slot].to(dtype=self.dtype).view(1, 1, -1)
            if self._ase_enabled and eff_idx == self._ase_post_middle_eff_idx:
                assert self._ase_unit_buf is not None and self._ase_scale_buf is not None
                h_norm = h_next.float().norm(dim=-1, keepdim=True)
                h_next = h_next + (self._ase_scale_buf * h_norm * self._ase_unit_buf).to(dtype=h_next.dtype)
            bank.append(h_next)
            keys.append(router.make_key(h_next))

        final_h = (
            bank[-1]
            if self.final_read_site is None
            else router.read(bank, keys, self.final_read_site, collect_stats=False)[0]
        )
        logits = self.model.lm_head(self.model.final_norm(final_h))
        if self.has_engram and not self.offload_engram_to_cpu:
            self._advance_device_engram_prev_ids(token_ids)
        self.pos = seq_len
        return logits

    def _capture_cuda_graph(self) -> None:
        saved_pos = self._pos
        saved_rc = [rc.clone() for rc in self.running_c]
        saved_ple = [ple.clone() for ple in self.prev_loop_exits]
        saved_p1 = [p1.clone() for p1 in self.canon_qk_prev1]
        saved_p2 = [p2.clone() for p2 in self.canon_qk_prev2]
        saved_eng_dev = self._engram_prev_ids_dev.clone() if self._engram_prev_ids_dev is not None else None
        saved_staged = {k: v.clone() for k, v in self._engram_staged_bufs.items()}

        def _restore_rolling() -> None:
            self.pos_tensor.fill_(saved_pos)
            for rc, src in zip(self.running_c, saved_rc):
                rc.copy_(src)
            for ple, src in zip(self.prev_loop_exits, saved_ple):
                ple.copy_(src)
            for p1, src in zip(self.canon_qk_prev1, saved_p1):
                p1.copy_(src)
            for p2, src in zip(self.canon_qk_prev2, saved_p2):
                p2.copy_(src)
            if self._engram_prev_ids_dev is not None and saved_eng_dev is not None:
                self._engram_prev_ids_dev.copy_(saved_eng_dev)
            for k, src in saved_staged.items():
                self._engram_staged_bufs[k].copy_(src)

        cur_stream = torch.cuda.current_stream(device=self.device)
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(cur_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                _restore_rolling()
                _ = self._decode_step_triton_body(self._graph_token_buf, inside_cuda_graph=True)
            _restore_rolling()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup_stream):
            self._graph_logits_out = self._decode_step_triton_body(self._graph_token_buf, inside_cuda_graph=True)

        # Restore state on warmup_stream once more, then sync current stream before first `.replay()`
        with torch.cuda.stream(warmup_stream):
            _restore_rolling()
        cur_stream.wait_stream(warmup_stream)
        self._cuda_graph = graph

    @torch.no_grad()
    def decode_step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Generates next-token logits `(B, 1, V)` for a single decode step `token_ids` `(B, 1)` at `self.pos`.
        Uses Grouped-Head BF16 Tensor-Core Flash-Decoding + `torch.cuda.CUDAGraph` on CUDA BF16, with optional
        zero-VRAM CPU-pinned `CausalEngram` prefetch into a static GPU staging buffer before graph replay.
        """
        bsz, step_len = token_ids.shape
        if bsz != self.batch_size or step_len != 1:
            raise ValueError(f"Expected (B={self.batch_size}, 1) token_ids, got {tuple(token_ids.shape)}")
        if self._pos + 1 > self.max_seq_len:
            raise RuntimeError(f"Decode position {self._pos + 1} exceeds max_seq_len={self.max_seq_len}")

        can_triton = (
            HAS_TRITON
            and self.device.type == "cuda"
            and self.dtype == torch.bfloat16
            and (self.is_absorbed_mla or ((self.cfg.head_dim & (self.cfg.head_dim - 1) == 0) and self.cfg.head_dim >= 16))
        )
        if not can_triton:
            return self._decode_step_reference_fallback(token_ids)

        if self.use_cuda_graph:
            self._graph_token_buf.copy_(token_ids)
            if self._cuda_graph is None:
                self._capture_cuda_graph()
            if self.offload_engram_to_cpu:
                self._stage_offloaded_engram_decode_step(token_ids, advance_prev=True, on_current_stream=True)
            assert self._cuda_graph is not None and self._graph_logits_out is not None
            self._cuda_graph.replay()
            self._pos += 1
            return self._graph_logits_out

        if self.offload_engram_to_cpu:
            self._stage_offloaded_engram_decode_step(token_ids, advance_prev=True, sync_current_stream=False)
        out = self._decode_step_triton_body(token_ids, inside_cuda_graph=False)
        self._pos += 1
        return out

    @torch.no_grad()
    def set_ase(self, unit_dirs: torch.Tensor | None = None, scales: torch.Tensor | Sequence[float] | None = None) -> None:
        """Sets Final-Loop ASE unit vectors `(B, D)` and relative scale `(B,)` in-place (CUDA-Graph safe)."""
        if not self._ase_enabled or self._ase_unit_buf is None or self._ase_scale_buf is None:
            return
        if unit_dirs is None or scales is None:
            self._ase_unit_buf.zero_()
            self._ase_scale_buf.zero_()
            return
        s_t = torch.as_tensor(scales, device=self.device, dtype=torch.float32).reshape(-1)
        n_rows = min(self.batch_size, int(unit_dirs.shape[0]), int(s_t.numel()))
        self._ase_unit_buf.zero_()
        self._ase_scale_buf.zero_()
        if n_rows > 0:
            u = unit_dirs[:n_rows].to(device=self.device, dtype=torch.float32)
            u = F.normalize(u, dim=-1)
            self._ase_unit_buf[:n_rows, 0, :].copy_(u)
            self._ase_scale_buf[:n_rows, 0, 0].copy_(s_t[:n_rows])

    @torch.no_grad()
    def update_ase_scales(self, scales: torch.Tensor | Sequence[float]) -> None:
        """Updates only Final-Loop ASE relative perturbation scales `(B,)` without changing unit directions."""
        if not self._ase_enabled or self._ase_scale_buf is None:
            return
        s_t = torch.as_tensor(scales, device=self.device, dtype=torch.float32).reshape(-1)
        n_rows = min(self.batch_size, int(s_t.numel()))
        self._ase_scale_buf.zero_()
        if n_rows > 0:
            self._ase_scale_buf[:n_rows, 0, 0].copy_(s_t[:n_rows])
