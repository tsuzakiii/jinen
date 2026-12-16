from __future__ import annotations

import math
import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_LOG2_E = 1.4426950408889634
CCE_BLOCK_M = 64
CCE_BLOCK_V = 128
CCE_BLOCK_D = 64


if HAS_TRITON:
    # ------------------------------------------------------------------
    # 1. Round 12 Liger-Style Chunked Fused Softmax / KL / Weighted MCE
    # ------------------------------------------------------------------
    @triton.jit
    def _vocab_ce_fwd_kernel(
        Logits,
        Targets,
        Lse_out,
        Loss_out,
        V,
        stride_row,
        IGNORE_INDEX: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(Targets + row)
        row_ptr = Logits + row * stride_row

        m_i = -1.0e30
        d_i = 0.0
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask = offs_v < V
            x = tl.load(row_ptr + offs_v, mask=mask, other=-1.0e30).to(tl.float32)
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            if USE_EXP2:
                rescale = tl.math.exp2((m_i - m_new) * 1.4426950408889634)
                terms = tl.where(mask, tl.math.exp2((x - m_new) * 1.4426950408889634), 0.0)
            else:
                rescale = tl.exp(m_i - m_new)
                terms = tl.where(mask, tl.exp(x - m_new), 0.0)
            d_i = d_i * rescale + tl.sum(terms, axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        tl.store(Lse_out + row, lse)

        valid = tgt != IGNORE_INDEX
        safe_t = tl.where(valid, tgt, 0)
        t_val = tl.load(row_ptr + safe_t).to(tl.float32)
        loss = tl.where(valid, lse - t_val, 0.0)
        tl.store(Loss_out + row, loss)

    @triton.jit
    def _vocab_ce_bwd_2d_kernel(
        Logits,
        Targets,
        Lse_in,
        RowScale,
        V,
        stride_row,
        IGNORE_INDEX: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs_v < V
        tgt = tl.load(Targets + row)
        scale = tl.load(RowScale + row).to(tl.float32)
        row_ptr = Logits + row * stride_row + offs_v

        if tgt == IGNORE_INDEX or scale == 0.0:
            tl.store(row_ptr, tl.zeros([BLOCK_V], dtype=Logits.dtype.element_ty), mask=mask)
            return

        lse = tl.load(Lse_in + row).to(tl.float32)
        x = tl.load(row_ptr, mask=mask, other=-1.0e30).to(tl.float32)
        if USE_EXP2:
            p = tl.math.exp2((x - lse) * 1.4426950408889634)
        else:
            p = tl.exp(x - lse)
        p = tl.minimum(p, 1.0)
        dl = scale * (p - tl.where(offs_v == tgt, 1.0, 0.0))
        tl.store(row_ptr, dl.to(Logits.dtype.element_ty), mask=mask)

    @triton.jit
    def _vocab_kl_ce_fwd_kernel(
        LogitsT,
        LogitsS,
        Targets,
        LseT_out,
        LseS_out,
        CeT_out,
        CeS_out,
        Kl_out,
        V,
        stride_t,
        stride_s,
        IGNORE_INDEX: tl.constexpr,
        COMPUTE_CE_T: tl.constexpr,
        COMPUTE_CE_S: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(Targets + row)
        row_t = LogitsT + row * stride_t
        row_s = LogitsS + row * stride_s

        mt = -1.0e30
        dt = 0.0
        ms = -1.0e30
        ds = 0.0
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask = offs_v < V
            xt = tl.load(row_t + offs_v, mask=mask, other=-1.0e30).to(tl.float32)
            xs = tl.load(row_s + offs_v, mask=mask, other=-1.0e30).to(tl.float32)

            mt_new = tl.maximum(mt, tl.max(xt, axis=0))
            ms_new = tl.maximum(ms, tl.max(xs, axis=0))
            if USE_EXP2:
                rt = tl.math.exp2((mt - mt_new) * 1.4426950408889634)
                rs = tl.math.exp2((ms - ms_new) * 1.4426950408889634)
                et = tl.where(mask, tl.math.exp2((xt - mt_new) * 1.4426950408889634), 0.0)
                es = tl.where(mask, tl.math.exp2((xs - ms_new) * 1.4426950408889634), 0.0)
            else:
                rt = tl.exp(mt - mt_new)
                rs = tl.exp(ms - ms_new)
                et = tl.where(mask, tl.exp(xt - mt_new), 0.0)
                es = tl.where(mask, tl.exp(xs - ms_new), 0.0)
            dt = dt * rt + tl.sum(et, axis=0)
            ds = ds * rs + tl.sum(es, axis=0)
            mt = mt_new
            ms = ms_new

        lse_t = mt + tl.log(dt)
        lse_s = ms + tl.log(ds)
        tl.store(LseT_out + row, lse_t)
        tl.store(LseS_out + row, lse_s)

        valid = tgt != IGNORE_INDEX
        if not valid:
            if COMPUTE_CE_T:
                tl.store(CeT_out + row, 0.0)
            if COMPUTE_CE_S:
                tl.store(CeS_out + row, 0.0)
            tl.store(Kl_out + row, 0.0)
            return

        if COMPUTE_CE_T:
            vt = tl.load(row_t + tgt).to(tl.float32)
            tl.store(CeT_out + row, lse_t - vt)
        if COMPUTE_CE_S:
            vs = tl.load(row_s + tgt).to(tl.float32)
            tl.store(CeS_out + row, lse_s - vs)

        kl_acc = 0.0
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask = offs_v < V
            xt = tl.load(row_t + offs_v, mask=mask, other=-1.0e30).to(tl.float32)
            xs = tl.load(row_s + offs_v, mask=mask, other=-1.0e30).to(tl.float32)
            log_pt = xt - lse_t
            log_ps = xs - lse_s
            if USE_EXP2:
                pt = tl.math.exp2(log_pt * 1.4426950408889634)
            else:
                pt = tl.exp(log_pt)
            kl_acc += tl.sum(tl.where(mask, pt * (log_pt - log_ps), 0.0), axis=0)
        tl.store(Kl_out + row, kl_acc)

    @triton.jit
    def _vocab_kl_ce_bwd_2d_kernel(
        LogitsT,
        LogitsS,
        Targets,
        LseT_in,
        LseS_in,
        Scales3,
        V,
        stride_t,
        stride_s,
        IGNORE_INDEX: tl.constexpr,
        UPDATE_T: tl.constexpr,
        COMPUTE_CE_S: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs_v < V
        tgt = tl.load(Targets + row)

        ptr_t = LogitsT + row * stride_t + offs_v
        ptr_s = LogitsS + row * stride_s + offs_v
        if tgt == IGNORE_INDEX:
            zeros_s = tl.zeros([BLOCK_V], dtype=LogitsS.dtype.element_ty)
            tl.store(ptr_s, zeros_s, mask=mask)
            if UPDATE_T:
                zeros_t = tl.zeros([BLOCK_V], dtype=LogitsT.dtype.element_ty)
                tl.store(ptr_t, zeros_t, mask=mask)
            return

        g_ce_t = tl.load(Scales3 + 0).to(tl.float32)
        g_ce_s = tl.load(Scales3 + 1).to(tl.float32)
        g_kl = tl.load(Scales3 + 2).to(tl.float32)
        lse_t = tl.load(LseT_in + row).to(tl.float32)
        lse_s = tl.load(LseS_in + row).to(tl.float32)

        xt = tl.load(ptr_t, mask=mask, other=-1.0e30).to(tl.float32)
        xs = tl.load(ptr_s, mask=mask, other=-1.0e30).to(tl.float32)
        if USE_EXP2:
            p_t = tl.math.exp2((xt - lse_t) * 1.4426950408889634)
            p_s = tl.math.exp2((xs - lse_s) * 1.4426950408889634)
        else:
            p_t = tl.exp(xt - lse_t)
            p_s = tl.exp(xs - lse_s)

        is_tgt = tl.where(offs_v == tgt, 1.0, 0.0)
        g_tot_s = (g_ce_s + g_kl) if COMPUTE_CE_S else g_kl
        dl_s = g_tot_s * p_s - g_kl * p_t
        if COMPUTE_CE_S:
            dl_s -= g_ce_s * is_tgt
        tl.store(ptr_s, dl_s.to(LogitsS.dtype.element_ty), mask=mask)

        if UPDATE_T:
            dl_t = g_ce_t * (p_t - is_tgt)
            tl.store(ptr_t, dl_t.to(LogitsT.dtype.element_ty), mask=mask)

    @triton.jit
    def _vocab_mce_fwd_kernel(
        Logits,
        TargetBags,
        NormBagWeights,
        RowValid,
        Lse_out,
        Loss_out,
        V,
        stride_row,
        stride_b,
        stride_w,
        BAG_SIZE: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_ptr = Logits + row * stride_row

        m_i = -1.0e30
        d_i = 0.0
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + tl.arange(0, BLOCK_V)
            mask = offs_v < V
            x = tl.load(row_ptr + offs_v, mask=mask, other=-1.0e30).to(tl.float32)
            m_new = tl.maximum(m_i, tl.max(x, axis=0))
            if USE_EXP2:
                rescale = tl.math.exp2((m_i - m_new) * 1.4426950408889634)
                terms = tl.where(mask, tl.math.exp2((x - m_new) * 1.4426950408889634), 0.0)
            else:
                rescale = tl.exp(m_i - m_new)
                terms = tl.where(mask, tl.exp(x - m_new), 0.0)
            d_i = d_i * rescale + tl.sum(terms, axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        tl.store(Lse_out + row, lse)

        if tl.load(RowValid + row) == 0:
            tl.store(Loss_out + row, 0.0)
            return

        weighted_tgt = 0.0
        for k in tl.static_range(0, BAG_SIZE):
            tk = tl.load(TargetBags + row * stride_b + k)
            wk = tl.load(NormBagWeights + row * stride_w + k).to(tl.float32)
            vk = (tk != IGNORE_INDEX) & (wk != 0.0)
            st = tl.where(vk, tk, 0)
            lv = tl.load(row_ptr + st).to(tl.float32)
            weighted_tgt += tl.where(vk, wk * lv, 0.0)

        tl.store(Loss_out + row, lse - weighted_tgt)

    @triton.jit
    def _vocab_mce_bwd_2d_kernel(
        Logits,
        TargetBags,
        NormBagWeights,
        RowValid,
        Lse_in,
        ScalePtr,
        V,
        stride_row,
        stride_b,
        stride_w,
        BAG_SIZE: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        BLOCK_V: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs_v < V
        row_ptr = Logits + row * stride_row + offs_v

        scale = tl.load(ScalePtr).to(tl.float32)
        if tl.load(RowValid + row) == 0 or scale == 0.0:
            tl.store(row_ptr, tl.zeros([BLOCK_V], dtype=Logits.dtype.element_ty), mask=mask)
            return

        tgt_contrib = tl.zeros([BLOCK_V], dtype=tl.float32)
        for k in tl.static_range(0, BAG_SIZE):
            tk = tl.load(TargetBags + row * stride_b + k)
            wk = tl.load(NormBagWeights + row * stride_w + k).to(tl.float32)
            vk = (tk != IGNORE_INDEX) & (wk != 0.0)
            tgt_contrib += tl.where(vk & (offs_v == tk), wk, 0.0)

        lse = tl.load(Lse_in + row).to(tl.float32)
        x = tl.load(row_ptr, mask=mask, other=-1.0e30).to(tl.float32)
        if USE_EXP2:
            p = tl.math.exp2((x - lse) * 1.4426950408889634)
        else:
            p = tl.exp(x - lse)
        p = tl.minimum(p, 1.0)
        dl = scale * (p - tgt_contrib)
        tl.store(row_ptr, dl.to(Logits.dtype.element_ty), mask=mask)

    # ------------------------------------------------------------------
    # 2. True Apple-Style Cut Cross-Entropy (`CCE`, arXiv:2411.09009)
    # ------------------------------------------------------------------
    @triton.jit
    def _cce_fwd_lse_tilemax_kernel(
        Z,
        W,
        PartialM,
        PartialD,
        TileMaxLogit,
        N,
        V,
        D,
        stride_zm,
        stride_zd,
        stride_wv,
        stride_wd,
        stride_pm_s,
        stride_tm_m,
        num_v_blocks,
        V_GROUP_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
        USE_EXP2: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_vs = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < N

        m_row = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        d_row = tl.zeros([BLOCK_M], dtype=tl.float32)

        v_blk_start = pid_vs * V_GROUP_TILES
        v_blk_end = tl.minimum(num_v_blocks, v_blk_start + V_GROUP_TILES)

        for v_blk in range(v_blk_start, v_blk_end):
            offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = offs_v < V
            acc = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                d_mask = offs_d < D
                z_tile = tl.load(
                    Z + offs_m[:, None] * stride_zm + offs_d[None, :] * stride_zd,
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    W + offs_v[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                if USE_IEEE:
                    acc = tl.dot(z_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")
                else:
                    acc = tl.dot(z_tile, tl.trans(w_tile), acc=acc)

            valid_2d = m_mask[:, None] & v_mask[None, :]
            logits_v = tl.where(valid_2d, acc, -1.0e30)
            row_max = tl.max(logits_v, axis=1)
            tile_max = tl.max(row_max, axis=0)
            tl.store(
                TileMaxLogit + pid_m * stride_tm_m + v_blk,
                tile_max.to(TileMaxLogit.dtype.element_ty),
            )

            m_new = tl.maximum(m_row, row_max)
            if USE_EXP2:
                rescale = tl.math.exp2((m_row - m_new) * 1.4426950408889634)
                terms = tl.where(valid_2d, tl.math.exp2((logits_v - m_new[:, None]) * 1.4426950408889634), 0.0)
            else:
                rescale = tl.exp(m_row - m_new)
                terms = tl.where(valid_2d, tl.exp(logits_v - m_new[:, None]), 0.0)
            d_row = d_row * rescale + tl.sum(terms, axis=1)
            m_row = m_new

        tl.store(PartialM + pid_vs * stride_pm_s + offs_m, m_row, mask=m_mask)
        tl.store(PartialD + pid_vs * stride_pm_s + offs_m, d_row, mask=m_mask)

    @triton.jit
    def _cce_reduce_lse_kernel(
        PartialM,
        PartialD,
        RowValid,
        LseOut,
        MinLseMBlk,
        N,
        stride_pm_s,
        V_SPLITS,
        BLOCK_M: tl.constexpr,
        USE_EXP2: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < N

        m_max = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        for vs in range(0, V_SPLITS):
            mv = tl.load(PartialM + vs * stride_pm_s + offs_m, mask=m_mask, other=-1.0e30)
            m_max = tl.maximum(m_max, mv)

        d_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
        for vs in range(0, V_SPLITS):
            mv = tl.load(PartialM + vs * stride_pm_s + offs_m, mask=m_mask, other=-1.0e30)
            dv = tl.load(PartialD + vs * stride_pm_s + offs_m, mask=m_mask, other=0.0)
            if USE_EXP2:
                scale = tl.math.exp2((mv - m_max) * 1.4426950408889634)
            else:
                scale = tl.exp(mv - m_max)
            d_sum += dv * scale

        lse = m_max + tl.log(d_sum)
        tl.store(LseOut + offs_m, lse, mask=m_mask)

        r_valid = tl.load(RowValid + offs_m, mask=m_mask, other=0) != 0
        lse_for_min = tl.where(m_mask & r_valid, lse, 1.0e30)
        tl.store(MinLseMBlk + pid_m, tl.min(lse_for_min, axis=0))

    @triton.jit
    def _cce_ce_tgt_loss_kernel(
        Z,
        W,
        Targets,
        LseIn,
        LossOut,
        D,
        stride_zm,
        stride_zd,
        stride_wv,
        stride_wd,
        BLOCK_D: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tgt = tl.load(Targets + row)
        if tgt == IGNORE_INDEX:
            tl.store(LossOut + row, 0.0)
            return

        acc = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            d_mask = offs_d < D
            zv = tl.load(Z + row * stride_zm + offs_d * stride_zd, mask=d_mask, other=0.0).to(tl.float32)
            wv = tl.load(W + tgt * stride_wv + offs_d * stride_wd, mask=d_mask, other=0.0).to(tl.float32)
            acc += tl.sum(zv * wv, axis=0)
        lse = tl.load(LseIn + row).to(tl.float32)
        tl.store(LossOut + row, lse - acc)

    @triton.jit
    def _cce_mce_tgt_loss_kernel(
        Z,
        W,
        TargetBags,
        NormBagWeights,
        RowValid,
        LseIn,
        LossOut,
        D,
        stride_zm,
        stride_zd,
        stride_wv,
        stride_wd,
        stride_bm,
        stride_wm,
        BAG_SIZE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if tl.load(RowValid + row) == 0:
            tl.store(LossOut + row, 0.0)
            return

        weighted_logit = 0.0
        for k in tl.static_range(0, BAG_SIZE):
            tk = tl.load(TargetBags + row * stride_bm + k)
            wk = tl.load(NormBagWeights + row * stride_wm + k).to(tl.float32)
            if tk != IGNORE_INDEX and wk != 0.0:
                dot_k = 0.0
                for d0 in range(0, D, BLOCK_D):
                    offs_d = d0 + tl.arange(0, BLOCK_D)
                    d_mask = offs_d < D
                    zv = tl.load(Z + row * stride_zm + offs_d * stride_zd, mask=d_mask, other=0.0).to(tl.float32)
                    wv = tl.load(W + tk * stride_wv + offs_d * stride_wd, mask=d_mask, other=0.0).to(tl.float32)
                    dot_k += tl.sum(zv * wv, axis=0)
                weighted_logit += wk * dot_k

        lse = tl.load(LseIn + row).to(tl.float32)
        tl.store(LossOut + row, lse - weighted_logit)

    @triton.jit
    def _cce_compact_rows_kernel(
        Mask,
        OutIdx,
        OutCnt,
        stride_r,
        stride_o,
        NUM_COLS,
        BLOCK_C: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        cnt = 0
        for c0 in range(0, NUM_COLS, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            c_mask = offs_c < NUM_COLS
            is_act = (tl.load(Mask + r * stride_r + offs_c, mask=c_mask, other=0) != 0).to(tl.int32)
            pos = cnt + tl.cumsum(is_act, axis=0) - 1
            tl.store(OutIdx + r * stride_o + pos, offs_c.to(tl.int32), mask=(c_mask & (is_act != 0)))
            cnt += tl.sum(is_act, axis=0)
        tl.store(OutCnt + r, cnt.to(tl.int32))

    @triton.jit
    def _cce_bwd_dz_kernel(
        Z,
        W,
        TargetsOrBags,
        NormBagWeights,
        RowValid,
        LseIn,
        RowScale,
        MActiveVBlks,
        MActiveCnt,
        dZBuf,
        N,
        V,
        D,
        stride_zm,
        stride_zd,
        stride_wv,
        stride_wd,
        stride_bm,
        stride_wm,
        stride_mav_m,
        stride_dzs,
        stride_dzm,
        stride_dzd,
        NUM_V_BLOCKS,
        V_SPLITS_DZ,
        BAG_SIZE: tl.constexpr,
        IS_MCE: tl.constexpr,
        FILTER_ACTIVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        USE_EXP2: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_vs = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = offs_m < N

        cnt_m = tl.load(MActiveCnt + pid_m) if FILTER_ACTIVE else NUM_V_BLOCKS
        per_split = (cnt_m + V_SPLITS_DZ - 1) // V_SPLITS_DZ
        idx_start = tl.minimum(cnt_m, pid_vs * per_split)
        idx_end = tl.minimum(cnt_m, idx_start + per_split)

        if idx_start >= idx_end:
            zeros_z = tl.zeros([BLOCK_M, BLOCK_D], dtype=dZBuf.dtype.element_ty)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                d_mask = offs_d < D
                tl.store(
                    dZBuf + pid_vs * stride_dzs + offs_m[:, None] * stride_dzm + offs_d[None, :] * stride_dzd,
                    zeros_z,
                    mask=m_mask[:, None] & d_mask[None, :],
                )
            return

        lse_m = tl.load(LseIn + offs_m, mask=m_mask, other=0.0).to(tl.float32)
        scale_m = tl.load(RowScale + offs_m, mask=m_mask, other=0.0).to(tl.float32)
        if IS_MCE:
            rvalid_m = m_mask & (tl.load(RowValid + offs_m, mask=m_mask, other=0) != 0)
        else:
            tgt_m = tl.load(TargetsOrBags + offs_m, mask=m_mask, other=IGNORE_INDEX)
            valid_m = m_mask & (tgt_m != IGNORE_INDEX)

        for idx in range(idx_start, idx_end):
            v_blk = tl.load(MActiveVBlks + pid_m * stride_mav_m + idx).to(tl.int64) if FILTER_ACTIVE else idx
            offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
            v_mask = offs_v < V
            acc = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                d_mask = offs_d < D
                z_tile = tl.load(
                    Z + offs_m[:, None] * stride_zm + offs_d[None, :] * stride_zd,
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    W + offs_v[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                if USE_IEEE:
                    acc = tl.dot(z_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")
                else:
                    acc = tl.dot(z_tile, tl.trans(w_tile), acc=acc)

            if USE_EXP2:
                p = tl.math.exp2((acc - lse_m[:, None]) * 1.4426950408889634)
            else:
                p = tl.exp(acc - lse_m[:, None])
            p = tl.where(v_mask[None, :], tl.minimum(p, 1.0), 0.0)

            if IS_MCE:
                tgt_term = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
                for k in tl.static_range(0, BAG_SIZE):
                    tk = tl.load(TargetsOrBags + offs_m * stride_bm + k, mask=m_mask, other=IGNORE_INDEX)
                    wk = tl.load(NormBagWeights + offs_m * stride_wm + k, mask=m_mask, other=0.0).to(tl.float32)
                    match = rvalid_m[:, None] & (tk[:, None] != IGNORE_INDEX) & (tk[:, None] == offs_v[None, :])
                    tgt_term += tl.where(match, wk[:, None], 0.0)
                dl_dot = (scale_m[:, None] * (p - tgt_term)).to(Z.dtype.element_ty)
            else:
                is_tgt = (tgt_m[:, None] == offs_v[None, :]) & valid_m[:, None]
                dl_dot = (scale_m[:, None] * (p - is_tgt.to(tl.float32))).to(Z.dtype.element_ty)

            is_first = idx == idx_start
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                d_mask = offs_d < D
                w_tile = tl.load(
                    W + offs_v[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                dz_ptr = dZBuf + pid_vs * stride_dzs + offs_m[:, None] * stride_dzm + offs_d[None, :] * stride_dzd
                if is_first:
                    if USE_IEEE:
                        dz_val = tl.dot(dl_dot, w_tile, input_precision="ieee")
                    else:
                        dz_val = tl.dot(dl_dot, w_tile)
                else:
                    dz_prev = tl.load(dz_ptr, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
                    if USE_IEEE:
                        dz_val = tl.dot(dl_dot, w_tile, acc=dz_prev, input_precision="ieee")
                    else:
                        dz_val = tl.dot(dl_dot, w_tile, acc=dz_prev)
                tl.store(dz_ptr, dz_val, mask=m_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _cce_bwd_dw_kernel(
        Z,
        W,
        TargetsOrBags,
        NormBagWeights,
        RowValid,
        LseIn,
        RowScale,
        VActiveMBlks,
        VActiveCnt,
        dWOut,
        N,
        V,
        D,
        stride_zm,
        stride_zd,
        stride_wv,
        stride_wd,
        stride_bm,
        stride_wm,
        stride_vam_v,
        stride_dwv,
        stride_dwd,
        NUM_M_BLOCKS,
        BAG_SIZE: tl.constexpr,
        IS_MCE: tl.constexpr,
        FILTER_ACTIVE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_D_ACC: tl.constexpr,
        IGNORE_INDEX: tl.constexpr,
        USE_EXP2: tl.constexpr,
        USE_IEEE: tl.constexpr,
    ):
        pid_v = tl.program_id(0).to(tl.int64)
        pid_da = tl.program_id(1).to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_da = pid_da * BLOCK_D_ACC + tl.arange(0, BLOCK_D_ACC)
        v_mask = offs_v < V
        da_mask = offs_da < D
        cnt_v = tl.load(VActiveCnt + pid_v) if FILTER_ACTIVE else NUM_M_BLOCKS

        dw_acc = tl.zeros([BLOCK_V, BLOCK_D_ACC], dtype=tl.float32)
        if cnt_v == 0:
            tl.store(
                dWOut + offs_v[:, None] * stride_dwv + offs_da[None, :] * stride_dwd,
                dw_acc,
                mask=v_mask[:, None] & da_mask[None, :],
            )
            return

        for idx in range(0, cnt_v):
            m_blk = tl.load(VActiveMBlks + pid_v * stride_vam_v + idx).to(tl.int64) if FILTER_ACTIVE else idx
            offs_m = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = offs_m < N

            acc = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
            for d0 in range(0, D, BLOCK_D):
                offs_d = d0 + tl.arange(0, BLOCK_D)
                d_mask = offs_d < D
                z_tile = tl.load(
                    Z + offs_m[:, None] * stride_zm + offs_d[None, :] * stride_zd,
                    mask=m_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                w_tile = tl.load(
                    W + offs_v[:, None] * stride_wv + offs_d[None, :] * stride_wd,
                    mask=v_mask[:, None] & d_mask[None, :],
                    other=0.0,
                )
                if USE_IEEE:
                    acc = tl.dot(z_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")
                else:
                    acc = tl.dot(z_tile, tl.trans(w_tile), acc=acc)

            lse_m = tl.load(LseIn + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            scale_m = tl.load(RowScale + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            if USE_EXP2:
                p = tl.math.exp2((acc - lse_m[:, None]) * 1.4426950408889634)
            else:
                p = tl.exp(acc - lse_m[:, None])
            p = tl.where(m_mask[:, None] & v_mask[None, :], tl.minimum(p, 1.0), 0.0)

            if IS_MCE:
                rvalid_m = m_mask & (tl.load(RowValid + offs_m, mask=m_mask, other=0) != 0)
                tgt_term = tl.zeros([BLOCK_M, BLOCK_V], dtype=tl.float32)
                for k in tl.static_range(0, BAG_SIZE):
                    tk = tl.load(TargetsOrBags + offs_m * stride_bm + k, mask=m_mask, other=IGNORE_INDEX)
                    wk = tl.load(NormBagWeights + offs_m * stride_wm + k, mask=m_mask, other=0.0).to(tl.float32)
                    match = rvalid_m[:, None] & (tk[:, None] != IGNORE_INDEX) & (tk[:, None] == offs_v[None, :])
                    tgt_term += tl.where(match, wk[:, None], 0.0)
                dl_dot = (scale_m[:, None] * (p - tgt_term)).to(Z.dtype.element_ty)
            else:
                tgt_m = tl.load(TargetsOrBags + offs_m, mask=m_mask, other=IGNORE_INDEX)
                valid_m = m_mask & (tgt_m != IGNORE_INDEX)
                is_tgt = (tgt_m[:, None] == offs_v[None, :]) & valid_m[:, None]
                dl_dot = (scale_m[:, None] * (p - is_tgt.to(tl.float32))).to(Z.dtype.element_ty)

            z_acc_tile = tl.load(
                Z + offs_m[:, None] * stride_zm + offs_da[None, :] * stride_zd,
                mask=m_mask[:, None] & da_mask[None, :],
                other=0.0,
            )
            if USE_IEEE:
                dw_acc = tl.dot(tl.trans(dl_dot), z_acc_tile, acc=dw_acc, input_precision="ieee")
            else:
                dw_acc = tl.dot(tl.trans(dl_dot), z_acc_tile, acc=dw_acc)

        tl.store(
            dWOut + offs_v[:, None] * stride_dwv + offs_da[None, :] * stride_dwd,
            dw_acc,
            mask=v_mask[:, None] & da_mask[None, :],
        )


# ------------------------------------------------------------------
# 3. Round 12 Liger-Style Chunked Wrappers (Unchanged API + Weighted MCE)
# ------------------------------------------------------------------
def triton_vocab_ce_fwd(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_out: torch.Tensor,
    loss_out: torch.Tensor,
    ignore_index: int = -100,
) -> None:
    n_rows, vocab = logits.shape
    if n_rows == 0:
        return
    block_v = min(4096, max(16, triton.next_power_of_2(vocab)))
    num_warps = 8 if block_v >= 2048 else 4
    use_exp2 = logits.dtype != torch.float32
    _vocab_ce_fwd_kernel[(n_rows,)](
        logits,
        targets,
        lse_out,
        loss_out,
        vocab,
        logits.stride(0),
        IGNORE_INDEX=int(ignore_index),
        BLOCK_V=block_v,
        USE_EXP2=use_exp2,
        num_warps=num_warps,
    )


def triton_vocab_ce_bwd_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse_in: torch.Tensor,
    row_scales: torch.Tensor,
    ignore_index: int = -100,
) -> None:
    n_rows, vocab = logits.shape
    if n_rows == 0:
        return
    block_v = min(1024, max(16, triton.next_power_of_2(vocab)))
    use_exp2 = logits.dtype != torch.float32
    _vocab_ce_bwd_2d_kernel[(n_rows, triton.cdiv(vocab, block_v))](
        logits,
        targets,
        lse_in,
        row_scales,
        vocab,
        logits.stride(0),
        IGNORE_INDEX=int(ignore_index),
        BLOCK_V=block_v,
        USE_EXP2=use_exp2,
        num_warps=4,
    )


def triton_vocab_kl_ce_fwd(
    logits_t: torch.Tensor,
    logits_s: torch.Tensor,
    targets: torch.Tensor,
    lse_t_out: torch.Tensor,
    lse_s_out: torch.Tensor,
    ce_t_out: torch.Tensor,
    ce_s_out: torch.Tensor,
    kl_out: torch.Tensor,
    ignore_index: int = -100,
    compute_ce_t: bool = True,
    compute_ce_s: bool = True,
) -> None:
    n_rows, vocab = logits_s.shape
    if n_rows == 0:
        return
    block_v = min(2048, max(16, triton.next_power_of_2(vocab)))
    num_warps = 8 if block_v >= 2048 else 4
    use_exp2 = logits_s.dtype != torch.float32
    _vocab_kl_ce_fwd_kernel[(n_rows,)](
        logits_t,
        logits_s,
        targets,
        lse_t_out,
        lse_s_out,
        ce_t_out,
        ce_s_out,
        kl_out,
        vocab,
        logits_t.stride(0),
        logits_s.stride(0),
        IGNORE_INDEX=int(ignore_index),
        COMPUTE_CE_T=bool(compute_ce_t),
        COMPUTE_CE_S=bool(compute_ce_s),
        BLOCK_V=block_v,
        USE_EXP2=use_exp2,
        num_warps=num_warps,
    )


def triton_vocab_kl_ce_bwd_inplace(
    logits_t: torch.Tensor,
    logits_s: torch.Tensor,
    targets: torch.Tensor,
    lse_t: torch.Tensor,
    lse_s: torch.Tensor,
    scales_3: torch.Tensor,
    ignore_index: int = -100,
    update_t: bool = True,
    compute_ce_s: bool = True,
) -> None:
    n_rows, vocab = logits_s.shape
    if n_rows == 0:
        return
    block_v = min(1024, max(16, triton.next_power_of_2(vocab)))
    use_exp2 = logits_s.dtype != torch.float32
    _vocab_kl_ce_bwd_2d_kernel[(n_rows, triton.cdiv(vocab, block_v))](
        logits_t,
        logits_s,
        targets,
        lse_t,
        lse_s,
        scales_3,
        vocab,
        logits_t.stride(0),
        logits_s.stride(0),
        IGNORE_INDEX=int(ignore_index),
        UPDATE_T=bool(update_t),
        COMPUTE_CE_S=bool(compute_ce_s),
        BLOCK_V=block_v,
        USE_EXP2=use_exp2,
        num_warps=4,
    )


def prepare_mce_row_weights(
    target_bags: torch.Tensor,
    bag_weights: torch.Tensor | None,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes normalized `(N, S)` target weights, `(N,)` uint8 valid flags, and `safe_denom`."""
    n_rows, bag_size = target_bags.shape
    valid_mask = target_bags != ignore_index
    if bag_weights is None:
        base_w = target_bags.new_ones((1, bag_size), dtype=torch.float32)
    else:
        base_w = bag_weights.to(device=target_bags.device, dtype=torch.float32).view(1, bag_size)
    raw_w = torch.where(valid_mask, base_w, target_bags.new_zeros((), dtype=torch.float32))
    sum_w = raw_w.sum(dim=-1, keepdim=True)
    row_valid_bool = sum_w.squeeze(-1) > 0.0
    norm_w = (raw_w / sum_w.clamp_min(1.0e-12)).contiguous()
    safe_denom = row_valid_bool.sum().to(dtype=torch.float32).clamp_min(1.0)
    return norm_w, row_valid_bool.to(dtype=torch.uint8).contiguous(), safe_denom


def triton_vocab_mce_fwd(
    logits: torch.Tensor,
    target_bags: torch.Tensor,
    norm_bag_weights: torch.Tensor,
    row_valid: torch.Tensor,
    lse_out: torch.Tensor,
    loss_out: torch.Tensor,
    ignore_index: int = -100,
) -> None:
    n_rows, vocab = logits.shape
    if n_rows == 0:
        return
    bag_size = int(target_bags.shape[1])
    block_v = min(4096, max(16, triton.next_power_of_2(vocab)))
    num_warps = 8 if block_v >= 2048 else 4
    use_exp2 = logits.dtype != torch.float32
    _vocab_mce_fwd_kernel[(n_rows,)](
        logits,
        target_bags,
        norm_bag_weights,
        row_valid,
        lse_out,
        loss_out,
        vocab,
        logits.stride(0),
        target_bags.stride(0),
        norm_bag_weights.stride(0),
        BAG_SIZE=bag_size,
        IGNORE_INDEX=int(ignore_index),
        BLOCK_V=block_v,
        USE_EXP2=use_exp2,
        num_warps=num_warps,
    )


def triton_vocab_mce_bwd_inplace(
    logits: torch.Tensor,
    target_bags: torch.Tensor,
    norm_bag_weights: torch.Tensor,
    row_valid: torch.Tensor,
    lse_in: torch.Tensor,
    scale_t: torch.Tensor,
    ignore_index: int = -100,
) -> None:
    n_rows, vocab = logits.shape
    if n_rows == 0:
        return
    bag_size = int(target_bags.shape[1])
    block_v = min(1024, max(16, triton.next_power_of_2(vocab)))
    use_exp2 = logits.dtype != torch.float32
    _vocab_mce_bwd_2d_kernel[(n_rows, triton.cdiv(vocab, block_v))](
        logits,
        target_bags,
        norm_bag_weights,
        row_valid,
        lse_in,
        scale_t,
        vocab,
        logits.stride(0),
        target_bags.stride(0),
        norm_bag_weights.stride(0),
        BAG_SIZE=bag_size,
        IGNORE_INDEX=int(ignore_index),
        BLOCK_V=block_v,
        USE_EXP2=use_exp2,
        num_warps=4,
    )


# ------------------------------------------------------------------
# 4. True CCE Public API (Zero-HBM Forward + Filtered/Adaptive Backward)
# ------------------------------------------------------------------
def _build_tile_has_target_1d(
    targets: torch.Tensor, num_m_blocks: int, num_v_blocks: int, ignore_index: int
) -> torch.Tensor:
    n_rows = targets.shape[0]
    row_ids = torch.arange(n_rows, device=targets.device)
    valid = targets != ignore_index
    m_blks = row_ids // CCE_BLOCK_M
    v_blks = torch.where(valid, targets // CCE_BLOCK_V, 0)
    lin_idx = m_blks * num_v_blocks + v_blks
    tht = torch.zeros((num_m_blocks * num_v_blocks,), device=targets.device, dtype=torch.uint8)
    tht.index_put_((lin_idx,), valid.to(torch.uint8), accumulate=True)
    return (tht != 0).view(num_m_blocks, num_v_blocks)


def _build_tile_has_target_bags(
    target_bags: torch.Tensor, num_m_blocks: int, num_v_blocks: int, ignore_index: int
) -> torch.Tensor:
    n_rows, bag_size = target_bags.shape
    row_ids = (torch.arange(n_rows, device=target_bags.device) // CCE_BLOCK_M).unsqueeze(1).expand(n_rows, bag_size).reshape(-1)
    flat_t = target_bags.reshape(-1)
    valid = flat_t != ignore_index
    v_blks = torch.where(valid, flat_t // CCE_BLOCK_V, 0)
    lin_idx = row_ids * num_v_blocks + v_blks
    tht = torch.zeros((num_m_blocks * num_v_blocks,), device=target_bags.device, dtype=torch.uint8)
    tht.index_put_((lin_idx,), valid.to(torch.uint8), accumulate=True)
    return (tht != 0).view(num_m_blocks, num_v_blocks)


def triton_cce_ce_forward(
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    True Cut Cross-Entropy forward (`ZERO [chunk, V]` HBM logit tensor allocation):
      Returns `(loss_per_row [N], lse [N], min_lse_m_blk [M_B], tile_max_logit [M_B, V_B], tile_has_target [M_B, V_B])`.
    """
    n_rows, dim = z_g.shape
    vocab = w_g.shape[0]
    if n_rows == 0:
        dev = z_g.device
        return (
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0, 0), device=dev, dtype=torch.float16),
            torch.empty((0, 0), device=dev, dtype=torch.bool),
        )

    targets = targets.contiguous()
    num_mb = triton.cdiv(n_rows, CCE_BLOCK_M)
    num_vb = triton.cdiv(vocab, CCE_BLOCK_V)
    v_group_tiles = 16 if num_vb >= 32 else max(1, triton.cdiv(num_vb, 4))
    v_splits = triton.cdiv(num_vb, v_group_tiles)
    use_ieee = z_g.dtype == torch.float32
    use_exp2 = not use_ieee
    tmax_dtype = torch.float32 if use_ieee else torch.float16

    partial_m = torch.empty((v_splits, n_rows), device=z_g.device, dtype=torch.float32)
    partial_d = torch.empty((v_splits, n_rows), device=z_g.device, dtype=torch.float32)
    tile_max = torch.empty((num_mb, num_vb), device=z_g.device, dtype=tmax_dtype)
    lse = torch.empty((n_rows,), device=z_g.device, dtype=torch.float32)
    min_lse_m_blk = torch.empty((num_mb,), device=z_g.device, dtype=torch.float32)
    loss_rows = torch.empty((n_rows,), device=z_g.device, dtype=torch.float32)

    _cce_fwd_lse_tilemax_kernel[(num_mb, v_splits)](
        z_g,
        w_g,
        partial_m,
        partial_d,
        tile_max,
        n_rows,
        vocab,
        dim,
        z_g.stride(0),
        z_g.stride(1),
        w_g.stride(0),
        w_g.stride(1),
        n_rows,
        num_vb,
        num_vb,
        V_GROUP_TILES=v_group_tiles,
        BLOCK_M=CCE_BLOCK_M,
        BLOCK_V=CCE_BLOCK_V,
        BLOCK_D=CCE_BLOCK_D,
        USE_EXP2=use_exp2,
        USE_IEEE=use_ieee,
        num_warps=4,
        num_stages=3,
    )

    row_valid = (targets != ignore_index).to(torch.uint8).contiguous()
    _cce_reduce_lse_kernel[(num_mb,)](
        partial_m,
        partial_d,
        row_valid,
        lse,
        min_lse_m_blk,
        n_rows,
        n_rows,
        v_splits,
        BLOCK_M=CCE_BLOCK_M,
        USE_EXP2=use_exp2,
        num_warps=4,
    )

    block_d_tgt = min(1024, max(16, triton.next_power_of_2(dim)))
    _cce_ce_tgt_loss_kernel[(n_rows,)](
        z_g,
        w_g,
        targets,
        lse,
        loss_rows,
        dim,
        z_g.stride(0),
        z_g.stride(1),
        w_g.stride(0),
        w_g.stride(1),
        BLOCK_D=block_d_tgt,
        IGNORE_INDEX=int(ignore_index),
        num_warps=4,
    )
    tile_has_target = _build_tile_has_target_1d(targets, num_mb, num_vb, ignore_index)
    return loss_rows, lse, min_lse_m_blk, tile_max, tile_has_target


def triton_cce_mce_forward(
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    target_bags: torch.Tensor,
    norm_bag_weights: torch.Tensor,
    row_valid: torch.Tensor,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """True Cut Multi-hot Cross-Entropy forward (`ZERO [chunk, V]` HBM logit tensor allocation)."""
    n_rows, dim = z_g.shape
    vocab = w_g.shape[0]
    bag_size = int(target_bags.shape[1])
    if n_rows == 0:
        dev = z_g.device
        return (
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0,), device=dev, dtype=torch.float32),
            torch.empty((0, 0), device=dev, dtype=torch.float16),
            torch.empty((0, 0), device=dev, dtype=torch.bool),
        )

    target_bags = target_bags.contiguous()
    norm_bag_weights = norm_bag_weights.contiguous()
    row_valid = row_valid.contiguous()
    num_mb = triton.cdiv(n_rows, CCE_BLOCK_M)
    num_vb = triton.cdiv(vocab, CCE_BLOCK_V)
    v_group_tiles = 16 if num_vb >= 32 else max(1, triton.cdiv(num_vb, 4))
    v_splits = triton.cdiv(num_vb, v_group_tiles)
    use_ieee = z_g.dtype == torch.float32
    use_exp2 = not use_ieee
    tmax_dtype = torch.float32 if use_ieee else torch.float16

    partial_m = torch.empty((v_splits, n_rows), device=z_g.device, dtype=torch.float32)
    partial_d = torch.empty((v_splits, n_rows), device=z_g.device, dtype=torch.float32)
    tile_max = torch.empty((num_mb, num_vb), device=z_g.device, dtype=tmax_dtype)
    lse = torch.empty((n_rows,), device=z_g.device, dtype=torch.float32)
    min_lse_m_blk = torch.empty((num_mb,), device=z_g.device, dtype=torch.float32)
    loss_rows = torch.empty((n_rows,), device=z_g.device, dtype=torch.float32)

    _cce_fwd_lse_tilemax_kernel[(num_mb, v_splits)](
        z_g,
        w_g,
        partial_m,
        partial_d,
        tile_max,
        n_rows,
        vocab,
        dim,
        z_g.stride(0),
        z_g.stride(1),
        w_g.stride(0),
        w_g.stride(1),
        n_rows,
        num_vb,
        num_vb,
        V_GROUP_TILES=v_group_tiles,
        BLOCK_M=CCE_BLOCK_M,
        BLOCK_V=CCE_BLOCK_V,
        BLOCK_D=CCE_BLOCK_D,
        USE_EXP2=use_exp2,
        USE_IEEE=use_ieee,
        num_warps=4,
        num_stages=3,
    )
    _cce_reduce_lse_kernel[(num_mb,)](
        partial_m,
        partial_d,
        row_valid,
        lse,
        min_lse_m_blk,
        n_rows,
        n_rows,
        v_splits,
        BLOCK_M=CCE_BLOCK_M,
        USE_EXP2=use_exp2,
        num_warps=4,
    )

    block_d_tgt = min(1024, max(16, triton.next_power_of_2(dim)))
    _cce_mce_tgt_loss_kernel[(n_rows,)](
        z_g,
        w_g,
        target_bags,
        norm_bag_weights,
        row_valid,
        lse,
        loss_rows,
        dim,
        z_g.stride(0),
        z_g.stride(1),
        w_g.stride(0),
        w_g.stride(1),
        target_bags.stride(0),
        norm_bag_weights.stride(0),
        BAG_SIZE=bag_size,
        BLOCK_D=block_d_tgt,
        IGNORE_INDEX=int(ignore_index),
        num_warps=4,
    )
    tile_has_target = _build_tile_has_target_bags(target_bags, num_mb, num_vb, ignore_index)
    return loss_rows, lse, min_lse_m_blk, tile_max, tile_has_target


def _linear_fp32_out(x: torch.Tensor, w_g: torch.Tensor) -> torch.Tensor:
    """Computes `x @ w_g^T` returning exact FP32 logits without BF16 logit rounding."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and w_g.dtype == x.dtype:
        try:
            return torch.mm(x, w_g.t(), out_dtype=torch.float32)
        except Exception:
            pass
    return F.linear(x.float(), w_g.float())


def _min_active_vocab_from_tiles(active_tiles: torch.Tensor, vocab: int) -> int:
    num_vb = active_tiles.shape[1]
    v_blk_starts = torch.arange(num_vb, device=active_tiles.device, dtype=torch.int64) * CCE_BLOCK_V
    tile_widths = torch.clamp(vocab - v_blk_starts, min=0, max=CCE_BLOCK_V)
    active_vocab_per_blk = (active_tiles.to(dtype=torch.int64) * tile_widths.unsqueeze(0)).sum(dim=1)
    return int(active_vocab_per_blk.min().item()) if active_vocab_per_blk.numel() > 0 else int(vocab)


def compute_cce_active_tiles(
    min_lse_m_blk: torch.Tensor,
    tile_max: torch.Tensor,
    tile_has_target: torch.Tensor,
    filter_eps: float,
) -> torch.Tensor:
    num_mb, num_vb = tile_max.shape
    if filter_eps <= 0.0:
        return torch.ones((num_mb, num_vb), device=tile_max.device, dtype=torch.uint8)
    safety = 0.02 if tile_max.dtype != torch.float32 else 0.0
    thresh = min_lse_m_blk[:, None] + (math.log(filter_eps) - safety)
    return (tile_has_target | (tile_max.float() >= thresh)).to(torch.uint8)


def _should_use_sparse_cce_bwd(
    vocab: int,
    min_lse_m_blk: torch.Tensor,
    tile_max: torch.Tensor,
    tile_has_target: torch.Tensor,
    *,
    filter_eps: float,
    force_sparse: bool,
    ce_mean: float | None,
    loss_mean_t: torch.Tensor | None,
    sparse_active_thresh: float = 0.20,
    max_total_dropped_mass: float = 0.01,
) -> tuple[bool, torch.Tensor | None]:
    eff_eps = float(filter_eps)
    if eff_eps <= 0.0:
        if force_sparse:
            return True, None
        return False, None

    thresh_ce = math.log(max(2, vocab)) - 2.0
    if not force_sparse and ce_mean is not None and ce_mean > thresh_ce:
        return False, None

    active_tiles = compute_cce_active_tiles(min_lse_m_blk, tile_max, tile_has_target, eff_eps)
    min_active_vocab = _min_active_vocab_from_tiles(active_tiles, vocab)
    worst_dropped_mass = float(max(0, vocab - min_active_vocab)) * eff_eps
    if max_total_dropped_mass > 0.0 and worst_dropped_mass > max_total_dropped_mass:
        # Tighten threshold so worst-case dropped mass (vocab - min_active_vocab) * eff_eps <= 0.01
        eff_eps = min(eff_eps, max_total_dropped_mass / float(max(1, vocab)))
        active_tiles = compute_cce_active_tiles(min_lse_m_blk, tile_max, tile_has_target, eff_eps)

    if force_sparse:
        return True, active_tiles

    active_frac_t = active_tiles.float().mean()
    if ce_mean is not None:
        use_sparse = bool((active_frac_t <= sparse_active_thresh).item())
    elif loss_mean_t is not None:
        use_sparse = bool(((loss_mean_t <= thresh_ce) & (active_frac_t <= sparse_active_thresh)).item())
    else:
        max_diff_t = (tile_max.float() - min_lse_m_blk[:, None]).max()
        use_sparse = bool(((max_diff_t >= -4.5) & (active_frac_t <= sparse_active_thresh)).item())
    return use_sparse, active_tiles


def _triton_cce_sparse_backward_core(
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    targets_or_bags: torch.Tensor,
    norm_bag_weights: torch.Tensor,
    row_valid: torch.Tensor,
    lse: torch.Tensor,
    row_scales: torch.Tensor,
    active_tiles: torch.Tensor | None,
    *,
    is_mce: bool,
    filter_active: bool,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, dim = z_g.shape
    vocab = w_g.shape[0]
    dev = z_g.device
    if n_rows == 0:
        return torch.empty((0, dim), device=dev, dtype=torch.float32), torch.zeros((vocab, dim), device=dev, dtype=torch.float32)

    targets_or_bags = targets_or_bags.contiguous()
    norm_bag_weights = norm_bag_weights.contiguous()
    row_valid = row_valid.contiguous()
    lse = lse.contiguous()
    row_scales = row_scales.contiguous()

    num_mb = triton.cdiv(n_rows, CCE_BLOCK_M)
    num_vb = triton.cdiv(vocab, CCE_BLOCK_V)
    use_ieee = z_g.dtype == torch.float32
    use_exp2 = not use_ieee
    bag_size = int(targets_or_bags.shape[1]) if is_mce else 1

    if filter_active:
        assert active_tiles is not None
        active_tiles = active_tiles.contiguous()
        mav = torch.empty((num_mb, num_vb), device=dev, dtype=torch.int32)
        mac = torch.empty((num_mb,), device=dev, dtype=torch.int32)
        block_vc = min(1024, max(16, triton.next_power_of_2(num_vb)))
        _cce_compact_rows_kernel[(num_mb,)](
            active_tiles, mav, mac, num_vb, num_vb, num_vb, BLOCK_C=block_vc, num_warps=4
        )
        act_t = active_tiles.T.contiguous()
        vam = torch.empty((num_vb, num_mb), device=dev, dtype=torch.int32)
        vac = torch.empty((num_vb,), device=dev, dtype=torch.int32)
        block_mc = min(1024, max(16, triton.next_power_of_2(num_mb)))
        _cce_compact_rows_kernel[(num_vb,)](
            act_t, vam, vac, num_mb, num_mb, num_mb, BLOCK_C=block_mc, num_warps=4
        )
    else:
        mav = torch.empty((1, 1), device=dev, dtype=torch.int32)
        mac = torch.empty((1,), device=dev, dtype=torch.int32)
        vam = torch.empty((1, 1), device=dev, dtype=torch.int32)
        vac = torch.empty((1,), device=dev, dtype=torch.int32)

    v_splits_dz = 1 if num_mb >= 128 else min(8, max(1, 128 // num_mb))
    dz_buf = torch.empty((v_splits_dz, n_rows, dim), device=dev, dtype=torch.float32)

    stride_bm = targets_or_bags.stride(0) if is_mce else 0
    stride_wm = norm_bag_weights.stride(0) if is_mce else 0
    _cce_bwd_dz_kernel[(num_mb, v_splits_dz)](
        z_g,
        w_g,
        targets_or_bags,
        norm_bag_weights,
        row_valid,
        lse,
        row_scales,
        mav,
        mac,
        dz_buf,
        n_rows,
        vocab,
        dim,
        z_g.stride(0),
        z_g.stride(1),
        w_g.stride(0),
        w_g.stride(1),
        stride_bm,
        stride_wm,
        mav.stride(0),
        n_rows * dim,
        dim,
        1,
        num_vb,
        v_splits_dz,
        BAG_SIZE=bag_size,
        IS_MCE=is_mce,
        FILTER_ACTIVE=filter_active,
        BLOCK_M=CCE_BLOCK_M,
        BLOCK_V=CCE_BLOCK_V,
        BLOCK_D=CCE_BLOCK_D,
        IGNORE_INDEX=int(ignore_index),
        USE_EXP2=use_exp2,
        USE_IEEE=use_ieee,
        num_warps=4,
        num_stages=3,
    )
    dz_f = dz_buf[0] if v_splits_dz == 1 else dz_buf.sum(dim=0)

    dw_f = torch.empty((vocab, dim), device=dev, dtype=torch.float32)
    n_da = triton.cdiv(dim, CCE_BLOCK_D)
    _cce_bwd_dw_kernel[(num_vb, n_da)](
        z_g,
        w_g,
        targets_or_bags,
        norm_bag_weights,
        row_valid,
        lse,
        row_scales,
        vam,
        vac,
        dw_f,
        n_rows,
        vocab,
        dim,
        z_g.stride(0),
        z_g.stride(1),
        w_g.stride(0),
        w_g.stride(1),
        stride_bm,
        stride_wm,
        vam.stride(0),
        dim,
        1,
        num_mb,
        BAG_SIZE=bag_size,
        IS_MCE=is_mce,
        FILTER_ACTIVE=filter_active,
        BLOCK_M=CCE_BLOCK_M,
        BLOCK_V=CCE_BLOCK_V,
        BLOCK_D=CCE_BLOCK_D,
        BLOCK_D_ACC=CCE_BLOCK_D,
        IGNORE_INDEX=int(ignore_index),
        USE_EXP2=use_exp2,
        USE_IEEE=use_ieee,
        num_warps=4,
        num_stages=3,
    )
    return dz_f, dw_f


def triton_cce_ce_backward(
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    row_scales: torch.Tensor,
    min_lse_m_blk: torch.Tensor,
    tile_max: torch.Tensor,
    tile_has_target: torch.Tensor,
    *,
    filter_eps: float = 0.0,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    force_sparse: bool = False,
    ce_mean: float | None = None,
    loss_mean_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-atomic two-pass CCE backward (or adaptive cached-LSE FP32-logit backward when filtering is disabled
    `filter_eps == 0.0` or active tiles exceed threshold, eliminating BF16 logit rounding sign-flips).
    """
    n_rows, dim = z_g.shape
    vocab = w_g.shape[0]
    if n_rows == 0:
        dev = z_g.device
        return torch.empty((0, dim), device=dev, dtype=torch.float32), torch.zeros((vocab, dim), device=dev, dtype=torch.float32)

    targets = targets.contiguous()
    lse = lse.contiguous()
    row_scales = row_scales.contiguous()
    use_sparse, active_tiles = _should_use_sparse_cce_bwd(
        vocab,
        min_lse_m_blk,
        tile_max,
        tile_has_target,
        filter_eps=filter_eps,
        force_sparse=force_sparse,
        ce_mean=ce_mean,
        loss_mean_t=loss_mean_t,
    )
    if use_sparse:
        return _triton_cce_sparse_backward_core(
            z_g,
            w_g,
            targets,
            lse,
            lse,
            lse,
            row_scales,
            active_tiles,
            is_mce=False,
            filter_active=(active_tiles is not None),
            ignore_index=ignore_index,
        )

    # Exact FP32 chunked logit recomputation & FP32 dW accumulation (`512 x V` <= 128 MiB)
    dz = torch.empty((n_rows, dim), device=z_g.device, dtype=z_g.dtype)
    dw_acc: torch.Tensor | None = None
    step_ck = min(512, max(1, int(chunk_size)))
    for start in range(0, n_rows, step_ck):
        end = min(n_rows, start + step_ck)
        z_c = z_g[start:end]
        logits_c = _linear_fp32_out(z_c, w_g)
        triton_vocab_ce_bwd_inplace(logits_c, targets[start:end], lse[start:end], row_scales[start:end], ignore_index)
        if z_g.dtype == torch.float32:
            dz[start:end] = torch.mm(logits_c, w_g)
        else:
            dz[start:end] = torch.mm(logits_c.to(dtype=w_g.dtype), w_g).to(dtype=z_g.dtype)
        z_cf = z_c.float()
        if dw_acc is None:
            dw_acc = torch.mm(logits_c.T, z_cf)
        else:
            dw_acc.addmm_(logits_c.T, z_cf)
    if dw_acc is None:
        dw_acc = torch.zeros((vocab, dim), device=z_g.device, dtype=torch.float32)
    return dz, dw_acc


def triton_cce_mce_backward(
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    target_bags: torch.Tensor,
    norm_bag_weights: torch.Tensor,
    row_valid: torch.Tensor,
    lse: torch.Tensor,
    scale_t: torch.Tensor,
    min_lse_m_blk: torch.Tensor,
    tile_max: torch.Tensor,
    tile_has_target: torch.Tensor,
    *,
    filter_eps: float = 0.0,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    force_sparse: bool = False,
    ce_mean: float | None = None,
    loss_mean_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_rows, dim = z_g.shape
    vocab = w_g.shape[0]
    if n_rows == 0:
        dev = z_g.device
        return torch.empty((0, dim), device=dev, dtype=torch.float32), torch.zeros((vocab, dim), device=dev, dtype=torch.float32)

    target_bags = target_bags.contiguous()
    norm_bag_weights = norm_bag_weights.contiguous()
    row_valid = row_valid.contiguous()
    lse = lse.contiguous()
    scale_t = scale_t.contiguous()
    use_sparse, active_tiles = _should_use_sparse_cce_bwd(
        vocab,
        min_lse_m_blk,
        tile_max,
        tile_has_target,
        filter_eps=filter_eps,
        force_sparse=force_sparse,
        ce_mean=ce_mean,
        loss_mean_t=loss_mean_t,
    )
    if use_sparse:
        row_scales = torch.where(row_valid != 0, scale_t[0], z_g.new_zeros((), dtype=torch.float32))
        return _triton_cce_sparse_backward_core(
            z_g,
            w_g,
            target_bags,
            norm_bag_weights,
            row_valid,
            lse,
            row_scales,
            active_tiles,
            is_mce=True,
            filter_active=(active_tiles is not None),
            ignore_index=ignore_index,
        )

    dz = torch.empty((n_rows, dim), device=z_g.device, dtype=z_g.dtype)
    dw_acc: torch.Tensor | None = None
    step_ck = min(512, max(1, int(chunk_size)))
    for start in range(0, n_rows, step_ck):
        end = min(n_rows, start + step_ck)
        z_c = z_g[start:end]
        logits_c = _linear_fp32_out(z_c, w_g)
        triton_vocab_mce_bwd_inplace(
            logits_c,
            target_bags[start:end],
            norm_bag_weights[start:end],
            row_valid[start:end],
            lse[start:end],
            scale_t,
            ignore_index=ignore_index,
        )
        if z_g.dtype == torch.float32:
            dz[start:end] = torch.mm(logits_c, w_g)
        else:
            dz[start:end] = torch.mm(logits_c.to(dtype=w_g.dtype), w_g).to(dtype=z_g.dtype)
        z_cf = z_c.float()
        if dw_acc is None:
            dw_acc = torch.mm(logits_c.T, z_cf)
        else:
            dw_acc.addmm_(logits_c.T, z_cf)
    if dw_acc is None:
        dw_acc = torch.zeros((vocab, dim), device=z_g.device, dtype=torch.float32)
    return dz, dw_acc
