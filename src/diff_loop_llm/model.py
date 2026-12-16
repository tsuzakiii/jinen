from __future__ import annotations

import math
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import RotaryEmbedding, UnifiedDiffAttention, _inv_sigmoid
from .config import DiffLoopConfig
from .engram import CausalEngram
from .ffn_moe import DenseFFN, PerLoopRouterMoE
from .moe import SharedExpertTiedMoEFFN
from .residuals import CumulativeRDDiffMHARRouter, DepthResidualRouter, SublayerDeltaRouter
from .vocab_loss_triton import (
    HAS_TRITON as HAS_VOCAB_TRITON,
    _linear_fp32_out,
    prepare_mce_row_weights,
    triton_cce_ce_backward,
    triton_cce_ce_forward,
    triton_cce_mce_backward,
    triton_cce_mce_forward,
    triton_vocab_ce_bwd_inplace,
    triton_vocab_ce_fwd,
    triton_vocab_kl_ce_bwd_inplace,
    triton_vocab_kl_ce_fwd,
    triton_vocab_mce_bwd_inplace,
    triton_vocab_mce_fwd,
)


def _resolve_linear_gemm_dtype(z: torch.Tensor, w: torch.Tensor) -> torch.dtype:
    if z.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if z.dtype in (torch.bfloat16, torch.float16):
        return z.dtype
    if w.dtype in (torch.bfloat16, torch.float16):
        return w.dtype
    return torch.float32


def _resolve_w_gemm(
    w: torch.Tensor,
    gemm_dtype: torch.dtype,
    w_gemm: torch.Tensor | None = None,
) -> torch.Tensor:
    if w_gemm is not None and w_gemm.dtype == gemm_dtype:
        return w_gemm
    return w if w.dtype == gemm_dtype else w.detach().to(dtype=gemm_dtype)


def _fused_rms_norm(norm: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    w = norm.weight
    if w is not None and w.dtype != x.dtype and x.dtype in (torch.bfloat16, torch.float16):
        return F.rms_norm(x, norm.normalized_shape, w.to(dtype=x.dtype), norm.eps)
    return norm(x).to(dtype=x.dtype)


def _mm_grad_x(dl_f: torch.Tensor, w_g: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if w_g.dtype == torch.float32:
        return torch.mm(dl_f, w_g).to(dtype=out_dtype)
    return torch.mm(dl_f.to(dtype=w_g.dtype), w_g).to(dtype=out_dtype)


class _ChunkedLinearCEFn(torch.autograd.Function):
    """
    Cut Cross-Entropy (`CCE`, arXiv:2411.09009) + Memory-fused fallback (`[N, D] x [V, D] -> scalar`).
    Uses SRAM online-LSE Triton forward (ZERO `[chunk, V]` HBM logits!) and adaptive zero-atomic
    sparse-filtered / cached-LSE backward on CUDA, preserving exact gradient parity at `filter_eps=0.0`.
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        w: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        w_gemm: torch.Tensor | None = None,
        cce_filter_eps: float = 0.0,
        force_sparse: bool = False,
    ) -> torch.Tensor:
        n_toks = z.shape[0]
        gemm_dtype = _resolve_linear_gemm_dtype(z, w)
        w_g = _resolve_w_gemm(w, gemm_dtype, w_gemm).contiguous()

        valid_count = (targets != ignore_index).sum().to(dtype=torch.float32)
        safe_denom = valid_count.clamp_min(1.0)
        loss_sum = z.new_zeros((), dtype=torch.float32)

        use_triton = bool(HAS_VOCAB_TRITON and z.is_cuda)
        if use_triton:
            z_g = (z if z.dtype == gemm_dtype else z.to(dtype=gemm_dtype)).contiguous()
            t_c = targets.contiguous()
            loss_rows, lse_all, min_lse_m_blk, tile_max, tile_has_target = triton_cce_ce_forward(
                z_g, w_g, t_c, ignore_index=ignore_index
            )
            loss_sum = loss_rows.sum()
            loss_mean = loss_sum / safe_denom
            ctx.save_for_backward(z_g, w, w_g, t_c, safe_denom, loss_mean, lse_all, min_lse_m_blk, tile_max, tile_has_target)
        else:
            step_ck = min(512, max(1, int(chunk_size)))
            for start in range(0, n_toks, step_ck):
                end = min(n_toks, start + step_ck)
                z_c = z[start:end]
                z_c_g = z_c if z_c.dtype == gemm_dtype else z_c.to(dtype=gemm_dtype)
                logits_c = _linear_fp32_out(z_c_g, w_g)
                loss_sum = loss_sum + F.cross_entropy(
                    logits_c,
                    targets[start:end],
                    ignore_index=ignore_index,
                    reduction="sum",
                )
            loss_mean = loss_sum / safe_denom
            ctx.save_for_backward(z, w, w_g, targets, safe_denom)

        ctx.use_triton = use_triton
        ctx.z_dtype = z.dtype
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        ctx.gemm_dtype = gemm_dtype
        ctx.cce_filter_eps = float(cce_filter_eps)
        ctx.force_sparse = bool(force_sparse)
        return loss_mean

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        use_triton: bool = ctx.use_triton
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        gemm_dtype: torch.dtype = ctx.gemm_dtype

        if use_triton:
            z_g, w, w_g, targets, safe_denom, loss_mean_t, lse_all, min_lse_m_blk, tile_max, tile_has_target = ctx.saved_tensors
            zero_f = z_g.new_zeros((), dtype=torch.float32)
            scale = grad_output.float() / safe_denom
            row_scales = torch.where(targets != ignore_index, scale, zero_f)
            dz_f, dw_f = triton_cce_ce_backward(
                z_g,
                w_g,
                targets,
                lse_all,
                row_scales,
                min_lse_m_blk,
                tile_max,
                tile_has_target,
                filter_eps=ctx.cce_filter_eps,
                ignore_index=ignore_index,
                chunk_size=chunk_size,
                force_sparse=ctx.force_sparse,
                loss_mean_t=loss_mean_t,
            )
            return dz_f.to(dtype=ctx.z_dtype), dw_f.to(dtype=w.dtype), None, None, None, None, None, None

        z, w, w_g, targets, safe_denom = ctx.saved_tensors
        n_toks = z.shape[0]
        dz = torch.empty_like(z)
        dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)
        scale = grad_output.float() / safe_denom
        zero_f = z.new_zeros((), dtype=torch.float32)

        step_ck = min(512, max(1, int(chunk_size)))
        for start in range(0, n_toks, step_ck):
            end = min(n_toks, start + step_ck)
            c_len = end - start
            z_c = z[start:end]
            targets_c = targets[start:end]
            z_c_g = z_c if z_c.dtype == gemm_dtype else z_c.to(dtype=gemm_dtype)

            logits_c = _linear_fp32_out(z_c_g, w_g)
            dlogits_c = torch.softmax(logits_c, dim=-1)
            valid_c = targets_c != ignore_index
            safe_t = torch.where(valid_c, targets_c, torch.zeros_like(targets_c))
            dlogits_c[torch.arange(c_len, device=z.device), safe_t] -= 1.0
            dlogits_c.mul_(torch.where(valid_c, scale, zero_f).unsqueeze(1))

            dz[start:end] = _mm_grad_x(dlogits_c, w_g, z.dtype)
            dw_acc.addmm_(dlogits_c.T, z_c_g.float())

        return dz, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None


def chunked_linear_ce(
    z: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    w_gemm: torch.Tensor | None = None,
    cce_filter_eps: float = 0.0,
    force_sparse: bool = False,
) -> torch.Tensor:
    return _ChunkedLinearCEFn.apply(
        z.reshape(-1, z.shape[-1]),
        w,
        targets.reshape(-1),
        chunk_size,
        ignore_index,
        w_gemm,
        cce_filter_eps,
        force_sparse,
    )


class _ChunkedLinearKLCEFn(torch.autograd.Function):
    """
    Memory-fused Chunked Linear + KL(sg(p_teacher) || p_student) + optional CE(p_student, targets).
    Used by single-pass variable-loop self-distillation (`r9d`) so R=1 and R=2 exits never allocate `[N, V]`.
    """

    @staticmethod
    def forward(
        ctx,
        z_teacher_det: torch.Tensor,
        z_student: torch.Tensor,
        w: torch.Tensor,
        targets: torch.Tensor,
        compute_ce: bool = True,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        w_gemm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_toks = z_student.shape[0]
        gemm_dtype = _resolve_linear_gemm_dtype(z_student, w)
        w_g = _resolve_w_gemm(w, gemm_dtype, w_gemm)
        zt_det = z_teacher_det.detach()

        valid_count = (targets != ignore_index).sum().to(dtype=torch.float32)
        safe_denom = valid_count.clamp_min(1.0)
        ce_sum = z_student.new_zeros((), dtype=torch.float32)
        kl_sum = z_student.new_zeros((), dtype=torch.float32)

        use_triton = bool(HAS_VOCAB_TRITON and z_student.is_cuda)
        step_ck = min(256, max(1, int(chunk_size) // 2 if int(chunk_size) >= 2 else 1))
        if use_triton:
            t_c = targets.contiguous()
            lse_t = z_student.new_empty((n_toks,), dtype=torch.float32)
            lse_s = z_student.new_empty((n_toks,), dtype=torch.float32)
            tmp_len = min(step_ck, max(1, n_toks))
            ce_tmp = z_student.new_empty((tmp_len,), dtype=torch.float32)
            kl_tmp = z_student.new_empty((tmp_len,), dtype=torch.float32)
            dummy_tmp = z_student.new_empty((1,), dtype=torch.float32)
            for start in range(0, n_toks, step_ck):
                end = min(n_toks, start + step_ck)
                c_len = end - start
                zt_c = zt_det[start:end]
                zs_c = z_student[start:end]
                zt_g = zt_c if zt_c.dtype == gemm_dtype else zt_c.to(dtype=gemm_dtype)
                zs_g = zs_c if zs_c.dtype == gemm_dtype else zs_c.to(dtype=gemm_dtype)
                logits_cat = _linear_fp32_out(torch.cat((zt_g, zs_g), dim=0), w_g)
                triton_vocab_kl_ce_fwd(
                    logits_cat[:c_len],
                    logits_cat[c_len:],
                    t_c[start:end],
                    lse_t[start:end],
                    lse_s[start:end],
                    dummy_tmp,
                    ce_tmp[:c_len],
                    kl_tmp[:c_len],
                    ignore_index=ignore_index,
                    compute_ce_t=False,
                    compute_ce_s=bool(compute_ce),
                )
                kl_sum = kl_sum + kl_tmp[:c_len].sum()
                if compute_ce:
                    ce_sum = ce_sum + ce_tmp[:c_len].sum()
            ctx.save_for_backward(zt_det, z_student, w, w_g, t_c, safe_denom, lse_t, lse_s)
        else:
            for start in range(0, n_toks, step_ck):
                end = min(n_toks, start + step_ck)
                c_len = end - start
                zt_c = zt_det[start:end]
                zs_c = z_student[start:end]
                tgt_c = targets[start:end]
                valid_c = tgt_c != ignore_index
                zt_g = zt_c if zt_c.dtype == gemm_dtype else zt_c.to(dtype=gemm_dtype)
                zs_g = zs_c if zs_c.dtype == gemm_dtype else zs_c.to(dtype=gemm_dtype)

                logits_cat = _linear_fp32_out(torch.cat((zt_g, zs_g), dim=0), w_g)
                log_p_t = torch.log_softmax(logits_cat[:c_len], dim=-1)
                p_t = torch.exp(log_p_t)
                log_p_s = torch.log_softmax(logits_cat[c_len:], dim=-1)

                tok_kl = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
                kl_sum = kl_sum + torch.where(valid_c, tok_kl, torch.zeros_like(tok_kl)).sum()
                if compute_ce:
                    ce_sum = ce_sum + F.nll_loss(log_p_s, tgt_c, ignore_index=ignore_index, reduction="sum")
            ctx.save_for_backward(zt_det, z_student, w, w_g, targets, safe_denom)

        ctx.use_triton = use_triton
        ctx.compute_ce = bool(compute_ce)
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        ctx.gemm_dtype = gemm_dtype
        return ce_sum / safe_denom, kl_sum / safe_denom

    @staticmethod
    def backward(ctx, grad_ce: torch.Tensor | None, grad_kl: torch.Tensor | None):
        use_triton: bool = ctx.use_triton
        compute_ce: bool = ctx.compute_ce
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        gemm_dtype: torch.dtype = ctx.gemm_dtype

        step_ck = min(256, max(1, int(chunk_size) // 2 if int(chunk_size) >= 2 else 1))
        if use_triton:
            zt_det, z_student, w, w_g, targets, safe_denom, lse_t, lse_s = ctx.saved_tensors
            n_toks = z_student.shape[0]
            zero_f = z_student.new_zeros((), dtype=torch.float32)
            g_ce = (grad_ce.float() / safe_denom) if (compute_ce and grad_ce is not None) else zero_f
            g_kl = (grad_kl.float() / safe_denom) if grad_kl is not None else zero_f
            scales_3 = torch.stack((zero_f, g_ce, g_kl)).contiguous()
            dz_s = torch.empty_like(z_student)
            dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)

            for start in range(0, n_toks, step_ck):
                end = min(n_toks, start + step_ck)
                c_len = end - start
                zt_c = zt_det[start:end]
                zs_c = z_student[start:end]
                zt_g = zt_c if zt_c.dtype == gemm_dtype else zt_c.to(dtype=gemm_dtype)
                zs_g = zs_c if zs_c.dtype == gemm_dtype else zs_c.to(dtype=gemm_dtype)

                logits_cat = _linear_fp32_out(torch.cat((zt_g, zs_g), dim=0), w_g)
                lt = logits_cat[:c_len]
                ls = logits_cat[c_len:]
                triton_vocab_kl_ce_bwd_inplace(
                    lt,
                    ls,
                    targets[start:end],
                    lse_t[start:end],
                    lse_s[start:end],
                    scales_3,
                    ignore_index=ignore_index,
                    update_t=False,
                    compute_ce_s=compute_ce,
                )
                dz_s[start:end] = _mm_grad_x(ls, w_g, z_student.dtype)
                dw_acc.addmm_(ls.T, zs_g.float())

            return None, dz_s, dw_acc.to(dtype=w.dtype), None, None, None, None, None

        zt_det, z_student, w, w_g, targets, safe_denom = ctx.saved_tensors
        n_toks = z_student.shape[0]
        zero_f = z_student.new_zeros((), dtype=torch.float32)

        g_ce = (
            grad_ce.float() / safe_denom
            if (compute_ce and grad_ce is not None)
            else zero_f
        )
        g_kl = (
            grad_kl.float() / safe_denom
            if grad_kl is not None
            else zero_f
        )
        g_tot = g_ce + g_kl

        dz_s = torch.empty_like(z_student)
        dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)

        for start in range(0, n_toks, step_ck):
            end = min(n_toks, start + step_ck)
            c_len = end - start
            zt_c = zt_det[start:end]
            zs_c = z_student[start:end]
            tgt_c = targets[start:end]
            valid_c = tgt_c != ignore_index
            zt_g = zt_c if zt_c.dtype == gemm_dtype else zt_c.to(dtype=gemm_dtype)
            zs_g = zs_c if zs_c.dtype == gemm_dtype else zs_c.to(dtype=gemm_dtype)

            logits_cat = _linear_fp32_out(torch.cat((zt_g, zs_g), dim=0), w_g)
            p_t = torch.softmax(logits_cat[:c_len], dim=-1)
            p_s = torch.softmax(logits_cat[c_len:], dim=-1)
            dlogits_s = g_tot * p_s - g_kl * p_t
            if compute_ce:
                safe_t = torch.where(valid_c, tgt_c, torch.zeros_like(tgt_c))
                dlogits_s[torch.arange(c_len, device=z_student.device), safe_t] -= g_ce
            dlogits_s.mul_(valid_c.to(dtype=torch.float32).unsqueeze(1))

            dz_s[start:end] = _mm_grad_x(dlogits_s, w_g, z_student.dtype)
            dw_acc.addmm_(dlogits_s.T, zs_g.float())

        return None, dz_s, dw_acc.to(dtype=w.dtype), None, None, None, None, None


class _ChunkedLinearDualCEFn(torch.autograd.Function):
    """
    Cut Cross-Entropy (`CCE`) Dual-Head Linear Cross-Entropy (`z_ntp` + `z_mtp`) sharing one pre-cast `w_g`
    with ZERO `[chunk, V]` HBM logit allocations in forward and unified adaptive backward across both heads.
    When `soft_mtp=True` and `seq_len >= 2`, adjusts the `h_mtp` contribution to `dW` from raw hard-CE
    `(P_mtp - Y)^T H_mtp` to exact Soft-MTP KL `(P_mtp - sg(P_ntp))^T H_mtp` (`< 1e-5` exact autograd match).
    """

    @staticmethod
    def forward(
        ctx,
        z_ntp: torch.Tensor,
        tgt_ntp: torch.Tensor,
        z_mtp: torch.Tensor,
        tgt_mtp: torch.Tensor,
        w: torch.Tensor,
        w_gemm: torch.Tensor | None = None,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        cce_filter_eps: float = 0.0,
        force_sparse: bool = False,
        soft_mtp: bool = False,
        seq_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_ntp = z_ntp.shape[0]
        n_mtp = z_mtp.shape[0]
        gemm_dtype = _resolve_linear_gemm_dtype(z_ntp, w)
        w_g = _resolve_w_gemm(w, gemm_dtype, w_gemm).contiguous()

        is_soft_mtp = bool(
            soft_mtp
            and seq_len >= 2
            and n_ntp > 0
            and n_mtp > 0
            and (n_ntp % seq_len == 0)
            and (n_mtp == (n_ntp // seq_len) * (seq_len - 1))
        )

        v_ntp = tgt_ntp != ignore_index
        v_mtp = tgt_mtp != ignore_index
        denom_ntp = v_ntp.sum().to(dtype=torch.float32).clamp_min(1.0)
        denom_mtp = v_mtp.sum().to(dtype=torch.float32).clamp_min(1.0)
        ce_sum = z_ntp.new_zeros((), dtype=torch.float32)
        mtp_sum = z_ntp.new_zeros((), dtype=torch.float32)

        use_triton = bool(HAS_VOCAB_TRITON and z_ntp.is_cuda)
        max_n = max(n_ntp, n_mtp)
        if use_triton:
            z1_g = (z_ntp if z_ntp.dtype == gemm_dtype else z_ntp.to(dtype=gemm_dtype)).contiguous()
            z2_g = (z_mtp if z_mtp.dtype == gemm_dtype else z_mtp.to(dtype=gemm_dtype)).contiguous()
            t1_c = tgt_ntp.contiguous()
            t2_c = tgt_mtp.contiguous()
            z_cat = z1_g if n_mtp == 0 else (z2_g if n_ntp == 0 else torch.cat((z1_g, z2_g), dim=0))
            t_cat = t1_c if n_mtp == 0 else (t2_c if n_ntp == 0 else torch.cat((t1_c, t2_c), dim=0))
            loss_rows, lse_cat, min_lse_m_blk, tile_max, tile_has_target = triton_cce_ce_forward(
                z_cat, w_g, t_cat, ignore_index=ignore_index
            )
            ce_sum = loss_rows[:n_ntp].sum()
            mtp_sum = loss_rows[n_ntp:].sum()
            denom_tot = (v_ntp.sum() + v_mtp.sum()).to(dtype=torch.float32).clamp_min(1.0)
            loss_mean_t = (ce_sum + mtp_sum) / denom_tot
            ctx.save_for_backward(
                z_cat, t_cat, w, w_g, denom_ntp, denom_mtp, loss_mean_t, lse_cat, min_lse_m_blk, tile_max, tile_has_target
            )
            ctx.n_ntp = int(n_ntp)
        else:
            step_ck = min(256, max(1, int(chunk_size) // 2 if int(chunk_size) >= 2 else 1))
            for start in range(0, max_n, step_ck):
                end_1 = min(n_ntp, start + step_ck)
                end_2 = min(n_mtp, start + step_ck)
                len_1 = max(0, end_1 - start)
                len_2 = max(0, end_2 - start)

                parts: list[torch.Tensor] = []
                if len_1 > 0:
                    z1 = z_ntp[start:end_1]
                    parts.append(z1 if z1.dtype == gemm_dtype else z1.to(dtype=gemm_dtype))
                if len_2 > 0:
                    z2 = z_mtp[start:end_2]
                    parts.append(z2 if z2.dtype == gemm_dtype else z2.to(dtype=gemm_dtype))
                z_cat_c = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                logits_cat = _linear_fp32_out(z_cat_c, w_g)

                if len_1 > 0:
                    ce_sum = ce_sum + F.cross_entropy(
                        logits_cat[:len_1],
                        tgt_ntp[start:end_1],
                        ignore_index=ignore_index,
                        reduction="sum",
                    )
                if len_2 > 0:
                    mtp_sum = mtp_sum + F.cross_entropy(
                        logits_cat[len_1:],
                        tgt_mtp[start:end_2],
                        ignore_index=ignore_index,
                        reduction="sum",
                    )

            ctx.save_for_backward(z_ntp, tgt_ntp, z_mtp, tgt_mtp, w, w_g, denom_ntp, denom_mtp)

        ctx.use_triton = use_triton
        ctx.is_soft_mtp = is_soft_mtp
        ctx.seq_len = int(seq_len)
        ctx.z_ntp_dtype = z_ntp.dtype
        ctx.z_mtp_dtype = z_mtp.dtype
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        ctx.gemm_dtype = gemm_dtype
        ctx.cce_filter_eps = float(cce_filter_eps)
        ctx.force_sparse = bool(force_sparse)
        return ce_sum / denom_ntp, mtp_sum / denom_mtp

    @staticmethod
    def backward(ctx, grad_ce: torch.Tensor | None, grad_mtp: torch.Tensor | None):
        use_triton: bool = ctx.use_triton
        is_soft_mtp: bool = ctx.is_soft_mtp
        seq_len: int = ctx.seq_len
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        gemm_dtype: torch.dtype = ctx.gemm_dtype

        if use_triton and not is_soft_mtp:
            z_cat, t_cat, w, w_g, denom_ntp, denom_mtp, loss_mean_t, lse_cat, min_lse_m_blk, tile_max, tile_has_target = (
                ctx.saved_tensors
            )
            n_ntp: int = ctx.n_ntp
            zero_f = z_cat.new_zeros((), dtype=torch.float32)
            scale_1 = (grad_ce.float() / denom_ntp) if grad_ce is not None else zero_f
            scale_2 = (grad_mtp.float() / denom_mtp) if grad_mtp is not None else zero_f
            t1_c = t_cat[:n_ntp]
            t2_c = t_cat[n_ntp:]
            rs_1 = torch.where(t1_c != ignore_index, scale_1, zero_f)
            rs_2 = torch.where(t2_c != ignore_index, scale_2, zero_f)
            r_cat = rs_1 if t2_c.numel() == 0 else (rs_2 if n_ntp == 0 else torch.cat((rs_1, rs_2), dim=0))

            dz_cat, dw_f = triton_cce_ce_backward(
                z_cat,
                w_g,
                t_cat,
                lse_cat,
                r_cat,
                min_lse_m_blk,
                tile_max,
                tile_has_target,
                filter_eps=ctx.cce_filter_eps,
                ignore_index=ignore_index,
                chunk_size=chunk_size,
                force_sparse=ctx.force_sparse,
                loss_mean_t=loss_mean_t,
            )
            dz_ntp = dz_cat[:n_ntp].to(dtype=ctx.z_ntp_dtype)
            dz_mtp = dz_cat[n_ntp:].to(dtype=ctx.z_mtp_dtype)
            return dz_ntp, None, dz_mtp, None, dw_f.to(dtype=w.dtype), None, None, None, None, None, None, None

        if use_triton:
            z_cat, t_cat, w, w_g, denom_ntp, denom_mtp, _, _, _, _, _ = ctx.saved_tensors
            n_ntp = ctx.n_ntp
            z1_g = z_cat[:n_ntp]
            z2_g = z_cat[n_ntp:]
            tgt_ntp = t_cat[:n_ntp]
            tgt_mtp = t_cat[n_ntp:]
        else:
            z_ntp, tgt_ntp, z_mtp, tgt_mtp, w, w_g, denom_ntp, denom_mtp = ctx.saved_tensors
            n_ntp = z_ntp.shape[0]
            z1_g = z_ntp if z_ntp.dtype == gemm_dtype else z_ntp.to(dtype=gemm_dtype)
            z2_g = z_mtp if z_mtp.dtype == gemm_dtype else z_mtp.to(dtype=gemm_dtype)

        n_mtp = z2_g.shape[0]
        dim = z1_g.shape[1]
        zero_f = z1_g.new_zeros((), dtype=torch.float32)
        scale_1 = (grad_ce.float() / denom_ntp) if grad_ce is not None else zero_f
        scale_2 = (grad_mtp.float() / denom_mtp) if grad_mtp is not None else zero_f

        dz_ntp = torch.empty((n_ntp, dim), device=w.device, dtype=ctx.z_ntp_dtype)
        dz_mtp = torch.empty((n_mtp, dim), device=w.device, dtype=ctx.z_mtp_dtype)
        dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)

        if is_soft_mtp:
            bsz = n_ntp // seq_len
            z_head = z1_g.view(bsz, seq_len, dim)[:, 0, :].contiguous()
            t_head = tgt_ntp.view(bsz, seq_len)[:, 0].contiguous()
            dz_head = torch.empty((bsz, dim), device=w.device, dtype=ctx.z_ntp_dtype)
            head_ck = min(512, max(1, int(chunk_size)))
            for st_h in range(0, bsz, head_ck):
                ed_h = min(bsz, st_h + head_ck)
                lh = ed_h - st_h
                zh_c = z_head[st_h:ed_h]
                logits_h = _linear_fp32_out(zh_c, w_g)
                dl_h = torch.softmax(logits_h, dim=-1)
                th_c = t_head[st_h:ed_h]
                vh_c = th_c != ignore_index
                sth_c = torch.where(vh_c, th_c, torch.zeros_like(th_c))
                dl_h[torch.arange(lh, device=w.device), sth_c] -= 1.0
                dl_h.mul_(torch.where(vh_c, scale_1, zero_f).unsqueeze(1))
                dz_head[st_h:ed_h] = _mm_grad_x(dl_h, w_g, ctx.z_ntp_dtype)
                dw_acc.addmm_(dl_h.T, zh_c.float())
            dz_ntp.view(bsz, seq_len, dim)[:, 0, :].copy_(dz_head)

            z_tail = z1_g.view(bsz, seq_len, dim)[:, 1:, :].reshape(n_mtp, dim).contiguous()
            t_tail = tgt_ntp.view(bsz, seq_len)[:, 1:].reshape(n_mtp).contiguous()
            dz_tail = torch.empty((n_mtp, dim), device=w.device, dtype=ctx.z_ntp_dtype)
            pair_ck = min(256, max(1, int(chunk_size) // 2 if int(chunk_size) >= 2 else 1))
            for st_p in range(0, n_mtp, pair_ck):
                ed_p = min(n_mtp, st_p + pair_ck)
                lp = ed_p - st_p
                zt_c = z_tail[st_p:ed_p]
                zm_c = z2_g[st_p:ed_p]
                logits_both = _linear_fp32_out(torch.cat((zt_c, zm_c), dim=0), w_g)
                p_ntp = torch.softmax(logits_both[:lp], dim=-1)
                p_mtp = torch.softmax(logits_both[lp:], dim=-1)
                rows_p = torch.arange(lp, device=w.device)

                t1_p = t_tail[st_p:ed_p]
                v1_p = t1_p != ignore_index
                st1_p = torch.where(v1_p, t1_p, torch.zeros_like(t1_p))

                t2_p = tgt_mtp[st_p:ed_p]
                v2_p = t2_p != ignore_index
                st2_p = torch.where(v2_p, t2_p, torch.zeros_like(t2_p))

                # Tied W receives exact Soft-MTP KL(sg(p_ntp) || p_mtp) gradient on active MTP rows
                dl_mtp_w = (p_mtp - p_ntp) * torch.where(v2_p, scale_2, zero_f).unsqueeze(1)

                p_ntp[rows_p, st1_p] -= 1.0
                p_ntp.mul_(torch.where(v1_p, scale_1, zero_f).unsqueeze(1))

                p_mtp[rows_p, st2_p] -= 1.0
                p_mtp.mul_(torch.where(v2_p, scale_2, zero_f).unsqueeze(1))

                dz_tail[st_p:ed_p] = _mm_grad_x(p_ntp, w_g, ctx.z_ntp_dtype)
                dz_mtp[st_p:ed_p] = _mm_grad_x(p_mtp, w_g, ctx.z_mtp_dtype)
                dw_acc.addmm_(p_ntp.T, zt_c.float())
                dw_acc.addmm_(dl_mtp_w.T, zm_c.float())
            dz_ntp.view(bsz, seq_len, dim)[:, 1:, :].copy_(dz_tail.view(bsz, seq_len - 1, dim))
            return dz_ntp, None, dz_mtp, None, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None, None

        step_ck = min(256, max(1, int(chunk_size) // 2 if int(chunk_size) >= 2 else 1))
        max_n = max(n_ntp, n_mtp)
        for start in range(0, max_n, step_ck):
            end_1 = min(n_ntp, start + step_ck)
            end_2 = min(n_mtp, start + step_ck)
            len_1 = max(0, end_1 - start)
            len_2 = max(0, end_2 - start)

            parts = []
            if len_1 > 0:
                parts.append(z1_g[start:end_1])
            if len_2 > 0:
                parts.append(z2_g[start:end_2])
            z_cat_c = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            logits_cat = _linear_fp32_out(z_cat_c, w_g)

            if len_1 > 0:
                t1 = tgt_ntp[start:end_1]
                v1 = t1 != ignore_index
                st1 = torch.where(v1, t1, torch.zeros_like(t1))
                dl1 = torch.softmax(logits_cat[:len_1], dim=-1)
                dl1[torch.arange(len_1, device=w.device), st1] -= 1.0
                dl1.mul_(torch.where(v1, scale_1, zero_f).unsqueeze(1))
                logits_cat[:len_1].copy_(dl1)
                del dl1
            if len_2 > 0:
                t2 = tgt_mtp[start:end_2]
                v2 = t2 != ignore_index
                st2 = torch.where(v2, t2, torch.zeros_like(t2))
                dl2 = torch.softmax(logits_cat[len_1:], dim=-1)
                dl2[torch.arange(len_2, device=w.device), st2] -= 1.0
                dl2.mul_(torch.where(v2, scale_2, zero_f).unsqueeze(1))
                logits_cat[len_1:].copy_(dl2)
                del dl2

            dz_cat_c = _mm_grad_x(logits_cat, w_g, torch.float32)
            if len_1 > 0:
                dz_ntp[start:end_1] = dz_cat_c[:len_1].to(dtype=ctx.z_ntp_dtype)
            if len_2 > 0:
                dz_mtp[start:end_2] = dz_cat_c[len_1:].to(dtype=ctx.z_mtp_dtype)
            dw_acc.addmm_(logits_cat.T, z_cat_c.float())

        return dz_ntp, None, dz_mtp, None, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None, None


class _ChunkedLinearR3R2MTPFn(torch.autograd.Function):
    """
    Fused R=3 + R=2 + Soft-MTP + KL(sg(p_R3) || p_R2) chunked LM head function.
    Computes `feat_3 @ W^T` ONCE per forward and ONCE per backward (eliminating 2 redundant
    65k-vocab matmuls per R=3 microbatch) while streaming `W` once per chunk across all 3 exits.
    """

    @staticmethod
    def forward(
        ctx,
        z_3: torch.Tensor,
        z_2: torch.Tensor,
        targets: torch.Tensor,
        z_mtp: torch.Tensor,
        tgt_mtp: torch.Tensor,
        w: torch.Tensor,
        w_gemm: torch.Tensor | None = None,
        compute_ce_2: bool = True,
        has_mtp: bool = True,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        soft_mtp: bool = False,
        seq_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_toks = z_3.shape[0]
        n_mtp = z_mtp.shape[0] if has_mtp else 0
        gemm_dtype = _resolve_linear_gemm_dtype(z_3, w)
        w_g = _resolve_w_gemm(w, gemm_dtype, w_gemm).contiguous()

        is_soft_mtp = bool(
            has_mtp
            and soft_mtp
            and seq_len >= 2
            and n_toks > 0
            and n_mtp > 0
            and (n_toks % seq_len == 0)
            and (n_mtp == (n_toks // seq_len) * (seq_len - 1))
        )

        denom_n = (targets != ignore_index).sum().to(dtype=torch.float32).clamp_min(1.0)
        denom_m = (
            (tgt_mtp != ignore_index).sum().to(dtype=torch.float32).clamp_min(1.0)
            if has_mtp
            else z_3.new_ones((), dtype=torch.float32)
        )
        ce_3_sum = z_3.new_zeros((), dtype=torch.float32)
        ce_2_sum = z_3.new_zeros((), dtype=torch.float32)
        kl_sum = z_3.new_zeros((), dtype=torch.float32)
        mtp_sum = z_3.new_zeros((), dtype=torch.float32)

        use_triton = bool(HAS_VOCAB_TRITON and z_3.is_cuda)
        step_ck = min(170, max(1, int(chunk_size) // 3 if int(chunk_size) >= 3 else 1))
        max_n = max(n_toks, n_mtp)
        if use_triton:
            t_c = targets.contiguous()
            tm_c = tgt_mtp.contiguous()
            lse_3 = z_3.new_empty((n_toks,), dtype=torch.float32)
            lse_2 = z_3.new_empty((n_toks,), dtype=torch.float32)
            lse_m = z_3.new_empty((n_mtp,), dtype=torch.float32)
            tmp_n = min(step_ck, max(1, n_toks))
            ce3_tmp = z_3.new_empty((tmp_n,), dtype=torch.float32)
            ce2_tmp = z_3.new_empty((tmp_n,), dtype=torch.float32)
            kl_tmp = z_3.new_empty((tmp_n,), dtype=torch.float32)
            mtp_tmp = z_3.new_empty((min(step_ck, max(1, n_mtp)),), dtype=torch.float32)

            for start in range(0, max_n, step_ck):
                end_n = min(n_toks, start + step_ck)
                len_n = max(0, end_n - start)
                end_m = min(n_mtp, start + step_ck) if has_mtp else 0
                len_m = max(0, end_m - start)

                parts: list[torch.Tensor] = []
                if len_n > 0:
                    z3_c = z_3[start:end_n]
                    z2_c = z_2[start:end_n]
                    parts.append(z3_c if z3_c.dtype == gemm_dtype else z3_c.to(dtype=gemm_dtype))
                    parts.append(z2_c if z2_c.dtype == gemm_dtype else z2_c.to(dtype=gemm_dtype))
                if len_m > 0:
                    zm_c = z_mtp[start:end_m]
                    parts.append(zm_c if zm_c.dtype == gemm_dtype else zm_c.to(dtype=gemm_dtype))

                z_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                logits_cat = _linear_fp32_out(z_cat, w_g)

                if len_n > 0:
                    triton_vocab_kl_ce_fwd(
                        logits_cat[:len_n],
                        logits_cat[len_n : 2 * len_n],
                        t_c[start:end_n],
                        lse_3[start:end_n],
                        lse_2[start:end_n],
                        ce3_tmp[:len_n],
                        ce2_tmp[:len_n],
                        kl_tmp[:len_n],
                        ignore_index=ignore_index,
                        compute_ce_t=True,
                        compute_ce_s=bool(compute_ce_2),
                    )
                    ce_3_sum = ce_3_sum + ce3_tmp[:len_n].sum()
                    if compute_ce_2:
                        ce_2_sum = ce_2_sum + ce2_tmp[:len_n].sum()
                    kl_sum = kl_sum + kl_tmp[:len_n].sum()

                if len_m > 0:
                    triton_vocab_ce_fwd(
                        logits_cat[2 * len_n :],
                        tm_c[start:end_m],
                        lse_m[start:end_m],
                        mtp_tmp[:len_m],
                        ignore_index=ignore_index,
                    )
                    mtp_sum = mtp_sum + mtp_tmp[:len_m].sum()

            ctx.save_for_backward(z_3, z_2, t_c, z_mtp, tm_c, w, w_g, denom_n, denom_m, lse_3, lse_2, lse_m)
        else:
            for start in range(0, max_n, step_ck):
                end_n = min(n_toks, start + step_ck)
                len_n = max(0, end_n - start)
                end_m = min(n_mtp, start + step_ck) if has_mtp else 0
                len_m = max(0, end_m - start)

                parts = []
                if len_n > 0:
                    z3_c = z_3[start:end_n]
                    z2_c = z_2[start:end_n]
                    parts.append(z3_c if z3_c.dtype == gemm_dtype else z3_c.to(dtype=gemm_dtype))
                    parts.append(z2_c if z2_c.dtype == gemm_dtype else z2_c.to(dtype=gemm_dtype))
                if len_m > 0:
                    zm_c = z_mtp[start:end_m]
                    parts.append(zm_c if zm_c.dtype == gemm_dtype else zm_c.to(dtype=gemm_dtype))

                z_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                logits_cat = _linear_fp32_out(z_cat, w_g)

                if len_n > 0:
                    tgt_c = targets[start:end_n]
                    valid_c = tgt_c != ignore_index
                    log_p_3 = torch.log_softmax(logits_cat[:len_n], dim=-1)
                    ce_3_sum = ce_3_sum + F.nll_loss(log_p_3, tgt_c, ignore_index=ignore_index, reduction="sum")
                    p_3 = torch.exp(log_p_3)
                    ent_3 = (p_3 * log_p_3).sum(dim=-1)
                    del log_p_3

                    log_p_2 = torch.log_softmax(logits_cat[len_n : 2 * len_n], dim=-1)
                    if compute_ce_2:
                        ce_2_sum = ce_2_sum + F.nll_loss(log_p_2, tgt_c, ignore_index=ignore_index, reduction="sum")
                    tok_kl = ent_3 - (p_3 * log_p_2).sum(dim=-1)
                    kl_sum = kl_sum + torch.where(valid_c, tok_kl, torch.zeros_like(tok_kl)).sum()
                    del p_3, log_p_2

                if len_m > 0:
                    mtp_sum = mtp_sum + F.cross_entropy(
                        logits_cat[2 * len_n :],
                        tgt_mtp[start:end_m],
                        ignore_index=ignore_index,
                        reduction="sum",
                    )

            ctx.save_for_backward(z_3, z_2, targets, z_mtp, tgt_mtp, w, w_g, denom_n, denom_m)

        ctx.use_triton = use_triton
        ctx.is_soft_mtp = is_soft_mtp
        ctx.seq_len = int(seq_len)
        ctx.compute_ce_2 = bool(compute_ce_2)
        ctx.has_mtp = bool(has_mtp)
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        ctx.gemm_dtype = gemm_dtype
        return (
            ce_3_sum / denom_n,
            ce_2_sum / denom_n,
            kl_sum / denom_n,
            (mtp_sum / denom_m if has_mtp else z_3.new_zeros((), dtype=torch.float32)),
        )

    @staticmethod
    def backward(
        ctx,
        grad_ce3: torch.Tensor | None,
        grad_ce2: torch.Tensor | None,
        grad_kl: torch.Tensor | None,
        grad_mtp: torch.Tensor | None,
    ):
        use_triton: bool = ctx.use_triton
        is_soft_mtp: bool = ctx.is_soft_mtp
        seq_len: int = ctx.seq_len
        compute_ce_2: bool = ctx.compute_ce_2
        has_mtp: bool = ctx.has_mtp
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        gemm_dtype: torch.dtype = ctx.gemm_dtype
        step_ck = min(170, max(1, int(chunk_size) // 3 if int(chunk_size) >= 3 else 1))

        if use_triton and not is_soft_mtp:
            z_3, z_2, targets, z_mtp, tgt_mtp, w, w_g, denom_n, denom_m, lse_3, lse_2, lse_m = ctx.saved_tensors
            n_toks = z_3.shape[0]
            n_mtp = z_mtp.shape[0] if has_mtp else 0
            zero_f = z_3.new_zeros((), dtype=torch.float32)

            g_ce3 = (grad_ce3.float() / denom_n) if grad_ce3 is not None else zero_f
            g_ce2 = (grad_ce2.float() / denom_n) if (compute_ce_2 and grad_ce2 is not None) else zero_f
            g_kl = (grad_kl.float() / denom_n) if grad_kl is not None else zero_f
            g_mtp = (grad_mtp.float() / denom_m) if (has_mtp and grad_mtp is not None) else zero_f

            scales_3 = torch.stack((g_ce3, g_ce2, g_kl)).contiguous()
            rs_mtp = torch.where(tgt_mtp != ignore_index, g_mtp, zero_f) if n_mtp > 0 else zero_f.view(1)

            dz_3 = torch.empty_like(z_3)
            dz_2 = torch.empty_like(z_2)
            dz_mtp = torch.empty_like(z_mtp) if has_mtp else None
            dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)

            max_n = max(n_toks, n_mtp)
            for start in range(0, max_n, step_ck):
                end_n = min(n_toks, start + step_ck)
                len_n = max(0, end_n - start)
                end_m = min(n_mtp, start + step_ck) if has_mtp else 0
                len_m = max(0, end_m - start)

                parts: list[torch.Tensor] = []
                if len_n > 0:
                    z3_c = z_3[start:end_n]
                    z2_c = z_2[start:end_n]
                    parts.append(z3_c if z3_c.dtype == gemm_dtype else z3_c.to(dtype=gemm_dtype))
                    parts.append(z2_c if z2_c.dtype == gemm_dtype else z2_c.to(dtype=gemm_dtype))
                if len_m > 0:
                    zm_c = z_mtp[start:end_m]
                    parts.append(zm_c if zm_c.dtype == gemm_dtype else zm_c.to(dtype=gemm_dtype))

                z_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                logits_cat = _linear_fp32_out(z_cat, w_g)

                if len_n > 0:
                    triton_vocab_kl_ce_bwd_inplace(
                        logits_cat[:len_n],
                        logits_cat[len_n : 2 * len_n],
                        targets[start:end_n],
                        lse_3[start:end_n],
                        lse_2[start:end_n],
                        scales_3,
                        ignore_index=ignore_index,
                        update_t=True,
                        compute_ce_s=bool(compute_ce_2),
                    )
                if len_m > 0:
                    triton_vocab_ce_bwd_inplace(
                        logits_cat[2 * len_n :],
                        tgt_mtp[start:end_m],
                        lse_m[start:end_m],
                        rs_mtp[start:end_m],
                        ignore_index=ignore_index,
                    )

                dz_cat = _mm_grad_x(logits_cat, w_g, torch.float32)
                if len_n > 0:
                    dz_3[start:end_n] = dz_cat[:len_n].to(dtype=z_3.dtype)
                    dz_2[start:end_n] = dz_cat[len_n : 2 * len_n].to(dtype=z_2.dtype)
                if len_m > 0:
                    assert dz_mtp is not None
                    dz_mtp[start:end_m] = dz_cat[2 * len_n :].to(dtype=z_mtp.dtype)
                dw_acc.addmm_(logits_cat.T, z_cat.float())

            return dz_3, dz_2, None, dz_mtp, None, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None, None

        if use_triton:
            z_3, z_2, targets, z_mtp, tgt_mtp, w, w_g, denom_n, denom_m, _, _, _ = ctx.saved_tensors
        else:
            z_3, z_2, targets, z_mtp, tgt_mtp, w, w_g, denom_n, denom_m = ctx.saved_tensors

        n_toks = z_3.shape[0]
        n_mtp = z_mtp.shape[0] if has_mtp else 0
        dim = z_3.shape[1]
        zero_f = z_3.new_zeros((), dtype=torch.float32)

        g_ce3 = (grad_ce3.float() / denom_n) if grad_ce3 is not None else zero_f
        g_ce2 = (grad_ce2.float() / denom_n) if (compute_ce_2 and grad_ce2 is not None) else zero_f
        g_kl = (grad_kl.float() / denom_n) if grad_kl is not None else zero_f
        g_tot2 = g_ce2 + g_kl
        g_mtp = (grad_mtp.float() / denom_m) if (has_mtp and grad_mtp is not None) else zero_f

        dz_3 = torch.empty_like(z_3)
        dz_2 = torch.empty_like(z_2)
        dz_mtp = torch.empty_like(z_mtp) if has_mtp else None
        dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)

        z3_all = z_3 if z_3.dtype == gemm_dtype else z_3.to(dtype=gemm_dtype)
        z2_all = z_2 if z_2.dtype == gemm_dtype else z_2.to(dtype=gemm_dtype)
        zm_all = (z_mtp if z_mtp.dtype == gemm_dtype else z_mtp.to(dtype=gemm_dtype)) if has_mtp else z_mtp

        if is_soft_mtp:
            assert dz_mtp is not None
            bsz = n_toks // seq_len
            z3_h = z3_all.view(bsz, seq_len, dim)[:, 0, :].contiguous()
            z2_h = z2_all.view(bsz, seq_len, dim)[:, 0, :].contiguous()
            t_h = targets.view(bsz, seq_len)[:, 0].contiguous()
            dz3_h = torch.empty((bsz, dim), device=w.device, dtype=z_3.dtype)
            dz2_h = torch.empty((bsz, dim), device=w.device, dtype=z_2.dtype)
            head_ck = min(256, max(1, int(chunk_size) // 2 if int(chunk_size) >= 2 else 1))
            for st_h in range(0, bsz, head_ck):
                ed_h = min(bsz, st_h + head_ck)
                lh = ed_h - st_h
                z_hc = torch.cat((z3_h[st_h:ed_h], z2_h[st_h:ed_h]), dim=0)
                lg_hc = _linear_fp32_out(z_hc, w_g)
                th_c = t_h[st_h:ed_h]
                vh_c = th_c != ignore_index
                sth_c = torch.where(vh_c, th_c, torch.zeros_like(th_c))
                rows_h = torch.arange(lh, device=w.device)
                p3_h = torch.softmax(lg_hc[:lh], dim=-1)
                p2_h = torch.softmax(lg_hc[lh:], dim=-1)
                dl2_h = g_tot2 * p2_h - g_kl * p3_h
                if compute_ce_2:
                    dl2_h[rows_h, sth_c] -= g_ce2
                dl2_h.mul_(vh_c.to(dtype=torch.float32).unsqueeze(1))
                p3_h[rows_h, sth_c] -= 1.0
                p3_h.mul_(torch.where(vh_c, g_ce3, zero_f).unsqueeze(1))
                lg_hc[:lh].copy_(p3_h)
                lg_hc[lh:].copy_(dl2_h)
                del p3_h, p2_h, dl2_h
                dz_hc = _mm_grad_x(lg_hc, w_g, torch.float32)
                dz3_h[st_h:ed_h] = dz_hc[:lh].to(dtype=z_3.dtype)
                dz2_h[st_h:ed_h] = dz_hc[lh:].to(dtype=z_2.dtype)
                dw_acc.addmm_(lg_hc.T, z_hc.float())
            dz_3.view(bsz, seq_len, dim)[:, 0, :].copy_(dz3_h)
            dz_2.view(bsz, seq_len, dim)[:, 0, :].copy_(dz2_h)

            z3_t = z3_all.view(bsz, seq_len, dim)[:, 1:, :].reshape(n_mtp, dim).contiguous()
            z2_t = z2_all.view(bsz, seq_len, dim)[:, 1:, :].reshape(n_mtp, dim).contiguous()
            t_t = targets.view(bsz, seq_len)[:, 1:].reshape(n_mtp).contiguous()
            dz3_t = torch.empty((n_mtp, dim), device=w.device, dtype=z_3.dtype)
            dz2_t = torch.empty((n_mtp, dim), device=w.device, dtype=z_2.dtype)
            for st_p in range(0, n_mtp, step_ck):
                ed_p = min(n_mtp, st_p + step_ck)
                lp = ed_p - st_p
                z3_c = z3_t[st_p:ed_p]
                z2_c = z2_t[st_p:ed_p]
                zm_c = zm_all[st_p:ed_p]
                z_pc = torch.cat((z3_c, z2_c, zm_c), dim=0)
                lg_pc = _linear_fp32_out(z_pc, w_g)
                rows_p = torch.arange(lp, device=w.device)

                t1_c = t_t[st_p:ed_p]
                v1_c = t1_c != ignore_index
                st1_c = torch.where(v1_c, t1_c, torch.zeros_like(t1_c))

                tm_c = tgt_mtp[st_p:ed_p]
                vm_c = tm_c != ignore_index
                stm_c = torch.where(vm_c, tm_c, torch.zeros_like(tm_c))

                p3_p = torch.softmax(lg_pc[:lp], dim=-1)
                p2_p = torch.softmax(lg_pc[lp : 2 * lp], dim=-1)
                pm_p = torch.softmax(lg_pc[2 * lp :], dim=-1)

                dl_mtp_w = (pm_p - p3_p) * torch.where(vm_c, g_mtp, zero_f).unsqueeze(1)
                dl2_p = g_tot2 * p2_p - g_kl * p3_p
                if compute_ce_2:
                    dl2_p[rows_p, st1_c] -= g_ce2
                dl2_p.mul_(v1_c.to(dtype=torch.float32).unsqueeze(1))

                p3_p[rows_p, st1_c] -= 1.0
                p3_p.mul_(torch.where(v1_c, g_ce3, zero_f).unsqueeze(1))

                pm_p[rows_p, stm_c] -= 1.0
                pm_p.mul_(torch.where(vm_c, g_mtp, zero_f).unsqueeze(1))

                dz3_t[st_p:ed_p] = _mm_grad_x(p3_p, w_g, z_3.dtype)
                dz2_t[st_p:ed_p] = _mm_grad_x(dl2_p, w_g, z_2.dtype)
                dz_mtp[st_p:ed_p] = _mm_grad_x(pm_p, w_g, z_mtp.dtype)
                dw_acc.addmm_(p3_p.T, z3_c.float())
                dw_acc.addmm_(dl2_p.T, z2_c.float())
                dw_acc.addmm_(dl_mtp_w.T, zm_c.float())
            dz_3.view(bsz, seq_len, dim)[:, 1:, :].copy_(dz3_t.view(bsz, seq_len - 1, dim))
            dz_2.view(bsz, seq_len, dim)[:, 1:, :].copy_(dz2_t.view(bsz, seq_len - 1, dim))
            return dz_3, dz_2, None, dz_mtp, None, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None, None

        max_n = max(n_toks, n_mtp)
        for start in range(0, max_n, step_ck):
            end_n = min(n_toks, start + step_ck)
            len_n = max(0, end_n - start)
            end_m = min(n_mtp, start + step_ck) if has_mtp else 0
            len_m = max(0, end_m - start)

            parts = []
            if len_n > 0:
                parts.append(z3_all[start:end_n])
                parts.append(z2_all[start:end_n])
            if len_m > 0:
                parts.append(zm_all[start:end_m])

            z_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            logits_cat = _linear_fp32_out(z_cat, w_g)

            if len_n > 0:
                tgt_c = targets[start:end_n]
                valid_c = tgt_c != ignore_index
                safe_t = torch.where(valid_c, tgt_c, torch.zeros_like(tgt_c))
                rows_n = torch.arange(len_n, device=z_3.device)

                p_3 = torch.softmax(logits_cat[:len_n], dim=-1)
                p_2 = torch.softmax(logits_cat[len_n : 2 * len_n], dim=-1)

                dl_2 = g_tot2 * p_2 - g_kl * p_3
                if compute_ce_2:
                    dl_2[rows_n, safe_t] -= g_ce2
                dl_2.mul_(valid_c.to(dtype=torch.float32).unsqueeze(1))

                p_3[rows_n, safe_t] -= 1.0
                p_3.mul_(torch.where(valid_c, g_ce3, zero_f).unsqueeze(1))

                logits_cat[:len_n].copy_(p_3)
                logits_cat[len_n : 2 * len_n].copy_(dl_2)
                del p_3, p_2, dl_2

            if len_m > 0:
                tm_c = tgt_mtp[start:end_m]
                vm_c = tm_c != ignore_index
                stm_c = torch.where(vm_c, tm_c, torch.zeros_like(tm_c))
                dl_m = torch.softmax(logits_cat[2 * len_n :], dim=-1)
                dl_m[torch.arange(len_m, device=z_3.device), stm_c] -= 1.0
                dl_m.mul_(torch.where(vm_c, g_mtp, zero_f).unsqueeze(1))
                logits_cat[2 * len_n :].copy_(dl_m)
                del dl_m

            dz_cat = _mm_grad_x(logits_cat, w_g, torch.float32)
            if len_n > 0:
                dz_3[start:end_n] = dz_cat[:len_n].to(dtype=z_3.dtype)
                dz_2[start:end_n] = dz_cat[len_n : 2 * len_n].to(dtype=z_2.dtype)
            if len_m > 0:
                assert dz_mtp is not None
                dz_mtp[start:end_m] = dz_cat[2 * len_n :].to(dtype=z_mtp.dtype)
            dw_acc.addmm_(logits_cat.T, z_cat.float())

        return dz_3, dz_2, None, dz_mtp, None, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None, None


class _ChunkedLinearMCEFn(torch.autograd.Function):
    """
    Cut Multi-hot Cross-Entropy (`CCE` + weighted MCE) for Token Superposition Training (`TST`):
      L = mean_i (logsumexp(z_i) - sum_{k=1..s} u_{i,k} * z_{i, target_{i,k}})
    Computes exact analytical gradients (correctly handling duplicate tokens inside a bag & per-position weights)
    with ZERO extra LM Head matmuls and ZERO `[N, V]` FP32 allocations.
    """

    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        w: torch.Tensor,
        target_bags: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        w_gemm: torch.Tensor | None = None,
        bag_weights: torch.Tensor | None = None,
        cce_filter_eps: float = 0.0,
        force_sparse: bool = False,
    ) -> torch.Tensor:
        n_toks = z.shape[0]
        gemm_dtype = _resolve_linear_gemm_dtype(z, w)
        w_g = _resolve_w_gemm(w, gemm_dtype, w_gemm).contiguous()

        norm_bag_weights, row_valid, safe_denom = prepare_mce_row_weights(
            target_bags, bag_weights, ignore_index=ignore_index
        )
        loss_sum = z.new_zeros((), dtype=torch.float32)
        zero_f = z.new_zeros((), dtype=torch.float32)

        use_triton = bool(HAS_VOCAB_TRITON and z.is_cuda and target_bags.shape[1] <= 32)
        if use_triton:
            z_g = (z if z.dtype == gemm_dtype else z.to(dtype=gemm_dtype)).contiguous()
            bags_c = target_bags.contiguous()
            loss_rows, lse_all, min_lse_m_blk, tile_max, tile_has_target = triton_cce_mce_forward(
                z_g,
                w_g,
                bags_c,
                norm_bag_weights,
                row_valid,
                ignore_index=ignore_index,
            )
            loss_sum = loss_rows.sum()
            loss_mean = loss_sum / safe_denom
            ctx.save_for_backward(
                z_g,
                w,
                w_g,
                bags_c,
                norm_bag_weights,
                row_valid,
                safe_denom,
                loss_mean,
                lse_all,
                min_lse_m_blk,
                tile_max,
                tile_has_target,
            )
        else:
            valid_mask = target_bags != ignore_index
            rv_bool = row_valid != 0
            step_ck = min(512, max(1, int(chunk_size)))
            for start in range(0, n_toks, step_ck):
                end = min(n_toks, start + step_ck)
                z_c = z[start:end]
                z_c_g = z_c if z_c.dtype == gemm_dtype else z_c.to(dtype=gemm_dtype)
                logits_c = _linear_fp32_out(z_c_g, w_g)

                tgt_c = target_bags[start:end]
                vm_c = valid_mask[start:end]
                nw_c = norm_bag_weights[start:end]
                rv_c = rv_bool[start:end]
                safe_bags_c = torch.where(vm_c, tgt_c, torch.zeros_like(tgt_c))

                lse_c = torch.logsumexp(logits_c, dim=-1)
                gathered_c = logits_c.gather(1, safe_bags_c)
                weighted_tgt_logit = (gathered_c * nw_c).sum(dim=-1)
                tok_loss = torch.where(rv_c, lse_c - weighted_tgt_logit, zero_f)
                loss_sum = loss_sum + tok_loss.sum()
            loss_mean = loss_sum / safe_denom
            ctx.save_for_backward(z, w, w_g, target_bags, norm_bag_weights, row_valid, safe_denom)

        ctx.use_triton = use_triton
        ctx.z_dtype = z.dtype
        ctx.chunk_size = int(chunk_size)
        ctx.ignore_index = int(ignore_index)
        ctx.gemm_dtype = gemm_dtype
        ctx.cce_filter_eps = float(cce_filter_eps)
        ctx.force_sparse = bool(force_sparse)
        return loss_mean

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        use_triton: bool = ctx.use_triton
        chunk_size: int = ctx.chunk_size
        ignore_index: int = ctx.ignore_index
        gemm_dtype: torch.dtype = ctx.gemm_dtype

        if use_triton:
            (
                z_g,
                w,
                w_g,
                target_bags,
                norm_bag_weights,
                row_valid,
                safe_denom,
                loss_mean_t,
                lse_all,
                min_lse_m_blk,
                tile_max,
                tile_has_target,
            ) = ctx.saved_tensors
            scale_t = (grad_output.float() / safe_denom).reshape(1).contiguous()
            dz_f, dw_f = triton_cce_mce_backward(
                z_g,
                w_g,
                target_bags,
                norm_bag_weights,
                row_valid,
                lse_all,
                scale_t,
                min_lse_m_blk,
                tile_max,
                tile_has_target,
                filter_eps=ctx.cce_filter_eps,
                ignore_index=ignore_index,
                chunk_size=chunk_size,
                force_sparse=ctx.force_sparse,
                loss_mean_t=loss_mean_t,
            )
            return dz_f.to(dtype=ctx.z_dtype), dw_f.to(dtype=w.dtype), None, None, None, None, None, None, None

        z, w, w_g, target_bags, norm_bag_weights, row_valid, safe_denom = ctx.saved_tensors
        n_toks = z.shape[0]
        dz = torch.empty_like(z)
        dw_acc = torch.zeros((w.shape[0], w.shape[1]), device=w.device, dtype=torch.float32)
        scale = grad_output.float() / safe_denom
        zero_f = z.new_zeros((), dtype=torch.float32)

        valid_mask = target_bags != ignore_index
        rv_bool = row_valid != 0

        step_ck = min(512, max(1, int(chunk_size)))
        for start in range(0, n_toks, step_ck):
            end = min(n_toks, start + step_ck)
            z_c = z[start:end]
            z_c_g = z_c if z_c.dtype == gemm_dtype else z_c.to(dtype=gemm_dtype)
            logits_c = _linear_fp32_out(z_c_g, w_g)

            dlogits_c = torch.softmax(logits_c, dim=-1)
            tgt_c = target_bags[start:end]
            vm_c = valid_mask[start:end]
            nw_c = norm_bag_weights[start:end]
            rv_c = rv_bool[start:end]
            safe_bags_c = torch.where(vm_c, tgt_c, torch.zeros_like(tgt_c))

            src_vals = torch.where(rv_c.unsqueeze(1) & vm_c, -nw_c, zero_f)
            dlogits_c.scatter_add_(1, safe_bags_c, src_vals)
            dlogits_c.mul_(torch.where(rv_c, scale, zero_f).unsqueeze(1))

            dz[start:end] = _mm_grad_x(dlogits_c, w_g, z.dtype)
            dw_acc.addmm_(dlogits_c.T, z_c_g.float())

        return dz, dw_acc.to(dtype=w.dtype), None, None, None, None, None, None, None


class DiffLoopBlock(nn.Module):
    def __init__(
        self,
        config: DiffLoopConfig,
        layer_idx: int,
        num_slots: int = 1,
        use_moe: bool = False,
        use_engram: bool = False,
        enable_latent_gmu: bool = False,
        allow_canon: bool | None = None,
        gmu_mode: str = "none",
    ) -> None:
        super().__init__()
        self.config = config
        self.num_slots = num_slots
        self.engram = CausalEngram(config) if use_engram else None

        self.attn_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=config.norm_eps) for _ in range(num_slots)]
        )
        self.attn = UnifiedDiffAttention(
            config,
            layer_idx=layer_idx,
            num_slots=num_slots,
            enable_latent_gmu=enable_latent_gmu,
            allow_canon=allow_canon,
            gmu_mode=gmu_mode,
        )
        res_scale = 1.0 / math.sqrt(2.0 * max(1, config.effective_depth))
        init_out_scale = res_scale if config.decouple_out_scale else 1.0
        out_std = config.init_std if config.decouple_out_scale else (config.init_std * res_scale)

        self.attn_out_scale = nn.Parameter(torch.full((num_slots, config.dim), init_out_scale))
        self.attn_out_scale._no_muon = True  # type: ignore[attr-defined]

        self.ffn_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=config.norm_eps) for _ in range(num_slots)]
        )
        if use_moe and config.uses_shared_expert_tied_moe:
            self.ffn: DenseFFN | PerLoopRouterMoE | SharedExpertTiedMoEFFN = SharedExpertTiedMoEFFN(
                dim=config.dim,
                d_ff_shared=config.resolved_moe_shared_ffn_dim,
                d_ff_exp=config.resolved_moe_expert_hidden_dim,
                num_experts=config.moe_num_experts,
                top_k=config.moe_top_k,
                num_slots=num_slots,
                init_std=config.init_std,
                effective_depth=config.effective_depth,
                decouple_out_scale=config.decouple_out_scale,
                bias_update_rate=config.resolved_moe_bias_update_rate,
                router_z_loss_weight=config.moe_router_z_loss,
                aux_loss_weight=config.moe_aux_loss_weight,
                share_slot0_during_warmup=config.moe_share_slot0_during_warmup,
                sync_ddp_counts=True,
            )
        elif use_moe:
            self.ffn = PerLoopRouterMoE(config, num_slots=num_slots)
        else:
            self.ffn = DenseFFN(
                dim=config.dim,
                hidden_dim=config.mlp_hidden_dim,
                activation=config.mlp_activation,
                init_std=config.init_std,
                out_std=out_std,
                num_slots=num_slots,
                use_subnorm=config.ffn_use_subnorm,
                norm_eps=config.norm_eps,
            )
        self.ffn_out_scale = nn.Parameter(torch.full((num_slots, config.dim), init_out_scale))
        self.ffn_out_scale._no_muon = True  # type: ignore[attr-defined]

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        input_ids: torch.Tensor,
        slot_id: int = 0,
        tala_base: torch.Tensor | None = None,
        cached_gmu_mem: torch.Tensor | None = None,
        kv_x: torch.Tensor | None = None,
        collect_stats: bool = True,
        doc_ids: torch.Tensor | None = None,
        shared_mla_cache: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
        prev_loop_xin: torch.Tensor | None = None,
        engram_prev_ids: torch.Tensor | None = None,
        engram_retrieved: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, torch.Tensor, dict[str, float]]:
        slot = slot_id % self.num_slots
        stats: dict[str, float] = {}

        if self.engram is not None:
            x, eng_stats = self.engram(
                x,
                input_ids,
                prev_input_ids=engram_prev_ids,
                precomputed_retrieved=engram_retrieved,
                collect_stats=collect_stats,
            )
            if kv_x is not None:
                kv_x, _ = self.engram(
                    kv_x,
                    input_ids,
                    prev_input_ids=engram_prev_ids,
                    precomputed_retrieved=engram_retrieved,
                    collect_stats=False,
                )
            if collect_stats:
                stats.update(eng_stats)

        x_block_in = x
        attn_in = self.attn_norms[slot](x).to(dtype=x.dtype)
        kv_in = self.attn_norms[slot](kv_x).to(dtype=kv_x.dtype) if kv_x is not None else None
        attn_delta, new_gmu_or_mla, attn_stats = self.attn(
            attn_in,
            rope=rope,
            input_ids=input_ids,
            slot_id=slot,
            tala_base=tala_base,
            cached_gmu_mem=cached_gmu_mem,
            kv_x=kv_in,
            collect_stats=collect_stats,
            doc_ids=doc_ids,
            shared_mla_cache=shared_mla_cache,
            prev_loop_xin=prev_loop_xin,
            cur_block_xin=x_block_in,
        )
        a_scale = self.attn_out_scale[slot].to(dtype=attn_delta.dtype).view(1, 1, -1)
        x = x + (attn_delta * a_scale).to(dtype=x.dtype)
        stats.update(attn_stats)

        ffn_in = self.ffn_norms[slot](x).to(dtype=x.dtype)
        if isinstance(self.ffn, SharedExpertTiedMoEFFN):
            ffn_delta, aux_loss, ffn_stats = self.ffn(
                ffn_in, slot_id=slot, collect_stats=collect_stats, token_mask=token_mask
            )
        else:
            ffn_delta, aux_loss, ffn_stats = self.ffn(ffn_in, slot_id=slot)
        f_scale = self.ffn_out_scale[slot].to(dtype=ffn_delta.dtype).view(1, 1, -1)
        x = x + (ffn_delta * f_scale).to(dtype=x.dtype)
        stats.update(ffn_stats)

        return x, new_gmu_or_mla, aux_loss, stats

    def forward_attn_delta(
        self,
        h_q: torch.Tensor,
        rope: RotaryEmbedding,
        input_ids: torch.Tensor,
        slot_id: int = 0,
        tala_base: torch.Tensor | None = None,
        cached_gmu_mem: torch.Tensor | None = None,
        h_kv: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        slot = slot_id % self.num_slots
        stats: dict[str, float] = {}

        if self.engram is not None:
            h_q, eng_stats = self.engram(h_q, input_ids)
            if h_kv is not None:
                h_kv, _ = self.engram(h_kv, input_ids)
            stats.update(eng_stats)

        attn_in = self.attn_norms[slot](h_q).to(dtype=h_q.dtype)
        kv_in = self.attn_norms[slot](h_kv).to(dtype=h_kv.dtype) if h_kv is not None else None
        attn_delta, new_gmu_mem, attn_stats = self.attn(
            attn_in,
            rope=rope,
            input_ids=input_ids,
            slot_id=slot,
            tala_base=tala_base,
            cached_gmu_mem=cached_gmu_mem,
            kv_x=kv_in,
            doc_ids=doc_ids,
        )
        a_scale = self.attn_out_scale[slot].to(dtype=attn_delta.dtype).view(1, 1, -1)
        attn_delta_scaled = (attn_delta * a_scale).to(dtype=h_q.dtype)
        stats.update(attn_stats)
        return attn_delta_scaled, new_gmu_mem, stats

    def forward_ffn_delta(
        self,
        h_ffn: torch.Tensor,
        slot_id: int = 0,
        collect_stats: bool = False,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        slot = slot_id % self.num_slots
        ffn_in = self.ffn_norms[slot](h_ffn).to(dtype=h_ffn.dtype)
        if isinstance(self.ffn, SharedExpertTiedMoEFFN):
            ffn_delta, aux_loss, ffn_stats = self.ffn(
                ffn_in, slot_id=slot, collect_stats=collect_stats, token_mask=token_mask
            )
        else:
            ffn_delta, aux_loss, ffn_stats = self.ffn(ffn_in, slot_id=slot)
        f_scale = self.ffn_out_scale[slot].to(dtype=ffn_delta.dtype).view(1, 1, -1)
        ffn_delta_scaled = (ffn_delta * f_scale).to(dtype=h_ffn.dtype)
        return ffn_delta_scaled, aux_loss, ffn_stats


class RecurloopBridge(nn.Module):
    """
    Exact 1-Pass Folded-Depth Recurloop Bridge (adapted from Recurloop Transformer, arXiv:2612.03907).
    Executes at each `Loop r-1 -> Loop r` boundary (`r >= 1`, first middle block):
      1. Stem-Anchored Channelwise Decay (Eq. 3):
           x_anch = d_r * x_in + (1 - d_r) * J_r(RMSNorm(h_stem))
      2. Exact 1-Pass Loop-Boundary Cross-Token Feedback (Eq. 5, placed across folded loop boundaries
         so h_{t-1}^{(r-1)} is already 100% computed in parallel during training and O(1)-cached during T=1 decode,
         eliminating Recurloop's 2-pass training approximation, 4.5x VRAM bloat, and 2x KV cache doubling):
           u_t = (U_r RMSNorm(h_{t-1}^{(r-1)})) * sigmoid(G_r RMSNorm(x_anch,t))
           x_out,t = x_anch,t + gamma_r * RMS(x_anch,t) * RMSNorm_{eps=1e-4}(u_t)
    """

    def __init__(self, config: DiffLoopConfig) -> None:
        super().__init__()
        self.dim = config.dim
        self.num_transitions = max(1, config.num_loops - 1)
        out_std = config.init_std / math.sqrt(2.0 * max(1, config.effective_depth))

        self.stem_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.anchor_projs = nn.ModuleList(
            [nn.Linear(config.dim, config.dim, bias=False) for _ in range(self.num_transitions)]
        )
        self.recurloop_decay_logit = nn.Parameter(
            torch.full((self.num_transitions, config.dim), _inv_sigmoid(config.recurloop_decay_init))
        )
        self.recurloop_decay_logit._no_muon = True  # type: ignore[attr-defined]

        self.prev_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=config.norm_eps) for _ in range(self.num_transitions)]
        )
        self.cur_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=config.norm_eps) for _ in range(self.num_transitions)]
        )
        self.fb_u_projs = nn.ModuleList(
            [nn.Linear(config.dim, config.dim, bias=False) for _ in range(self.num_transitions)]
        )
        self.fb_g_projs = nn.ModuleList(
            [nn.Linear(config.dim, config.dim, bias=False) for _ in range(self.num_transitions)]
        )
        self.fb_out_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=1e-4) for _ in range(self.num_transitions)]
        )
        self.recurloop_fb_gain = nn.Parameter(
            torch.full((self.num_transitions, config.dim), config.recurloop_fb_scale_init)
        )
        self.recurloop_fb_gain._no_muon = True  # type: ignore[attr-defined]

        for ap, up, gp in zip(self.anchor_projs, self.fb_u_projs, self.fb_g_projs):
            nn.init.normal_(ap.weight, mean=0.0, std=out_std)
            nn.init.normal_(up.weight, mean=0.0, std=config.init_std)
            nn.init.normal_(gp.weight, mean=0.0, std=config.init_std)

    def apply_transition(
        self,
        x_in: torch.Tensor,
        h_stem: torch.Tensor,
        h_prev_tok: torch.Tensor,
        tr_idx: int = 0,
        collect_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        tr = tr_idx % self.num_transitions
        d_gate = torch.sigmoid(self.recurloop_decay_logit[tr]).to(dtype=x_in.dtype).view(1, 1, -1)
        anchor = self.anchor_projs[tr](_fused_rms_norm(self.stem_norm, h_stem).to(dtype=x_in.dtype))
        x_anch = d_gate * x_in + (1.0 - d_gate) * anchor

        u_val = self.fb_u_projs[tr](_fused_rms_norm(self.prev_norms[tr], h_prev_tok).to(dtype=x_in.dtype))
        g_val = torch.sigmoid(self.fb_g_projs[tr](_fused_rms_norm(self.cur_norms[tr], x_anch).to(dtype=x_in.dtype)))
        u_gated = _fused_rms_norm(self.fb_out_norms[tr], u_val * g_val).to(dtype=x_in.dtype)

        x_rms = torch.sqrt(x_anch.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(dtype=x_anch.dtype)
        fb_gain = self.recurloop_fb_gain[tr].to(dtype=x_anch.dtype).view(1, 1, -1)
        x_out = x_anch + fb_gain * x_rms * u_gated

        stats: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            stats["recurloop_decay_mean"] = float(d_gate.detach().float().mean().item())
            stats["recurloop_fb_gain_abs"] = float(fb_gain.detach().float().abs().mean().item())
        return x_out, stats


class AdditiveCrossTokenBridge(nn.Module):
    """
    Purely Additive Low-Rank `<EOS>`-Masked Cross-Token Loop Bridge (`r9e`).
    Injects a gated low-rank (`dim -> rank -> dim`) horizontal shortcut from `h_{t-1}^{(r-1)}`
    into `x_{in,t}^{(r)}` at each `Loop r-1 -> Loop r` boundary without damping `x_in` or shrinking FFN width,
    and zeros `h_{t-1}` across `<EOS>` boundaries when `use_eos_doc_reset` or `use_hard_doc_mask` is enabled.
    """

    def __init__(self, config: DiffLoopConfig) -> None:
        super().__init__()
        self.dim = config.dim
        self.rank = config.xtoken_bridge_rank
        self.num_transitions = max(1, config.num_loops - 1)
        self.use_eos_mask = bool(config.use_eos_doc_reset or config.use_hard_doc_mask)
        self.eos_token_id = config.eos_token_id

        self.prev_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=config.norm_eps) for _ in range(self.num_transitions)]
        )
        self.cur_norms = nn.ModuleList(
            [nn.RMSNorm(config.dim, eps=config.norm_eps) for _ in range(self.num_transitions)]
        )
        self.prev_down = nn.ModuleList(
            [nn.Linear(config.dim, self.rank, bias=False) for _ in range(self.num_transitions)]
        )
        self.cur_gate = nn.ModuleList(
            [nn.Linear(config.dim, self.rank, bias=False) for _ in range(self.num_transitions)]
        )
        self.mid_norms = nn.ModuleList(
            [nn.RMSNorm(self.rank, eps=1e-4) for _ in range(self.num_transitions)]
        )
        self.up_projs = nn.ModuleList(
            [nn.Linear(self.rank, config.dim, bias=False) for _ in range(self.num_transitions)]
        )
        self.xtoken_gain = nn.Parameter(torch.full((self.num_transitions, config.dim), 0.05))
        self.xtoken_gain._no_muon = True  # type: ignore[attr-defined]

        for pd, cg, up in zip(self.prev_down, self.cur_gate, self.up_projs):
            nn.init.normal_(pd.weight, mean=0.0, std=config.init_std)
            nn.init.normal_(cg.weight, mean=0.0, std=config.init_std)
            nn.init.normal_(up.weight, mean=0.0, std=config.init_std)

    def apply_transition(
        self,
        x_in: torch.Tensor,
        h_prev_tok: torch.Tensor,
        token_ids: torch.Tensor,
        tr_idx: int = 0,
        collect_stats: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        tr = tr_idx % self.num_transitions
        if self.use_eos_mask:
            eos_mask = (token_ids == self.eos_token_id).unsqueeze(-1)
            h_prev_tok = h_prev_tok.masked_fill(eos_mask, 0.0)

        u = self.prev_down[tr](_fused_rms_norm(self.prev_norms[tr], h_prev_tok).to(dtype=x_in.dtype))
        g = torch.sigmoid(self.cur_gate[tr](_fused_rms_norm(self.cur_norms[tr], x_in).to(dtype=x_in.dtype)))
        gated = _fused_rms_norm(self.mid_norms[tr], u * g).to(dtype=x_in.dtype)
        delta = self.up_projs[tr](gated)
        gain = self.xtoken_gain[tr].to(dtype=x_in.dtype).view(1, 1, -1)
        x_out = x_in + gain * delta

        stats: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            stats["xtoken_gain_abs"] = float(gain.detach().float().abs().mean().item())
        return x_out, stats


class DiffLoopLM(nn.Module):
    def __init__(self, config: DiffLoopConfig) -> None:
        super().__init__()
        self.config = config
        # Tied token_embedding.weight intentionally stays in Muon (proven in Round 7 r7b where
        # moving it out of Muon collapsed res_stem_weight +0.0609 nats), while _no_hyperball=True
        # keeps its Frobenius norm unconstrained under true_hyperball.
        self.token_embedding = nn.Embedding(config.vocab_size, config.dim)
        self.token_embedding.weight._no_hyperball = True  # type: ignore[attr-defined]

        # TALA / TALA-MLA shared token-anchored base latent projection (computed once from initial token embeddings)
        if config.kv_mode in {"tala", "tala_mla"}:
            self.tala_base_proj: nn.Linear | None = nn.Linear(config.dim, config.tala_base_dim, bias=False)
            self.tala_base_norm: nn.RMSNorm | None = nn.RMSNorm(config.tala_base_dim, eps=config.norm_eps)
        else:
            self.tala_base_proj = None
            self.tala_base_norm = None

        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=max(config.context_length * 2, 4096),
            theta=config.rope_theta,
        )

        non_stem_canon = config.use_canon_conv and (config.canon_scope == "all")

        def _stem_use_engram(stem_idx: int) -> bool:
            if not config.use_engram:
                return False
            if config.engram_scope == "all_stem":
                return True
            if config.engram_scope == "second_stem":
                target_idx = 1 if config.begin_layers >= 2 else 0
                return stem_idx == target_idx
            return stem_idx == 0

        self.begin = nn.ModuleList(
            [
                DiffLoopBlock(
                    config,
                    layer_idx=i,
                    num_slots=1,
                    use_moe=False,
                    use_engram=_stem_use_engram(i),
                    allow_canon=config.use_canon_conv,
                    gmu_mode="none",
                )
                for i in range(config.begin_layers)
            ]
        )

        def _middle_gmu_mode(m_idx: int) -> str:
            if config.num_loops <= 1:
                return "none"
            if config.loop_mixer_mode == "latent_gmu":
                return "latent_gmu"
            if config.loop_mixer_mode == "interleaved_diff_lgmu":
                return "diff_lgmu" if (m_idx % 2 == 0) else "none"
            return "none"

        self.middle = nn.ModuleList(
            [
                DiffLoopBlock(
                    config,
                    layer_idx=config.begin_layers + i,
                    num_slots=config.num_loops,
                    use_moe=config.uses_middle_moe,
                    use_engram=False,
                    allow_canon=non_stem_canon,
                    gmu_mode=_middle_gmu_mode(i),
                )
                for i in range(config.middle_layers)
            ]
        )
        self.loop_embedding = nn.Parameter(torch.empty(config.num_loops, config.dim))
        self.loop_embedding._no_muon = True  # type: ignore[attr-defined]
        self.recurloop_bridge: RecurloopBridge | None = (
            RecurloopBridge(config) if (config.use_recurloop_bridge and config.num_loops > 1) else None
        )
        self.xtoken_bridge: AdditiveCrossTokenBridge | None = (
            AdditiveCrossTokenBridge(config) if (config.use_xtoken_bridge and config.num_loops > 1) else None
        )

        end_base = config.begin_layers + config.middle_layers * config.num_loops
        self.end = nn.ModuleList(
            [
                DiffLoopBlock(
                    config,
                    layer_idx=end_base + i,
                    num_slots=1,
                    use_moe=False,
                    use_engram=False,
                    allow_canon=non_stem_canon,
                    gmu_mode="none",
                )
                for i in range(config.end_layers)
            ]
        )

        if config.is_sublayer_delta_residual:
            self.num_read_sites = 2 * config.effective_depth + 1
            self.residuals: DepthResidualRouter | SublayerDeltaRouter | CumulativeRDDiffMHARRouter = (
                SublayerDeltaRouter(
                    config,
                    num_sublayer_sites=self.num_read_sites,
                    num_kv_sites=config.effective_depth,
                )
            )
        elif config.residual_mode == "rd_cum_diff_mhar":
            self.num_read_sites = config.effective_depth + 1
            self.residuals = CumulativeRDDiffMHARRouter(
                config,
                num_read_sites=self.num_read_sites,
                num_kv_sites=config.effective_depth,
            )
        else:
            if config.multi_exit_residuals:
                core_sites = config.begin_layers + config.middle_layers * config.num_loops
                tail_per_exit = config.end_layers + 1
                self.num_read_sites = core_sites + (config.num_loops + 1) * tail_per_exit
                rec_indices = list(range(core_sites))
                for r_loops in range(config.num_loops + 1):
                    base_state = config.begin_layers + config.middle_layers * r_loops
                    for t_offset in range(tail_per_exit):
                        rec_indices.append(base_state + t_offset)
                self.residuals = DepthResidualRouter(
                    config,
                    num_read_sites=self.num_read_sites,
                    site_recency_indices=rec_indices,
                )
            else:
                self.num_read_sites = config.effective_depth + 1
                self.residuals = DepthResidualRouter(config, num_read_sites=self.num_read_sites)

        self.final_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.lm_head.weight._no_hyperball = True  # type: ignore[attr-defined]

        if config.resolved_mtp_mode != "none":
            self.mtp_emb_norm: nn.RMSNorm | None = nn.RMSNorm(config.dim, eps=config.norm_eps)
            self.mtp_proj: nn.Linear | None = nn.Linear(2 * config.dim, config.dim, bias=False)
            self.mtp_out_norm: nn.RMSNorm | None = nn.RMSNorm(config.dim, eps=config.norm_eps)
        else:
            self.mtp_emb_norm = None
            self.mtp_proj = None
            self.mtp_out_norm = None

        self._last_aux_loss: torch.Tensor | None = None
        self._last_diagnostics: dict[str, float] = {}
        self._collect_diagnostics: bool = False
        self._blocks_compiled: bool = False
        self._capture_post_middle: bool = False
        self._last_post_middle_h: torch.Tensor | None = None
        self._ase_final_middle_delta: torch.Tensor | None = None
        self._register_load_state_dict_pre_hook(self._strip_orig_mod_load_hook)

        self.reset_parameters()
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _strip_orig_mod_load_hook(
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        *args: object,
    ) -> None:
        dirty = [k for k in state_dict if "_orig_mod." in k]
        for k in dirty:
            clean_k = k.replace("._orig_mod.", ".")
            if clean_k.startswith("_orig_mod."):
                clean_k = clean_k[len("_orig_mod."):]
            state_dict[clean_k] = state_dict.pop(k)

    def compile_blocks(self) -> bool:
        """
        Compiles every Transformer / DiffLoop block (`begin`, `middle`, `end`) in-place via `nn.Module.compile`
        and `DepthResidualRouter.make_key` into fused Inductor Triton kernels (`fox_attention` is wrapped with
        `@torch.compiler.disable` so Pre/Post-FoX norms, RoPE, TALA-MLA weight-norm, SubNorm+Gate, SwiGLU,
        and Diff-AttnRes all fuse without polluting `state_dict()` with `._orig_mod.` keys!).
        """
        if self._blocks_compiled or not hasattr(torch, "compile"):
            return self._blocks_compiled
        try:
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                cur_lim = int(getattr(torch._dynamo.config, "recompile_limit", 8))
                if cur_lim < 32:
                    torch._dynamo.config.recompile_limit = 32
            for grp in (self.begin, self.middle, self.end):
                for blk in grp:
                    if hasattr(blk, "compile"):
                        blk.compile(dynamic=False)
                    else:
                        blk.forward = torch.compile(blk.forward, dynamic=False)  # type: ignore[method-assign]
            if isinstance(self.residuals, DepthResidualRouter) and self.residuals.mode != "standard":
                self.residuals.make_key = torch.compile(self.residuals.make_key, dynamic=False)  # type: ignore[method-assign]
            if self.xtoken_bridge is not None:
                self.xtoken_bridge.apply_transition = torch.compile(  # type: ignore[method-assign]
                    self.xtoken_bridge.apply_transition, dynamic=False
                )
            if self.recurloop_bridge is not None:
                self.recurloop_bridge.apply_transition = torch.compile(  # type: ignore[method-assign]
                    self.recurloop_bridge.apply_transition, dynamic=False
                )
            self._tst_engram_retrieve_compiled = torch.compile(  # type: ignore[method-assign]
                self._tst_engram_retrieve_eager, dynamic=False
            )
            self._blocks_compiled = True
        except Exception:
            self._blocks_compiled = False
        return self._blocks_compiled

    def reset_parameters(self) -> None:
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=self.config.init_std)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=self.config.init_std)
        nn.init.normal_(self.loop_embedding, mean=0.0, std=1e-3)
        if self.tala_base_proj is not None:
            nn.init.normal_(self.tala_base_proj.weight, mean=0.0, std=self.config.init_std)
        if self.mtp_proj is not None:
            out_std = (
                self.config.init_std
                if self.config.decouple_out_scale
                else (self.config.init_std / math.sqrt(2.0 * max(1, self.config.effective_depth)))
            )
            nn.init.normal_(self.mtp_proj.weight, mean=0.0, std=out_std)

    def set_deferred_moe_bias_update(self, enabled: bool = True) -> None:
        for blk in self.middle:
            if isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                blk.ffn.router.defer_bias_update = bool(enabled)

    @torch.no_grad()
    def step_moe_router_biases(self, *, sync_ddp: bool = True) -> int:
        routers = [
            blk.ffn.router
            for blk in self.middle
            if isinstance(blk.ffn, SharedExpertTiedMoEFFN)
        ]
        if not routers:
            return 0
        counts_list = [r._pending_counts.to(dtype=torch.float32) for r in routers]
        stacked = torch.stack(counts_list, dim=0)
        if (
            sync_ddp
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
        for idx_r, r in enumerate(routers):
            r.apply_pending_bias_updates(stacked[idx_r])
        return len(routers)

    def _compute_token_mask(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        pad_id = int(self.config.pad_token_id)
        if pad_id < 0:
            return None
        return (input_ids != pad_id).contiguous()

    def _finalize_aux_loss(
        self,
        aux_losses: list[torch.Tensor],
        active_middle_loops: int,
        ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        if not aux_losses:
            return ref_tensor.new_zeros((), dtype=torch.float32)
        tot = torch.stack(aux_losses).sum()
        if self.config.uses_shared_expert_tied_moe:
            n_moe_mid = sum(1 for blk in self.middle if isinstance(blk.ffn, SharedExpertTiedMoEFFN))
            denom = max(1, n_moe_mid * max(1, int(active_middle_loops)))
            return tot / float(denom)
        return tot

    def _run_block(
        self,
        block: DiffLoopBlock,
        x_in: torch.Tensor,
        input_ids: torch.Tensor,
        slot_id: int,
        tala_base: torch.Tensor | None,
        cached_gmu_mem: torch.Tensor | None,
        use_ckpt: bool,
        kv_x_in: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        shared_mla_cache: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = None,
        prev_loop_xin: torch.Tensor | None = None,
        engram_retrieved: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, torch.Tensor, dict[str, float]]:
        # Keep `collect_stats` constant (`False`) when blocks are compiled during training so toggling
        # `_collect_diagnostics` on logging steps never triggers a Dynamo boolean-guard recompilation.
        collect_stats = False if (self._blocks_compiled and self.training) else ((not self.training) or self._collect_diagnostics)
        can_ckpt = use_ckpt and self.training and not self.config.use_loop_shared_mla
        if can_ckpt:
            moe_router = block.ffn.router if isinstance(block.ffn, SharedExpertTiedMoEFFN) else None
            pass_counter = [0]
            saved_router_bias: list[torch.Tensor | None] = [None]
            if kv_x_in is None:
                def _fn(h: torch.Tensor, eng_ret: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
                    is_recompute = pass_counter[0] > 0
                    pass_counter[0] += 1
                    bias_after_fwd: torch.Tensor | None = None
                    if moe_router is not None:
                        if not is_recompute:
                            saved_router_bias[0] = moe_router.router_bias.detach().clone()
                            moe_router._skip_bias_update = False
                        else:
                            bias_after_fwd = moe_router.router_bias.detach().clone()
                            assert saved_router_bias[0] is not None
                            with torch.no_grad():
                                moe_router.router_bias.copy_(saved_router_bias[0])
                            moe_router._skip_bias_update = True
                    try:
                        out, _, aux, _ = block(
                            h,
                            self.rope,
                            input_ids,
                            slot_id=slot_id,
                            tala_base=tala_base,
                            cached_gmu_mem=cached_gmu_mem,
                            kv_x=None,
                            collect_stats=False,
                            doc_ids=doc_ids,
                            shared_mla_cache=shared_mla_cache,
                            prev_loop_xin=prev_loop_xin,
                            engram_retrieved=eng_ret,
                            token_mask=token_mask,
                        )
                    finally:
                        if moe_router is not None:
                            moe_router._skip_bias_update = False
                            if is_recompute and bias_after_fwd is not None:
                                with torch.no_grad():
                                    moe_router.router_bias.copy_(bias_after_fwd)
                    return out, aux

                if engram_retrieved is not None:
                    out, aux = checkpoint(_fn, x_in, engram_retrieved, use_reentrant=False)
                else:
                    def _fn_noeng(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        return _fn(h, None)

                    out, aux = checkpoint(_fn_noeng, x_in, use_reentrant=False)
            else:
                def _fn_kv(h: torch.Tensor, hkv: torch.Tensor, eng_ret: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
                    is_recompute = pass_counter[0] > 0
                    pass_counter[0] += 1
                    bias_after_fwd: torch.Tensor | None = None
                    if moe_router is not None:
                        if not is_recompute:
                            saved_router_bias[0] = moe_router.router_bias.detach().clone()
                            moe_router._skip_bias_update = False
                        else:
                            bias_after_fwd = moe_router.router_bias.detach().clone()
                            assert saved_router_bias[0] is not None
                            with torch.no_grad():
                                moe_router.router_bias.copy_(saved_router_bias[0])
                            moe_router._skip_bias_update = True
                    try:
                        out, _, aux, _ = block(
                            h,
                            self.rope,
                            input_ids,
                            slot_id=slot_id,
                            tala_base=tala_base,
                            cached_gmu_mem=cached_gmu_mem,
                            kv_x=hkv,
                            collect_stats=False,
                            doc_ids=doc_ids,
                            shared_mla_cache=shared_mla_cache,
                            prev_loop_xin=prev_loop_xin,
                            engram_retrieved=eng_ret,
                            token_mask=token_mask,
                        )
                    finally:
                        if moe_router is not None:
                            moe_router._skip_bias_update = False
                            if is_recompute and bias_after_fwd is not None:
                                with torch.no_grad():
                                    moe_router.router_bias.copy_(bias_after_fwd)
                    return out, aux

                if engram_retrieved is not None:
                    out, aux = checkpoint(_fn_kv, x_in, kv_x_in, engram_retrieved, use_reentrant=False)
                else:
                    def _fn_kv_noeng(h: torch.Tensor, hkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                        return _fn_kv(h, hkv, None)

                    out, aux = checkpoint(_fn_kv_noeng, x_in, kv_x_in, use_reentrant=False)
            return out, cached_gmu_mem, aux, {}
        return block(
            x_in,
            self.rope,
            input_ids,
            slot_id=slot_id,
            tala_base=tala_base,
            cached_gmu_mem=cached_gmu_mem,
            kv_x=kv_x_in,
            collect_stats=collect_stats,
            doc_ids=doc_ids,
            shared_mla_cache=shared_mla_cache,
            prev_loop_xin=prev_loop_xin,
            engram_retrieved=engram_retrieved,
            token_mask=token_mask,
        )

    @staticmethod
    def compute_tst_bag_weights(
        bag_size: int,
        tst_decay: float,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes `(in_weights_l2, out_weights_l1)` in float32 on `device`:
          - `in_weights_l2[k]`: asymmetric causal-frontier weights `gamma^(s-1-k)` L2-normalized (`sum w^2 == 1`),
            preserving `Var(h0_tst) == Var(emb)` and `Engram` RMS across `s -> 1`.
          - `out_weights_l1[k]`: next-bag decay weights `gamma^k` L1-normalized (`sum u == 1`) for weighted MCE.
        """
        if bag_size <= 0:
            raise ValueError(f"bag_size must be positive, got {bag_size}")
        if not (0.0 <= tst_decay <= 1.0):
            raise ValueError(f"tst_decay must be in [0.0, 1.0], got {tst_decay}")
        if tst_decay == 0.0:
            in_raw = torch.zeros((bag_size,), device=device, dtype=torch.float32)
            in_raw[-1] = 1.0
            out_raw = torch.zeros((bag_size,), device=device, dtype=torch.float32)
            out_raw[0] = 1.0
        else:
            idx = torch.arange(bag_size, device=device, dtype=torch.float32)
            in_raw = torch.pow(float(tst_decay), float(bag_size - 1) - idx)
            out_raw = torch.pow(float(tst_decay), idx)
        in_l2 = in_raw / torch.linalg.vector_norm(in_raw).clamp_min(1e-12)
        out_l1 = out_raw / out_raw.sum().clamp_min(1e-12)
        return in_l2, out_l1

    @staticmethod
    def _tst_engram_retrieve_eager(
        engram: CausalEngram,
        raw_engram_ids: torch.Tensor,
        bsz: int,
        seq_len: int,
        bag_size: int,
        out_dtype: torch.dtype,
        target_device: torch.device,
        bag_weights_l2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raw_ret = engram.retrieve_embeddings(
            raw_engram_ids,
            out_dtype=torch.float32,
            target_device=target_device,
        ).view(bsz, seq_len, bag_size, engram.engram_dim)
        if bag_weights_l2 is not None:
            w_dev = bag_weights_l2.to(device=target_device, dtype=torch.float32)
            if w_dev.ndim == 3:
                w = w_dev.view(bsz, seq_len, bag_size, 1)
            else:
                w = w_dev.view(1, 1, bag_size, 1)
            pooled = (raw_ret * w).sum(dim=2)
        else:
            pooled = raw_ret.sum(dim=2) / math.sqrt(float(bag_size))
        return pooled.to(dtype=out_dtype)

    def _compute_tst_engram_retrieved(
        self,
        block: DiffLoopBlock,
        raw_engram_ids: torch.Tensor | None,
        bsz: int,
        seq_len: int,
        bag_size: int,
        out_dtype: torch.dtype,
        target_device: torch.device,
        bag_weights_l2: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if raw_engram_ids is None or block.engram is None:
            return None
        if (
            self._blocks_compiled
            and raw_engram_ids.device == block.engram.memory_table.weight.device
            and hasattr(self, "_tst_engram_retrieve_compiled")
        ):
            return self._tst_engram_retrieve_compiled(
                block.engram, raw_engram_ids, bsz, seq_len, bag_size, out_dtype, target_device, bag_weights_l2
            )
        return self._tst_engram_retrieve_eager(
            block.engram, raw_engram_ids, bsz, seq_len, bag_size, out_dtype, target_device, bag_weights_l2
        )

    def _forward_features_sublayer(
        self,
        input_ids: torch.Tensor,
        h0: torch.Tensor,
        tala_base: torch.Tensor | None,
        loops: int,
        doc_ids: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert isinstance(self.residuals, SublayerDeltaRouter)
        router = self.residuals
        # Keep `collect_stats` constant (`False`) when blocks are compiled during training so toggling
        # `_collect_diagnostics` on logging steps never triggers a Dynamo boolean-guard recompilation.
        collect_stats = False if (self._blocks_compiled and self.training) else ((not self.training) or self._collect_diagnostics)

        active_blocks = self.config.begin_layers + self.config.middle_layers * loops + self.config.end_layers
        ws = router.create_workspace(max_states=2 * active_blocks + 1, h0=h0)
        delta_bank = ws.v_list
        keys = ws.k_list
        aux_losses: list[torch.Tensor] = []
        agg_stats: dict[str, list[float]] = {}

        def _push_stats(d: dict[str, float]) -> None:
            if not collect_stats:
                return
            for k, v in d.items():
                agg_stats.setdefault(k, []).append(v)

        def _exec_block(
            block: DiffLoopBlock,
            block_idx: int,
            slot_id: int,
            loop_emb: torch.Tensor | None,
            cached_gmu_mem: torch.Tensor | None,
            use_ckpt: bool,
        ) -> torch.Tensor | None:
            attn_site = 2 * block_idx
            h_q, h_kv, qkv_stats = router.read_q_and_kv(
                delta_bank,
                keys,
                attn_site_idx=attn_site,
                kv_site_idx=block_idx,
                collect_stats=collect_stats,
                workspace=ws,
            )
            _push_stats(qkv_stats)
            if loop_emb is not None:
                h_q = h_q + loop_emb
                if h_kv is not None:
                    h_kv = h_kv + loop_emb

            if use_ckpt and self.training:
                if h_kv is None:
                    def _attn_fn(hq: torch.Tensor) -> torch.Tensor:
                        d_a, _, _ = block.forward_attn_delta(
                            hq,
                            self.rope,
                            input_ids,
                            slot_id=slot_id,
                            tala_base=tala_base,
                            cached_gmu_mem=cached_gmu_mem,
                            h_kv=None,
                            doc_ids=doc_ids,
                        )
                        return d_a

                    attn_delta = checkpoint(_attn_fn, h_q, use_reentrant=False)
                else:
                    def _attn_kv_fn(hq: torch.Tensor, hkv: torch.Tensor) -> torch.Tensor:
                        d_a, _, _ = block.forward_attn_delta(
                            hq,
                            self.rope,
                            input_ids,
                            slot_id=slot_id,
                            tala_base=tala_base,
                            cached_gmu_mem=cached_gmu_mem,
                            h_kv=hkv,
                            doc_ids=doc_ids,
                        )
                        return d_a

                    attn_delta = checkpoint(_attn_kv_fn, h_q, h_kv, use_reentrant=False)
                new_mem = cached_gmu_mem
            else:
                attn_delta, new_mem, a_stats = block.forward_attn_delta(
                    h_q,
                    self.rope,
                    input_ids,
                    slot_id=slot_id,
                    tala_base=tala_base,
                    cached_gmu_mem=cached_gmu_mem,
                    h_kv=h_kv,
                    doc_ids=doc_ids,
                )
                _push_stats(a_stats)

            ws.append(attn_delta, router.make_key(attn_delta))

            ffn_site = 2 * block_idx + 1
            h_ffn, f_r_stats = router.read(
                delta_bank,
                keys,
                site_idx=ffn_site,
                collect_stats=collect_stats,
                workspace=ws,
            )
            _push_stats(f_r_stats)

            if use_ckpt and self.training:
                def _ffn_fn(hf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    d_f, aux_f, _ = block.forward_ffn_delta(hf, slot_id=slot_id, token_mask=token_mask)
                    return d_f, aux_f

                ffn_delta, aux_loss = checkpoint(_ffn_fn, h_ffn, use_reentrant=False)
            else:
                ffn_delta, aux_loss, f_stats = block.forward_ffn_delta(h_ffn, slot_id=slot_id, token_mask=token_mask)
                _push_stats(f_stats)

            ws.append(ffn_delta, router.make_key(ffn_delta))
            aux_losses.append(aux_loss)
            return new_mem

        # 1. Stem (Begin)
        for b_idx, block in enumerate(self.begin):
            _exec_block(block, block_idx=b_idx, slot_id=0, loop_emb=None, cached_gmu_mem=None, use_ckpt=False)

        # 2. Recurrent Core (Middle x loops)
        gmu_mems: list[torch.Tensor | None] = [None] * len(self.middle)
        for loop_id in range(loops):
            loop_emb = self.loop_embedding[loop_id].to(dtype=h0.dtype).view(1, 1, -1)
            for m_idx, block in enumerate(self.middle):
                b_idx = self.config.begin_layers + loop_id * self.config.middle_layers + m_idx
                new_mem = _exec_block(
                    block,
                    block_idx=b_idx,
                    slot_id=loop_id,
                    loop_emb=(loop_emb if m_idx == 0 else None),
                    cached_gmu_mem=gmu_mems[m_idx],
                    use_ckpt=self.config.checkpoint_loops,
                )
                if loop_id == 0:
                    gmu_mems[m_idx] = new_mem
                if (loop_id == loops - 1) and (m_idx == len(self.middle) - 1):
                    if delta_bank:
                        if self._ase_final_middle_delta is not None:
                            d_ase = self._ase_final_middle_delta.to(dtype=delta_bank[-1].dtype, device=delta_bank[-1].device)
                            delta_bank[-1] = delta_bank[-1] + d_ase
                            keys[-1] = router.make_key(delta_bank[-1])
                        if self._capture_post_middle:
                            self._last_post_middle_h = delta_bank[-1].detach()

        # 3. Tail (End) — works identically even when active_loops < num_loops!
        end_block_base = self.config.begin_layers + self.config.middle_layers * self.config.num_loops
        for e_idx, block in enumerate(self.end):
            _exec_block(
                block,
                block_idx=end_block_base + e_idx,
                slot_id=0,
                loop_emb=None,
                cached_gmu_mem=None,
                use_ckpt=False,
            )

        # 4. Final Readout across the complete sublayer raw-delta bank
        final_h, final_r_stats = router.read(
            delta_bank,
            keys,
            site_idx=self.num_read_sites - 1,
            collect_stats=collect_stats,
            workspace=ws,
        )
        _push_stats(final_r_stats)

        self._last_aux_loss = self._finalize_aux_loss(aux_losses, loops, h0)
        if collect_stats and not torch.compiler.is_compiling():
            self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}

        return self.final_norm(final_h)

    def _forward_features_from_h0(
        self,
        input_ids: torch.Tensor,
        h0: torch.Tensor,
        active_loops: int | None = None,
        *,
        raw_engram_ids: torch.Tensor | None = None,
        bag_size: int = 1,
        bag_weights_l2: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loops = self.config.num_loops if active_loops is None else active_loops
        if not (0 <= loops <= self.config.num_loops):
            raise ValueError(f"active_loops must be in [0, {self.config.num_loops}]")

        if self.tala_base_proj is not None and self.tala_base_norm is not None:
            tala_base: torch.Tensor | None = _fused_rms_norm(self.tala_base_norm, self.tala_base_proj(h0)).to(dtype=h0.dtype)
        else:
            tala_base = None

        doc_ids: torch.Tensor | None = (
            torch.cumsum((input_ids == self.config.eos_token_id).to(torch.int32), dim=-1).contiguous()
            if self.config.use_hard_doc_mask
            else None
        )
        eff_tok_mask = self._compute_token_mask(input_ids)
        eff_tok_mask = token_mask if token_mask is not None else self._compute_token_mask(input_ids)

        if self.config.is_sublayer_delta_residual:
            return self._forward_features_sublayer(
                input_ids, h0, tala_base, loops, doc_ids=doc_ids, token_mask=eff_tok_mask
            )

        bsz, seq_len = input_ids.shape
        is_rd_cum = isinstance(self.residuals, CumulativeRDDiffMHARRouter)
        # Keep `collect_stats` constant (`False`) when blocks are compiled during training so toggling
        # `_collect_diagnostics` on logging steps never triggers a Dynamo boolean-guard recompilation.
        collect_stats = False if (self._blocks_compiled and self.training) else ((not self.training) or self._collect_diagnostics)
        active_blocks = self.config.begin_layers + self.config.middle_layers * loops + self.config.end_layers

        if is_rd_cum:
            assert isinstance(self.residuals, CumulativeRDDiffMHARRouter)
            cum_ws = self.residuals.create_workspace(max_states=active_blocks + 1, h0=h0)
            depth_ws = None
            bank = cum_ws.v_list
            keys = cum_ws.k_list
        else:
            assert isinstance(self.residuals, DepthResidualRouter)
            cum_ws = None
            depth_ws = self.residuals.create_workspace(max_states=active_blocks + 1, h0=h0)
            bank = depth_ws.v_list
            keys = depth_ws.k_list

        aux_losses: list[torch.Tensor] = []
        agg_stats: dict[str, list[float]] = {}
        site_idx = 0

        def _push_stats(d: dict[str, float]) -> None:
            for k, v in d.items():
                agg_stats.setdefault(k, []).append(v)

        def _read_block_inputs(s_idx: int) -> tuple[torch.Tensor, torch.Tensor | None]:
            if is_rd_cum:
                assert isinstance(self.residuals, CumulativeRDDiffMHARRouter)
                hq, hkv, r_s = self.residuals.read_block_q_and_kv(
                    bank, keys, site_idx=s_idx, collect_stats=collect_stats, workspace=cum_ws
                )
                _push_stats(r_s)
                return hq, hkv
            assert isinstance(self.residuals, DepthResidualRouter)
            hq, r_s = self.residuals.read(bank, keys, s_idx, collect_stats=collect_stats, workspace=depth_ws)
            _push_stats(r_s)
            return hq, None

        def _append_state(h_state: torch.Tensor) -> None:
            k_state = self.residuals.make_key(h_state)
            if cum_ws is not None:
                cum_ws.append(h_state, k_state)
            elif depth_ws is not None:
                depth_ws.append(h_state, k_state)
            else:
                bank.append(h_state)
                keys.append(k_state)

        # 1. Stem (Begin)
        for block in self.begin:
            x_in, kv_in = _read_block_inputs(site_idx)
            eng_ret = self._compute_tst_engram_retrieved(
                block,
                raw_engram_ids,
                bsz,
                seq_len,
                bag_size,
                out_dtype=h0.dtype,
                target_device=h0.device,
                bag_weights_l2=bag_weights_l2,
            )
            h_next, _, aux, b_stats = self._run_block(
                block,
                x_in,
                input_ids,
                slot_id=0,
                tala_base=tala_base,
                cached_gmu_mem=None,
                use_ckpt=self.config.checkpoint_loops,
                kv_x_in=kv_in,
                doc_ids=doc_ids,
                engram_retrieved=eng_ret,
            )
            _append_state(h_next)
            aux_losses.append(aux)
            _push_stats(b_stats)
            site_idx += 1

        # 2. Recurrent Core (Middle x loops)
        gmu_mems: list[torch.Tensor | None] = [None] * len(self.middle)
        shared_mla_caches: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = [None] * len(self.middle)
        prev_loop_xins: list[torch.Tensor | None] = [None] * len(self.middle)
        use_sh_mla = self.config.use_loop_shared_mla
        use_rfox = self.config.use_row_fox_temp
        for loop_id in range(loops):
            loop_emb = self.loop_embedding[loop_id].to(dtype=h0.dtype).view(1, 1, -1)
            for m_idx, block in enumerate(self.middle):
                x_in, kv_in = _read_block_inputs(site_idx)
                if m_idx == 0 and self.config.num_loops > 1:
                    x_in = x_in + loop_emb
                    if kv_in is not None:
                        kv_in = kv_in + loop_emb
                    if loop_id >= 1 and self.recurloop_bridge is not None:
                        h_stem = bank[self.config.begin_layers]
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, br_stats = self.recurloop_bridge.apply_transition(
                            x_in,
                            h_stem,
                            h_prev_tok,
                            tr_idx=loop_id - 1,
                            collect_stats=collect_stats,
                        )
                        _push_stats(br_stats)
                        if kv_in is not None:
                            kv_in, _ = self.recurloop_bridge.apply_transition(
                                kv_in,
                                h_stem,
                                h_prev_tok,
                                tr_idx=loop_id - 1,
                                collect_stats=False,
                            )
                    elif loop_id >= 1 and self.xtoken_bridge is not None:
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, xb_stats = self.xtoken_bridge.apply_transition(
                            x_in,
                            h_prev_tok,
                            input_ids,
                            tr_idx=loop_id - 1,
                            collect_stats=collect_stats,
                        )
                        _push_stats(xb_stats)
                        if kv_in is not None:
                            kv_in, _ = self.xtoken_bridge.apply_transition(
                                kv_in,
                                h_prev_tok,
                                input_ids,
                                tr_idx=loop_id - 1,
                                collect_stats=False,
                            )
                cur_xin_det = x_in.detach() if use_rfox else None
                h_next, new_mem, aux, b_stats = self._run_block(
                    block,
                    x_in,
                    input_ids,
                    slot_id=loop_id,
                    tala_base=tala_base,
                    cached_gmu_mem=(None if use_sh_mla else gmu_mems[m_idx]),
                    use_ckpt=self.config.checkpoint_loops,
                    kv_x_in=kv_in,
                    doc_ids=doc_ids,
                    shared_mla_cache=(shared_mla_caches[m_idx] if (use_sh_mla and loop_id >= 1) else None),
                    prev_loop_xin=(prev_loop_xins[m_idx] if (use_rfox and loop_id >= 1) else None),
                    token_mask=eff_tok_mask,
                )
                if loop_id == 0:
                    if use_sh_mla:
                        shared_mla_caches[m_idx] = new_mem
                    else:
                        gmu_mems[m_idx] = new_mem
                if use_rfox:
                    prev_loop_xins[m_idx] = cur_xin_det
                if (loop_id == loops - 1) and (m_idx == len(self.middle) - 1):
                    if self._ase_final_middle_delta is not None:
                        h_next = h_next + self._ase_final_middle_delta.to(dtype=h_next.dtype, device=h_next.device)
                    if self._capture_post_middle:
                        self._last_post_middle_h = h_next.detach()
                _append_state(h_next)
                aux_losses.append(aux)
                _push_stats(b_stats)
                site_idx += 1

        end_site_base = self.config.begin_layers + self.config.middle_layers * self.config.num_loops
        is_truncated = loops < self.config.num_loops
        tail_per_exit = self.config.end_layers + 1
        exit_tail_base = end_site_base + loops * tail_per_exit

        # 3. Tail (End)
        for e_idx, block in enumerate(self.end):
            if self.config.multi_exit_residuals:
                x_in, kv_in = _read_block_inputs(exit_tail_base + e_idx)
            elif is_truncated:
                x_in, kv_in = bank[-1], None
            else:
                x_in, kv_in = _read_block_inputs(end_site_base + e_idx)
            h_next, _, aux, b_stats = self._run_block(
                block,
                x_in,
                input_ids,
                slot_id=0,
                tala_base=tala_base,
                cached_gmu_mem=None,
                use_ckpt=self.config.checkpoint_loops,
                kv_x_in=kv_in,
                doc_ids=doc_ids,
            )
            _append_state(h_next)
            aux_losses.append(aux)
            _push_stats(b_stats)

        # 4. Final Readout
        if self.config.multi_exit_residuals:
            assert isinstance(self.residuals, DepthResidualRouter)
            final_h, r_stats = self.residuals.read(
                bank, keys, exit_tail_base + self.config.end_layers, collect_stats=collect_stats, workspace=depth_ws
            )
            _push_stats(r_stats)
        elif is_truncated:
            final_h = bank[-1]
        elif is_rd_cum:
            assert isinstance(self.residuals, CumulativeRDDiffMHARRouter)
            final_h, r_stats = self.residuals.read(
                bank,
                keys,
                self.num_read_sites - 1,
                collect_stats=collect_stats,
                workspace=cum_ws,
            )
            _push_stats(r_stats)
        else:
            assert isinstance(self.residuals, DepthResidualRouter)
            final_h, r_stats = self.residuals.read(
                bank, keys, self.num_read_sites - 1, collect_stats=collect_stats, workspace=depth_ws
            )
            _push_stats(r_stats)

        self._last_aux_loss = self._finalize_aux_loss(aux_losses, loops, h0)
        if not torch.compiler.is_compiling():
            self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}

        return _fused_rms_norm(self.final_norm, final_h)

    def forward_features(
        self,
        input_ids: torch.Tensor,
        active_loops: int | None = None,
    ) -> torch.Tensor:
        h0 = self.token_embedding(input_ids)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))
        return self._forward_features_from_h0(input_ids, h0, active_loops=active_loops)

    def forward_multi_exit_features(
        self,
        input_ids: torch.Tensor,
        *,
        exits: tuple[int, ...] = (1, 2, 3),
        detach_r1_trunk: bool = True,
    ) -> dict[int, torch.Tensor]:
        """
        Single-pass `Stem + Middle x max(exits)` feature extraction returning normalized final features
        `{r: final_normed_h}` for the requested loop exits `r in exits`. When `detach_r1_trunk=True`, exit `r == 1`
        branches from a detached core trunk prefix (`Begin`/`Middle` receive zero gradient from `R=1`).
        """
        if self.config.num_loops <= 1 or not self.config.multi_exit_residuals:
            f = self.forward_features(input_ids)
            return {int(r): f for r in exits}
        assert isinstance(self.residuals, DepthResidualRouter)

        req_exits = tuple(sorted({max(1, min(int(r), self.config.num_loops)) for r in exits}))
        active_core_loops = max(req_exits)

        h0 = self.token_embedding(input_ids)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))
        if self.tala_base_proj is not None and self.tala_base_norm is not None:
            tala_base: torch.Tensor | None = _fused_rms_norm(self.tala_base_norm, self.tala_base_proj(h0)).to(dtype=h0.dtype)
        else:
            tala_base = None

        doc_ids: torch.Tensor | None = (
            torch.cumsum((input_ids == self.config.eos_token_id).to(torch.int32), dim=-1).contiguous()
            if self.config.use_hard_doc_mask
            else None
        )
        eff_tok_mask = self._compute_token_mask(input_ids)
        eff_tok_mask = self._compute_token_mask(input_ids)
        collect_stats = (
            False
            if (self._blocks_compiled and self.training)
            else ((not self.training) or self._collect_diagnostics)
        )
        max_core_plus_tail = (
            1
            + self.config.begin_layers
            + self.config.middle_layers * active_core_loops
            + self.config.end_layers
        )
        core_ws = self.residuals.create_workspace(max_states=max_core_plus_tail, h0=h0)
        bank = core_ws.v_list
        keys = core_ws.k_list
        aux_losses: list[torch.Tensor] = []
        agg_stats: dict[str, list[float]] = {}
        site_idx = 0

        def _push_stats(d: dict[str, float]) -> None:
            for k, v in d.items():
                agg_stats.setdefault(k, []).append(v)

        for block in self.begin:
            x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
            _push_stats(r_s)
            h_next, _, aux, b_stats = self._run_block(
                block, x_in, input_ids, slot_id=0, tala_base=tala_base, cached_gmu_mem=None, use_ckpt=self.config.checkpoint_loops, doc_ids=doc_ids
            )
            core_ws.append(h_next, self.residuals.make_key(h_next))
            aux_losses.append(aux)
            _push_stats(b_stats)
            site_idx += 1

        gmu_mems: list[torch.Tensor | None] = [None] * len(self.middle)
        shared_mla_caches: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = [None] * len(self.middle)
        prev_loop_xins: list[torch.Tensor | None] = [None] * len(self.middle)
        use_sh_mla = self.config.use_loop_shared_mla
        use_rfox = self.config.use_row_fox_temp
        prefix_lengths: dict[int, int] = {}

        for loop_id in range(active_core_loops):
            loop_emb = self.loop_embedding[loop_id].to(dtype=h0.dtype).view(1, 1, -1)
            for m_idx, block in enumerate(self.middle):
                x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
                _push_stats(r_s)
                if m_idx == 0 and self.config.num_loops > 1:
                    x_in = x_in + loop_emb
                    if loop_id >= 1 and self.recurloop_bridge is not None:
                        h_stem = bank[self.config.begin_layers]
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, br_stats = self.recurloop_bridge.apply_transition(
                            x_in, h_stem, h_prev_tok, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(br_stats)
                    elif loop_id >= 1 and self.xtoken_bridge is not None:
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, xb_stats = self.xtoken_bridge.apply_transition(
                            x_in, h_prev_tok, input_ids, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(xb_stats)
                cur_xin_det = x_in.detach() if use_rfox else None
                h_next, new_mem, aux, b_stats = self._run_block(
                    block,
                    x_in,
                    input_ids,
                    slot_id=loop_id,
                    tala_base=tala_base,
                    cached_gmu_mem=(None if use_sh_mla else gmu_mems[m_idx]),
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                    shared_mla_cache=(shared_mla_caches[m_idx] if (use_sh_mla and loop_id >= 1) else None),
                    prev_loop_xin=(prev_loop_xins[m_idx] if (use_rfox and loop_id >= 1) else None),
                    token_mask=eff_tok_mask,
                )
                if loop_id == 0:
                    if use_sh_mla:
                        shared_mla_caches[m_idx] = new_mem
                    else:
                        gmu_mems[m_idx] = new_mem
                if use_rfox:
                    prev_loop_xins[m_idx] = cur_xin_det
                core_ws.append(h_next, self.residuals.make_key(h_next))
                aux_losses.append(aux)
                _push_stats(b_stats)
                site_idx += 1
            prefix_lengths[loop_id + 1] = len(core_ws)

        end_site_base = self.config.begin_layers + self.config.middle_layers * self.config.num_loops
        tail_per_exit = self.config.end_layers + 1
        out_feats: dict[int, torch.Tensor] = {}

        for r_val in req_exits:
            detach_prefix = bool(detach_r1_trunk and r_val == 1)
            record_stats = r_val == req_exits[-1]
            tail_ws = core_ws.branch_from_prefix(
                prefix_len=prefix_lengths[r_val],
                extra_states=self.config.end_layers,
                detach_prefix=detach_prefix,
            )
            cur_bank = tail_ws.v_list
            cur_keys = tail_ws.k_list
            tb_in = tala_base.detach() if (detach_prefix and tala_base is not None) else tala_base
            exit_base = end_site_base + r_val * tail_per_exit
            for e_idx, block in enumerate(self.end):
                x_e, r_s = self.residuals.read(
                    cur_bank,
                    cur_keys,
                    exit_base + e_idx,
                    collect_stats=(collect_stats and record_stats),
                    workspace=tail_ws,
                )
                if record_stats:
                    _push_stats(r_s)
                h_e, _, aux_e, b_s = self._run_block(
                    block,
                    x_e,
                    input_ids,
                    slot_id=0,
                    tala_base=tb_in,
                    cached_gmu_mem=None,
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                )
                tail_ws.append(h_e, self.residuals.make_key(h_e))
                if record_stats:
                    aux_losses.append(aux_e)
                    _push_stats(b_s)
            final_h_r, final_s = self.residuals.read(
                cur_bank,
                cur_keys,
                exit_base + self.config.end_layers,
                collect_stats=(collect_stats and record_stats),
                workspace=tail_ws,
            )
            if record_stats:
                _push_stats(final_s)
            out_feats[r_val] = _fused_rms_norm(self.final_norm, final_h_r)

        self._last_aux_loss = self._finalize_aux_loss(aux_losses, active_core_loops, h0)
        if not torch.compiler.is_compiling():
            self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}
        return out_feats

    def forward(self, input_ids: torch.Tensor, active_loops: int | None = None) -> torch.Tensor:
        return self.lm_head(self.forward_features(input_ids, active_loops=active_loops))

    def compute_mtp_hidden(self, final_normed_h: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        assert self.mtp_proj is not None and self.mtp_emb_norm is not None and self.mtp_out_norm is not None
        h_t = final_normed_h[:, :-1, :]
        safe_next_ids = target_ids[:, :-1].clamp_min(0)
        emb_next = self.token_embedding(safe_next_ids).to(dtype=h_t.dtype)
        e_next = _fused_rms_norm(self.mtp_emb_norm, emb_next).to(dtype=h_t.dtype)
        return _fused_rms_norm(self.mtp_out_norm, h_t + self.mtp_proj(torch.cat([h_t, e_next], dim=-1)))

    def _prepare_mtp_inputs(
        self,
        final_normed_h: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        mtp_weight_override: float | None = None,
        ntp_loss_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mode = self.config.resolved_mtp_mode
        eff_mtp_w = float(self.config.loop_mtp_weight if mtp_weight_override is None else mtp_weight_override)
        eff_ntp_scale = max(1e-8, float(ntp_loss_scale))

        h_mtp = self.compute_mtp_hidden(final_normed_h, target_ids)
        valid_ntp = target_ids != -100
        n_ntp_t = valid_ntp.sum().clamp_min(1).to(dtype=torch.float32)
        invalid_mtp = (~valid_ntp[:, :-1]) | (~valid_ntp[:, 1:])
        if self.config.use_eos_doc_reset or self.config.use_hard_doc_mask:
            invalid_mtp = invalid_mtp | (target_ids[:, :-1] == self.config.eos_token_id)

        mtp_targets = target_ids[:, 1:].masked_fill(invalid_mtp, -100)
        n_mtp_t = (~invalid_mtp).sum().clamp_min(1).to(dtype=torch.float32)

        if mode == "soft":
            coupled_ratio = eff_mtp_w / eff_ntp_scale
            valid_f = (~invalid_mtp).unsqueeze(-1).to(dtype=h_mtp.dtype)
            kl_scale = (coupled_ratio * (n_ntp_t / n_mtp_t)).to(dtype=h_mtp.dtype)
            coupled_tail = final_normed_h[:, 1:, :] + kl_scale * ((h_mtp.detach() - h_mtp) * valid_f)
            ntp_feat = torch.cat([final_normed_h[:, :1, :], coupled_tail], dim=1)
        else:
            ntp_feat = final_normed_h

        return h_mtp, mtp_targets, ntp_feat

    def forward_ntp_and_mtp_losses(
        self,
        final_normed_h: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        mtp_weight_override: float | None = None,
        ntp_loss_scale: float = 1.0,
        w_gemm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes `(ce_loss, mtp_loss)` for Hard-MTP or Soft-MTP (Teoh et al., arXiv:2610.38331),
        with memory-fused BF16 Tensor-Core chunked linear cross-entropy (`use_chunked_ce=True`),
        `<EOS>` cross-document MTP boundary masking (`eos_token_id`, strictly distinct from chat `<|im_end|>`),
        and sync-free `ignore_index=-100` masking for Assistant-Masked Chat SFT.
        """
        mode = self.config.resolved_mtp_mode
        use_chunked = self.config.use_chunked_ce
        chunk_sz = self.config.ce_chunk_tokens
        gemm_dtype = _resolve_linear_gemm_dtype(final_normed_h, self.lm_head.weight)
        w_g = _resolve_w_gemm(self.lm_head.weight, gemm_dtype, w_gemm) if use_chunked else None

        if mode == "none" or final_normed_h.shape[1] < 2 or self.mtp_proj is None:
            if use_chunked:
                ce = chunked_linear_ce(
                    final_normed_h,
                    self.lm_head.weight,
                    target_ids,
                    chunk_size=chunk_sz,
                    ignore_index=-100,
                    w_gemm=w_g,
                    cce_filter_eps=self.config.cce_filter_eps,
                )
            else:
                logits = self.lm_head(final_normed_h)
                ce = F.cross_entropy(
                    logits.float().reshape(-1, self.config.vocab_size),
                    target_ids.reshape(-1),
                    ignore_index=-100,
                )
            return ce, ce.new_zeros((), dtype=torch.float32)

        h_mtp, mtp_targets, ntp_feat = self._prepare_mtp_inputs(
            final_normed_h,
            target_ids,
            mtp_weight_override=mtp_weight_override,
            ntp_loss_scale=ntp_loss_scale,
        )

        if use_chunked or mode == "soft":
            ck_eff = chunk_sz if use_chunked else max(1, final_normed_h.shape[0] * final_normed_h.shape[1])
            return _ChunkedLinearDualCEFn.apply(
                ntp_feat.reshape(-1, self.config.dim),
                target_ids.reshape(-1),
                h_mtp.reshape(-1, self.config.dim),
                mtp_targets.reshape(-1),
                self.lm_head.weight,
                w_g,
                ck_eff,
                -100,
                self.config.cce_filter_eps,
                False,
                (mode == "soft"),
                int(final_normed_h.shape[1]),
            )

        mtp_logits = self.lm_head(h_mtp)
        n_mtp_t = (mtp_targets != -100).sum().clamp_min(1).to(dtype=torch.float32)
        mtp_sum = F.cross_entropy(
            mtp_logits.float().reshape(-1, self.config.vocab_size),
            mtp_targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        mtp_loss = mtp_sum / n_mtp_t
        logits = self.lm_head(ntp_feat)
        ce_loss = F.cross_entropy(
            logits.float().reshape(-1, self.config.vocab_size),
            target_ids.reshape(-1),
            ignore_index=-100,
        )
        return ce_loss, mtp_loss

    def forward_varloop_distill_losses(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        r1_kl_weight: float = 0.15,
        r2_ce_weight: float = 0.25,
        r2_kl_weight: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Single-Pass KL-Self-Distilled Variable-Loop Training (`r9d`):
          - Runs `Stem` + `Middle x 3` ONCE so 100% of tokens train all 3 recurrent slots.
          - Evaluates calibrated `multi_exit_residuals` tails at `R=3` (full teacher), `R=2` (iso-FLOP student),
            and `R=1` (fast exit with detached core prefix so Loop-0 states are protected from premature collapse).
          - Uses memory-fused `_ChunkedLinearKLCEFn` so `[N, V]` logits are never materialized across the 3 exits.
        """
        if self.config.is_sublayer_delta_residual or not self.config.multi_exit_residuals:
            raise ValueError("forward_varloop_distill_losses requires cumulative residual_mode with multi_exit_residuals=True")
        if self.config.num_loops < 3:
            raise ValueError(f"forward_varloop_distill_losses expects num_loops >= 3, got {self.config.num_loops}")
        assert isinstance(self.residuals, DepthResidualRouter)

        h0 = self.token_embedding(input_ids)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))

        if self.tala_base_proj is not None and self.tala_base_norm is not None:
            tala_base: torch.Tensor | None = _fused_rms_norm(self.tala_base_norm, self.tala_base_proj(h0)).to(dtype=h0.dtype)
        else:
            tala_base = None

        doc_ids: torch.Tensor | None = (
            torch.cumsum((input_ids == self.config.eos_token_id).to(torch.int32), dim=-1).contiguous()
            if self.config.use_hard_doc_mask
            else None
        )
        eff_tok_mask = self._compute_token_mask(input_ids)

        # Keep `collect_stats` constant (`False`) when blocks are compiled during training so toggling
        # `_collect_diagnostics` on logging steps never triggers a Dynamo boolean-guard recompilation.
        collect_stats = False if (self._blocks_compiled and self.training) else ((not self.training) or self._collect_diagnostics)
        max_core_plus_tail = (
            1
            + self.config.begin_layers
            + self.config.middle_layers * self.config.num_loops
            + self.config.end_layers
        )
        core_ws = self.residuals.create_workspace(max_states=max_core_plus_tail, h0=h0)
        bank = core_ws.v_list
        keys = core_ws.k_list
        aux_losses: list[torch.Tensor] = []
        agg_stats: dict[str, list[float]] = {}
        site_idx = 0

        def _push_stats(d: dict[str, float]) -> None:
            for k, v in d.items():
                agg_stats.setdefault(k, []).append(v)

        # 1. Stem (Begin)
        for block in self.begin:
            x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
            _push_stats(r_s)
            h_next, _, aux, b_stats = self._run_block(
                block,
                x_in,
                input_ids,
                slot_id=0,
                tala_base=tala_base,
                cached_gmu_mem=None,
                use_ckpt=self.config.checkpoint_loops,
                doc_ids=doc_ids,
            )
            core_ws.append(h_next, self.residuals.make_key(h_next))
            aux_losses.append(aux)
            _push_stats(b_stats)
            site_idx += 1

        # 2. Recurrent Core (Middle x num_loops) — single pass!
        gmu_mems: list[torch.Tensor | None] = [None] * len(self.middle)
        shared_mla_caches: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = [None] * len(self.middle)
        prev_loop_xins: list[torch.Tensor | None] = [None] * len(self.middle)
        use_sh_mla = self.config.use_loop_shared_mla
        use_rfox = self.config.use_row_fox_temp
        prefix_lengths: dict[int, int] = {}

        for loop_id in range(self.config.num_loops):
            loop_emb = self.loop_embedding[loop_id].to(dtype=h0.dtype).view(1, 1, -1)
            for m_idx, block in enumerate(self.middle):
                x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
                _push_stats(r_s)
                if m_idx == 0 and self.config.num_loops > 1:
                    x_in = x_in + loop_emb
                    if loop_id >= 1 and self.recurloop_bridge is not None:
                        h_stem = bank[self.config.begin_layers]
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, br_stats = self.recurloop_bridge.apply_transition(
                            x_in, h_stem, h_prev_tok, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(br_stats)
                    elif loop_id >= 1 and self.xtoken_bridge is not None:
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, xb_stats = self.xtoken_bridge.apply_transition(
                            x_in, h_prev_tok, input_ids, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(xb_stats)
                cur_xin_det = x_in.detach() if use_rfox else None
                h_next, new_mem, aux, b_stats = self._run_block(
                    block,
                    x_in,
                    input_ids,
                    slot_id=loop_id,
                    tala_base=tala_base,
                    cached_gmu_mem=(None if use_sh_mla else gmu_mems[m_idx]),
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                    shared_mla_cache=(shared_mla_caches[m_idx] if (use_sh_mla and loop_id >= 1) else None),
                    prev_loop_xin=(prev_loop_xins[m_idx] if (use_rfox and loop_id >= 1) else None),
                    token_mask=eff_tok_mask,
                )
                if loop_id == 0:
                    if use_sh_mla:
                        shared_mla_caches[m_idx] = new_mem
                    else:
                        gmu_mems[m_idx] = new_mem
                if use_rfox:
                    prev_loop_xins[m_idx] = cur_xin_det
                core_ws.append(h_next, self.residuals.make_key(h_next))
                aux_losses.append(aux)
                _push_stats(b_stats)
                site_idx += 1
            prefix_lengths[loop_id + 1] = len(core_ws)

        end_site_base = self.config.begin_layers + self.config.middle_layers * self.config.num_loops
        tail_per_exit = self.config.end_layers + 1

        def _run_tail_from_prefix(
            p_len: int,
            loops_r: int,
            detach_prefix: bool,
            record_stats: bool,
        ) -> torch.Tensor:
            assert isinstance(self.residuals, DepthResidualRouter)
            tail_ws = core_ws.branch_from_prefix(
                prefix_len=p_len,
                extra_states=self.config.end_layers,
                detach_prefix=detach_prefix,
            )
            cur_bank = tail_ws.v_list
            cur_keys = tail_ws.k_list
            tb_in = (tala_base.detach() if (detach_prefix and tala_base is not None) else tala_base)
            exit_base = end_site_base + loops_r * tail_per_exit

            for e_idx, block in enumerate(self.end):
                x_e, r_s = self.residuals.read(
                    cur_bank, cur_keys, exit_base + e_idx, collect_stats=(collect_stats and record_stats), workspace=tail_ws
                )
                if record_stats:
                    _push_stats(r_s)
                h_e, _, aux_e, b_s = self._run_block(
                    block,
                    x_e,
                    input_ids,
                    slot_id=0,
                    tala_base=tb_in,
                    cached_gmu_mem=None,
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                )
                tail_ws.append(h_e, self.residuals.make_key(h_e))
                if record_stats:
                    aux_losses.append(aux_e)
                    _push_stats(b_s)

            final_h_r, final_s = self.residuals.read(
                cur_bank,
                cur_keys,
                exit_base + self.config.end_layers,
                collect_stats=(collect_stats and record_stats),
                workspace=tail_ws,
            )
            if record_stats:
                _push_stats(final_s)
            return _fused_rms_norm(self.final_norm, final_h_r)

        r_full = self.config.num_loops
        feat_full = _run_tail_from_prefix(prefix_lengths[r_full], loops_r=r_full, detach_prefix=False, record_stats=True)
        feat_r2 = _run_tail_from_prefix(prefix_lengths[2], loops_r=2, detach_prefix=False, record_stats=False)
        feat_r1 = _run_tail_from_prefix(prefix_lengths[1], loops_r=1, detach_prefix=True, record_stats=False)

        self._last_aux_loss = self._finalize_aux_loss(aux_losses, r_full, h0)
        if not torch.compiler.is_compiling():
            self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}

        ce_full, mtp_full = self.forward_ntp_and_mtp_losses(feat_full, target_ids)
        flat_teacher = feat_full.detach().reshape(-1, self.config.dim)
        flat_targets = target_ids.reshape(-1)
        chunk_sz = self.config.ce_chunk_tokens

        ce_r2, kl_r2 = _ChunkedLinearKLCEFn.apply(
            flat_teacher,
            feat_r2.reshape(-1, self.config.dim),
            self.lm_head.weight,
            flat_targets,
            r2_ce_weight > 0.0,
            chunk_sz,
        )
        _, kl_r1 = _ChunkedLinearKLCEFn.apply(
            flat_teacher,
            feat_r1.reshape(-1, self.config.dim),
            self.lm_head.weight,
            flat_targets,
            False,
            chunk_sz,
        )

        main_loss = ce_full + r2_ce_weight * ce_r2 + r2_kl_weight * kl_r2 + r1_kl_weight * kl_r1
        metrics: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            metrics = {
                "ce_full": float(ce_full.detach().item()),
                "ce_r2": float(ce_r2.detach().item()),
                "kl_r2": float(kl_r2.detach().item()),
                "kl_r1": float(kl_r1.detach().item()),
            }
        return main_loss, mtp_full, metrics

    @torch.no_grad()
    def warm_clone_loop_slot(
        self,
        src_slot: int = 1,
        dst_slot: int = 2,
        *,
        clone_r1_exit: bool = True,
    ) -> list[tuple[nn.Parameter, int | list[int] | None]]:
        """
        Warm-clones all per-slot parameters of `src_slot` into `dst_slot` across `loop_embedding`,
        `middle` blocks (norms, output scales, TALA-MLA stage/RoPE projections, gate/lambda/forget slot biases,
        FFN/MoE slot modules), loop-transition bridges, and `DepthResidualRouter` core & multi-exit read sites.

        Returns `(param, row_selector)` tuples (`None` for standalone destination tensors, `int` or `list[int]`
        for sliced multi-slot tensors) so the optimizer can clear momentum buffers ONLY for newly cloned entries.
        """
        n_loops = self.config.num_loops
        if not (0 <= src_slot < n_loops and 0 <= dst_slot < n_loops) or src_slot == dst_slot:
            raise ValueError(f"Invalid warm_clone_loop_slot({src_slot} -> {dst_slot}) for num_loops={n_loops}")

        cloned: list[tuple[nn.Parameter, int | list[int] | None]] = []

        def _copy_module(src_mod: nn.Module, dst_mod: nn.Module) -> None:
            dst_mod.load_state_dict(src_mod.state_dict())
            for p in dst_mod.parameters():
                cloned.append((p, None))

        self.loop_embedding[dst_slot].copy_(self.loop_embedding[src_slot])
        cloned.append((self.loop_embedding, dst_slot))

        for blk in self.middle:
            _copy_module(blk.attn_norms[src_slot], blk.attn_norms[dst_slot])
            _copy_module(blk.ffn_norms[src_slot], blk.ffn_norms[dst_slot])
            blk.attn_out_scale[dst_slot].copy_(blk.attn_out_scale[src_slot])
            cloned.append((blk.attn_out_scale, dst_slot))
            blk.ffn_out_scale[dst_slot].copy_(blk.ffn_out_scale[src_slot])
            cloned.append((blk.ffn_out_scale, dst_slot))

            if isinstance(blk.ffn, DenseFFN):
                if blk.ffn.sub_norms is not None:
                    _copy_module(blk.ffn.sub_norms[src_slot], blk.ffn.sub_norms[dst_slot])
            elif isinstance(blk.ffn, PerLoopRouterMoE):
                _copy_module(blk.ffn.routers[src_slot], blk.ffn.routers[dst_slot])
                blk.ffn.router_bias[dst_slot].copy_(blk.ffn.router_bias[src_slot])
                if blk.ffn.sub_norms is not None:
                    _copy_module(blk.ffn.sub_norms[src_slot], blk.ffn.sub_norms[dst_slot])
            elif isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                rtr = blk.ffn.router
                if rtr.share_slot0_during_warmup and not rtr._routers_cloned:
                    cloned.extend(blk.ffn.warm_clone_loop0_routers(src_slot=0))
                else:
                    _copy_module(rtr.routers[src_slot], rtr.routers[dst_slot])
                    rtr.router_bias[dst_slot].copy_(rtr.router_bias[src_slot])
                    rtr._routers_cloned = True
                    rtr.share_slot0_during_warmup = False

            attn = blk.attn
            for mlist in (
                attn.tala_stage_projs,
                attn.tala_stage_norms,
                attn.k_pe_projs,
                attn.k_pe_norms,
                attn.tala_base_kv_slots,
                attn.tala_stage_kv_slots,
            ):
                if mlist is not None and src_slot < len(mlist) and dst_slot < len(mlist):
                    _copy_module(mlist[src_slot], mlist[dst_slot])
            for bias_p in (attn.out_gate_slot_bias, attn.lambda_slot_bias, attn.forget_slot_bias):
                if bias_p is not None and src_slot < bias_p.shape[0] and dst_slot < bias_p.shape[0]:
                    bias_p[dst_slot].copy_(bias_p[src_slot])
                    cloned.append((bias_p, dst_slot))
            if attn.tala_mla_kv_gain is not None and attn.tala_mla_kv_gain.ndim == 2:
                if src_slot < attn.tala_mla_kv_gain.shape[0] and dst_slot < attn.tala_mla_kv_gain.shape[0]:
                    attn.tala_mla_kv_gain[dst_slot].copy_(attn.tala_mla_kv_gain[src_slot])
                    cloned.append((attn.tala_mla_kv_gain, dst_slot))
            if attn.canon_qk is not None and dst_slot < attn.canon_qk.num_slots:
                attn.canon_qk.conv_weight[dst_slot].copy_(attn.canon_qk.conv_weight[src_slot])
                cloned.append((attn.canon_qk.conv_weight, dst_slot))
                attn.canon_qk.gate[dst_slot].copy_(attn.canon_qk.gate[src_slot])
                cloned.append((attn.canon_qk.gate, dst_slot))
            if attn.row_fox_bias is not None and attn.row_fox_weight is not None and src_slot >= 1 and dst_slot >= 1:
                rf_s, rf_d = src_slot - 1, dst_slot - 1
                if rf_s < attn.row_fox_bias.shape[0] and rf_d < attn.row_fox_bias.shape[0]:
                    attn.row_fox_bias[rf_d].copy_(attn.row_fox_bias[rf_s])
                    cloned.append((attn.row_fox_bias, rf_d))
                    attn.row_fox_weight[rf_d].copy_(attn.row_fox_weight[rf_s])
                    cloned.append((attn.row_fox_weight, rf_d))

            if attn.latent_gmu is not None and src_slot >= 1 and dst_slot >= 1:
                r_src, r_dst = src_slot - 1, dst_slot - 1
                gmu = attn.latent_gmu
                if r_src < gmu.num_reused_loops and r_dst < gmu.num_reused_loops:
                    _copy_module(gmu.gate_projs[r_src], gmu.gate_projs[r_dst])
                    _copy_module(gmu.up_projs[r_src], gmu.up_projs[r_dst])
                    if hasattr(gmu, "latent_canons"):
                        _copy_module(gmu.latent_canons[r_src], gmu.latent_canons[r_dst])  # type: ignore[index]
                    if hasattr(gmu, "sub_norms"):
                        _copy_module(gmu.sub_norms[r_src], gmu.sub_norms[r_dst])  # type: ignore[index]
                    if hasattr(gmu, "gmu_lambda_logit"):
                        lam_g: nn.Parameter = gmu.gmu_lambda_logit  # type: ignore[assignment]
                        lam_g[r_dst].copy_(lam_g[r_src])
                        cloned.append((lam_g, r_dst))

        if src_slot >= 1 and dst_slot >= 1:
            tr_s, tr_d = src_slot - 1, dst_slot - 1
            if self.xtoken_bridge is not None and tr_d < self.xtoken_bridge.num_transitions:
                xb = self.xtoken_bridge
                for ml in (xb.prev_norms, xb.cur_norms, xb.mid_norms, xb.prev_down, xb.cur_gate, xb.up_projs):
                    _copy_module(ml[tr_s], ml[tr_d])
                xb.xtoken_gain[tr_d].copy_(xb.xtoken_gain[tr_s])
                cloned.append((xb.xtoken_gain, tr_d))
            if self.recurloop_bridge is not None and tr_d < self.recurloop_bridge.num_transitions:
                rb = self.recurloop_bridge
                for ml in (rb.anchor_projs, rb.prev_norms, rb.cur_norms, rb.fb_u_projs, rb.fb_g_projs, rb.fb_out_norms):
                    _copy_module(ml[tr_s], ml[tr_d])
                rb.recurloop_decay_logit[tr_d].copy_(rb.recurloop_decay_logit[tr_s])
                cloned.append((rb.recurloop_decay_logit, tr_d))
                rb.recurloop_fb_gain[tr_d].copy_(rb.recurloop_fb_gain[tr_s])
                cloned.append((rb.recurloop_fb_gain, tr_d))

        if isinstance(self.residuals, DepthResidualRouter) and self.residuals.mode != "standard":
            res = self.residuals
            assert res.q_pos is not None and res.pos_lag_bias is not None
            b_len = self.config.begin_layers
            m_len = self.config.middle_layers
            cloned_rows: list[int] = []

            def _clone_res_site(s_from: int, s_to: int, src_bank_len: int, shift: int) -> None:
                res.q_pos[s_to].copy_(res.q_pos[s_from])  # type: ignore[index]
                res.pos_lag_bias[s_to].zero_()  # type: ignore[index]
                res.pos_lag_bias[s_to, : b_len + 1].copy_(res.pos_lag_bias[s_from, : b_len + 1])  # type: ignore[index]
                if shift >= 0:
                    tail_cnt = max(0, src_bank_len - (b_len + 1))
                    if tail_cnt > 0:
                        res.pos_lag_bias[s_to, b_len + 1 + shift : b_len + 1 + shift + tail_cnt].copy_(  # type: ignore[index]
                            res.pos_lag_bias[s_from, b_len + 1 : b_len + 1 + tail_cnt]  # type: ignore[index]
                        )
                else:
                    # Mapping from deeper exit (e.g. R=2) to shallower exit (e.g. R=1): align latest loop + tail states
                    abs_s = -shift
                    tail_cnt = max(0, src_bank_len - (b_len + 1 + abs_s))
                    if tail_cnt > 0:
                        res.pos_lag_bias[s_to, b_len + 1 : b_len + 1 + tail_cnt].copy_(  # type: ignore[index]
                            res.pos_lag_bias[s_from, b_len + 1 + abs_s : b_len + 1 + abs_s + tail_cnt]  # type: ignore[index]
                        )
                if res.mode == "diff_attn_res":
                    assert res.q_neg is not None and res.neg_lag_bias is not None and res.lambda_logit is not None
                    res.q_neg[s_to].copy_(res.q_neg[s_from])
                    res.lambda_logit[s_to].copy_(res.lambda_logit[s_from])
                    res.neg_lag_bias[s_to].zero_()
                    res.neg_lag_bias[s_to, : b_len + 1].copy_(res.neg_lag_bias[s_from, : b_len + 1])
                    if shift >= 0:
                        tail_cnt = max(0, src_bank_len - (b_len + 1))
                        if tail_cnt > 0:
                            res.neg_lag_bias[s_to, b_len + 1 + shift : b_len + 1 + shift + tail_cnt].copy_(
                                res.neg_lag_bias[s_from, b_len + 1 : b_len + 1 + tail_cnt]
                            )
                    else:
                        abs_s = -shift
                        tail_cnt = max(0, src_bank_len - (b_len + 1 + abs_s))
                        if tail_cnt > 0:
                            res.neg_lag_bias[s_to, b_len + 1 : b_len + 1 + tail_cnt].copy_(
                                res.neg_lag_bias[s_from, b_len + 1 + abs_s : b_len + 1 + abs_s + tail_cnt]
                            )
                cloned_rows.append(s_to)

            # 1. Core middle read sites for dst_slot
            shift_core = (dst_slot - src_slot) * m_len
            for m_idx in range(m_len):
                s_from = b_len + src_slot * m_len + m_idx
                s_to = b_len + dst_slot * m_len + m_idx
                src_b_len = b_len + 1 + src_slot * m_len + m_idx
                _clone_res_site(s_from, s_to, src_b_len, shift_core)

            # 2. Multi-exit tail read sites (e.g. R=2 -> R=3, plus R=2 -> R=1 fast-exit calibration)
            if self.config.multi_exit_residuals:
                end_site_base = b_len + m_len * n_loops
                tail_per_exit = self.config.end_layers + 1
                r_src = src_slot + 1
                r_dst = dst_slot + 1
                for t_off in range(tail_per_exit):
                    e_from = end_site_base + r_src * tail_per_exit + t_off
                    e_to = end_site_base + r_dst * tail_per_exit + t_off
                    src_b_len = b_len + 1 + r_src * m_len + t_off
                    _clone_res_site(e_from, e_to, src_b_len, (r_dst - r_src) * m_len)
                if clone_r1_exit and r_src == 2 and r_dst != 1:
                    for t_off in range(tail_per_exit):
                        e_from = end_site_base + 2 * tail_per_exit + t_off
                        e_r1 = end_site_base + 1 * tail_per_exit + t_off
                        src_b_len = b_len + 1 + 2 * m_len + t_off
                        _clone_res_site(e_from, e_r1, src_b_len, -m_len)

            if cloned_rows:
                cloned.append((res.q_pos, cloned_rows))
                cloned.append((res.pos_lag_bias, cloned_rows))
                if res.mode == "diff_attn_res":
                    assert res.q_neg is not None and res.neg_lag_bias is not None and res.lambda_logit is not None
                    cloned.append((res.q_neg, cloned_rows))
                    cloned.append((res.neg_lag_bias, cloned_rows))
                    cloned.append((res.lambda_logit, cloned_rows))

        return cloned

    @torch.no_grad()
    def warm_clone_loop0_to_all(
        self,
        *,
        clone_r1_exit: bool = False,
    ) -> list[tuple[nn.Parameter, int | list[int] | None]]:
        """
        Clones Loop-0 slot weights, norms, TALA/FoX states, residual queries, and Middle MoE routers
        across all recurrent loop slots `1 .. num_loops - 1` (Step-300 Warm-Clone).
        """
        n_loops = self.config.num_loops
        cloned: list[tuple[nn.Parameter, int | list[int] | None]] = []
        seen: set[tuple[int, str]] = set()

        def _append_unique(items: list[tuple[nn.Parameter, int | list[int] | None]]) -> None:
            for p, sel in items:
                key = (id(p), repr(sel))
                if key not in seen:
                    seen.add(key)
                    cloned.append((p, sel))

        for dst_slot in range(1, n_loops):
            _append_unique(
                self.warm_clone_loop_slot(
                    src_slot=0,
                    dst_slot=dst_slot,
                    clone_r1_exit=(clone_r1_exit and dst_slot == n_loops - 1),
                )
            )
        for blk in self.middle:
            if isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                _append_unique(blk.ffn.warm_clone_loop0_routers(src_slot=0))
        return cloned

    def forward_late_varloop_stage2_losses(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        r3_ce_weight: float = 0.45,
        r2_ce_weight: float = 0.45,
        r1_ce_weight: float = 0.10,
        r2_kl_weight: float = 0.02,
        r1_kl_weight: float = 0.02,
        mtp_weight: float = 0.10,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Stage-2 Single-Pass Hard-CE-Dominant Variable-Loop Curriculum (`r9i_late_varloop_curriculum`):
          - Runs `Stem` + `Middle x 3` ONCE.
          - `L_ntp = 0.45 * CE(z_2, y) + 0.45 * CE(z_3, y) + 0.10 * CE(z_1_trunk_detached, y)`
          - `L_kl  = 0.02 * KL(sg(p_3) || p_2) + 0.02 * KL(sg(p_2) || p_1_trunk_detached)` (T=1.0)
          - `<EOS>`-masked `Soft-MTP` (`weight = 0.10`) on `h_3` with exact `ntp_loss_scale = r3_ce_weight` KL recovery.
        """
        if self.config.is_sublayer_delta_residual or not self.config.multi_exit_residuals:
            raise ValueError("forward_late_varloop_stage2_losses requires cumulative residual_mode with multi_exit_residuals=True")
        if self.config.num_loops < 3:
            raise ValueError(f"forward_late_varloop_stage2_losses expects num_loops >= 3, got {self.config.num_loops}")
        assert isinstance(self.residuals, DepthResidualRouter)

        h0 = self.token_embedding(input_ids)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))

        if self.tala_base_proj is not None and self.tala_base_norm is not None:
            tala_base: torch.Tensor | None = _fused_rms_norm(self.tala_base_norm, self.tala_base_proj(h0)).to(dtype=h0.dtype)
        else:
            tala_base = None

        doc_ids: torch.Tensor | None = (
            torch.cumsum((input_ids == self.config.eos_token_id).to(torch.int32), dim=-1).contiguous()
            if self.config.use_hard_doc_mask
            else None
        )
        eff_tok_mask = self._compute_token_mask(input_ids)

        # Keep `collect_stats` constant (`False`) when blocks are compiled during training so toggling
        # `_collect_diagnostics` on logging steps never triggers a Dynamo boolean-guard recompilation.
        collect_stats = False if (self._blocks_compiled and self.training) else ((not self.training) or self._collect_diagnostics)
        max_core_plus_tail = (
            1
            + self.config.begin_layers
            + self.config.middle_layers * self.config.num_loops
            + self.config.end_layers
        )
        core_ws = self.residuals.create_workspace(max_states=max_core_plus_tail, h0=h0)
        bank = core_ws.v_list
        keys = core_ws.k_list
        aux_losses: list[torch.Tensor] = []
        agg_stats: dict[str, list[float]] = {}
        site_idx = 0

        def _push_stats(d: dict[str, float]) -> None:
            for k, v in d.items():
                agg_stats.setdefault(k, []).append(v)

        for block in self.begin:
            x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
            _push_stats(r_s)
            h_next, _, aux, b_stats = self._run_block(
                block, x_in, input_ids, slot_id=0, tala_base=tala_base, cached_gmu_mem=None, use_ckpt=self.config.checkpoint_loops, doc_ids=doc_ids
            )
            core_ws.append(h_next, self.residuals.make_key(h_next))
            aux_losses.append(aux)
            _push_stats(b_stats)
            site_idx += 1

        gmu_mems: list[torch.Tensor | None] = [None] * len(self.middle)
        shared_mla_caches: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = [None] * len(self.middle)
        prev_loop_xins: list[torch.Tensor | None] = [None] * len(self.middle)
        use_sh_mla = self.config.use_loop_shared_mla
        use_rfox = self.config.use_row_fox_temp
        prefix_lengths: dict[int, int] = {}

        for loop_id in range(self.config.num_loops):
            loop_emb = self.loop_embedding[loop_id].to(dtype=h0.dtype).view(1, 1, -1)
            for m_idx, block in enumerate(self.middle):
                x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
                _push_stats(r_s)
                if m_idx == 0 and self.config.num_loops > 1:
                    x_in = x_in + loop_emb
                    if loop_id >= 1 and self.recurloop_bridge is not None:
                        h_stem = bank[self.config.begin_layers]
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, br_stats = self.recurloop_bridge.apply_transition(
                            x_in, h_stem, h_prev_tok, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(br_stats)
                    elif loop_id >= 1 and self.xtoken_bridge is not None:
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, xb_stats = self.xtoken_bridge.apply_transition(
                            x_in, h_prev_tok, input_ids, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(xb_stats)
                cur_xin_det = x_in.detach() if use_rfox else None
                h_next, new_mem, aux, b_stats = self._run_block(
                    block,
                    x_in,
                    input_ids,
                    slot_id=loop_id,
                    tala_base=tala_base,
                    cached_gmu_mem=(None if use_sh_mla else gmu_mems[m_idx]),
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                    shared_mla_cache=(shared_mla_caches[m_idx] if (use_sh_mla and loop_id >= 1) else None),
                    prev_loop_xin=(prev_loop_xins[m_idx] if (use_rfox and loop_id >= 1) else None),
                    token_mask=eff_tok_mask,
                )
                if loop_id == 0:
                    if use_sh_mla:
                        shared_mla_caches[m_idx] = new_mem
                    else:
                        gmu_mems[m_idx] = new_mem
                if use_rfox:
                    prev_loop_xins[m_idx] = cur_xin_det
                core_ws.append(h_next, self.residuals.make_key(h_next))
                aux_losses.append(aux)
                _push_stats(b_stats)
                site_idx += 1
            prefix_lengths[loop_id + 1] = len(core_ws)

        end_site_base = self.config.begin_layers + self.config.middle_layers * self.config.num_loops
        tail_per_exit = self.config.end_layers + 1

        def _run_tail_from_prefix(
            p_len: int,
            loops_r: int,
            detach_prefix: bool,
            record_stats: bool,
        ) -> torch.Tensor:
            assert isinstance(self.residuals, DepthResidualRouter)
            tail_ws = core_ws.branch_from_prefix(
                prefix_len=p_len,
                extra_states=self.config.end_layers,
                detach_prefix=detach_prefix,
            )
            cur_bank = tail_ws.v_list
            cur_keys = tail_ws.k_list
            tb_in = (tala_base.detach() if (detach_prefix and tala_base is not None) else tala_base)
            exit_base = end_site_base + loops_r * tail_per_exit

            for e_idx, block in enumerate(self.end):
                x_e, r_s = self.residuals.read(
                    cur_bank, cur_keys, exit_base + e_idx, collect_stats=(collect_stats and record_stats), workspace=tail_ws
                )
                if record_stats:
                    _push_stats(r_s)
                h_e, _, aux_e, b_s = self._run_block(
                    block, x_e, input_ids, slot_id=0, tala_base=tb_in, cached_gmu_mem=None, use_ckpt=self.config.checkpoint_loops, doc_ids=doc_ids
                )
                tail_ws.append(h_e, self.residuals.make_key(h_e))
                if record_stats:
                    aux_losses.append(aux_e)
                    _push_stats(b_s)

            final_h_r, final_s = self.residuals.read(
                cur_bank, cur_keys, exit_base + self.config.end_layers, collect_stats=(collect_stats and record_stats), workspace=tail_ws
            )
            if record_stats:
                _push_stats(final_s)
            return _fused_rms_norm(self.final_norm, final_h_r)

        r_full = self.config.num_loops
        feat_3 = _run_tail_from_prefix(prefix_lengths[r_full], loops_r=r_full, detach_prefix=False, record_stats=True)
        feat_2 = _run_tail_from_prefix(prefix_lengths[2], loops_r=2, detach_prefix=False, record_stats=False)
        feat_1 = _run_tail_from_prefix(prefix_lengths[1], loops_r=1, detach_prefix=True, record_stats=False)

        self._last_aux_loss = self._finalize_aux_loss(aux_losses, r_full, h0)
        if not torch.compiler.is_compiling():
            self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}

        ce_3, mtp_3 = self.forward_ntp_and_mtp_losses(
            feat_3,
            target_ids,
            mtp_weight_override=mtp_weight,
            ntp_loss_scale=r3_ce_weight,
        )
        flat_targets = target_ids.reshape(-1)
        chunk_sz = self.config.ce_chunk_tokens

        ce_2, kl_2_vs_3 = _ChunkedLinearKLCEFn.apply(
            feat_3.detach().reshape(-1, self.config.dim),
            feat_2.reshape(-1, self.config.dim),
            self.lm_head.weight,
            flat_targets,
            r2_ce_weight > 0.0,
            chunk_sz,
        )
        ce_1, kl_1_vs_2 = _ChunkedLinearKLCEFn.apply(
            feat_2.detach().reshape(-1, self.config.dim),
            feat_1.reshape(-1, self.config.dim),
            self.lm_head.weight,
            flat_targets,
            r1_ce_weight > 0.0,
            chunk_sz,
        )

        main_loss = (
            r3_ce_weight * ce_3
            + r2_ce_weight * ce_2
            + r1_ce_weight * ce_1
            + r2_kl_weight * kl_2_vs_3
            + r1_kl_weight * kl_1_vs_2
        )
        metrics: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            metrics = {
                "ce_full": float(ce_3.detach().item()),
                "ce_r3": float(ce_3.detach().item()),
                "ce_r2": float(ce_2.detach().item()),
                "ce_r1": float(ce_1.detach().item()),
                "kl_r2_r3": float(kl_2_vs_3.detach().item()),
                "kl_r1_r2": float(kl_1_vs_2.detach().item()),
            }
        return main_loss, mtp_3, metrics

    def forward_detached_r1_varloop_losses(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor,
        *,
        run_r3: bool = False,
        run_r1: bool = True,
        r1_ce_weight_on_r2: float = 0.20,
        r3_ce_weight: float = 0.50,
        r2_ce_weight_on_r3: float = 0.50,
        r3_to_r2_kl_weight: float = 0.15,
        r1_ce_weight_on_r3: float = 0.15,
        mtp_weight: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Zero-Pollution Detached R=1 Variable-Loop Training (`--varloop-detached-r1`, Arena B `r11a`):
          - `not run_r3` (80% of steps): runs `R=2` forward (`12` eff layers) + `CE_R2`
            + `0.20 * CE_R1(end_readout(detach(bank_after_loop0)))` (when `run_r1=True`) + `Soft-MTP` (`0.15` on `h_2`).
          - `run_r3` (20% of steps): runs `R=3` forward (`16` eff layers) + `0.50 * CE_R3 + 0.50 * CE_R2`
            + `0.15 * KL(sg(p_R3) || p_R2)` + `0.15 * CE_R1(end_readout(detach(bank_after_loop0)))` (when `run_r1=True`)
            + `Soft-MTP` (`0.15` on `h_3`).
          - When `run_r1=False`, the 2-layer `End` pass and `65k` CE for `R=1` are completely skipped.
          - `Begin` and `Middle` receive exact `0.0` gradient from `CE_R1`, eliminating shallow-exit trunk pollution
            while training `R=1` multi-exit readout queries and `End` blocks smoothly throughout training.
        """
        if self.config.is_sublayer_delta_residual or not self.config.multi_exit_residuals:
            raise ValueError(
                "forward_detached_r1_varloop_losses requires cumulative residual_mode with multi_exit_residuals=True"
            )
        if self.config.num_loops < 3:
            raise ValueError(
                f"forward_detached_r1_varloop_losses expects num_loops >= 3, got {self.config.num_loops}"
            )
        assert isinstance(self.residuals, DepthResidualRouter)

        h0 = self.token_embedding(input_ids)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))

        if self.tala_base_proj is not None and self.tala_base_norm is not None:
            tala_base: torch.Tensor | None = _fused_rms_norm(self.tala_base_norm, self.tala_base_proj(h0)).to(dtype=h0.dtype)
        else:
            tala_base = None

        doc_ids: torch.Tensor | None = (
            torch.cumsum((input_ids == self.config.eos_token_id).to(torch.int32), dim=-1).contiguous()
            if self.config.use_hard_doc_mask
            else None
        )
        eff_tok_mask = self._compute_token_mask(input_ids)

        collect_stats = (
            False
            if (self._blocks_compiled and self.training)
            else ((not self.training) or self._collect_diagnostics)
        )
        active_core_loops = self.config.num_loops if run_r3 else 2
        max_core_plus_tail = (
            1
            + self.config.begin_layers
            + self.config.middle_layers * active_core_loops
            + self.config.end_layers
        )
        core_ws = self.residuals.create_workspace(max_states=max_core_plus_tail, h0=h0)
        bank = core_ws.v_list
        keys = core_ws.k_list
        aux_losses: list[torch.Tensor] = []
        agg_stats: dict[str, list[float]] = {}
        site_idx = 0

        def _push_stats(d: dict[str, float]) -> None:
            for k, v in d.items():
                agg_stats.setdefault(k, []).append(v)

        for block in self.begin:
            x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
            _push_stats(r_s)
            h_next, _, aux, b_stats = self._run_block(
                block,
                x_in,
                input_ids,
                slot_id=0,
                tala_base=tala_base,
                cached_gmu_mem=None,
                use_ckpt=self.config.checkpoint_loops,
                doc_ids=doc_ids,
            )
            core_ws.append(h_next, self.residuals.make_key(h_next))
            aux_losses.append(aux)
            _push_stats(b_stats)
            site_idx += 1

        gmu_mems: list[torch.Tensor | None] = [None] * len(self.middle)
        shared_mla_caches: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None] = [
            None
        ] * len(self.middle)
        prev_loop_xins: list[torch.Tensor | None] = [None] * len(self.middle)
        use_sh_mla = self.config.use_loop_shared_mla
        use_rfox = self.config.use_row_fox_temp
        prefix_lengths: dict[int, int] = {}

        for loop_id in range(active_core_loops):
            loop_emb = self.loop_embedding[loop_id].to(dtype=h0.dtype).view(1, 1, -1)
            for m_idx, block in enumerate(self.middle):
                x_in, r_s = self.residuals.read(bank, keys, site_idx, collect_stats=collect_stats, workspace=core_ws)
                _push_stats(r_s)
                if m_idx == 0 and self.config.num_loops > 1:
                    x_in = x_in + loop_emb
                    if loop_id >= 1 and self.recurloop_bridge is not None:
                        h_stem = bank[self.config.begin_layers]
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, br_stats = self.recurloop_bridge.apply_transition(
                            x_in, h_stem, h_prev_tok, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(br_stats)
                    elif loop_id >= 1 and self.xtoken_bridge is not None:
                        h_loop_prev = bank[site_idx]
                        h_prev_tok = F.pad(h_loop_prev[:, :-1, :], (0, 0, 1, 0))
                        x_in, xb_stats = self.xtoken_bridge.apply_transition(
                            x_in, h_prev_tok, input_ids, tr_idx=loop_id - 1, collect_stats=collect_stats
                        )
                        _push_stats(xb_stats)
                cur_xin_det = x_in.detach() if use_rfox else None
                h_next, new_mem, aux, b_stats = self._run_block(
                    block,
                    x_in,
                    input_ids,
                    slot_id=loop_id,
                    tala_base=tala_base,
                    cached_gmu_mem=(None if use_sh_mla else gmu_mems[m_idx]),
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                    shared_mla_cache=(shared_mla_caches[m_idx] if (use_sh_mla and loop_id >= 1) else None),
                    prev_loop_xin=(prev_loop_xins[m_idx] if (use_rfox and loop_id >= 1) else None),
                    token_mask=eff_tok_mask,
                )
                if loop_id == 0:
                    if use_sh_mla:
                        shared_mla_caches[m_idx] = new_mem
                    else:
                        gmu_mems[m_idx] = new_mem
                if use_rfox:
                    prev_loop_xins[m_idx] = cur_xin_det
                core_ws.append(h_next, self.residuals.make_key(h_next))
                aux_losses.append(aux)
                _push_stats(b_stats)
                site_idx += 1
            prefix_lengths[loop_id + 1] = len(core_ws)

        end_site_base = self.config.begin_layers + self.config.middle_layers * self.config.num_loops
        tail_per_exit = self.config.end_layers + 1

        def _run_tail_from_prefix(
            p_len: int,
            loops_r: int,
            detach_prefix: bool,
            record_stats: bool,
        ) -> torch.Tensor:
            assert isinstance(self.residuals, DepthResidualRouter)
            tail_ws = core_ws.branch_from_prefix(
                prefix_len=p_len,
                extra_states=self.config.end_layers,
                detach_prefix=detach_prefix,
            )
            cur_bank = tail_ws.v_list
            cur_keys = tail_ws.k_list
            tb_in = tala_base.detach() if (detach_prefix and tala_base is not None) else tala_base
            exit_base = end_site_base + loops_r * tail_per_exit

            for e_idx, block in enumerate(self.end):
                x_e, r_s = self.residuals.read(
                    cur_bank,
                    cur_keys,
                    exit_base + e_idx,
                    collect_stats=(collect_stats and record_stats),
                    workspace=tail_ws,
                )
                if record_stats:
                    _push_stats(r_s)
                h_e, _, aux_e, b_s = self._run_block(
                    block,
                    x_e,
                    input_ids,
                    slot_id=0,
                    tala_base=tb_in,
                    cached_gmu_mem=None,
                    use_ckpt=self.config.checkpoint_loops,
                    doc_ids=doc_ids,
                )
                tail_ws.append(h_e, self.residuals.make_key(h_e))
                if record_stats:
                    aux_losses.append(aux_e)
                    _push_stats(b_s)

            final_h_r, final_s = self.residuals.read(
                cur_bank,
                cur_keys,
                exit_base + self.config.end_layers,
                collect_stats=(collect_stats and record_stats),
                workspace=tail_ws,
            )
            if record_stats:
                _push_stats(final_s)
            return _fused_rms_norm(self.final_norm, final_h_r)

        chunk_sz = self.config.ce_chunk_tokens
        eff_mtp_w = self.config.loop_mtp_weight if mtp_weight is None else float(mtp_weight)
        want_metrics = ((not self.training) or self._collect_diagnostics) and not torch.compiler.is_compiling()

        if not run_r3:
            feat_2 = _run_tail_from_prefix(prefix_lengths[2], loops_r=2, detach_prefix=False, record_stats=True)
            do_r1 = bool(run_r1 and r1_ce_weight_on_r2 > 0.0)
            feat_1 = (
                _run_tail_from_prefix(prefix_lengths[1], loops_r=1, detach_prefix=True, record_stats=False)
                if do_r1
                else None
            )

            self._last_aux_loss = self._finalize_aux_loss(aux_losses, active_core_loops, h0)
            if not torch.compiler.is_compiling():
                self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}

            gemm_dtype = _resolve_linear_gemm_dtype(feat_2, self.lm_head.weight)
            w_g = _resolve_w_gemm(self.lm_head.weight, gemm_dtype) if self.config.use_chunked_ce else None

            ce_2, mtp_2 = self.forward_ntp_and_mtp_losses(
                feat_2,
                target_ids,
                mtp_weight_override=eff_mtp_w,
                ntp_loss_scale=1.0,
                w_gemm=w_g,
            )
            if feat_1 is not None:
                if self.config.use_chunked_ce:
                    ce_1 = chunked_linear_ce(
                        feat_1,
                        self.lm_head.weight,
                        target_ids,
                        chunk_size=chunk_sz,
                        ignore_index=-100,
                        w_gemm=w_g,
                        cce_filter_eps=self.config.cce_filter_eps,
                    )
                else:
                    ce_1 = F.cross_entropy(
                        self.lm_head(feat_1).float().reshape(-1, self.config.vocab_size),
                        target_ids.reshape(-1),
                        ignore_index=-100,
                    )
                main_loss = ce_2 + r1_ce_weight_on_r2 * ce_1
            else:
                ce_1 = None
                main_loss = ce_2

            if want_metrics:
                metrics = {
                    "ce_primary": float(ce_2.detach().item()),
                    "ce_r2": float(ce_2.detach().item()),
                    "detached_r1_active_loops": 2.0,
                }
                if ce_1 is not None:
                    metrics["ce_r1"] = float(ce_1.detach().item())
            else:
                metrics = {}
            return main_loss, mtp_2, metrics

        r_full = self.config.num_loops
        feat_3 = _run_tail_from_prefix(prefix_lengths[r_full], loops_r=r_full, detach_prefix=False, record_stats=True)
        feat_2 = _run_tail_from_prefix(prefix_lengths[2], loops_r=2, detach_prefix=False, record_stats=False)
        do_r1_r3 = bool(run_r1 and r1_ce_weight_on_r3 > 0.0)
        feat_1 = (
            _run_tail_from_prefix(prefix_lengths[1], loops_r=1, detach_prefix=True, record_stats=False)
            if do_r1_r3
            else None
        )

        self._last_aux_loss = self._finalize_aux_loss(aux_losses, r_full, h0)
        if not torch.compiler.is_compiling():
            self._last_diagnostics = {k: sum(vals) / len(vals) for k, vals in agg_stats.items() if vals}

        gemm_dtype = _resolve_linear_gemm_dtype(feat_3, self.lm_head.weight)
        w_g = _resolve_w_gemm(self.lm_head.weight, gemm_dtype) if self.config.use_chunked_ce else None

        if self.config.use_chunked_ce:
            mode = self.config.resolved_mtp_mode
            has_mtp = mode != "none" and feat_3.shape[1] >= 2 and self.mtp_proj is not None
            if has_mtp:
                h_mtp_3, mtp_targets_3, ntp_feat_3 = self._prepare_mtp_inputs(
                    feat_3,
                    target_ids,
                    mtp_weight_override=eff_mtp_w,
                    ntp_loss_scale=r3_ce_weight,
                )
                z_mtp_arg = h_mtp_3.reshape(-1, self.config.dim)
                t_mtp_arg = mtp_targets_3.reshape(-1)
            else:
                ntp_feat_3 = feat_3
                z_mtp_arg = feat_3.reshape(-1, self.config.dim)[:0]
                t_mtp_arg = target_ids.reshape(-1)[:0]

            ce_3, ce_2, kl_3_to_2, mtp_3 = _ChunkedLinearR3R2MTPFn.apply(
                ntp_feat_3.reshape(-1, self.config.dim),
                feat_2.reshape(-1, self.config.dim),
                target_ids.reshape(-1),
                z_mtp_arg,
                t_mtp_arg,
                self.lm_head.weight,
                w_g,
                r2_ce_weight_on_r3 > 0.0,
                has_mtp,
                chunk_sz,
                -100,
                (has_mtp and mode == "soft"),
                int(feat_3.shape[1]),
            )
        else:
            ce_3, mtp_3 = self.forward_ntp_and_mtp_losses(
                feat_3,
                target_ids,
                mtp_weight_override=eff_mtp_w,
                ntp_loss_scale=r3_ce_weight,
                w_gemm=w_g,
            )
            ce_2, kl_3_to_2 = _ChunkedLinearKLCEFn.apply(
                feat_3.detach().reshape(-1, self.config.dim),
                feat_2.reshape(-1, self.config.dim),
                self.lm_head.weight,
                target_ids.reshape(-1),
                r2_ce_weight_on_r3 > 0.0,
                chunk_sz,
                -100,
                w_g,
            )

        if feat_1 is not None:
            if self.config.use_chunked_ce:
                ce_1 = chunked_linear_ce(
                    feat_1,
                    self.lm_head.weight,
                    target_ids,
                    chunk_size=chunk_sz,
                    ignore_index=-100,
                    w_gemm=w_g,
                    cce_filter_eps=self.config.cce_filter_eps,
                )
            else:
                ce_1 = F.cross_entropy(
                    self.lm_head(feat_1).float().reshape(-1, self.config.vocab_size),
                    target_ids.reshape(-1),
                    ignore_index=-100,
                )
        else:
            ce_1 = None

        main_loss = (
            r3_ce_weight * ce_3
            + r2_ce_weight_on_r3 * ce_2
            + r3_to_r2_kl_weight * kl_3_to_2
            + (r1_ce_weight_on_r3 * ce_1 if ce_1 is not None else 0.0)
        )
        if want_metrics:
            metrics = {
                "ce_primary": float(ce_3.detach().item()),
                "ce_r3": float(ce_3.detach().item()),
                "ce_r2": float(ce_2.detach().item()),
                "kl_r2_r3": float(kl_3_to_2.detach().item()),
                "detached_r1_active_loops": float(r_full),
            }
            if ce_1 is not None:
                metrics["ce_r1"] = float(ce_1.detach().item())
        else:
            metrics = {}
        return main_loss, mtp_3, metrics

    def forward_tst_losses(
        self,
        raw_in_flat: torch.Tensor,
        target_bags: torch.Tensor,
        bag_size: int = 4,
        tst_decay: float = 0.65,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Asymmetric Variance-Preserving Token Superposition Training (`TST v2`, arXiv:2605.06546)
        forward + Weighted Cut Multi-hot Cross-Entropy (`MCE`):
          - `raw_in_flat`: `(B, s * T)` consecutive raw token IDs
          - `target_bags`: `(B, T, s)` next-bag raw token IDs (`raw[:, s : s*(T+1)].view(B, T, s)`)
          - Pools `token_embedding(raw_in)` in FP32 with causal-frontier L2-normalized weights
            `w_k = gamma^(s-1-k) / sqrt(sum_j gamma^(2*(s-1-j)))` -> preserves `Var(h0_tst) == Var(emb)`
            AND breaks within-bag permutation symmetry (`[a, b] != [b, a]`).
          - Computes raw N-gram `CausalEngram v2` lookups on `[B, s*T]` and pools across `s` with the
            same L2-normalized `in_w`, keeping `Begin` + `Engram` RMS matched across `s=1 <-> TST`.
          - Builds synthetic `bag_token_ids` where a bag gets `eos_token_id` iff ANY of its `s` raw tokens is `eos_token_id`.
          - Runs `R=2` (`min(2, num_loops)`) forward pass and weighted `CCE-MCE` (`u_k = gamma^k / sum_j gamma^j`).
        """
        if bag_size <= 1:
            raise ValueError(f"forward_tst_losses expects bag_size > 1, got {bag_size}")
        bsz, raw_len = raw_in_flat.shape
        if raw_len % bag_size != 0:
            raise ValueError(f"raw_in_flat length ({raw_len}) must be divisible by bag_size ({bag_size})")
        seq_len = raw_len // bag_size
        if target_bags.shape != (bsz, seq_len, bag_size):
            raise ValueError(f"Expected target_bags shape ({bsz}, {seq_len}, {bag_size}), got {tuple(target_bags.shape)}")

        in_w, out_w = self.compute_tst_bag_weights(bag_size, tst_decay, raw_in_flat.device)
        raw_bags = raw_in_flat.view(bsz, seq_len, bag_size)
        eos_id = int(self.config.eos_token_id)
        is_in_eos = raw_bags == eos_id
        has_eos = is_in_eos.any(dim=-1)
        bag_idx = torch.arange(bag_size, device=raw_in_flat.device, dtype=torch.int64).view(1, 1, bag_size)
        last_eos_k = torch.where(is_in_eos, bag_idx, torch.full_like(bag_idx, -1)).amax(dim=-1, keepdim=True)
        keep_mask = (~has_eos.unsqueeze(-1)) | (bag_idx >= last_eos_k)
        in_w_bag = torch.where(
            keep_mask,
            in_w.view(1, 1, bag_size),
            torch.zeros((1, 1, bag_size), device=raw_in_flat.device, dtype=torch.float32),
        )
        in_w_bag = in_w_bag / torch.linalg.vector_norm(in_w_bag, dim=-1, keepdim=True).clamp_min(1e-12)

        emb = self.token_embedding(raw_bags)  # (B, T, s, D)
        h0 = (emb.float() * in_w_bag.unsqueeze(-1)).sum(dim=2)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))
        else:
            h0 = h0.to(dtype=self.token_embedding.weight.dtype)

        bag_token_ids = torch.where(has_eos, torch.full_like(raw_bags[:, :, -1], eos_id), raw_bags[:, :, -1])
        pad_id = int(self.config.pad_token_id)
        bag_tok_mask = (raw_bags != pad_id).any(dim=-1).contiguous() if pad_id >= 0 else None

        is_tgt_eos = (target_bags == eos_id) & (target_bags != -100)
        tgt_has_eos = is_tgt_eos.any(dim=-1)
        first_eos_k = torch.where(is_tgt_eos, bag_idx, torch.full_like(bag_idx, bag_size)).amin(dim=-1, keepdim=True)
        eff_target_bags = torch.where(
            tgt_has_eos.unsqueeze(-1) & (bag_idx > first_eos_k),
            torch.full_like(target_bags, -100),
            target_bags,
        )

        tst_loops = min(2, self.config.num_loops)
        feat_2 = self._forward_features_from_h0(
            bag_token_ids,
            h0,
            active_loops=tst_loops,
            raw_engram_ids=raw_in_flat,
            bag_size=bag_size,
            bag_weights_l2=in_w_bag,
            token_mask=bag_tok_mask,
        )

        if self.config.use_chunked_ce:
            gemm_dtype = _resolve_linear_gemm_dtype(feat_2, self.lm_head.weight)
            w_g = _resolve_w_gemm(self.lm_head.weight, gemm_dtype)
            mce_loss = _ChunkedLinearMCEFn.apply(
                feat_2.reshape(-1, self.config.dim),
                self.lm_head.weight,
                eff_target_bags.reshape(-1, bag_size),
                self.config.ce_chunk_tokens,
                -100,
                w_g,
                out_w,
                self.config.cce_filter_eps,
                False,
            )
        else:
            flat_bags = eff_target_bags.reshape(-1, bag_size)
            norm_bw, row_valid, safe_denom = prepare_mce_row_weights(flat_bags, out_w, ignore_index=-100)
            valid_mask = flat_bags != -100
            safe_bags = torch.where(valid_mask, flat_bags, torch.zeros_like(flat_bags))
            logits_flat = self.lm_head(feat_2).float().reshape(-1, self.config.vocab_size)
            lse = torch.logsumexp(logits_flat, dim=-1)
            tgt_log = (logits_flat.gather(1, safe_bags) * norm_bw).sum(dim=-1)
            tok_loss = torch.where(
                row_valid != 0,
                lse - tgt_log,
                lse.new_zeros((), dtype=torch.float32),
            )
            mce_loss = tok_loss.sum() / safe_denom

        want_metrics = ((not self.training) or self._collect_diagnostics) and not torch.compiler.is_compiling()
        metrics = (
            {
                "ce_primary": float(mce_loss.detach().item()),
                "mce_tst": float(mce_loss.detach().item()),
                "tst_bag_size": float(bag_size),
                "tst_decay": float(tst_decay),
            }
            if want_metrics
            else {}
        )
        return mce_loss, metrics

    @torch.compiler.disable
    @torch.no_grad()
    def collect_engram_diagnostics(self, sample_input_ids: torch.Tensor) -> dict[str, float]:
        """
        Lightweight Dynamo-safe Engram activation & table-norm probe (`< 0.2 ms`, run only on periodic logging steps)
        so `engram_out_rms`, `engram_gate_mean`, and `engram_table_rms` are tracked cleanly even when blocks are compiled.
        """
        engram_indices = [i for i, blk in enumerate(self.begin) if blk.engram is not None]
        if not engram_indices:
            return {}
        last_eng_idx = engram_indices[-1]
        ids_s = sample_input_ids[:1, : min(256, int(sample_input_ids.shape[1]))]
        h0 = self.token_embedding(ids_s)
        if h0.is_cuda and torch.is_autocast_enabled("cuda"):
            h0 = h0.to(dtype=torch.get_autocast_dtype("cuda"))
        tala_base = (
            self.tala_base_norm(self.tala_base_proj(h0)).to(dtype=h0.dtype)
            if (self.tala_base_proj is not None and self.tala_base_norm is not None)
            else None
        )
        doc_ids = (
            torch.cumsum((ids_s == self.config.eos_token_id).to(torch.int32), dim=-1).contiguous()
            if self.config.use_hard_doc_mask
            else None
        )
        out_stats: dict[str, float] = {}
        if isinstance(self.residuals, DepthResidualRouter):
            bank = [h0]
            keys = [self.residuals.make_key(h0)]
            for b_idx in range(last_eng_idx + 1):
                blk = self.begin[b_idx]
                x_in, _ = self.residuals.read(bank, keys, b_idx, collect_stats=False)
                if blk.engram is not None:
                    _, e_st = blk.engram(x_in, ids_s, collect_stats=True)
                    tbl_w = blk.engram.memory_table.weight.detach().float()
                    e_st["engram_table_rms"] = float(tbl_w.pow(2).mean().sqrt().item())
                    e_st["engram_table_max_abs"] = float(tbl_w.abs().max().item())
                    for k_s, v_s in e_st.items():
                        out_stats[k_s] = v_s
                if b_idx < last_eng_idx:
                    h_next, _, _, _ = blk(
                        x_in,
                        self.rope,
                        ids_s,
                        slot_id=0,
                        tala_base=tala_base,
                        collect_stats=False,
                        doc_ids=doc_ids,
                    )
                    bank.append(h_next)
                    keys.append(self.residuals.make_key(h_next))
        return out_stats

    def compute_mtp_loss(self, final_normed_h: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """
        Training-only 2-token-ahead Multi-Token Prediction (LoopMTP) auxiliary loss using shared `lm_head`.
        Given `final_normed_h` at `t` (which knows `x_{<=t}`) and `target_ids` (`target_ids[:, t] == x_{t+1}`),
        fuses `(h_t, RMSNorm(emb(x_{t+1})))` for `t in [0, T-2]` to predict `target_ids[:, t+1] == x_{t+2}`.
        Discarded at eval/decode for zero inference FLOP or KV overhead.
        """
        if self.mtp_proj is None or self.mtp_emb_norm is None or self.mtp_out_norm is None:
            return final_normed_h.new_zeros((), dtype=torch.float32)
        if final_normed_h.shape[1] < 2:
            return final_normed_h.new_zeros((), dtype=torch.float32)
        h_mtp = self.compute_mtp_hidden(final_normed_h, target_ids)
        mtp_logits = self.lm_head(h_mtp)
        return F.cross_entropy(mtp_logits.float().reshape(-1, self.config.vocab_size), target_ids[:, 1:].reshape(-1))

    @torch.no_grad()
    def evaluate_mtp_draft_acceptance(
        self,
        input_ids: torch.Tensor,
        active_loops: int | None = None,
    ) -> dict[str, float]:
        if self.mtp_proj is None or input_ids.shape[1] < 3:
            return {"spec_accept_top1": 0.0, "gt_2ahead_top1": 0.0, "ntp_top1_acc": 0.0}
        feat = self.forward_features(input_ids, active_loops=active_loops)
        ntp_top1 = self.lm_head(feat).argmax(dim=-1)
        h_mtp = self.compute_mtp_hidden(feat, ntp_top1)
        draft_tok_2 = self.lm_head(h_mtp).argmax(dim=-1)
        spec_accept_top1 = float((draft_tok_2 == ntp_top1[:, 1:]).float().mean().item())
        gt_2ahead_top1 = float((draft_tok_2[:, :-1] == input_ids[:, 2:]).float().mean().item())
        ntp_top1_acc = float((ntp_top1[:, :-1] == input_ids[:, 1:]).float().mean().item())
        return {
            "spec_accept_top1": spec_accept_top1,
            "gt_2ahead_top1": gt_2ahead_top1,
            "ntp_top1_acc": ntp_top1_acc,
        }

    def regularizer_loss(self) -> torch.Tensor:
        if self._last_aux_loss is None:
            return self.token_embedding.weight.new_zeros((), dtype=torch.float32)
        return self._last_aux_loss

    def diagnostics(self) -> dict[str, float]:
        return dict(self._last_diagnostics)
