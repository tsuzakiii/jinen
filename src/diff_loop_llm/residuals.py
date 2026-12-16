from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .config import DiffLoopConfig

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def _inv_sigmoid(y: float) -> float:
    y = min(max(y, 1e-4), 1.0 - 1e-4)
    return math.log(y / (1.0 - y))


if HAS_TRITON:
    @triton.jit
    def _diff_attn_res_fwd_kernel(
        V_buf,
        K_buf,
        Q_pos,
        Q_neg,
        PosBias,
        NegBias,
        LamLogit_ptr,
        Out,
        AlphaPos_out,
        AlphaNeg_out,
        stride_vs,
        stride_vn,
        stride_ks,
        stride_kn,
        stride_on,
        N_TOK,
        DIM: tl.constexpr,
        NUM_STATES: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        LAMBDA_MAX: tl.constexpr,
        IS_DIFF: tl.constexpr,
        SAVE_FOR_BWD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        c_mask = offs_c < DIM
        offs_s = tl.arange(0, BLOCK_S)
        s_mask = offs_s < NUM_STATES

        k_elem_ty = K_buf.dtype.element_ty
        v_elem_ty = V_buf.dtype.element_ty
        q_p = tl.load(Q_pos + offs_c, mask=c_mask, other=0.0).to(k_elem_ty).to(tl.float32)
        logits_p = tl.full([BLOCK_S], -1.0e30, dtype=tl.float32)

        if IS_DIFF:
            q_n = tl.load(Q_neg + offs_c, mask=c_mask, other=0.0).to(k_elem_ty).to(tl.float32)
            logits_n = tl.full([BLOCK_S], -1.0e30, dtype=tl.float32)
            lam_logit = tl.load(LamLogit_ptr).to(tl.float32)
            lam = LAMBDA_MAX * tl.sigmoid(lam_logit)
            inv_one_minus_lam = 1.0 / (1.0 - lam)

        for s in range(0, NUM_STATES):
            k_s = tl.load(K_buf + s * stride_ks + pid_n * stride_kn + offs_c, mask=c_mask, other=0.0).to(tl.float32)
            pb_s = tl.load(PosBias + s).to(tl.float32)
            lp = tl.sum(k_s * q_p, axis=0) * INV_SQRT_D + pb_s
            logits_p = tl.where(offs_s == s, lp, logits_p)
            if IS_DIFF:
                nb_s = tl.load(NegBias + s).to(tl.float32)
                ln = tl.sum(k_s * q_n, axis=0) * INV_SQRT_D + nb_s
                logits_n = tl.where(offs_s == s, ln, logits_n)

        m_p = tl.max(logits_p, axis=0)
        exp_p = tl.where(s_mask, tl.exp(logits_p - m_p), 0.0)
        alpha_p = exp_p / tl.sum(exp_p, axis=0)

        if IS_DIFF:
            m_n = tl.max(logits_n, axis=0)
            exp_n = tl.where(s_mask, tl.exp(logits_n - m_n), 0.0)
            alpha_n = exp_n / tl.sum(exp_n, axis=0)
            w_vec = (alpha_p - lam * alpha_n) * inv_one_minus_lam
        else:
            w_vec = alpha_p

        if SAVE_FOR_BWD:
            tl.store(AlphaPos_out + offs_s * N_TOK + pid_n, alpha_p, mask=s_mask)
            if IS_DIFF:
                tl.store(AlphaNeg_out + offs_s * N_TOK + pid_n, alpha_n, mask=s_mask)

        out_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for s in range(0, NUM_STATES):
            w_s = tl.sum(tl.where(offs_s == s, w_vec, 0.0), axis=0)
            w_cast = w_s.to(v_elem_ty).to(tl.float32)
            v_s = tl.load(V_buf + s * stride_vs + pid_n * stride_vn + offs_c, mask=c_mask, other=0.0).to(tl.float32)
            out_acc += w_cast * v_s

        tl.store(Out + pid_n * stride_on + offs_c, out_acc.to(Out.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _diff_attn_res_bwd_token_kernel(
        GradOut,
        V_buf,
        Q_pos,
        Q_neg,
        LamLogit_ptr,
        AlphaPos,
        AlphaNeg,
        GradV_out,
        GradK_out,
        GradLogitsPos_out,
        GradLogitsNeg_out,
        GradLam_out,
        stride_gon,
        stride_vs,
        stride_vn,
        stride_gvs,
        stride_gvn,
        stride_gks,
        stride_gkn,
        N_TOK,
        DIM: tl.constexpr,
        NUM_STATES: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
        INV_SQRT_D: tl.constexpr,
        LAMBDA_MAX: tl.constexpr,
        IS_DIFF: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        offs_c = tl.arange(0, BLOCK_C)
        c_mask = offs_c < DIM
        offs_s = tl.arange(0, BLOCK_S)
        s_mask = offs_s < NUM_STATES

        v_elem_ty = V_buf.dtype.element_ty
        k_elem_ty = GradK_out.dtype.element_ty

        go = tl.load(GradOut + pid_n * stride_gon + offs_c, mask=c_mask, other=0.0).to(v_elem_ty).to(tl.float32)
        q_p = tl.load(Q_pos + offs_c, mask=c_mask, other=0.0).to(k_elem_ty).to(tl.float32)
        alpha_p = tl.load(AlphaPos + offs_s * N_TOK + pid_n, mask=s_mask, other=0.0).to(tl.float32)

        if IS_DIFF:
            q_n = tl.load(Q_neg + offs_c, mask=c_mask, other=0.0).to(k_elem_ty).to(tl.float32)
            alpha_n = tl.load(AlphaNeg + offs_s * N_TOK + pid_n, mask=s_mask, other=0.0).to(tl.float32)
            lam_logit = tl.load(LamLogit_ptr).to(tl.float32)
            sig_lam = tl.sigmoid(lam_logit)
            lam = LAMBDA_MAX * sig_lam
            inv_one_minus_lam = 1.0 / (1.0 - lam)
            w_vec = (alpha_p - lam * alpha_n) * inv_one_minus_lam
        else:
            w_vec = alpha_p

        gw_vec = tl.zeros([BLOCK_S], dtype=tl.float32)
        for s in range(0, NUM_STATES):
            w_s = tl.sum(tl.where(offs_s == s, w_vec, 0.0), axis=0)
            w_cast = w_s.to(v_elem_ty).to(tl.float32)
            v_s = tl.load(V_buf + s * stride_vs + pid_n * stride_vn + offs_c, mask=c_mask, other=0.0).to(tl.float32)
            gw_s = tl.sum(go * v_s, axis=0)
            gw_vec = tl.where(offs_s == s, gw_s, gw_vec)
            gv_s = (w_cast * go).to(v_elem_ty)
            tl.store(GradV_out + s * stride_gvs + pid_n * stride_gvn + offs_c, gv_s, mask=c_mask)

        if IS_DIFF:
            ga_p = gw_vec * inv_one_minus_lam
            ga_n = (-lam * gw_vec) * inv_one_minus_lam
            dot_p = tl.sum(alpha_p * ga_p, axis=0)
            dot_n = tl.sum(alpha_n * ga_n, axis=0)
            gl_p = tl.where(s_mask, alpha_p * (ga_p - dot_p), 0.0)
            gl_n = tl.where(s_mask, alpha_n * (ga_n - dot_n), 0.0)

            dlam_n = (
                tl.sum(gw_vec * (alpha_p - alpha_n), axis=0)
                * inv_one_minus_lam
                * inv_one_minus_lam
                * LAMBDA_MAX
                * sig_lam
                * (1.0 - sig_lam)
            )
            tl.store(GradLam_out + pid_n, dlam_n)
            tl.store(GradLogitsPos_out + offs_s * N_TOK + pid_n, gl_p, mask=s_mask)
            tl.store(GradLogitsNeg_out + offs_s * N_TOK + pid_n, gl_n, mask=s_mask)
        else:
            dot_p = tl.sum(alpha_p * gw_vec, axis=0)
            gl_p = tl.where(s_mask, alpha_p * (gw_vec - dot_p), 0.0)
            tl.store(GradLogitsPos_out + offs_s * N_TOK + pid_n, gl_p, mask=s_mask)

        for s in range(0, NUM_STATES):
            glp_s = tl.sum(tl.where(offs_s == s, gl_p, 0.0), axis=0)
            if IS_DIFF:
                gln_s = tl.sum(tl.where(offs_s == s, gl_n, 0.0), axis=0)
                gk_s = ((glp_s * q_p + gln_s * q_n) * INV_SQRT_D).to(k_elem_ty)
            else:
                gk_s = ((glp_s * q_p) * INV_SQRT_D).to(k_elem_ty)
            tl.store(GradK_out + s * stride_gks + pid_n * stride_gkn + offs_c, gk_s, mask=c_mask)


class CumulativeBankWorkspace:
    """
    Append-only pre-allocated contiguous depth bank `(v_buf, k_buf)` of shape `(max_states, B * T, C)`
    for `DepthResidualRouter` (`attn_res` / `diff_attn_res`), eliminating O(S^2) `torch.stack` copies
    while preserving full autograd connectivity across all prior layer outputs and RMSNorm keys.
    """

    def __init__(
        self,
        max_states: int,
        bsz: int,
        seq_len: int,
        dim: int,
        dtype: torch.dtype,
        device: torch.device,
        allocate_buffers: bool = True,
    ) -> None:
        self.bsz = bsz
        self.seq_len = seq_len
        self.n_tok = bsz * seq_len
        self.dim = dim
        self.dtype = dtype
        self.device = device
        self.allocate_buffers = allocate_buffers
        if allocate_buffers:
            self.v_buf: torch.Tensor | None = torch.empty((max_states, self.n_tok, dim), dtype=dtype, device=device)
            self.k_buf: torch.Tensor | None = torch.empty((max_states, self.n_tok, dim), dtype=dtype, device=device)
        else:
            self.v_buf = None
            self.k_buf = None
        self.v_list: list[torch.Tensor] = []
        self.k_list: list[torch.Tensor] = []

    def append(self, v_state: torch.Tensor, k_state: torch.Tensor) -> None:
        idx = len(self.v_list)
        if self.v_buf is not None and self.k_buf is not None:
            with torch.no_grad():
                self.v_buf[idx].copy_(v_state.detach().reshape(self.n_tok, self.dim))
                self.k_buf[idx].copy_(k_state.detach().reshape(self.n_tok, self.dim))
        self.v_list.append(v_state)
        self.k_list.append(k_state)

    def branch_from_prefix(
        self,
        prefix_len: int,
        extra_states: int,
        *,
        detach_prefix: bool = False,
    ) -> CumulativeBankWorkspace:
        # Fast zero-copy reuse when extending the full prefix in-place without detaching
        if (
            not detach_prefix
            and prefix_len == len(self.v_list)
            and (self.v_buf is None or self.v_buf.shape[0] >= prefix_len + extra_states)
        ):
            return self

        child = CumulativeBankWorkspace(
            max_states=prefix_len + extra_states,
            bsz=self.bsz,
            seq_len=self.seq_len,
            dim=self.dim,
            dtype=self.dtype,
            device=self.device,
            allocate_buffers=self.allocate_buffers,
        )
        if self.v_buf is not None and self.k_buf is not None and child.v_buf is not None and child.k_buf is not None:
            with torch.no_grad():
                child.v_buf[:prefix_len].copy_(self.v_buf[:prefix_len])
                child.k_buf[:prefix_len].copy_(self.k_buf[:prefix_len])
        if detach_prefix:
            child.v_list = [t.detach() for t in self.v_list[:prefix_len]]
            child.k_list = [t.detach() for t in self.k_list[:prefix_len]]
        else:
            child.v_list = list(self.v_list[:prefix_len])
            child.k_list = list(self.k_list[:prefix_len])
        return child

    def __len__(self) -> int:
        return len(self.v_list)


def _run_triton_diff_attn_res_fwd(
    v_buf: torch.Tensor,
    k_buf: torch.Tensor,
    num_states: int,
    q_pos: torch.Tensor,
    q_neg: torch.Tensor | None,
    pos_bias: torch.Tensor,
    neg_bias: torch.Tensor | None,
    lam_logit: torch.Tensor | None,
    lambda_max: float,
    is_diff: bool,
    save_for_bwd: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_tok, dim = v_buf.shape[1], v_buf.shape[2]
    block_c = max(32, triton.next_power_of_2(dim))
    block_s = max(16, triton.next_power_of_2(num_states))
    num_warps = 8 if block_c >= 1024 else 4

    out = torch.empty((n_tok, dim), device=v_buf.device, dtype=v_buf.dtype)
    if save_for_bwd:
        alpha_p = torch.empty((num_states, n_tok), device=v_buf.device, dtype=torch.float32)
        alpha_n = torch.empty((num_states, n_tok), device=v_buf.device, dtype=torch.float32) if is_diff else alpha_p
    else:
        alpha_p = out  # dummy pointer, never accessed when SAVE_FOR_BWD=False
        alpha_n = out

    q_neg_arg = q_neg if (is_diff and q_neg is not None) else q_pos
    neg_bias_arg = neg_bias if (is_diff and neg_bias is not None) else pos_bias
    lam_arg = lam_logit if (is_diff and lam_logit is not None) else pos_bias

    _diff_attn_res_fwd_kernel[(n_tok,)](
        v_buf,
        k_buf,
        q_pos.contiguous(),
        q_neg_arg.contiguous(),
        pos_bias.contiguous(),
        neg_bias_arg.contiguous(),
        lam_arg,
        out,
        alpha_p,
        alpha_n,
        v_buf.stride(0),
        v_buf.stride(1),
        k_buf.stride(0),
        k_buf.stride(1),
        out.stride(0),
        N_TOK=n_tok,
        DIM=dim,
        NUM_STATES=num_states,
        BLOCK_S=block_s,
        BLOCK_C=block_c,
        INV_SQRT_D=1.0 / math.sqrt(float(dim)),
        LAMBDA_MAX=float(lambda_max),
        IS_DIFF=is_diff,
        SAVE_FOR_BWD=save_for_bwd,
        num_warps=num_warps,
    )
    if save_for_bwd:
        return out, alpha_p, (alpha_n if is_diff else None)
    return out, None, None


class _TritonDiffAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        v_buf: torch.Tensor,
        k_buf: torch.Tensor,
        bsz: int,
        seq_len: int,
        num_states: int,
        lambda_max: float,
        is_diff: bool,
        q_pos: torch.Tensor,
        q_neg_or_dummy: torch.Tensor,
        pos_bias_row: torch.Tensor,
        neg_bias_or_dummy: torch.Tensor,
        lam_logit_or_dummy: torch.Tensor,
        *vk_tensors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_flat, alpha_p, alpha_n = _run_triton_diff_attn_res_fwd(
            v_buf=v_buf,
            k_buf=k_buf,
            num_states=num_states,
            q_pos=q_pos,
            q_neg=q_neg_or_dummy if is_diff else None,
            pos_bias=pos_bias_row,
            neg_bias=neg_bias_or_dummy if is_diff else None,
            lam_logit=lam_logit_or_dummy if is_diff else None,
            lambda_max=lambda_max,
            is_diff=is_diff,
            save_for_bwd=True,
        )
        assert alpha_p is not None
        alpha_n_saved = alpha_n if (is_diff and alpha_n is not None) else alpha_p
        ctx.v_buf = v_buf
        ctx.k_buf = k_buf
        ctx.bsz = bsz
        ctx.seq_len = seq_len
        ctx.num_states = num_states
        ctx.lambda_max = float(lambda_max)
        ctx.is_diff = bool(is_diff)
        ctx.pos_bias_len = int(pos_bias_row.shape[0])
        ctx.v_dtypes = [t.dtype for t in vk_tensors[:num_states]]
        ctx.k_dtypes = [t.dtype for t in vk_tensors[num_states:]]
        ctx.save_for_backward(q_pos, q_neg_or_dummy, lam_logit_or_dummy, alpha_p, alpha_n_saved)
        ctx.mark_non_differentiable(alpha_p, alpha_n_saved)
        return out_flat.view(bsz, seq_len, v_buf.shape[2]), alpha_p, alpha_n_saved

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_ap: torch.Tensor | None, _grad_an: torch.Tensor | None):  # type: ignore[override]
        q_pos, q_neg_or_dummy, lam_logit_or_dummy, alpha_p, alpha_n_saved = ctx.saved_tensors
        v_buf: torch.Tensor = ctx.v_buf
        k_buf: torch.Tensor = ctx.k_buf
        bsz: int = ctx.bsz
        seq_len: int = ctx.seq_len
        num_states: int = ctx.num_states
        is_diff: bool = ctx.is_diff
        lambda_max: float = ctx.lambda_max

        n_tok = bsz * seq_len
        dim = v_buf.shape[2]
        inv_sqrt_d = 1.0 / math.sqrt(float(dim))
        block_c = max(32, triton.next_power_of_2(dim))
        block_s = max(16, triton.next_power_of_2(num_states))
        num_warps = 8 if block_c >= 1024 else 4

        go_flat = grad_out.contiguous().view(n_tok, dim)
        grad_v = torch.empty((num_states, n_tok, dim), device=v_buf.device, dtype=v_buf.dtype)
        grad_k = torch.empty((num_states, n_tok, dim), device=k_buf.device, dtype=k_buf.dtype)
        gl_pos = torch.empty((num_states, n_tok), device=v_buf.device, dtype=torch.float32)
        gl_neg = torch.empty((num_states, n_tok), device=v_buf.device, dtype=torch.float32) if is_diff else gl_pos
        grad_lam_vec = torch.empty((n_tok,), device=v_buf.device, dtype=torch.float32) if is_diff else gl_pos[:1].view(-1)

        _diff_attn_res_bwd_token_kernel[(n_tok,)](
            go_flat,
            v_buf,
            q_pos.contiguous(),
            q_neg_or_dummy.contiguous() if is_diff else q_pos.contiguous(),
            lam_logit_or_dummy,
            alpha_p,
            alpha_n_saved,
            grad_v,
            grad_k,
            gl_pos,
            gl_neg,
            grad_lam_vec,
            go_flat.stride(0),
            v_buf.stride(0),
            v_buf.stride(1),
            grad_v.stride(0),
            grad_v.stride(1),
            grad_k.stride(0),
            grad_k.stride(1),
            N_TOK=n_tok,
            DIM=dim,
            NUM_STATES=num_states,
            BLOCK_S=block_s,
            BLOCK_C=block_c,
            INV_SQRT_D=inv_sqrt_d,
            LAMBDA_MAX=lambda_max,
            IS_DIFF=is_diff,
            num_warps=num_warps,
        )

        k_flat = k_buf[:num_states].reshape(num_states * n_tok, dim)
        if is_diff:
            gl_pair = torch.stack((gl_pos.reshape(-1), gl_neg.reshape(-1)), dim=0) * inv_sqrt_d
            if k_flat.dtype == torch.float32:
                gq_pair = gl_pair @ k_flat
            else:
                gq_pair = (gl_pair.to(dtype=k_flat.dtype) @ k_flat).float()
            grad_q_pos = gq_pair[0].to(dtype=q_pos.dtype)
            grad_q_neg: torch.Tensor | None = gq_pair[1].to(dtype=q_neg_or_dummy.dtype)
        else:
            gl_1 = (gl_pos.reshape(1, -1) * inv_sqrt_d)
            if k_flat.dtype == torch.float32:
                gq_1 = gl_1 @ k_flat
            else:
                gq_1 = (gl_1.to(dtype=k_flat.dtype) @ k_flat).float()
            grad_q_pos = gq_1.squeeze(0).to(dtype=q_pos.dtype)
            grad_q_neg = None

        grad_pos_bias = torch.zeros((ctx.pos_bias_len,), device=v_buf.device, dtype=q_pos.dtype)
        grad_pos_bias[:num_states] = gl_pos.sum(dim=1).to(dtype=q_pos.dtype)

        if is_diff:
            grad_neg_bias: torch.Tensor | None = torch.zeros((ctx.pos_bias_len,), device=v_buf.device, dtype=q_neg_or_dummy.dtype)
            grad_neg_bias[:num_states] = gl_neg.sum(dim=1).to(dtype=q_neg_or_dummy.dtype)
            grad_lam_logit: torch.Tensor | None = grad_lam_vec.sum().to(dtype=lam_logit_or_dummy.dtype)
        else:
            grad_neg_bias = None
            grad_lam_logit = None

        needs = ctx.needs_input_grad
        base_offset = 12
        grad_vs = tuple(
            (grad_v[s].view(bsz, seq_len, dim).to(dtype=ctx.v_dtypes[s]) if needs[base_offset + s] else None)
            for s in range(num_states)
        )
        grad_ks = tuple(
            (grad_k[s].view(bsz, seq_len, dim).to(dtype=ctx.k_dtypes[s]) if needs[base_offset + num_states + s] else None)
            for s in range(num_states)
        )
        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            grad_q_pos if needs[7] else None,
            grad_q_neg if (is_diff and needs[8]) else None,
            grad_pos_bias if needs[9] else None,
            grad_neg_bias if (is_diff and needs[10]) else None,
            grad_lam_logit if (is_diff and needs[11]) else None,
            *grad_vs,
            *grad_ks,
        )


class DepthResidualRouter(nn.Module):
    """
    Routes hidden states across network depth and recurrent loops.

    Modes:
      - 'standard': Identity pass-through of the latest state h_s (standard PreNorm residual).
      - 'attn_res': Full Attention Residuals (Kimi-style convex softmax over all prior states h_{0..s}).
      - 'diff_attn_res': Affine-Constrained Differential Attention Residuals:
            w_tilde = (alpha_pos - lambda_s * alpha_neg) / (1 - lambda_s),  with sum(w_tilde) == 1.
        Allows signed depth combinations:
          * Extrapolation / momentum (e.g. 1.5 * h_s - 0.5 * h_{s-1}) to cure looped under-stepping.
          * Subtraction of stale early-layer surface features (-lambda * h_0).
          * Zero readout blindspot since final readout also attends across the full state bank.
    """

    def __init__(
        self,
        config: DiffLoopConfig,
        num_read_sites: int,
        site_recency_indices: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mode = config.residual_mode
        self.dim = config.dim
        self.num_read_sites = num_read_sites
        self.lambda_max = config.diff_res_lambda_max
        self.site_recency_indices = site_recency_indices
        max_bank_len = (
            max(site_recency_indices) + 2
            if site_recency_indices
            else (num_read_sites + 1)
        )
        self.max_bank_len = max(num_read_sites + 1, max_bank_len)

        if self.mode == "standard":
            self.key_norm = None
            self.q_pos = None
            self.q_neg = None
            self.pos_lag_bias = None
            self.neg_lag_bias = None
            self.lambda_logit = None
            return

        self.key_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        # Each read site s reads from prior states in bank: [h_0, h_1, ..., h_last]
        self.q_pos = nn.Parameter(torch.zeros(num_read_sites, config.dim))
        self.q_pos._no_muon = True  # type: ignore[attr-defined]
        self.pos_lag_bias = nn.Parameter(torch.zeros(num_read_sites, self.max_bank_len))
        self.pos_lag_bias._no_muon = True  # type: ignore[attr-defined]

        if self.mode == "diff_attn_res":
            self.q_neg = nn.Parameter(torch.zeros(num_read_sites, config.dim))
            self.q_neg._no_muon = True  # type: ignore[attr-defined]
            self.neg_lag_bias = nn.Parameter(torch.zeros(num_read_sites, self.max_bank_len))
            self.neg_lag_bias._no_muon = True  # type: ignore[attr-defined]
            self.lambda_logit = nn.Parameter(torch.empty(num_read_sites))
            self.lambda_logit._no_muon = True  # type: ignore[attr-defined]
        else:
            self.q_neg = None
            self.neg_lag_bias = None
            self.lambda_logit = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.mode == "standard":
            return
        assert self.q_pos is not None and self.pos_lag_bias is not None
        nn.init.normal_(self.q_pos, mean=0.0, std=0.02)
        nn.init.zeros_(self.pos_lag_bias)
        with torch.no_grad():
            # Favor the latest state at initialization so step-0 behaves smoothly like standard residual
            for s in range(self.num_read_sites):
                rec_idx = self.site_recency_indices[s] if self.site_recency_indices is not None else s
                self.pos_lag_bias[s, rec_idx] = self.config.diff_res_recency_bias

        if self.mode == "diff_attn_res":
            assert self.q_neg is not None and self.neg_lag_bias is not None and self.lambda_logit is not None
            nn.init.normal_(self.q_neg, mean=0.0, std=0.02)
            nn.init.zeros_(self.neg_lag_bias)
            init_ratio = self.config.diff_res_lambda_init / self.lambda_max
            with torch.no_grad():
                self.lambda_logit.fill_(_inv_sigmoid(init_ratio))

    def create_workspace(self, max_states: int, h0: torch.Tensor) -> CumulativeBankWorkspace:
        bsz, seq_len, _ = h0.shape
        ws = CumulativeBankWorkspace(
            max_states=max_states,
            bsz=bsz,
            seq_len=seq_len,
            dim=self.dim,
            dtype=h0.dtype,
            device=h0.device,
            allocate_buffers=(self.mode != "standard"),
        )
        ws.append(h0, self.make_key(h0))
        return ws

    def read_buffer_inference(
        self,
        v_buf: torch.Tensor,
        k_buf: torch.Tensor,
        num_states: int,
        site_idx: int,
    ) -> torch.Tensor:
        """
        Zero-stack, zero-allocation inference depth readout from pre-allocated `(max_states, N_tok, C)` buffers.
        100% static-shape & `torch.cuda.CUDAGraph` safe!
        """
        if self.mode == "standard" or num_states <= 1:
            return v_buf[num_states - 1]
        assert self.q_pos is not None and self.pos_lag_bias is not None
        is_diff = self.mode == "diff_attn_res"
        can_triton = HAS_TRITON and v_buf.is_cuda and self.dim <= 2048 and num_states <= 64
        if can_triton:
            out_flat, _, _ = _run_triton_diff_attn_res_fwd(
                v_buf=v_buf,
                k_buf=k_buf,
                num_states=num_states,
                q_pos=self.q_pos[site_idx],
                q_neg=(self.q_neg[site_idx] if (is_diff and self.q_neg is not None) else None),
                pos_bias=self.pos_lag_bias[site_idx],
                neg_bias=(self.neg_lag_bias[site_idx] if (is_diff and self.neg_lag_bias is not None) else None),
                lam_logit=(self.lambda_logit[site_idx] if (is_diff and self.lambda_logit is not None) else None),
                lambda_max=self.lambda_max,
                is_diff=is_diff,
                save_for_bwd=False,
            )
            return out_flat

        v_slice = v_buf[:num_states]
        k_slice = k_buf[:num_states]
        inv_sqrt_d = 1.0 / math.sqrt(self.dim)
        q_p = self.q_pos[site_idx].to(dtype=k_slice.dtype)
        logits_pos = torch.einsum("snc,c->sn", k_slice, q_p).float() * inv_sqrt_d
        logits_pos = logits_pos + self.pos_lag_bias[site_idx, :num_states].float().unsqueeze(1)
        alpha_pos = F.softmax(logits_pos, dim=0)
        if is_diff:
            assert self.q_neg is not None and self.neg_lag_bias is not None and self.lambda_logit is not None
            q_n = self.q_neg[site_idx].to(dtype=k_slice.dtype)
            logits_neg = torch.einsum("snc,c->sn", k_slice, q_n).float() * inv_sqrt_d
            logits_neg = logits_neg + self.neg_lag_bias[site_idx, :num_states].float().unsqueeze(1)
            alpha_neg = F.softmax(logits_neg, dim=0)
            lam = self.lambda_max * torch.sigmoid(self.lambda_logit[site_idx].float())
            weights = (alpha_pos - lam * alpha_neg) / (1.0 - lam)
        else:
            weights = alpha_pos
        return torch.einsum("sn,snc->nc", weights.to(dtype=v_slice.dtype), v_slice)

    def read(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        site_idx: int,
        collect_stats: bool = True,
        workspace: CumulativeBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        bank: list of length (S) where each tensor has shape (B, T, C).
        site_idx: index in [0, num_read_sites - 1].
        Uses zero-copy `CumulativeBankWorkspace` + Fused Triton kernel when `workspace` is provided on CUDA.
        """
        if self.mode == "standard" or len(bank) == 1:
            return bank[-1], {}

        num_states = len(bank)
        is_diff = self.mode == "diff_attn_res"
        can_triton_ws = (
            workspace is not None
            and workspace.v_buf is not None
            and workspace.k_buf is not None
            and HAS_TRITON
            and workspace.v_buf.is_cuda
            and self.dim <= 2048
            and num_states <= 64
        )
        if can_triton_ws:
            assert workspace is not None and workspace.v_buf is not None and workspace.k_buf is not None
            assert self.q_pos is not None and self.pos_lag_bias is not None
            bsz, seq_len = workspace.bsz, workspace.seq_len
            stats: dict[str, float] = {}
            q_pos_s = self.q_pos[site_idx]
            pos_bias_s = self.pos_lag_bias[site_idx]
            q_neg_s = self.q_neg[site_idx] if (is_diff and self.q_neg is not None) else q_pos_s
            neg_bias_s = self.neg_lag_bias[site_idx] if (is_diff and self.neg_lag_bias is not None) else pos_bias_s
            lam_s = self.lambda_logit[site_idx] if (is_diff and self.lambda_logit is not None) else pos_bias_s[:1].squeeze(0)

            if torch.is_grad_enabled():
                out, alpha_p, alpha_n = _TritonDiffAttnResFn.apply(
                    workspace.v_buf,
                    workspace.k_buf,
                    bsz,
                    seq_len,
                    num_states,
                    self.lambda_max,
                    is_diff,
                    q_pos_s,
                    q_neg_s,
                    pos_bias_s,
                    neg_bias_s,
                    lam_s,
                    *bank,
                    *normed_keys,
                )
            else:
                want_st = bool(is_diff and collect_stats and not torch.compiler.is_compiling())
                out_flat, alpha_p, alpha_n = _run_triton_diff_attn_res_fwd(
                    v_buf=workspace.v_buf,
                    k_buf=workspace.k_buf,
                    num_states=num_states,
                    q_pos=q_pos_s,
                    q_neg=(q_neg_s if is_diff else None),
                    pos_bias=pos_bias_s,
                    neg_bias=(neg_bias_s if is_diff else None),
                    lam_logit=(lam_s if is_diff else None),
                    lambda_max=self.lambda_max,
                    is_diff=is_diff,
                    save_for_bwd=want_st,
                )
                out = out_flat.view(bsz, seq_len, self.dim)

            if is_diff and collect_stats and not torch.compiler.is_compiling() and alpha_p is not None and alpha_n is not None:
                lam_val = self.lambda_max * torch.sigmoid(lam_s.detach().float())
                w_det = (alpha_p.detach() - lam_val * alpha_n.detach()) / (1.0 - lam_val)
                stats["res_lambda"] = float(lam_val.item())
                stats["res_neg_mass"] = float(w_det.clamp(max=0.0).abs().sum(dim=0).mean().item())
                stats["res_latest_weight"] = float(w_det[-1].mean().item())
                stats["res_stem_weight"] = float(w_det[0].mean().item())

            return out, stats

        # Reference / CPU fallback path
        v_stack = torch.stack(bank, dim=0)
        k_stack = torch.stack(normed_keys, dim=0)
        inv_sqrt_d = 1.0 / math.sqrt(self.dim)

        q_p = self.q_pos[site_idx].to(dtype=k_stack.dtype)  # type: ignore[index]
        logits_pos = torch.einsum("sbtc,c->sbt", k_stack, q_p).float() * inv_sqrt_d
        logits_pos = logits_pos + self.pos_lag_bias[site_idx, :num_states].float().view(num_states, 1, 1)  # type: ignore[index]
        alpha_pos = F.softmax(logits_pos, dim=0)  # (S, B, T)

        stats = {}
        if self.mode == "attn_res":
            weights = alpha_pos
        else:
            q_n = self.q_neg[site_idx].to(dtype=k_stack.dtype)  # type: ignore[index]
            logits_neg = torch.einsum("sbtc,c->sbt", k_stack, q_n).float() * inv_sqrt_d
            logits_neg = logits_neg + self.neg_lag_bias[site_idx, :num_states].float().view(num_states, 1, 1)  # type: ignore[index]
            alpha_neg = F.softmax(logits_neg, dim=0)

            lam = self.lambda_max * torch.sigmoid(self.lambda_logit[site_idx].float())  # type: ignore[index]
            weights = (alpha_pos - lam * alpha_neg) / (1.0 - lam)

            if collect_stats and not torch.compiler.is_compiling():
                stats["res_lambda"] = float(lam.detach().item())
                stats["res_neg_mass"] = float(weights.detach().clamp(max=0.0).abs().sum(dim=0).mean().item())
                stats["res_latest_weight"] = float(weights[-1].detach().mean().item())
                stats["res_stem_weight"] = float(weights[0].detach().mean().item())

        out = torch.einsum("sbt,sbtc->btc", weights.to(dtype=v_stack.dtype), v_stack)
        return out, stats

    def make_key(self, state: torch.Tensor) -> torch.Tensor:
        if self.key_norm is None:
            return state
        # Match weight dtype to compact activation dtype (BF16 under autocast) so PyTorch dispatches directly
        # to its single fused CUDA `rms_norm` kernel instead of unfused 6-kernel FP32 `layer_norm.cpp` fallback.
        w = self.key_norm.weight
        if w is not None and w.dtype != state.dtype and state.dtype in (torch.bfloat16, torch.float16):
            return F.rms_norm(state, self.key_norm.normalized_shape, w.to(dtype=state.dtype), self.key_norm.eps)
        return self.key_norm(state).to(dtype=state.dtype)


class DeltaBankWorkspace:
    """
    Append-only pre-allocated contiguous depth buffers (v_buf, k_buf) for zero-copy sublayer routing.
    Eliminates O(S^2) redundant `torch.stack` copies (~9.5 GB VRAM saved at S=25, B=4, T=2048, D=960)
    while keeping full autograd connectivity to every individual sublayer delta and normalized key.
    """

    def __init__(
        self,
        max_states: int,
        bsz: int,
        seq_len: int,
        groups: int,
        group_dim: int,
        key_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.groups = groups
        self.group_dim = group_dim
        self.key_dim = key_dim
        self.v_buf = torch.empty(
            (max_states, bsz, seq_len, groups, group_dim), dtype=dtype, device=device
        )
        self.k_buf = torch.empty(
            (max_states, bsz, seq_len, groups, key_dim), dtype=dtype, device=device
        )
        self.v_list: list[torch.Tensor] = []
        self.k_list: list[torch.Tensor] = []

    def append(self, v_state: torch.Tensor, k_state: torch.Tensor) -> None:
        idx = len(self.v_list)
        bsz, seq_len, _ = v_state.shape
        with torch.no_grad():
            self.v_buf[idx].copy_(v_state.detach().view(bsz, seq_len, self.groups, self.group_dim))
            self.k_buf[idx].copy_(k_state.detach())
        self.v_list.append(v_state)
        self.k_list.append(k_state)

    def __len__(self) -> int:
        return len(self.v_list)


class _SharedKeyLogitsFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        k_buf: torch.Tensor,
        q: torch.Tensor,
        is_dynamic: bool,
        *k_tensors: torch.Tensor,
    ) -> torch.Tensor:
        num_states = len(k_tensors)
        k_slice = k_buf[:num_states]  # (S, B, T, G, K_d), zero-copy slice
        q_cast = q.to(dtype=k_slice.dtype)
        if is_dynamic:
            logits = torch.einsum("sbtgk,btgk->sbtg", k_slice, q_cast).float()
        else:
            logits = torch.einsum("sbtgk,gk->sbtg", k_slice, q_cast).float()
        ctx.k_buf = k_buf
        ctx.num_states = num_states
        ctx.is_dynamic = is_dynamic
        ctx.q_dtype = q.dtype
        ctx.k_dtypes = [kt.dtype for kt in k_tensors]
        ctx.save_for_backward(q_cast)
        return logits

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):  # type: ignore[override]
        (q_cast,) = ctx.saved_tensors
        num_states: int = ctx.num_states
        k_slice = ctx.k_buf[:num_states]
        gl = grad_logits.to(dtype=k_slice.dtype)

        if ctx.is_dynamic:
            grad_q = torch.einsum("sbtg,sbtgk->btgk", gl, k_slice).to(dtype=ctx.q_dtype)
            grad_k_all = gl.unsqueeze(-1) * q_cast.unsqueeze(0)
        else:
            grad_q = torch.einsum("sbtg,sbtgk->gk", gl, k_slice).to(dtype=ctx.q_dtype)
            grad_k_all = gl.unsqueeze(-1) * q_cast.view(1, 1, 1, *q_cast.shape)

        grad_ks = tuple(
            gk.to(dtype=dt) for gk, dt in zip(grad_k_all.unbind(dim=0), ctx.k_dtypes)
        )
        return (None, grad_q, None, *grad_ks)


class _SharedValueMixFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        v_buf: torch.Tensor,
        weights: torch.Tensor,
        *v_tensors: torch.Tensor,
    ) -> torch.Tensor:
        num_states = len(v_tensors)
        v_slice = v_buf[:num_states]  # (S, B, T, G, d_g), zero-copy slice
        _, bsz, seq_len, groups, group_dim = v_slice.shape
        w_cast = weights.to(dtype=v_slice.dtype)
        out = torch.einsum("sbtg,sbtgd->btgd", w_cast, v_slice).reshape(
            bsz, seq_len, groups * group_dim
        )
        ctx.v_buf = v_buf
        ctx.num_states = num_states
        ctx.w_dtype = weights.dtype
        ctx.v_dtypes = [vt.dtype for vt in v_tensors]
        ctx.save_for_backward(w_cast)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        (w_cast,) = ctx.saved_tensors
        num_states: int = ctx.num_states
        v_slice = ctx.v_buf[:num_states]
        _, bsz, seq_len, groups, group_dim = v_slice.shape
        go = grad_out.to(dtype=v_slice.dtype).view(bsz, seq_len, groups, group_dim)

        grad_weights = torch.einsum("btgd,sbtgd->sbtg", go, v_slice).to(dtype=ctx.w_dtype)
        grad_v_all = (w_cast.unsqueeze(-1) * go.unsqueeze(0)).reshape(
            num_states, bsz, seq_len, groups * group_dim
        )
        grad_vs = tuple(
            gv.to(dtype=dt) for gv, dt in zip(grad_v_all.unbind(dim=0), ctx.v_dtypes)
        )
        return (None, grad_weights, *grad_vs)


class SublayerDeltaRouter(nn.Module):
    """
    Multi-Group Sublayer Raw-Delta Residual Router (Round 4: MHAR / Diff-MHAR v2 / RD-Dyn-Diff-MHAR).

    Fixes the three structural bottlenecks of block-level cumulative `DepthResidualRouter`:
      1. Raw Sublayer Delta Bank [v_0 = h_0, v_1 = Delta_{attn,0}, v_2 = Delta_{ffn,0}, ...]:
         Eliminates the cumulative-bank affine lock (`M3Former` Lemma 1) that previously pinned the
         coefficient on initial token embedding h_0 identically to +1.0 at every depth.
      2. Unthrottled Multi-Group Routing (`Kimi AttnRes 2603.15031` + `MHAR 2607.27230`):
         Splits width D into G channel groups (d_g = D // G), uses per-group RMSNorm keys, omits the
         1/sqrt(D) gradient throttle and recency lag-bias dead-zone, and zero-initializes w_pos.
      3. Modes:
         - 'kimi_mhar': Positive multi-group softmax routing over raw sublayer deltas.
         - 'diff_mhar_v2': Signed affine differential multi-group routing:
               w_tilde^{(g)} = (alpha_pos^{(g)} - lambda_s^{(g)} * alpha_neg^{(g)}) / (1 - lambda_s^{(g)})
           with zero-init w_pos and gently symmetry-broken w_neg (logit std ~ 0.15).
         - 'rd_dyn_diff_mhar': Adds tail-sliced low-rank keys r_g = d_g // lr_key_div (`LR-AttnRes 2607.09694`,
           -75% key-bank HBM traffic), zero-init token-dynamic low-rank query offsets Delta_q(k_latest),
           and Role-Decoupled Pre-Attention Q vs KV depth routing (`RD-AttnRes 2608.01075`).
    """

    def __init__(
        self,
        config: DiffLoopConfig,
        num_sublayer_sites: int,
        num_kv_sites: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        self.mode = config.residual_mode
        self.dim = config.dim
        self.groups = config.mhar_groups
        self.group_dim = config.dim // self.groups
        self.num_sublayer_sites = num_sublayer_sites
        self.num_kv_sites = num_kv_sites
        self.lambda_max = config.diff_res_lambda_max
        self.eps = config.norm_eps

        self.is_diff = self.mode in {"diff_mhar_v2", "rd_dyn_diff_mhar"}
        self.is_rd_dyn = self.mode == "rd_dyn_diff_mhar"
        self.key_dim = (self.group_dim // config.lr_key_div) if self.is_rd_dyn else self.group_dim
        self.flat_key_dim = self.groups * self.key_dim
        self.dyn_rank = config.dyn_query_rank

        self.key_gain = nn.Parameter(torch.ones(self.groups, self.key_dim))
        self.key_gain._no_muon = True  # type: ignore[attr-defined]

        # Main sublayer read sites: 2 * effective_depth + 1 (Pre-Attn, Pre-FFN for each block, plus Final Readout)
        self.w_pos = nn.Parameter(torch.zeros(num_sublayer_sites, self.groups, self.key_dim))
        self.w_pos._no_muon = True  # type: ignore[attr-defined]

        if self.is_diff:
            self.w_neg: nn.Parameter | None = nn.Parameter(
                torch.empty(num_sublayer_sites, self.groups, self.key_dim)
            )
            self.w_neg._no_muon = True  # type: ignore[attr-defined]
            self.lambda_logit: nn.Parameter | None = nn.Parameter(
                torch.empty(num_sublayer_sites, self.groups)
            )
            self.lambda_logit._no_muon = True  # type: ignore[attr-defined]
        else:
            self.w_neg = None
            self.lambda_logit = None

        if self.is_rd_dyn:
            self.dyn_w1: nn.Parameter | None = nn.Parameter(
                torch.empty(num_sublayer_sites, self.flat_key_dim, self.dyn_rank)
            )
            self.dyn_w1._no_muon = True  # type: ignore[attr-defined]
            self.dyn_w2: nn.Parameter | None = nn.Parameter(
                torch.zeros(num_sublayer_sites, self.dyn_rank, 2 * self.flat_key_dim)
            )
            self.dyn_w2._no_muon = True  # type: ignore[attr-defined]

            # Independent Role-Decoupled KV routing parameters at each block's Pre-Attention site
            self.kv_w_pos: nn.Parameter | None = nn.Parameter(
                torch.zeros(num_kv_sites, self.groups, self.key_dim)
            )
            self.kv_w_pos._no_muon = True  # type: ignore[attr-defined]
            self.kv_w_neg: nn.Parameter | None = nn.Parameter(
                torch.empty(num_kv_sites, self.groups, self.key_dim)
            )
            self.kv_w_neg._no_muon = True  # type: ignore[attr-defined]
            self.kv_lambda_logit: nn.Parameter | None = nn.Parameter(
                torch.empty(num_kv_sites, self.groups)
            )
            self.kv_lambda_logit._no_muon = True  # type: ignore[attr-defined]
            self.kv_dyn_w1: nn.Parameter | None = nn.Parameter(
                torch.empty(num_kv_sites, self.flat_key_dim, self.dyn_rank)
            )
            self.kv_dyn_w1._no_muon = True  # type: ignore[attr-defined]
            self.kv_dyn_w2: nn.Parameter | None = nn.Parameter(
                torch.zeros(num_kv_sites, self.dyn_rank, 2 * self.flat_key_dim)
            )
            self.kv_dyn_w2._no_muon = True  # type: ignore[attr-defined]
        else:
            self.dyn_w1 = None
            self.dyn_w2 = None
            self.kv_w_pos = None
            self.kv_w_neg = None
            self.kv_lambda_logit = None
            self.kv_dyn_w1 = None
            self.kv_dyn_w2 = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.key_gain)
        nn.init.zeros_(self.w_pos)

        # Keep initial negative-branch logit std ~ 0.15 across any key_dim (160 or 40) to break symmetry cleanly
        neg_std = 0.15 / math.sqrt(self.key_dim)
        init_ratio = self.config.diff_res_lambda_init / self.lambda_max
        init_lam_logit = _inv_sigmoid(init_ratio)

        if self.is_diff:
            assert self.w_neg is not None and self.lambda_logit is not None
            nn.init.normal_(self.w_neg, mean=0.0, std=neg_std)
            with torch.no_grad():
                self.lambda_logit.fill_(init_lam_logit)

        if self.is_rd_dyn:
            dyn_in_std = 1.0 / math.sqrt(self.flat_key_dim)
            assert (
                self.dyn_w1 is not None
                and self.dyn_w2 is not None
                and self.kv_w_pos is not None
                and self.kv_w_neg is not None
                and self.kv_lambda_logit is not None
                and self.kv_dyn_w1 is not None
                and self.kv_dyn_w2 is not None
            )
            nn.init.normal_(self.dyn_w1, mean=0.0, std=dyn_in_std)
            nn.init.zeros_(self.dyn_w2)

            nn.init.zeros_(self.kv_w_pos)
            nn.init.normal_(self.kv_w_neg, mean=0.0, std=neg_std)
            with torch.no_grad():
                self.kv_lambda_logit.fill_(init_lam_logit)
            nn.init.normal_(self.kv_dyn_w1, mean=0.0, std=dyn_in_std)
            nn.init.zeros_(self.kv_dyn_w2)

    def create_workspace(self, max_states: int, h0: torch.Tensor) -> DeltaBankWorkspace:
        bsz, seq_len, _ = h0.shape
        ws = DeltaBankWorkspace(
            max_states=max_states,
            bsz=bsz,
            seq_len=seq_len,
            groups=self.groups,
            group_dim=self.group_dim,
            key_dim=self.key_dim,
            dtype=h0.dtype,
            device=h0.device,
        )
        ws.append(h0, self.make_key(h0))
        return ws

    def make_key(self, state: torch.Tensor) -> torch.Tensor:
        """
        Maps a raw sublayer delta (B, T, D) to per-group RMS-normalized keys (B, T, G, key_dim).
        Uses native fused `F.rms_norm` so no intermediate FP32 `(B, T, G, key_dim)` activation is stored.
        """
        bsz, seq_len, _ = state.shape
        v_g = state.view(bsz, seq_len, self.groups, self.group_dim)
        if self.is_rd_dyn:
            v_g = v_g[..., -self.key_dim :]
        normed = F.rms_norm(v_g, (self.key_dim,), eps=self.eps)
        return (normed * self.key_gain.to(dtype=state.dtype).view(1, 1, self.groups, self.key_dim)).to(
            dtype=state.dtype
        )

    def _route_core(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        w_pos_s: torch.Tensor,
        w_neg_s: torch.Tensor | None,
        lam_logit_s: torch.Tensor | None,
        dyn_w1_s: torch.Tensor | None,
        dyn_w2_s: torch.Tensor | None,
        collect_stats: bool,
        stat_prefix: str = "res_",
        workspace: DeltaBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        if len(bank) == 1:
            return bank[0], None, {}

        bsz, seq_len, _ = bank[0].shape
        num_states = len(bank)
        act_dtype = normed_keys[-1].dtype

        if self.is_rd_dyn:
            assert dyn_w1_s is not None and dyn_w2_s is not None and w_neg_s is not None
            k_latest_flat = normed_keys[-1].reshape(bsz, seq_len, self.flat_key_dim)
            h_dyn = F.silu(torch.matmul(k_latest_flat, dyn_w1_s.to(dtype=act_dtype)))
            dq = torch.matmul(h_dyn, dyn_w2_s.to(dtype=act_dtype)).view(
                bsz, seq_len, 2, self.groups, self.key_dim
            )
            q_p = w_pos_s.to(dtype=act_dtype).view(1, 1, self.groups, self.key_dim) + dq[:, :, 0]
            q_n: torch.Tensor | None = (
                w_neg_s.to(dtype=act_dtype).view(1, 1, self.groups, self.key_dim) + dq[:, :, 1]
            )
            is_dyn = True
        else:
            q_p = w_pos_s.to(dtype=act_dtype)
            q_n = w_neg_s.to(dtype=act_dtype) if (self.is_diff and w_neg_s is not None) else None
            is_dyn = False

        if workspace is not None:
            logits_pos = _SharedKeyLogitsFn.apply(workspace.k_buf, q_p, is_dyn, *normed_keys)
            logits_neg: torch.Tensor | None = (
                _SharedKeyLogitsFn.apply(workspace.k_buf, q_n, is_dyn, *normed_keys)
                if q_n is not None
                else None
            )
        else:
            k_stack = torch.stack(normed_keys, dim=0)
            eq = "sbtgk,btgk->sbtg" if is_dyn else "sbtgk,gk->sbtg"
            logits_pos = torch.einsum(eq, k_stack, q_p).float()
            logits_neg = torch.einsum(eq, k_stack, q_n).float() if q_n is not None else None

        alpha_pos = F.softmax(logits_pos, dim=0)  # (S, B, T, G)

        if not self.is_diff:
            weights = alpha_pos
            lam_val: torch.Tensor | None = None
        else:
            assert logits_neg is not None and lam_logit_s is not None
            alpha_neg = F.softmax(logits_neg, dim=0)
            lam_g = self.lambda_max * torch.sigmoid(lam_logit_s.float())  # (G,)
            lam_view = lam_g.view(1, 1, 1, self.groups)
            weights = (alpha_pos - lam_view * alpha_neg) / (1.0 - lam_view)
            lam_val = lam_g

        stats: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            w_det = weights.detach()
            if lam_val is not None:
                stats[f"{stat_prefix}lambda"] = float(lam_val.detach().mean().item())
                stats[f"{stat_prefix}neg_mass"] = float(w_det.clamp(max=0.0).abs().sum(dim=0).mean().item())
                stats[f"{stat_prefix}stem_neg_frac"] = float((w_det[0] < 0.0).float().mean().item())
            else:
                stats[f"{stat_prefix}neg_mass"] = 0.0
            stats[f"{stat_prefix}latest_weight"] = float(w_det[-1].mean().item())
            stats[f"{stat_prefix}stem_weight"] = float(w_det[0].mean().item())
            if self.groups > 1:
                stats[f"{stat_prefix}group_std"] = float(w_det.std(dim=-1).mean().item())

        if workspace is not None:
            out = _SharedValueMixFn.apply(workspace.v_buf, weights, *bank)
        else:
            v_stack = torch.stack(bank, dim=0).view(num_states, bsz, seq_len, self.groups, self.group_dim)
            out = torch.einsum("sbtg,sbtgd->btgd", weights.to(dtype=v_stack.dtype), v_stack).reshape(
                bsz, seq_len, self.dim
            )
        return out, (weights.detach() if collect_stats else None), stats

    def read(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        site_idx: int,
        collect_stats: bool = True,
        workspace: DeltaBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out, _, stats = self._route_core(
            bank=bank,
            normed_keys=normed_keys,
            w_pos_s=self.w_pos[site_idx],
            w_neg_s=self.w_neg[site_idx] if self.w_neg is not None else None,
            lam_logit_s=self.lambda_logit[site_idx] if self.lambda_logit is not None else None,
            dyn_w1_s=self.dyn_w1[site_idx] if self.dyn_w1 is not None else None,
            dyn_w2_s=self.dyn_w2[site_idx] if self.dyn_w2 is not None else None,
            collect_stats=collect_stats,
            stat_prefix="res_",
            workspace=workspace,
        )
        return out, stats

    def read_q_and_kv(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        attn_site_idx: int,
        kv_site_idx: int,
        collect_stats: bool = True,
        workspace: DeltaBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        """
        Reads Pre-Attention query state `h_q`, and when `mode == 'rd_dyn_diff_mhar'`,
        simultaneously reads an independent depth mixture `h_kv` for KV projection.
        """
        if len(bank) == 1:
            return bank[0], None, {}

        h_q, w_q, stats = self._route_core(
            bank=bank,
            normed_keys=normed_keys,
            w_pos_s=self.w_pos[attn_site_idx],
            w_neg_s=self.w_neg[attn_site_idx] if self.w_neg is not None else None,
            lam_logit_s=self.lambda_logit[attn_site_idx] if self.lambda_logit is not None else None,
            dyn_w1_s=self.dyn_w1[attn_site_idx] if self.dyn_w1 is not None else None,
            dyn_w2_s=self.dyn_w2[attn_site_idx] if self.dyn_w2 is not None else None,
            collect_stats=collect_stats,
            stat_prefix="res_",
            workspace=workspace,
        )
        if not self.is_rd_dyn:
            return h_q, None, stats

        assert (
            self.kv_w_pos is not None
            and self.kv_w_neg is not None
            and self.kv_lambda_logit is not None
            and self.kv_dyn_w1 is not None
            and self.kv_dyn_w2 is not None
        )
        h_kv, w_kv, kv_stats = self._route_core(
            bank=bank,
            normed_keys=normed_keys,
            w_pos_s=self.kv_w_pos[kv_site_idx],
            w_neg_s=self.kv_w_neg[kv_site_idx],
            lam_logit_s=self.kv_lambda_logit[kv_site_idx],
            dyn_w1_s=self.kv_dyn_w1[kv_site_idx],
            dyn_w2_s=self.kv_dyn_w2[kv_site_idx],
            collect_stats=collect_stats,
            stat_prefix="res_kv_",
            workspace=workspace,
        )
        if collect_stats and not torch.compiler.is_compiling():
            stats["res_kv_lambda"] = kv_stats.get("res_kv_lambda", 0.0)
            stats["res_kv_neg_mass"] = kv_stats.get("res_kv_neg_mass", 0.0)
            if w_q is not None and w_kv is not None:
                stats["res_q_kv_l1_div"] = float((w_q - w_kv).abs().sum(dim=0).mean().item())
        return h_q, h_kv, stats


class CumulativeRDDiffMHARRouter(nn.Module):
    """
    Block-Level Cumulative Multi-Group Role-Decoupled Differential Residual Router (`rd_cum_diff_mhar`).

    Combines the two empirical winners from Rounds 3A and 4 while discarding their failure modes:
      1. Preserves the 13-state Block-Level Cumulative Bank `[h_0, h_1, ..., h_L]` and step-0 Markov
         recency bias (`pos_lag_bias[s, s] = 2.0`) of `fox_tala` (`0L: 4.98`, `~28k tok/s`), avoiding
         the 25-state raw-delta dilution (`0L: 5.50-5.89`) and +1.7M dynamic-MLP overfitting/slowdown.
      2. Upgrades width routing to G=6 channel groups (`MHAR`, scaled by 1/sqrt(d_g)) with per-(site, group)
         signed differential cancellation `(alpha_pos - lam * alpha_neg) / (1 - lam)`.
      3. Decouples Pre-Attention Q routing from KV (`Looped TALA` stage) routing (`RD-AttnRes`) using
         lightweight static queries (+23K params = 0.02%), unlocking the +16pt long-range copy retrieval gain.
    """

    def __init__(self, config: DiffLoopConfig, num_read_sites: int, num_kv_sites: int) -> None:
        super().__init__()
        self.config = config
        self.dim = config.dim
        self.groups = config.mhar_groups
        self.group_dim = config.dim // self.groups
        self.num_read_sites = num_read_sites
        self.num_kv_sites = num_kv_sites
        self.lambda_max = config.diff_res_lambda_max
        self.eps = config.norm_eps
        self.inv_sqrt_dg = 1.0 / math.sqrt(self.group_dim)

        self.key_gain = nn.Parameter(torch.ones(self.groups, self.group_dim))
        self.key_gain._no_muon = True  # type: ignore[attr-defined]

        # Main stream (Pre-Block Q/backbone + Final Readout)
        self.q_pos = nn.Parameter(torch.empty(num_read_sites, self.groups, self.group_dim))
        self.q_pos._no_muon = True  # type: ignore[attr-defined]
        self.q_neg = nn.Parameter(torch.empty(num_read_sites, self.groups, self.group_dim))
        self.q_neg._no_muon = True  # type: ignore[attr-defined]
        self.pos_lag_bias = nn.Parameter(torch.zeros(num_read_sites, num_read_sites + 1, self.groups))
        self.pos_lag_bias._no_muon = True  # type: ignore[attr-defined]
        self.neg_lag_bias = nn.Parameter(torch.zeros(num_read_sites, num_read_sites + 1, self.groups))
        self.neg_lag_bias._no_muon = True  # type: ignore[attr-defined]
        self.lambda_logit = nn.Parameter(torch.empty(num_read_sites, self.groups))
        self.lambda_logit._no_muon = True  # type: ignore[attr-defined]

        # Independent KV stream at each block's Pre-Attention site
        self.kv_q_pos = nn.Parameter(torch.empty(num_kv_sites, self.groups, self.group_dim))
        self.kv_q_pos._no_muon = True  # type: ignore[attr-defined]
        self.kv_q_neg = nn.Parameter(torch.empty(num_kv_sites, self.groups, self.group_dim))
        self.kv_q_neg._no_muon = True  # type: ignore[attr-defined]
        self.kv_pos_lag_bias = nn.Parameter(torch.zeros(num_kv_sites, num_kv_sites + 1, self.groups))
        self.kv_pos_lag_bias._no_muon = True  # type: ignore[attr-defined]
        self.kv_neg_lag_bias = nn.Parameter(torch.zeros(num_kv_sites, num_kv_sites + 1, self.groups))
        self.kv_neg_lag_bias._no_muon = True  # type: ignore[attr-defined]
        self.kv_lambda_logit = nn.Parameter(torch.empty(num_kv_sites, self.groups))
        self.kv_lambda_logit._no_muon = True  # type: ignore[attr-defined]

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.key_gain)
        nn.init.normal_(self.q_pos, mean=0.0, std=0.02)
        nn.init.normal_(self.q_neg, mean=0.0, std=0.02)
        nn.init.normal_(self.kv_q_pos, mean=0.0, std=0.02)
        nn.init.normal_(self.kv_q_neg, mean=0.0, std=0.02)

        nn.init.zeros_(self.pos_lag_bias)
        nn.init.zeros_(self.neg_lag_bias)
        nn.init.zeros_(self.kv_pos_lag_bias)
        nn.init.zeros_(self.kv_neg_lag_bias)

        init_lam_logit = _inv_sigmoid(self.config.diff_res_lambda_init / self.lambda_max)
        with torch.no_grad():
            for s in range(self.num_read_sites):
                self.pos_lag_bias[s, s, :].fill_(self.config.diff_res_recency_bias)
            for b in range(self.num_kv_sites):
                self.kv_pos_lag_bias[b, b, :].fill_(self.config.diff_res_recency_bias)
            self.lambda_logit.fill_(init_lam_logit)
            self.kv_lambda_logit.fill_(init_lam_logit)

    def create_workspace(self, max_states: int, h0: torch.Tensor) -> DeltaBankWorkspace:
        bsz, seq_len, _ = h0.shape
        ws = DeltaBankWorkspace(
            max_states=max_states,
            bsz=bsz,
            seq_len=seq_len,
            groups=self.groups,
            group_dim=self.group_dim,
            key_dim=self.group_dim,
            dtype=h0.dtype,
            device=h0.device,
        )
        ws.append(h0, self.make_key(h0))
        return ws

    def make_key(self, state: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = state.shape
        v_g = state.view(bsz, seq_len, self.groups, self.group_dim)
        normed = F.rms_norm(v_g, (self.group_dim,), eps=self.eps)
        return (normed * self.key_gain.to(dtype=state.dtype).view(1, 1, self.groups, self.group_dim)).to(
            dtype=state.dtype
        )

    def _route_single(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        q_p_param: torch.Tensor,
        q_n_param: torch.Tensor,
        pos_bias_s: torch.Tensor,
        neg_bias_s: torch.Tensor,
        lam_logit_s: torch.Tensor,
        collect_stats: bool,
        stat_prefix: str,
        workspace: DeltaBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        if len(bank) == 1:
            return bank[0], None, {}

        bsz, seq_len, _ = bank[0].shape
        num_states = len(bank)
        act_dtype = normed_keys[-1].dtype
        q_p = q_p_param.to(dtype=act_dtype)
        q_n = q_n_param.to(dtype=act_dtype)

        if workspace is not None:
            raw_pos = _SharedKeyLogitsFn.apply(workspace.k_buf, q_p, False, *normed_keys)
            raw_neg = _SharedKeyLogitsFn.apply(workspace.k_buf, q_n, False, *normed_keys)
        else:
            k_stack = torch.stack(normed_keys, dim=0)
            raw_pos = torch.einsum("sbtgk,gk->sbtg", k_stack, q_p).float()
            raw_neg = torch.einsum("sbtgk,gk->sbtg", k_stack, q_n).float()

        logits_pos = raw_pos * self.inv_sqrt_dg + pos_bias_s[:num_states].float().view(
            num_states, 1, 1, self.groups
        )
        logits_neg = raw_neg * self.inv_sqrt_dg + neg_bias_s[:num_states].float().view(
            num_states, 1, 1, self.groups
        )

        alpha_pos = F.softmax(logits_pos, dim=0)
        alpha_neg = F.softmax(logits_neg, dim=0)
        lam_g = self.lambda_max * torch.sigmoid(lam_logit_s.float())
        lam_view = lam_g.view(1, 1, 1, self.groups)
        weights = (alpha_pos - lam_view * alpha_neg) / (1.0 - lam_view)

        stats: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            w_det = weights.detach()
            stats[f"{stat_prefix}lambda"] = float(lam_g.detach().mean().item())
            stats[f"{stat_prefix}neg_mass"] = float(w_det.clamp(max=0.0).abs().sum(dim=0).mean().item())
            stats[f"{stat_prefix}latest_weight"] = float(w_det[-1].mean().item())
            stats[f"{stat_prefix}stem_weight"] = float(w_det[0].mean().item())
            if self.groups > 1:
                stats[f"{stat_prefix}group_std"] = float(w_det.std(dim=-1).mean().item())

        if workspace is not None:
            out = _SharedValueMixFn.apply(workspace.v_buf, weights, *bank)
        else:
            v_stack = torch.stack(bank, dim=0).view(num_states, bsz, seq_len, self.groups, self.group_dim)
            out = torch.einsum("sbtg,sbtgd->btgd", weights.to(dtype=v_stack.dtype), v_stack).reshape(
                bsz, seq_len, self.dim
            )
        return out, (weights.detach() if collect_stats else None), stats

    def read(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        site_idx: int,
        collect_stats: bool = True,
        workspace: DeltaBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        out, _, stats = self._route_single(
            bank=bank,
            normed_keys=normed_keys,
            q_p_param=self.q_pos[site_idx],
            q_n_param=self.q_neg[site_idx],
            pos_bias_s=self.pos_lag_bias[site_idx],
            neg_bias_s=self.neg_lag_bias[site_idx],
            lam_logit_s=self.lambda_logit[site_idx],
            collect_stats=collect_stats,
            stat_prefix="res_",
            workspace=workspace,
        )
        return out, stats

    def read_block_q_and_kv(
        self,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        site_idx: int,
        collect_stats: bool = True,
        workspace: DeltaBankWorkspace | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        if len(bank) == 1:
            return bank[0], None, {}

        h_q, w_q, stats = self._route_single(
            bank=bank,
            normed_keys=normed_keys,
            q_p_param=self.q_pos[site_idx],
            q_n_param=self.q_neg[site_idx],
            pos_bias_s=self.pos_lag_bias[site_idx],
            neg_bias_s=self.neg_lag_bias[site_idx],
            lam_logit_s=self.lambda_logit[site_idx],
            collect_stats=collect_stats,
            stat_prefix="res_",
            workspace=workspace,
        )
        h_kv, w_kv, kv_stats = self._route_single(
            bank=bank,
            normed_keys=normed_keys,
            q_p_param=self.kv_q_pos[site_idx],
            q_n_param=self.kv_q_neg[site_idx],
            pos_bias_s=self.kv_pos_lag_bias[site_idx],
            neg_bias_s=self.kv_neg_lag_bias[site_idx],
            lam_logit_s=self.kv_lambda_logit[site_idx],
            collect_stats=collect_stats,
            stat_prefix="res_kv_",
            workspace=workspace,
        )
        if collect_stats and not torch.compiler.is_compiling():
            for k_name in ("res_kv_lambda", "res_kv_neg_mass", "res_kv_latest_weight", "res_kv_stem_weight"):
                if k_name in kv_stats:
                    stats[k_name] = kv_stats[k_name]
            if w_q is not None and w_kv is not None:
                stats["res_q_kv_l1_div"] = float((w_q - w_kv).abs().sum(dim=0).mean().item())
        return h_q, h_kv, stats
