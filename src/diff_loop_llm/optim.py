from __future__ import annotations

from collections.abc import Callable, Iterable
import math
import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_TURBO_AOL_CONSTS: tuple[tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


if HAS_TRITON:
    @triton.jit
    def _fused_muon_update_3d_kernel(
        P,
        U,
        R,
        C,
        stride_pb,
        stride_pr,
        stride_pc,
        stride_ub,
        stride_ur,
        stride_uc,
        lr,
        wd,
        aspect,
        NUM_C_BLOCKS,
        CAUTIOUS_WD: tl.constexpr,
        HAS_WD: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_rc = tl.program_id(0)
        pid_b = tl.program_id(1).to(tl.int64)
        pid_r = pid_rc // NUM_C_BLOCKS
        pid_c = pid_rc % NUM_C_BLOCKS

        offs_r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
        offs_c = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        mask = (offs_r[:, None] < R) & (offs_c[None, :] < C)

        p_ptrs = P + pid_b * stride_pb + offs_r[:, None] * stride_pr + offs_c[None, :] * stride_pc
        u_ptrs = U + pid_b * stride_ub + offs_r[:, None] * stride_ur + offs_c[None, :] * stride_uc

        p_f = tl.load(p_ptrs, mask=mask, other=0.0).to(tl.float32)
        u_f = tl.load(u_ptrs, mask=mask, other=0.0).to(tl.float32) * aspect

        if HAS_WD:
            if CAUTIOUS_WD:
                cwd_mask = tl.where((u_f * p_f) >= 0.0, 1.0, 0.0)
                p_new = p_f - lr * (u_f + wd * p_f * cwd_mask)
            else:
                p_new = p_f * (1.0 - lr * wd) - lr * u_f
        else:
            p_new = p_f - lr * u_f

        tl.store(p_ptrs, p_new.to(P.dtype.element_ty), mask=mask)


def _ns5_3d_oriented(g_3d: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    # g_3d: (K, M, N) with M <= N
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if g_3d.is_cuda else torch.float32
    x = g_3d.to(dtype=compute_dtype)
    norm = torch.linalg.vector_norm(x.float(), dim=(-2, -1), keepdim=True).clamp_min(eps).to(dtype=compute_dtype)
    x = x / norm
    for _ in range(steps):
        gram = torch.bmm(x, x.transpose(-2, -1))
        gram_poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_poly, x, beta=a, alpha=1.0)
    return x


def _turbo_aol4_3d_oriented(g_3d: torch.Tensor, steps: int = 4, eps: float = 1e-7) -> torch.Tensor:
    # g_3d: (K, M, N) with M <= N
    ns_consts = _TURBO_AOL_CONSTS[-steps:]
    compute_dtype = torch.bfloat16 if g_3d.is_cuda else torch.float32
    g_f = g_3d.float()
    amax = g_f.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    x = (g_f / amax).to(dtype=compute_dtype)

    for i, (a, b, c) in enumerate(ns_consts):
        gram = torch.bmm(x, x.transpose(-2, -1))
        if i == 0:
            s = torch.rsqrt(gram.float().abs().sum(dim=-1).clamp_min(eps)).to(dtype=compute_dtype)
            x = x * s.unsqueeze(-1)
            gram = gram * (s.unsqueeze(-1) * s.unsqueeze(-2))
        gram_poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_poly, x, beta=a, alpha=1.0)
    return x


_COMPILED_TURBO4_FN: Callable[[torch.Tensor], torch.Tensor] | None = None
_COMPILED_NS5_FN: Callable[[torch.Tensor], torch.Tensor] | None = None
_COMPILED_RETRACT3D_FN: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None
_COMPILE_FAILED: bool = False
_RETRACT_COMPILE_FAILED: bool = False


def _retract_hyperball_3d_tensors(
    w_3d: torch.Tensor,
    u_3d: torch.Tensor,
    radius_3d: torch.Tensor,
    step_len_3d: torch.Tensor,
) -> torch.Tensor:
    """
    Batched 3D Hyperball tangent projection + Frobenius retraction (arXiv:2606.16899):
      U_perp = U - (<U, W> / ||W||_F^2) * W
      W_next = R_0 * normalize_F(W - (eta_sphere * R_0) * (U_perp / (||U_perp||_F + 1e-8)))
    All arguments are tensors (`step_len_3d = eta_sphere * R_0`) so `torch.compile(dynamic=True)`
    compiles once with zero LR-schedule guard recompilations.
    """
    w_f = w_3d.float()
    u_f = u_3d.float()
    r_f = radius_3d.float()
    s_f = step_len_3d.float()
    w_norm_sq = (w_f * w_f).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-16)
    radial_scale = (u_f * w_f).sum(dim=(-2, -1), keepdim=True) / w_norm_sq
    u_perp = u_f - radial_scale * w_f
    u_perp_norm = torch.linalg.vector_norm(u_perp, dim=(-2, -1), keepdim=True)
    u_hat = torch.where(u_perp_norm > 1e-12, u_perp / (u_perp_norm + 1e-8), torch.zeros_like(u_perp))
    w_next = w_f - s_f * u_hat
    w_next_norm = torch.linalg.vector_norm(w_next, dim=(-2, -1), keepdim=True).clamp_min(1e-8)
    return r_f * (w_next / w_next_norm)


def _run_retract_hyperball_3d(
    w_3d: torch.Tensor,
    u_3d: torch.Tensor,
    radius_3d: torch.Tensor,
    lr: float,
    *,
    use_compile: bool,
) -> torch.Tensor:
    global _COMPILED_RETRACT3D_FN, _RETRACT_COMPILE_FAILED
    step_len_3d = radius_3d.float() * float(lr)
    if use_compile and w_3d.is_cuda and not _RETRACT_COMPILE_FAILED and hasattr(torch, "compile") and not torch.compiler.is_compiling():
        if _COMPILED_RETRACT3D_FN is None:
            _COMPILED_RETRACT3D_FN = torch.compile(_retract_hyperball_3d_tensors, dynamic=True)
        try:
            return _COMPILED_RETRACT3D_FN(w_3d, u_3d, radius_3d, step_len_3d)
        except Exception:
            _RETRACT_COMPILE_FAILED = True
    return _retract_hyperball_3d_tensors(w_3d, u_3d, radius_3d, step_len_3d)


def _get_compiled_ortho_3d(turbo: bool, steps: int) -> Callable[[torch.Tensor], torch.Tensor] | None:
    global _COMPILED_TURBO4_FN, _COMPILED_NS5_FN, _COMPILE_FAILED
    if _COMPILE_FAILED or not hasattr(torch, "compile"):
        return None
    if turbo and steps == 4:
        if _COMPILED_TURBO4_FN is None:
            def _fn_t4(g_3d: torch.Tensor) -> torch.Tensor:
                return _turbo_aol4_3d_oriented(g_3d, steps=4, eps=1e-7)

            _COMPILED_TURBO4_FN = torch.compile(_fn_t4, dynamic=True)
        return _COMPILED_TURBO4_FN
    if (not turbo) and steps == 5:
        if _COMPILED_NS5_FN is None:
            def _fn_n5(g_3d: torch.Tensor) -> torch.Tensor:
                return _ns5_3d_oriented(g_3d, steps=5, eps=1e-7)

            _COMPILED_NS5_FN = torch.compile(_fn_n5, dynamic=True)
        return _COMPILED_NS5_FN
    return None


def _run_ortho_3d_oriented(
    g_3d: torch.Tensor,
    *,
    turbo: bool,
    steps: int,
    use_compile: bool,
) -> torch.Tensor:
    global _COMPILE_FAILED
    if use_compile and g_3d.is_cuda and not torch.compiler.is_compiling():
        cfn = _get_compiled_ortho_3d(turbo=turbo, steps=steps)
        if cfn is not None:
            try:
                return cfn(g_3d)
            except Exception:
                _COMPILE_FAILED = True
    if turbo:
        return _turbo_aol4_3d_oriented(g_3d, steps=steps)
    return _ns5_3d_oriented(g_3d, steps=steps)


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Quintic Newton-Schulz iteration to orthogonalize 2D matrices (M, N) or batched 3D expert stacks (E, M, N).
    Runs in bfloat16 on CUDA when available for Tensor Core throughput.
    """
    if g.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Newton-Schulz, got shape {tuple(g.shape)}")
    was_2d = g.ndim == 2
    x = g.unsqueeze(0) if was_2d else g
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    out = _ns5_3d_oriented(x, steps=steps, eps=eps)
    if transposed:
        out = out.transpose(-2, -1)
    return out.squeeze(0) if was_2d else out


def zeropower_via_turbo_aol4(g: torch.Tensor, steps: int = 4, eps: float = 1e-7) -> torch.Tensor:
    """
    4-Step AOL + Polar Express Newton-Schulz orthogonalization (Turbo-Muon, arXiv:2512.04632).
    Replaces Frobenius pre-normalization + step-0 GEMM rescaling with dynamic row-L1 AOL preconditioning
    followed by Polar Express optimal quintic polynomials on 2D (M, N) or batched 3D (E, M, N) tensors.
    """
    if g.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Turbo-Muon, got shape {tuple(g.shape)}")
    if not (1 <= steps <= 5):
        raise ValueError(f"Expected steps in [1, 5], got {steps}")
    was_2d = g.ndim == 2
    x = g.unsqueeze(0) if was_2d else g
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    out = _turbo_aol4_3d_oriented(x, steps=steps, eps=eps)
    if transposed:
        out = out.transpose(-2, -1)
    return out.squeeze(0) if was_2d else out


class MuonH(Optimizer):
    """
    3D-Batched & Fused Muon / Muon-Hyperball (MuonH / MuonH-v2) optimizer for 2D matrices and 3D MoE stacks.

    Systems optimizations (Round 9):
      - Multi-tensor C++ `torch._foreach_lerp_` momentum update across all active parameters.
      - Transpose-normalized `(M_short, N_long)` 3D shape bucketing across all layers & split branches
        (merging e.g. 16 SwiGLU `(2080, 960)^T` and 8 `out_proj (960, 2080)` slices into one `(24, 960, 2080)` batch).
      - Dynamic `torch.compile` + cuBLAS `baddbmm` epilogue fusion on 4-step `Turbo-Muon` / 5-step `NS5`.
      - Single-pass strided 3D Triton update kernel fusing BF16->FP32 `ortho * aspect` + `Cautious Weight Decay`
        in-place with zero giant `[32000, 960]` FP32 temporary allocations.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, object]],
        lr: float = 0.012,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        hyperball: bool = True,
        weight_decay: float = 0.01,
        mona_alpha: float = 0.0,
        mona_beta: float = 0.9,
        sym_compat: bool = False,
        turbo_muon: bool = False,
        cautious_wd: bool = False,
        split_concat: bool = False,
        muon_split_concat: bool = False,
        compile_muon: bool = True,
        batched: bool = True,
        dist_shard: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        defaults = dict(
            lr=lr,
            base_lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            hyperball=hyperball,
            weight_decay=weight_decay,
            mona_alpha=mona_alpha,
            mona_beta=mona_beta,
            sym_compat=sym_compat,
            turbo_muon=turbo_muon,
            cautious_wd=cautious_wd,
            split_concat=bool(split_concat or muon_split_concat),
            compile_muon=compile_muon,
            batched=batched,
            dist_shard=dist_shard,
        )
        super().__init__(params, defaults)

    @staticmethod
    def _retract_hyperball(w_f: torch.Tensor, ortho: torch.Tensor, radius: torch.Tensor, lr: float) -> torch.Tensor:
        return _retract_hyperball_3d_tensors(w_f, ortho, radius, radius.float() * float(lr))

    @staticmethod
    def _retract_hyperball_rowwise(
        w_f: torch.Tensor,
        ortho: torch.Tensor,
        row_radius: torch.Tensor,
        lr: float,
    ) -> torch.Tensor:
        w_unit = w_f / torch.linalg.vector_norm(w_f, dim=-1, keepdim=True).clamp_min(1e-8)
        radial_dot = (ortho * w_unit).sum(dim=-1, keepdim=True)
        tangent = ortho - radial_dot * w_unit
        tangent_norm = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
        u_hat = torch.where(tangent_norm > 1e-8, tangent / tangent_norm.clamp_min(1e-8), torch.zeros_like(tangent))
        w_new = w_f - lr * row_radius * u_hat
        w_new_norm = torch.linalg.vector_norm(w_new, dim=-1, keepdim=True).clamp_min(1e-8)
        return row_radius * (w_new / w_new_norm)

    @staticmethod
    def _apply_non_hyperball_update_3d(
        p_3d: torch.Tensor,
        u_3d: torch.Tensor,
        lr: float,
        wd: float,
        aspect: float,
        cautious_wd: bool,
    ) -> None:
        if HAS_TRITON and p_3d.is_cuda:
            bsz, rows, cols = p_3d.shape
            block_r = 32
            block_c = 64
            num_c_blocks = triton.cdiv(cols, block_c)
            num_r_blocks = triton.cdiv(rows, block_r)
            _fused_muon_update_3d_kernel[(num_r_blocks * num_c_blocks, bsz)](
                p_3d,
                u_3d,
                rows,
                cols,
                p_3d.stride(0),
                p_3d.stride(1),
                p_3d.stride(2),
                u_3d.stride(0),
                u_3d.stride(1),
                u_3d.stride(2),
                float(lr),
                float(wd),
                float(aspect),
                num_c_blocks,
                CAUTIOUS_WD=bool(cautious_wd),
                HAS_WD=bool(wd > 0.0),
                BLOCK_R=block_r,
                BLOCK_C=block_c,
                num_warps=4,
            )
            return

        u_scaled = u_3d.float() * aspect
        if cautious_wd and wd > 0.0:
            p_f = p_3d.float()
            cwd_mask = ((u_scaled * p_f) >= 0.0).to(torch.float32)
            p_3d.add_((u_scaled + wd * p_f * cwd_mask).to(dtype=p_3d.dtype), alpha=-lr)
        else:
            if wd > 0.0:
                p_3d.mul_(1.0 - lr * wd)
            p_3d.add_(u_scaled.to(dtype=p_3d.dtype), alpha=-lr)

    def _init_param_state(
        self,
        p: torch.Tensor,
        grad: torch.Tensor,
        mona_alpha: float,
        is_swiglu_2d: bool,
        is_swiglu_3d: bool,
        is_swiglu_3d_dim1: bool,
        row_splits: tuple[int, ...] | None,
        is_rowwise: bool,
    ) -> dict[str, object]:
        state = self.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(grad)
            if mona_alpha > 0.0:
                state["prev_grad"] = grad.detach().clone()
                state["diff_ema"] = torch.zeros_like(grad)
            if is_rowwise:
                state["init_row_radius"] = torch.linalg.vector_norm(
                    p.detach().float(), dim=-1, keepdim=True
                ).clamp_min(1e-6)
                state["init_radius"] = torch.linalg.vector_norm(
                    p.detach().float(), dim=(-2, -1), keepdim=True
                ).clamp_min(1e-6)
            elif is_swiglu_2d:
                h_half = p.shape[0] // 2
                state["init_radius"] = torch.linalg.vector_norm(
                    p.detach().float().view(2, h_half, p.shape[1]), dim=(-2, -1), keepdim=True
                ).clamp_min(1e-6)
            elif is_swiglu_3d:
                e_cnt, d_io, two_h = p.shape
                h_half = two_h // 2
                state["init_radius"] = torch.linalg.vector_norm(
                    p.detach().float().view(e_cnt, d_io, 2, h_half).permute(0, 2, 1, 3).reshape(e_cnt * 2, d_io, h_half),
                    dim=(-2, -1),
                    keepdim=True,
                ).clamp_min(1e-6)
            elif is_swiglu_3d_dim1:
                e_cnt, two_h, d_io = p.shape
                h_half = two_h // 2
                state["init_radius"] = torch.linalg.vector_norm(
                    p.detach().float().view(e_cnt, 2, h_half, d_io).reshape(e_cnt * 2, h_half, d_io),
                    dim=(-2, -1),
                    keepdim=True,
                ).clamp_min(1e-6)
            elif row_splits is not None:
                state["init_radius"] = [
                    torch.linalg.vector_norm(sl.float(), dim=(-2, -1), keepdim=True).clamp_min(1e-6)
                    for sl in p.detach().split(row_splits, dim=0)
                ]
            else:
                state["init_radius"] = torch.linalg.vector_norm(
                    p.detach().float(), dim=(-2, -1), keepdim=True
                ).clamp_min(1e-6)
        elif is_rowwise and "init_row_radius" not in state:
            state["init_row_radius"] = torch.linalg.vector_norm(
                p.detach().float(), dim=-1, keepdim=True
            ).clamp_min(1e-6)
        return state

    def _step_group_unbatched(self, group: dict[str, object]) -> None:
        lr: float = group["lr"]  # type: ignore[assignment]
        momentum: float = group["momentum"]  # type: ignore[assignment]
        nesterov: bool = group["nesterov"]  # type: ignore[assignment]
        ns_steps: int = group["ns_steps"]  # type: ignore[assignment]
        hyperball: bool = group["hyperball"]  # type: ignore[assignment]
        wd: float = group["weight_decay"]  # type: ignore[assignment]
        mona_alpha: float = group.get("mona_alpha", 0.0)  # type: ignore[assignment]
        mona_beta: float = group.get("mona_beta", 0.9)  # type: ignore[assignment]
        sym_compat: bool = group.get("sym_compat", False)  # type: ignore[assignment]
        turbo_muon: bool = group.get("turbo_muon", False)  # type: ignore[assignment]
        cautious_wd: bool = group.get("cautious_wd", False)  # type: ignore[assignment]
        split_concat: bool = group.get("split_concat", False)  # type: ignore[assignment]
        use_split = bool(sym_compat or split_concat)

        def _orth(mat: torch.Tensor) -> torch.Tensor:
            if turbo_muon:
                return zeropower_via_turbo_aol4(mat, steps=4)
            return zeropower_via_newtonschulz5(mat, steps=ns_steps)

        for p in group["params"]:  # type: ignore[attr-defined]
            if p.grad is None:
                continue
            grad = p.grad
            if grad.ndim not in (2, 3):
                raise RuntimeError(f"MuonH only supports 2D or 3D matrix parameters, got {tuple(grad.shape)}")

            is_rowwise = bool(hyperball and grad.ndim == 2 and getattr(p, "_hyperball_rowwise", False))
            is_swiglu_2d = use_split and grad.ndim == 2 and getattr(p, "_swiglu_concat", False)
            is_swiglu_3d = use_split and grad.ndim == 3 and getattr(p, "_swiglu_concat_last", False)
            is_swiglu_3d_dim1 = use_split and grad.ndim == 3 and getattr(p, "_swiglu_concat_dim1", False)
            row_splits: tuple[int, ...] | None = (
                getattr(p, "_muon_row_splits", None) if (use_split and grad.ndim == 2) else None
            )

            state = self._init_param_state(
                p, grad, mona_alpha, is_swiglu_2d, is_swiglu_3d, is_swiglu_3d_dim1, row_splits, is_rowwise
            )
            buf: torch.Tensor = state["momentum_buffer"]  # type: ignore[assignment]
            buf.lerp_(grad, 1.0 - momentum)
            g_eff = grad.lerp(buf, momentum) if nesterov else buf

            if mona_alpha > 0.0:
                prev_g: torch.Tensor = state["prev_grad"]  # type: ignore[assignment]
                diff_ema: torch.Tensor = state["diff_ema"]  # type: ignore[assignment]
                g_diff = grad - prev_g
                prev_g.copy_(grad)
                diff_ema.lerp_(g_diff, 1.0 - mona_beta)
                g_eff = g_eff + mona_alpha * diff_ema

            if is_rowwise:
                ortho_2d = _orth(g_eff).float()
                row_rad: torch.Tensor = state["init_row_radius"]  # type: ignore[assignment]
                w_ret = self._retract_hyperball_rowwise(p.detach().float(), ortho_2d, row_rad, lr)
                p.copy_(w_ret.to(dtype=p.dtype))
            elif is_swiglu_2d:
                h_half, d_in = p.shape[0] // 2, p.shape[1]
                ortho_3d = _orth(g_eff.view(2, h_half, d_in))
                if hyperball:
                    w_3d = p.detach().float().view(2, h_half, d_in)
                    rad_3d: torch.Tensor = state["init_radius"]  # type: ignore[assignment]
                    w_ret = self._retract_hyperball(w_3d, ortho_3d.float(), rad_3d, lr)
                    p.copy_(w_ret.view_as(p).to(dtype=p.dtype))
                else:
                    aspect = math.sqrt(max(1.0, h_half / d_in))
                    self._apply_non_hyperball_update_3d(
                        p.view(2, h_half, d_in), ortho_3d, lr, wd, aspect, cautious_wd
                    )
            elif is_swiglu_3d:
                e_cnt, d_io, two_h = p.shape
                h_half = two_h // 2
                g_batched = g_eff.view(e_cnt, d_io, 2, h_half).permute(0, 2, 1, 3).reshape(e_cnt * 2, d_io, h_half)
                ortho_b = _orth(g_batched)
                if hyperball:
                    w_b = p.detach().float().view(e_cnt, d_io, 2, h_half).permute(0, 2, 1, 3).reshape(e_cnt * 2, d_io, h_half)
                    rad_b: torch.Tensor = state["init_radius"]  # type: ignore[assignment]
                    w_ret_b = self._retract_hyperball(w_b, ortho_b.float(), rad_b, lr)
                    w_unperm = w_ret_b.view(e_cnt, 2, d_io, h_half).permute(0, 2, 1, 3).reshape_as(p)
                    p.copy_(w_unperm.to(dtype=p.dtype))
                else:
                    aspect = math.sqrt(max(1.0, d_io / h_half))
                    ortho_pair = ortho_b.view(e_cnt, 2, d_io, h_half)
                    self._apply_non_hyperball_update_3d(
                        p[:, :, :h_half], ortho_pair[:, 0], lr, wd, aspect, cautious_wd
                    )
                    self._apply_non_hyperball_update_3d(
                        p[:, :, h_half:], ortho_pair[:, 1], lr, wd, aspect, cautious_wd
                    )
            elif is_swiglu_3d_dim1:
                e_cnt, two_h, d_io = p.shape
                h_half = two_h // 2
                g_batched = g_eff.view(e_cnt, 2, h_half, d_io).reshape(e_cnt * 2, h_half, d_io)
                ortho_b = _orth(g_batched)
                if hyperball:
                    w_b = p.detach().float().view(e_cnt, 2, h_half, d_io).reshape(e_cnt * 2, h_half, d_io)
                    rad_b: torch.Tensor = state["init_radius"]  # type: ignore[assignment]
                    w_ret_b = self._retract_hyperball(w_b, ortho_b.float(), rad_b, lr)
                    p.copy_(w_ret_b.view_as(p).to(dtype=p.dtype))
                else:
                    aspect = math.sqrt(max(1.0, h_half / d_io))
                    ortho_pair = ortho_b.view(e_cnt, 2, h_half, d_io)
                    self._apply_non_hyperball_update_3d(
                        p[:, :h_half, :], ortho_pair[:, 0], lr, wd, aspect, cautious_wd
                    )
                    self._apply_non_hyperball_update_3d(
                        p[:, h_half:, :], ortho_pair[:, 1], lr, wd, aspect, cautious_wd
                    )
            elif row_splits is not None:
                d_in = p.shape[1]
                g_slices = g_eff.split(row_splits, dim=0)
                p_slices = p.split(row_splits, dim=0)
                if hyperball:
                    rad_list: list[torch.Tensor] = state["init_radius"]  # type: ignore[assignment]
                    for ps, gs, rs in zip(p_slices, g_slices, rad_list):
                        w_ret = self._retract_hyperball(ps.detach().float(), _orth(gs).float(), rs, lr)
                        ps.copy_(w_ret.to(dtype=p.dtype))
                else:
                    for ps, gs in zip(p_slices, g_slices):
                        aspect = math.sqrt(max(1.0, gs.shape[0] / d_in))
                        self._apply_non_hyperball_update_3d(
                            ps.unsqueeze(0), _orth(gs).unsqueeze(0), lr, wd, aspect, cautious_wd
                        )
            else:
                ortho = _orth(g_eff)
                if hyperball:
                    w_f = p.detach().float()
                    radius: torch.Tensor = state["init_radius"]  # type: ignore[assignment]
                    w_retracted = self._retract_hyperball(w_f, ortho.float(), radius, lr)
                    p.copy_(w_retracted.to(dtype=p.dtype))
                else:
                    aspect = math.sqrt(max(1.0, p.shape[-2] / p.shape[-1]))
                    p_3d = p.unsqueeze(0) if p.ndim == 2 else p
                    u_3d = ortho.unsqueeze(0) if ortho.ndim == 2 else ortho
                    self._apply_non_hyperball_update_3d(p_3d, u_3d, lr, wd, aspect, cautious_wd)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if not group.get("batched", True):
                self._step_group_unbatched(group)
                continue

            lr: float = group["lr"]
            momentum: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            hyperball: bool = group["hyperball"]
            wd: float = group["weight_decay"]
            mona_alpha: float = group.get("mona_alpha", 0.0)
            mona_beta: float = group.get("mona_beta", 0.9)
            sym_compat: bool = group.get("sym_compat", False)
            turbo_muon: bool = group.get("turbo_muon", False)
            cautious_wd: bool = group.get("cautious_wd", False)
            split_concat: bool = group.get("split_concat", False)
            compile_muon: bool = group.get("compile_muon", True)
            dist_shard: bool = group.get("dist_shard", True)
            use_split = bool(sym_compat or split_concat)
            ortho_steps = 4 if turbo_muon else ns_steps
            use_dist_shard = (
                bool(dist_shard)
                and dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            )

            active_params: list[torch.nn.Parameter] = []
            meta_list: list[tuple[bool, bool, bool, bool, tuple[int, ...] | None, dict[str, object]]] = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.ndim not in (2, 3):
                    raise RuntimeError(f"MuonH only supports 2D or 3D matrix parameters, got {tuple(grad.shape)}")
                is_rowwise = bool(hyperball and grad.ndim == 2 and getattr(p, "_hyperball_rowwise", False))
                is_swiglu_2d = use_split and grad.ndim == 2 and getattr(p, "_swiglu_concat", False)
                is_swiglu_3d = use_split and grad.ndim == 3 and getattr(p, "_swiglu_concat_last", False)
                is_swiglu_3d_dim1 = use_split and grad.ndim == 3 and getattr(p, "_swiglu_concat_dim1", False)
                row_splits: tuple[int, ...] | None = (
                    getattr(p, "_muon_row_splits", None) if (use_split and grad.ndim == 2) else None
                )
                state = self._init_param_state(
                    p, grad, mona_alpha, is_swiglu_2d, is_swiglu_3d, is_swiglu_3d_dim1, row_splits, is_rowwise
                )
                active_params.append(p)
                meta_list.append((is_rowwise, is_swiglu_2d, is_swiglu_3d, is_swiglu_3d_dim1, row_splits, state))

            if not active_params:
                continue

            # 1. Batched multi-tensor momentum update via C++ `_foreach_lerp_`
            by_dev_dt: dict[tuple[torch.device, torch.dtype], list[int]] = {}
            for idx, p in enumerate(active_params):
                assert p.grad is not None
                by_dev_dt.setdefault((p.device, p.grad.dtype), []).append(idx)

            defer_nesterov = bool(nesterov and mona_alpha <= 0.0)
            g_eff_list: list[torch.Tensor | None] = [None] * len(active_params)
            buf_list: list[torch.Tensor | None] = [None] * len(active_params)
            for indices in by_dev_dt.values():
                grads = [active_params[i].grad for i in indices]  # type: ignore[misc]
                bufs = [meta_list[i][5]["momentum_buffer"] for i in indices]  # type: ignore[misc]
                torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
                if mona_alpha > 0.0:
                    effs = torch._foreach_lerp(grads, bufs, momentum) if nesterov else bufs
                    prevs = [meta_list[i][5]["prev_grad"] for i in indices]  # type: ignore[misc]
                    emas = [meta_list[i][5]["diff_ema"] for i in indices]  # type: ignore[misc]
                    diffs = torch._foreach_sub(grads, prevs)
                    torch._foreach_copy_(prevs, grads)
                    torch._foreach_lerp_(emas, diffs, 1.0 - mona_beta)
                    effs = torch._foreach_add(effs, emas, alpha=mona_alpha)
                    for i, ge in zip(indices, effs):
                        g_eff_list[i] = ge
                elif defer_nesterov:
                    for i, g_t, b_t in zip(indices, grads, bufs):
                        g_eff_list[i] = g_t
                        buf_list[i] = b_t
                else:
                    for i, b_t in zip(indices, bufs):
                        g_eff_list[i] = b_t

            # 2. Transpose-normalized 3D shape bucketing `(device, M_short, N_long)` with bounded chunking
            # Each task entry: (p_3d, g_3d_oriented, b_3d_oriented_or_None, trans, aspect, is_rowwise, rad_tensor_or_None)
            world_scale = dist.get_world_size() if use_dist_shard else 1
            chunk_elem_budget = 32_000_000 * max(1, int(world_scale))
            buckets: dict[
                tuple[torch.device, int, int],
                list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool, float, bool, torch.Tensor | None]],
            ] = {}

            def _push_chunk(
                p_3d: torch.Tensor,
                g_3d: torch.Tensor,
                b_3d: torch.Tensor | None,
                is_rowwise_flag: bool,
                rad_t: torch.Tensor | None,
            ) -> None:
                n_sl, r_dim, c_dim = g_3d.shape
                aspect = math.sqrt(max(1.0, r_dim / c_dim))
                if r_dim > c_dim:
                    g_ori = g_3d.transpose(-2, -1)
                    b_ori = b_3d.transpose(-2, -1) if b_3d is not None else None
                    trans = True
                    m_s, n_l = c_dim, r_dim
                else:
                    g_ori = g_3d
                    b_ori = b_3d
                    trans = False
                    m_s, n_l = r_dim, c_dim

                per_slice_elems = max(1, m_s * n_l)
                max_slices = max(1, chunk_elem_budget // per_slice_elems)
                b_key = (p_3d.device, m_s, n_l)
                if n_sl <= max_slices:
                    buckets.setdefault(b_key, []).append(
                        (p_3d, g_ori, b_ori, trans, aspect, is_rowwise_flag, rad_t)
                    )
                    return
                for st in range(0, n_sl, max_slices):
                    ed = min(n_sl, st + max_slices)
                    rad_sub = rad_t[st:ed] if (rad_t is not None and rad_t.ndim >= 1 and rad_t.shape[0] == n_sl) else rad_t
                    buckets.setdefault(b_key, []).append(
                        (
                            p_3d[st:ed],
                            g_ori[st:ed],
                            b_ori[st:ed] if b_ori is not None else None,
                            trans,
                            aspect,
                            is_rowwise_flag,
                            rad_sub,
                        )
                    )

            for p, ge_opt, b_opt, (is_rowwise, is_swiglu_2d, is_swiglu_3d, is_swiglu_3d_dim1, row_splits, state) in zip(
                active_params, g_eff_list, buf_list, meta_list
            ):
                assert ge_opt is not None
                g_eff = ge_opt
                b_eff = b_opt
                if is_rowwise:
                    rad_row: torch.Tensor = state["init_row_radius"]  # type: ignore[assignment]
                    _push_chunk(
                        p.unsqueeze(0),
                        g_eff.unsqueeze(0),
                        b_eff.unsqueeze(0) if b_eff is not None else None,
                        True,
                        rad_row,
                    )
                elif is_swiglu_2d:
                    h_half, d_in = p.shape[0] // 2, p.shape[1]
                    rad_3d = state["init_radius"] if hyperball else None  # type: ignore[assignment]
                    _push_chunk(
                        p.view(2, h_half, d_in),
                        g_eff.view(2, h_half, d_in),
                        b_eff.view(2, h_half, d_in) if b_eff is not None else None,
                        False,
                        rad_3d,  # type: ignore[arg-type]
                    )
                elif is_swiglu_3d:
                    _, _, two_h = p.shape
                    h_half = two_h // 2
                    rad_b: torch.Tensor | None = state["init_radius"] if hyperball else None  # type: ignore[assignment]
                    _push_chunk(
                        p[:, :, :h_half],
                        g_eff[:, :, :h_half],
                        b_eff[:, :, :h_half] if b_eff is not None else None,
                        False,
                        rad_b[0::2] if rad_b is not None else None,
                    )
                    _push_chunk(
                        p[:, :, h_half:],
                        g_eff[:, :, h_half:],
                        b_eff[:, :, h_half:] if b_eff is not None else None,
                        False,
                        rad_b[1::2] if rad_b is not None else None,
                    )
                elif is_swiglu_3d_dim1:
                    _, two_h, _ = p.shape
                    h_half = two_h // 2
                    rad_b1: torch.Tensor | None = state["init_radius"] if hyperball else None  # type: ignore[assignment]
                    _push_chunk(
                        p[:, :h_half, :],
                        g_eff[:, :h_half, :],
                        b_eff[:, :h_half, :] if b_eff is not None else None,
                        False,
                        rad_b1[0::2] if rad_b1 is not None else None,
                    )
                    _push_chunk(
                        p[:, h_half:, :],
                        g_eff[:, h_half:, :],
                        b_eff[:, h_half:, :] if b_eff is not None else None,
                        False,
                        rad_b1[1::2] if rad_b1 is not None else None,
                    )
                elif row_splits is not None:
                    p_slices = p.split(row_splits, dim=0)
                    g_slices = g_eff.split(row_splits, dim=0)
                    b_slices = b_eff.split(row_splits, dim=0) if b_eff is not None else (None,) * len(p_slices)
                    rad_list: list[torch.Tensor] | None = state["init_radius"] if hyperball else None  # type: ignore[assignment]
                    for s_idx, (ps, gs, bs) in enumerate(zip(p_slices, g_slices, b_slices)):
                        rs = rad_list[s_idx].unsqueeze(0) if rad_list is not None else None
                        _push_chunk(
                            ps.unsqueeze(0),
                            gs.unsqueeze(0),
                            bs.unsqueeze(0) if bs is not None else None,
                            False,
                            rs,
                        )
                elif p.ndim == 3:
                    rad_e = state["init_radius"] if hyperball else None  # type: ignore[assignment]
                    _push_chunk(p, g_eff, b_eff, False, rad_e)  # type: ignore[arg-type]
                else:
                    rad_2d = state["init_radius"].unsqueeze(0) if hyperball else None  # type: ignore[union-attr]
                    _push_chunk(
                        p.unsqueeze(0),
                        g_eff.unsqueeze(0),
                        b_eff.unsqueeze(0) if b_eff is not None else None,
                        False,
                        rad_2d,
                    )

            g_eff_list.clear()
            buf_list.clear()

            # 3. Execute batched 3D orthogonalization & fused in-place updates in memory-bounded chunks
            for all_tasks in buckets.values():
                sub_chunks: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool, float, bool, torch.Tensor | None]]] = []
                cur_chunk: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, bool, float, bool, torch.Tensor | None]] = []
                cur_elems = 0
                for t_item in all_tasks:
                    t_elems = t_item[1].numel()
                    if cur_chunk and (cur_elems + t_elems) > chunk_elem_budget:
                        sub_chunks.append(cur_chunk)
                        cur_chunk = []
                        cur_elems = 0
                    cur_chunk.append(t_item)
                    cur_elems += t_elems
                if cur_chunk:
                    sub_chunks.append(cur_chunk)

                for tasks in sub_chunks:
                    if len(tasks) == 1:
                        t0 = tasks[0]
                        g_batch = t0[1].lerp(t0[2], momentum) if t0[2] is not None else t0[1]
                    else:
                        if tasks[0][2] is not None:
                            g_batch = torch.cat([t[1].lerp(t[2], momentum) for t in tasks], dim=0)  # type: ignore[arg-type]
                        else:
                            g_batch = torch.cat([t[1] for t in tasks], dim=0)

                    if use_dist_shard:
                        world_size = dist.get_world_size()
                        rank = dist.get_rank()
                        n_slices, m_dim, n_dim = g_batch.shape
                        comm_dt = torch.bfloat16 if g_batch.is_cuda else torch.float32
                        if n_slices == 1:
                            if rank == 0:
                                ortho_batch = _run_ortho_3d_oriented(
                                    g_batch,
                                    turbo=turbo_muon,
                                    steps=ortho_steps,
                                    use_compile=compile_muon,
                                ).to(dtype=comm_dt).contiguous()
                            else:
                                ortho_batch = torch.empty(
                                    (1, m_dim, n_dim), device=g_batch.device, dtype=comm_dt
                                )
                            dist.broadcast(ortho_batch, src=0)
                        else:
                            chunk = (n_slices + world_size - 1) // world_size
                            n_pad = chunk * world_size
                            s0 = rank * chunk
                            s1 = min(n_slices, s0 + chunk)
                            if s0 < n_slices:
                                local_g = g_batch[s0:s1]
                                if local_g.shape[0] < chunk:
                                    pad_g = torch.zeros(
                                        (chunk - local_g.shape[0], m_dim, n_dim),
                                        device=g_batch.device,
                                        dtype=g_batch.dtype,
                                    )
                                    local_g = torch.cat((local_g, pad_g), dim=0)
                                local_ortho = _run_ortho_3d_oriented(
                                    local_g,
                                    turbo=turbo_muon,
                                    steps=ortho_steps,
                                    use_compile=compile_muon,
                                ).to(dtype=comm_dt).contiguous()
                            else:
                                local_ortho = torch.zeros(
                                    (chunk, m_dim, n_dim), device=g_batch.device, dtype=comm_dt
                                )
                            gathered = torch.empty(
                                (n_pad, m_dim, n_dim), device=g_batch.device, dtype=comm_dt
                            )
                            dist.all_gather_into_tensor(gathered, local_ortho)
                            ortho_batch = gathered[:n_slices]
                    else:
                        ortho_batch = _run_ortho_3d_oriented(
                            g_batch,
                            turbo=turbo_muon,
                            steps=ortho_steps,
                            use_compile=compile_muon,
                        )
                    del g_batch

                    if hyperball and not any(t[5] for t in tasks):
                        # Fast 3D-bucketed Hyperball tangent projection + Frobenius retraction (transpose-equivariant!)
                        p_ori_list = [t[0].transpose(-2, -1) if t[3] else t[0] for t in tasks]
                        w_batch = p_ori_list[0] if len(p_ori_list) == 1 else torch.cat(p_ori_list, dim=0)
                        rad_batch = (
                            tasks[0][6]
                            if len(tasks) == 1
                            else torch.cat([t[6] for t in tasks], dim=0)  # type: ignore[list-item]
                        )
                        assert rad_batch is not None
                        w_ret_batch = _run_retract_hyperball_3d(
                            w_batch,
                            ortho_batch,
                            rad_batch,
                            lr,
                            use_compile=compile_muon,
                        )
                        offset = 0
                        for p_3d, g_ori, _, trans, _, _, _ in tasks:
                            k_cnt = g_ori.shape[0]
                            w_chunk = w_ret_batch[offset : offset + k_cnt]
                            offset += k_cnt
                            w_dst = w_chunk.transpose(-2, -1) if trans else w_chunk
                            p_3d.copy_(w_dst.to(dtype=p_3d.dtype))
                        del w_batch, w_ret_batch
                    else:
                        offset = 0
                        for p_3d, g_ori, _, trans, aspect, is_rowwise_flag, rad_t in tasks:
                            k_cnt = g_ori.shape[0]
                            u_chunk = ortho_batch[offset : offset + k_cnt]
                            offset += k_cnt
                            u_3d = u_chunk.transpose(-2, -1) if trans else u_chunk

                            if hyperball:
                                assert rad_t is not None
                                if is_rowwise_flag:
                                    p_2d = p_3d.squeeze(0)
                                    w_ret = self._retract_hyperball_rowwise(
                                        p_2d.detach().float(), u_3d.squeeze(0).float(), rad_t, lr
                                    )
                                    p_2d.copy_(w_ret.to(dtype=p_2d.dtype))
                                else:
                                    w_ret = self._retract_hyperball(
                                        p_3d.detach().float(), u_3d.float(), rad_t, lr
                                    )
                                    p_3d.copy_(w_ret.to(dtype=p_3d.dtype))
                            else:
                                self._apply_non_hyperball_update_3d(p_3d, u_3d, lr, wd, aspect, cautious_wd)
                    del ortho_batch

        return loss


class SymRowAdamW(Optimizer):
    """
    S_V x O(D) Symmetry-Compatible Row-RMS Optimizer for Vocabulary Embeddings & Tied LM Head
    (Lau & Su, NeurIPS 2026).
    """

    def __init__(
        self,
        params: Iterable[dict[str, object]] | Iterable[torch.nn.Parameter],
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        cautious_wd: bool = False,
    ) -> None:
        defaults = dict(lr=lr, base_lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, cautious_wd=cautious_wd)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            wd: float = group["weight_decay"]
            cautious_wd: bool = group.get("cautious_wd", False)

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise RuntimeError(f"SymRowAdamW expects 2D (V, D) parameter, got {tuple(p.shape)}")
                g = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_row_sq"] = torch.zeros((p.shape[0], 1), device=p.device, dtype=torch.float32)

                state["step"] += 1
                t: int = state["step"]
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_row_sq: torch.Tensor = state["exp_avg_row_sq"]

                if not cautious_wd and wd > 0.0:
                    p.mul_(1.0 - lr * wd)

                exp_avg.lerp_(g, 1.0 - beta1)
                row_msq = g.pow(2).mean(dim=-1, keepdim=True)
                exp_avg_row_sq.lerp_(row_msq, 1.0 - beta2)

                bc1 = 1.0 - beta1**t
                bc2 = 1.0 - beta2**t
                denom = (exp_avg_row_sq / bc2).sqrt().add_(eps)

                if cautious_wd:
                    u_scaled = (exp_avg / bc1) / denom
                    p_f = p.float()
                    if wd > 0.0:
                        cwd_mask = ((u_scaled * p_f) >= 0.0).to(torch.float32)
                        total_u = u_scaled + wd * p_f * cwd_mask
                    else:
                        total_u = u_scaled
                    if p.dtype == torch.float32:
                        p.add_(total_u, alpha=-lr)
                    else:
                        p.copy_((p_f - lr * total_u).to(dtype=p.dtype))
                else:
                    step_size = lr / bc1
                    if p.dtype == torch.float32:
                        p.addcdiv_(exp_avg, denom, value=-step_size)
                    else:
                        p.copy_((p.float() - step_size * (exp_avg / denom)).to(dtype=p.dtype))

        return loss


class HybridMuonAdamW:
    """
    Unified wrapper coordinating 3D-Batched MuonH (for 2D linear & 3D MoE expert matrices),
    optional SymRowAdamW, and AdamW (with dedicated zero-decay fast groups for sparse Engram
    memory tables, MoE routers, and MuonH-v2 zero-init gates / decoupled output scales).
    """

    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 0.012,
        adamw_lr: float = 3e-4,
        sym_row_lr: float | None = None,
        adamw_weight_decay: float = 0.1,
        muon_weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
        hyperball: bool = True,
        hyperball_v2: bool = False,
        true_hyperball: bool = False,
        muon_hyperball_lr: float | None = None,
        mona_alpha: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.95),
        sym_compat: bool = False,
        turbo_muon: bool = False,
        cautious_wd: bool = False,
        muon_split_concat: bool = False,
        engram_lr_mult: float = 1.0,
        compile_muon: bool = True,
        batched_muon: bool = True,
        dist_shard: bool = True,
    ) -> None:
        if hyperball_v2 and true_hyperball:
            raise ValueError("hyperball_v2 and true_hyperball are mutually exclusive")
        if hyperball_v2 or true_hyperball:
            hyperball = True
        self.sym_compat = sym_compat
        self.hyperball = hyperball
        self.hyperball_v2 = hyperball_v2
        self.true_hyperball = true_hyperball
        self.turbo_muon = turbo_muon
        self.cautious_wd = cautious_wd
        self.muon_split_concat = muon_split_concat
        self.engram_lr_mult = float(engram_lr_mult)
        resolved_sym_row_lr = (0.3 * muon_lr) if sym_row_lr is None else sym_row_lr
        # Exact empirical median steady-state angular step rate measured from r9a/model-final-step-00012208.pt: 0.00387 rad
        resolved_hb_lr = (
            float(muon_hyperball_lr)
            if (muon_hyperball_lr is not None and muon_hyperball_lr > 0.0)
            else (0.0039 if true_hyperball else muon_lr)
        )
        self.muon_hyperball_base_lr = resolved_hb_lr

        muon_params: list[nn.Parameter] = []
        muon_unconstrained_params: list[nn.Parameter] = []
        sym_row_decay_params: list[nn.Parameter] = []
        sym_row_nodecay_params: list[nn.Parameter] = []
        engram_sparse_table_params: list[nn.Parameter] = []
        engram_table_3e3_params: list[nn.Parameter] = []
        out_scale_3e3_params: list[nn.Parameter] = []
        router_engram_gate_params: list[nn.Parameter] = []
        fast_1e3_nodecay_params: list[nn.Parameter] = []
        adam_decay_params: list[nn.Parameter] = []
        adam_nodecay_params: list[nn.Parameter] = []

        vocab_row_markers = ("token_embedding.weight", "lm_head.weight", "engram.memory_table", "token_v_mem")
        narrow_gate_markers = ("lambda_proj.", "forget_proj.")
        no_wd_markers = (
            "engram.memory_table",
            "engram.gate_proj",
            "engram.out_proj",
            "token_v_mem",
            "router",
            "xtoken_gain",
            "canon",
            "lambda",
            "screening_rho",
            "forget_",
            "lag_bias",
            "lag_weights",
            "q_pos",
            "q_neg",
            "w_pos",
            "w_neg",
            "key_gain",
            "out_scale",
            "out_gate_slot_bias",
            "tala_mla_kv_gain",
            "row_fox",
            "recurloop_",
            "loop_embedding",
        )

        seen: set[int] = set()
        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))

            is_engram_table = bool(getattr(param, "_is_engram_table", False))
            if is_engram_table:
                engram_sparse_table_params.append(param)
                continue

            is_vocab_row = sym_compat and param.ndim == 2 and any(m in name for m in vocab_row_markers)
            no_muon = getattr(param, "_no_muon", False) or (
                sym_compat and any(m in name for m in narrow_gate_markers)
            )
            is_conv = ".canon." in name

            if not is_vocab_row and not no_muon and not is_conv and param.ndim in (2, 3):
                if true_hyperball:
                    init_frob = float(torch.linalg.vector_norm(param.detach().float()).item())
                    no_hb = (
                        bool(getattr(param, "_no_hyperball", False))
                        or ("token_embedding.weight" in name)
                        or ("lm_head.weight" in name)
                        or (init_frob < 1e-3)
                    )
                    if no_hb:
                        muon_unconstrained_params.append(param)
                    else:
                        muon_params.append(param)
                    continue
                if hyperball_v2:
                    init_frob = float(torch.linalg.vector_norm(param.detach().float()).item())
                    if init_frob < 1e-3:
                        fast_1e3_nodecay_params.append(param)
                        continue
                    if "token_embedding.weight" in name or "lm_head.weight" in name:
                        param._hyperball_rowwise = True  # type: ignore[attr-defined]
                muon_params.append(param)
            else:
                is_no_wd = param.ndim < 2 or any(m in name for m in no_wd_markers)
                if is_vocab_row:
                    if is_no_wd:
                        sym_row_nodecay_params.append(param)
                    else:
                        sym_row_decay_params.append(param)
                elif "engram.memory_table" in name:
                    if self.engram_lr_mult != 1.0:
                        engram_sparse_table_params.append(param)
                    else:
                        engram_table_3e3_params.append(param)
                elif ("engram.gate_proj" in name) or ("engram.out_proj" in name) or (".routers." in name):
                    router_engram_gate_params.append(param)
                elif (hyperball_v2 or true_hyperball) and ("out_scale" in name):
                    out_scale_3e3_params.append(param)
                else:
                    if is_no_wd:
                        adam_nodecay_params.append(param)
                    else:
                        adam_decay_params.append(param)

        self.muon_base_lr = muon_lr
        self.sym_row_base_lr = resolved_sym_row_lr
        self.adamw_base_lr = adamw_lr
        self.muon_hyperball_param_count = sum(p.numel() for p in muon_params) if hyperball else 0
        self.muon_unconstrained_param_count = (
            sum(p.numel() for p in muon_unconstrained_params)
            if true_hyperball
            else (0 if hyperball else sum(p.numel() for p in muon_params))
        )
        self.muon_param_count = sum(p.numel() for p in muon_params) + sum(
            p.numel() for p in muon_unconstrained_params
        )
        self.sym_row_param_count = sum(p.numel() for p in sym_row_decay_params) + sum(
            p.numel() for p in sym_row_nodecay_params
        )
        all_adam_params = (
            engram_sparse_table_params
            + engram_table_3e3_params
            + out_scale_3e3_params
            + router_engram_gate_params
            + fast_1e3_nodecay_params
            + adam_decay_params
            + adam_nodecay_params
        )
        self.adamw_param_count = self.sym_row_param_count + sum(p.numel() for p in all_adam_params)

        if true_hyperball:
            muon_groups: list[dict[str, object]] = []
            if muon_params:
                muon_groups.append(
                    {
                        "params": muon_params,
                        "lr": resolved_hb_lr,
                        "base_lr": resolved_hb_lr,
                        "hyperball": True,
                        "weight_decay": 0.0,
                        "cautious_wd": False,
                    }
                )
            if muon_unconstrained_params:
                muon_groups.append(
                    {
                        "params": muon_unconstrained_params,
                        "lr": muon_lr,
                        "base_lr": muon_lr,
                        "hyperball": False,
                        "weight_decay": muon_weight_decay,
                        "cautious_wd": cautious_wd,
                    }
                )
            self.muon: MuonH | None = (
                MuonH(
                    muon_groups,
                    lr=resolved_hb_lr,
                    momentum=muon_momentum,
                    ns_steps=ns_steps,
                    hyperball=True,
                    weight_decay=0.0,
                    mona_alpha=mona_alpha,
                    sym_compat=sym_compat,
                    turbo_muon=turbo_muon,
                    cautious_wd=cautious_wd,
                    muon_split_concat=muon_split_concat,
                    compile_muon=compile_muon,
                    batched=batched_muon,
                    dist_shard=dist_shard,
                )
                if muon_groups
                else None
            )
        else:
            eff_muon_lr = resolved_hb_lr if (hyperball and muon_hyperball_lr is not None and muon_hyperball_lr > 0.0) else muon_lr
            self.muon = (
                MuonH(
                    muon_params,
                    lr=eff_muon_lr,
                    momentum=muon_momentum,
                    ns_steps=ns_steps,
                    hyperball=hyperball,
                    weight_decay=0.0 if hyperball else muon_weight_decay,
                    mona_alpha=mona_alpha,
                    sym_compat=sym_compat,
                    turbo_muon=turbo_muon,
                    cautious_wd=cautious_wd,
                    muon_split_concat=muon_split_concat,
                    compile_muon=compile_muon,
                    batched=batched_muon,
                    dist_shard=dist_shard,
                )
                if muon_params
                else None
            )

        sym_row_groups: list[dict[str, object]] = []
        if sym_row_decay_params:
            sym_row_groups.append(
                {"params": sym_row_decay_params, "weight_decay": muon_weight_decay, "lr": resolved_sym_row_lr, "base_lr": resolved_sym_row_lr}
            )
        if sym_row_nodecay_params:
            sym_row_groups.append(
                {"params": sym_row_nodecay_params, "weight_decay": 0.0, "lr": resolved_sym_row_lr, "base_lr": resolved_sym_row_lr}
            )
        self.sym_row_adamw: SymRowAdamW | None = (
            SymRowAdamW(sym_row_groups, lr=resolved_sym_row_lr, betas=betas, cautious_wd=cautious_wd)
            if sym_row_groups
            else None
        )

        adam_groups: list[dict[str, object]] = []

        def _append_adam_by_dtype(params_list: list[nn.Parameter], **kwargs: object) -> None:
            if not params_list:
                return
            by_dt: dict[torch.dtype, list[nn.Parameter]] = {}
            for prm in params_list:
                by_dt.setdefault(prm.dtype, []).append(prm)
            for dt_params in by_dt.values():
                adam_groups.append({"params": dt_params, **kwargs})

        router_engram_lr = min(1e-3, 4.0 * float(adamw_lr))
        _append_adam_by_dtype(adam_decay_params, weight_decay=adamw_weight_decay, lr=adamw_lr, base_lr=adamw_lr)
        _append_adam_by_dtype(adam_nodecay_params, weight_decay=0.0, lr=adamw_lr, base_lr=adamw_lr)
        _append_adam_by_dtype(router_engram_gate_params, weight_decay=0.0, lr=router_engram_lr, base_lr=router_engram_lr)
        _append_adam_by_dtype(fast_1e3_nodecay_params, weight_decay=0.0, lr=1e-3, base_lr=1e-3)
        _append_adam_by_dtype(out_scale_3e3_params, weight_decay=0.0, lr=3e-3, base_lr=3e-3)
        if engram_sparse_table_params:
            engram_table_lr = float(adamw_lr) * self.engram_lr_mult
            _append_adam_by_dtype(
                engram_sparse_table_params,
                weight_decay=0.0,
                lr=engram_table_lr,
                base_lr=engram_table_lr,
                betas=(0.9, 0.99),
            )
        _append_adam_by_dtype(engram_table_3e3_params, weight_decay=0.0, lr=3e-3, base_lr=3e-3)
        use_fused = any(p.is_cuda for p in all_adam_params)
        self.adamw: torch.optim.AdamW | None = (
            torch.optim.AdamW(adam_groups, lr=adamw_lr, betas=betas, fused=use_fused)
            if adam_groups
            else None
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        if self.sym_row_adamw is not None:
            self.sym_row_adamw.zero_grad(set_to_none=set_to_none)
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr_multiplier(self, mult: float) -> None:
        if self.muon is not None:
            for g in self.muon.param_groups:
                g["lr"] = float(g.get("base_lr", self.muon_base_lr)) * mult
        if self.sym_row_adamw is not None:
            for g in self.sym_row_adamw.param_groups:
                g["lr"] = float(g.get("base_lr", self.sym_row_base_lr)) * mult
        if self.adamw is not None:
            for g in self.adamw.param_groups:
                g["lr"] = float(g.get("base_lr", self.adamw_base_lr)) * mult

    def step(self) -> None:
        if self.muon is not None:
            self.muon.step()
        if self.sym_row_adamw is not None:
            self.sym_row_adamw.step()
        if self.adamw is not None:
            self.adamw.step()

    def state_dict(self) -> dict[str, object]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "sym_row_adamw": self.sym_row_adamw.state_dict() if self.sym_row_adamw is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])  # type: ignore[arg-type]
        if self.sym_row_adamw is not None and state.get("sym_row_adamw") is not None:
            self.sym_row_adamw.load_state_dict(state["sym_row_adamw"])  # type: ignore[arg-type]
        if self.adamw is not None and state.get("adamw") is not None:
            self.adamw.load_state_dict(state["adamw"])  # type: ignore[arg-type]

    @torch.no_grad()
    def reset_param_slices_state(
        self,
        targets: Iterable[tuple[torch.nn.Parameter, int | list[int] | None]],
    ) -> None:
        """
        Resets optimizer momentum/variance state ONLY for newly warm-cloned parameters or row slices
        (e.g., `slot=2` and `R=3` multi-exit residual queries at the Stage 1 -> Stage 2 curriculum transition),
        preserving all existing momentum buffers for `slot=0, 1` and shared trunk parameters.
        """
        sub_opts: list[Optimizer] = [
            opt for opt in (self.muon, self.sym_row_adamw, self.adamw) if opt is not None
        ]
        for param, row_sel in targets:
            for opt in sub_opts:
                if param not in opt.state:
                    continue
                if row_sel is None:
                    opt.state.pop(param, None)
                else:
                    st = opt.state[param]
                    for val in st.values():
                        if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == param.shape[0]:
                            val[row_sel] = 0
