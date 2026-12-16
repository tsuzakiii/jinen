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


if HAS_TRITON:
    @triton.jit
    def _relu2_fwd_kernel(X, Y, N_ELEMENTS, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMENTS
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        y = r * r
        tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _relu2_bwd_kernel(X, dY, dX, N_ELEMENTS, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMENTS
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dY + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(x, 0.0)
        dx = 2.0 * r * dy
        tl.store(dX + offs, dx.to(dX.dtype.element_ty), mask=mask)

    @triton.jit
    def _moe_combine_fwd_kernel(
        ExpOut,
        Weights,
        InvOrder,
        Out,
        D,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        base_tk = tok * TOP_K
        for k in tl.static_range(0, TOP_K):
            s_idx = tl.load(InvOrder + base_tk + k).to(tl.int64)
            w_tk = tl.load(Weights + base_tk + k).to(tl.float32)
            val = tl.load(ExpOut + s_idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += w_tk * val

        tl.store(Out + tok.to(tl.int64) * D + offs_d, acc.to(Out.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _moe_combine_bwd_kernel(
        dOut,
        ExpOut,
        Weights,
        Order,
        dExpOut,
        dWeights,
        D,
        TOP_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        flat_tk = tl.load(Order + pid_s).to(tl.int64)
        tok = flat_tk // TOP_K
        w_tk = tl.load(Weights + flat_tk).to(tl.float32)

        dw_acc = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs_d = d0 + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            dy = tl.load(dOut + tok * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            eo = tl.load(ExpOut + pid_s * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            dw_acc += tl.sum(dy * eo, axis=0)
            dx = dy * w_tk
            tl.store(dExpOut + pid_s * D + offs_d, dx.to(dExpOut.dtype.element_ty), mask=mask_d)

        tl.store(dWeights + flat_tk, dw_acc)


class _TritonReLU2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        y = torch.empty_like(x_c)
        n = x_c.numel()
        block = 1024
        _relu2_fwd_kernel[(triton.cdiv(n, block),)](x_c, y, n, BLOCK=block)
        ctx.save_for_backward(x_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x_c,) = ctx.saved_tensors
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        n = x_c.numel()
        block = 1024
        _relu2_bwd_kernel[(triton.cdiv(n, block),)](x_c, dy_c, dx, n, BLOCK=block)
        return dx


class _TritonMoECombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        exp_out: torch.Tensor,
        chosen_weights: torch.Tensor,
        inv_order: torch.Tensor,
        order: torch.Tensor,
    ) -> torch.Tensor:
        exp_c = exp_out if exp_out.is_contiguous() else exp_out.contiguous()
        w_c = chosen_weights if chosen_weights.is_contiguous() else chosen_weights.contiguous()
        inv_c = inv_order if inv_order.is_contiguous() else inv_order.contiguous()
        ord_c = order if order.is_contiguous() else order.contiguous()

        num_tokens, top_k = w_c.shape
        dim = exp_c.shape[1]
        out = torch.empty((num_tokens, dim), device=exp_c.device, dtype=exp_c.dtype)
        block_d = 128
        _moe_combine_fwd_kernel[(num_tokens, triton.cdiv(dim, block_d))](
            exp_c,
            w_c,
            inv_c,
            out,
            dim,
            TOP_K=top_k,
            BLOCK_D=block_d,
            num_warps=4,
        )
        ctx.save_for_backward(exp_c, w_c, ord_c)
        ctx.top_k = top_k
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        exp_c, w_c, ord_c = ctx.saved_tensors
        dy_c = d_out if d_out.is_contiguous() else d_out.contiguous()
        nk, dim = exp_c.shape
        d_exp = torch.empty_like(exp_c)
        d_w = torch.empty((nk,), device=exp_c.device, dtype=torch.float32)
        _moe_combine_bwd_kernel[(nk,)](
            dy_c,
            exp_c,
            w_c,
            ord_c,
            d_exp,
            d_w,
            dim,
            TOP_K=ctx.top_k,
            BLOCK_D=256,
            num_warps=4,
        )
        return d_exp, d_w.view_as(w_c).to(dtype=w_c.dtype), None, None


class _GroupedMMFn(torch.autograd.Function):
    """
    Autocast-safe & non-contiguous-grad-safe wrapper around cuBLAS `torch._grouped_mm`.
      x:    (M, K)
      w:    (E, K, N) (may be FP32 master weights while x is BF16 under autocast)
      offs: (E,) int32 cumulative token end offsets on CUDA
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        x_bf = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(dtype=torch.bfloat16).contiguous()
        w_bf = w if (w.dtype == torch.bfloat16 and w.is_contiguous()) else w.to(dtype=torch.bfloat16).contiguous()
        y = torch._grouped_mm(x_bf, w_bf, offs=offs)
        ctx.save_for_backward(x_bf, w_bf, offs)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_bf, w_bf, offs = ctx.saved_tensors
        dy_bf = dy if (dy.dtype == torch.bfloat16 and dy.is_contiguous()) else dy.to(dtype=torch.bfloat16).contiguous()
        dx_bf = torch._grouped_mm(dy_bf, w_bf.transpose(-2, -1), offs=offs)
        dw_bf = torch._grouped_mm(x_bf.transpose(0, 1), dy_bf, offs=offs)
        dx = dx_bf if ctx.x_dtype == torch.bfloat16 else dx_bf.to(dtype=ctx.x_dtype)
        dw = dw_bf if ctx.w_dtype == torch.bfloat16 else dw_bf.to(dtype=ctx.w_dtype)
        return dx, dw, None


def _apply_ffn_activation(proj: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "swiglu":
        value, gate = proj.chunk(2, dim=-1)
        return value * F.silu(gate)
    if activation == "relu2":
        if HAS_TRITON and proj.is_cuda and proj.dtype in {torch.float16, torch.bfloat16}:
            return _TritonReLU2Fn.apply(proj)
        return F.relu(proj).square()
    raise ValueError(f"Unsupported activation: {activation}")


class DenseFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        activation: str = "swiglu",
        init_std: float = 0.02,
        out_std: float = 0.02,
        num_slots: int = 1,
        use_subnorm: bool = False,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.num_slots = max(1, num_slots)
        in_mult = 2 if activation == "swiglu" else 1
        self.in_proj = nn.Linear(dim, in_mult * hidden_dim, bias=False)
        if activation == "swiglu":
            self.in_proj.weight._swiglu_concat = True  # type: ignore[attr-defined]
        self.sub_norms: nn.ModuleList | None = (
            nn.ModuleList([nn.RMSNorm(hidden_dim, eps=norm_eps) for _ in range(self.num_slots)])
            if use_subnorm
            else None
        )
        self.out_proj = nn.Linear(hidden_dim, dim, bias=False)
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=out_std)

    def forward(self, x: torch.Tensor, slot_id: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        hidden = _apply_ffn_activation(self.in_proj(x), self.activation)
        if self.sub_norms is not None:
            hidden = self.sub_norms[slot_id % self.num_slots](hidden).to(dtype=x.dtype)
        out = self.out_proj(hidden)
        return out, x.new_zeros((), dtype=torch.float32), {}


class PerLoopRouterMoE(nn.Module):
    """
    Weight-shared Mixture-of-Experts with per-loop independent routers & sync-free Grouped GEMM,
    supporting both Full-Width MoE (`moe_latent_dim == 0`) and **Looped LatentMoE** (`moe_latent_dim > 0`).

    - When `moe_latent_dim > 0` (Nemotron-3 LatentMoE adapted to Recurrent-Depth Loops):
        * Per-loop `latent_down[slot]` (`D -> l`) + `latent_norms[slot]` project each loop's distinct
          representation subspace into a compact shared latent space `R^l`.
        * Fine-grained `SubNorm-ReLU^2` (or SwiGLU) routed experts `(E, l, H_e)` and `(E, H_e, l)` are
          shared across loops, cutting inactive expert params & All-to-All payload by `D/l` and speeding
          up batched `Muon` Newton-Schulz orthogonalization by `(D/l)^2`.
        * Per-loop `latent_up[slot]` (`l -> D`) maps back to the residual stream, while an optional
          Always-On `shared_expert` operates directly at full width `D` on 100% of tokens.
    """

    def __init__(
        self,
        config: DiffLoopConfig,
        num_slots: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.dim = config.dim
        self.latent_dim = config.moe_latent_dim
        self.expert_io_dim = self.latent_dim if self.latent_dim > 0 else self.dim
        self.num_experts = config.moe_num_experts
        self.top_k = config.moe_top_k
        self.expert_hidden = config.resolved_moe_expert_hidden_dim
        self.activation = config.resolved_moe_activation
        self.num_slots = num_slots
        self.bias_update_rate = config.moe_router_bias_update_rate
        self.aux_loss_weight = config.moe_aux_loss_weight

        in_mult = 2 if self.activation == "swiglu" else 1
        out_std = (
            config.init_std
            if config.decouple_out_scale
            else (config.init_std / math.sqrt(2.0 * max(1, config.effective_depth)))
        )

        if self.latent_dim > 0:
            self.latent_down: nn.ModuleList | None = nn.ModuleList(
                [nn.Linear(self.dim, self.latent_dim, bias=False) for _ in range(num_slots)]
            )
            self.latent_norms: nn.ModuleList | None = nn.ModuleList(
                [nn.RMSNorm(self.latent_dim, eps=config.norm_eps) for _ in range(num_slots)]
            )
            self.latent_up: nn.ModuleList | None = nn.ModuleList(
                [nn.Linear(self.latent_dim, self.dim, bias=False) for _ in range(num_slots)]
            )
            for down_proj, up_proj in zip(self.latent_down, self.latent_up):
                nn.init.normal_(down_proj.weight, mean=0.0, std=config.init_std)
                nn.init.normal_(up_proj.weight, mean=0.0, std=out_std)
            expert_out_std = config.init_std
        else:
            self.latent_down = None
            self.latent_norms = None
            self.latent_up = None
            expert_out_std = out_std

        # 3D stacked 2D expert matrices -> directly compatible with batched Muon/MuonH orthogonalization
        self.expert_in = nn.Parameter(
            torch.empty(self.num_experts, self.expert_io_dim, in_mult * self.expert_hidden)
        )
        if self.activation == "swiglu":
            self.expert_in._swiglu_concat_last = True  # type: ignore[attr-defined]
        self.expert_out = nn.Parameter(
            torch.empty(self.num_experts, self.expert_hidden, self.expert_io_dim)
        )
        nn.init.normal_(self.expert_in, mean=0.0, std=config.init_std)
        nn.init.normal_(self.expert_out, mean=0.0, std=expert_out_std)

        self.sub_norms = (
            nn.ModuleList([nn.RMSNorm(self.expert_hidden, eps=config.norm_eps) for _ in range(num_slots)])
            if config.moe_use_subnorm
            else None
        )

        # Independent router per loop pass (reads full-width `dim` for zero routing information loss)
        self.routers = nn.ModuleList(
            [nn.Linear(self.dim, self.num_experts, bias=False) for _ in range(num_slots)]
        )
        for router in self.routers:
            nn.init.normal_(router.weight, mean=0.0, std=config.init_std)
            router.weight._no_muon = True  # type: ignore[attr-defined]

        # Aux-loss-free load-balancing bias buffer per (slot, expert)
        self.register_buffer("router_bias", torch.zeros(num_slots, self.num_experts, dtype=torch.float32))

        if config.moe_use_shared_expert and config.moe_shared_hidden_dim > 0:
            self.shared_expert: DenseFFN | None = DenseFFN(
                dim=self.dim,
                hidden_dim=config.moe_shared_hidden_dim,
                activation=config.mlp_activation,
                init_std=config.init_std,
                out_std=out_std,
            )
        else:
            self.shared_expert = None

    def forward(self, x: torch.Tensor, slot_id: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        bsz, seq_len, dim = x.shape
        num_tokens = bsz * seq_len
        flat_x = x.reshape(num_tokens, dim)
        slot = slot_id % self.num_slots

        router_logits = self.routers[slot](flat_x).float()  # (N, E)
        scores = torch.sigmoid(router_logits)

        biased_scores = scores + self.router_bias[slot].unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (N, K)

        chosen_scores = torch.gather(scores, dim=-1, index=topk_idx)  # (N, K)
        chosen_weights = chosen_scores / (chosen_scores.sum(dim=-1, keepdim=True) + 1e-6)
        chosen_weights = chosen_weights.to(dtype=x.dtype)

        counts_i64 = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts)
        counts = counts_i64.float()
        target_count = float(num_tokens * self.top_k) / float(self.num_experts)
        if self.training and self.bias_update_rate > 0.0:
            with torch.no_grad():
                load_error = target_count - counts
                self.router_bias[slot].add_(self.bias_update_rate * torch.sign(load_error))
                self.router_bias[slot].clamp_(-2.0, 2.0)

        if self.aux_loss_weight > 0.0 and self.training:
            probs = F.softmax(router_logits, dim=-1)
            frac = counts / max(1.0, float(num_tokens * self.top_k))
            aux_loss = self.aux_loss_weight * float(self.num_experts) * (probs.mean(dim=0) * frac).sum()
        else:
            aux_loss = x.new_zeros((), dtype=torch.float32)

        if self.latent_down is not None and self.latent_norms is not None:
            dispatch_in = self.latent_norms[slot](self.latent_down[slot](flat_x)).to(dtype=flat_x.dtype)
        else:
            dispatch_in = flat_x

        use_grouped_mm = (
            x.is_cuda
            and hasattr(torch, "_grouped_mm")
            and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
        )

        if use_grouped_mm:
            flat_expert_i32 = topk_idx.to(dtype=torch.int32).reshape(-1)
            order = torch.argsort(flat_expert_i32)
            sorted_tokens = torch.div(order, self.top_k, rounding_mode="floor")
            offs = counts_i64.cumsum(dim=0).to(dtype=torch.int32)
            dispatch_bf = dispatch_in if dispatch_in.dtype == torch.bfloat16 else dispatch_in.to(dtype=torch.bfloat16)
            inp = dispatch_bf.index_select(0, sorted_tokens)
            proj = _GroupedMMFn.apply(inp, self.expert_in, offs)
            act = _apply_ffn_activation(proj, self.activation)
            if self.sub_norms is not None:
                act = self.sub_norms[slot](act).to(dtype=torch.bfloat16)
            raw_exp_out = _GroupedMMFn.apply(act, self.expert_out, offs)
            if HAS_TRITON and self.top_k <= 16:
                order_i32 = order.to(dtype=torch.int32)
                inv_order = torch.empty_like(order_i32)
                inv_order.scatter_(
                    0,
                    order,
                    torch.arange(order.numel(), device=x.device, dtype=torch.int32),
                )
                out_routed = _TritonMoECombineFn.apply(
                    raw_exp_out,
                    chosen_weights.to(dtype=torch.bfloat16),
                    inv_order.view(num_tokens, self.top_k),
                    order_i32,
                ).to(dtype=dispatch_in.dtype)
            else:
                sorted_weights = chosen_weights.reshape(-1, 1).index_select(0, order).to(dtype=raw_exp_out.dtype)
                out_routed = torch.zeros_like(dispatch_in)
                out_routed.index_add_(0, sorted_tokens, (raw_exp_out * sorted_weights).to(dtype=out_routed.dtype))
        else:
            out_routed = torch.zeros_like(dispatch_in)
            flat_expert_ids = topk_idx.reshape(-1)
            order = torch.argsort(flat_expert_ids)
            sorted_tokens = torch.div(order, self.top_k, rounding_mode="floor")
            sorted_weights = chosen_weights.reshape(-1, 1).index_select(0, order)
            expert_counts = counts_i64.tolist()
            offset = 0
            for exp_id, cnt in enumerate(expert_counts):
                if cnt == 0:
                    continue
                tok_slice = sorted_tokens[offset : offset + cnt]
                w_slice = sorted_weights[offset : offset + cnt]
                inp = dispatch_in.index_select(0, tok_slice)
                proj = inp @ self.expert_in[exp_id]
                act = _apply_ffn_activation(proj, self.activation)
                if self.sub_norms is not None:
                    act = self.sub_norms[slot](act).to(dtype=inp.dtype)
                exp_out = (act @ self.expert_out[exp_id]) * w_slice
                out_routed.index_add_(0, tok_slice, exp_out.to(dtype=out_routed.dtype))
                offset += cnt

        if self.latent_up is not None:
            out_flat = self.latent_up[slot](out_routed)
        else:
            out_flat = out_routed

        out = out_flat.view(bsz, seq_len, dim)
        if self.shared_expert is not None:
            shared_out, _, _ = self.shared_expert(x)
            out = out + shared_out

        # Record lightweight summary tensor values only when not compiling; note `.item()` only runs if requested
        stats: dict[str, float] = {}
        if not torch.compiler.is_compiling() and not self.training:
            stats[f"moe_slot{slot}_max_load_ratio"] = float((counts.max() / max(1.0, target_count)).item())
            stats[f"moe_slot{slot}_active_experts"] = float((counts_i64 > 0).sum().item())

        return out, aux_loss, stats
