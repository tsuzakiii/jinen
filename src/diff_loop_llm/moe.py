from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

try:
    from .ffn_moe import HAS_TRITON as _HAS_MOE_TRITON, _TritonMoECombineFn
except Exception:  # pragma: no cover - graceful standalone import
    _HAS_MOE_TRITON = False
    _TritonMoECombineFn = None  # type: ignore[assignment, misc]


def _apply_swiglu_last(proj: torch.Tensor) -> torch.Tensor:
    """Applies SwiGLU on the last dimension `[..., 2 * D_ff] -> [..., D_ff]`."""
    val, gate = proj.chunk(2, dim=-1)
    return val * F.silu(gate)


class _GroupedMMTransposedFn(torch.autograd.Function):
    """
    Autocast-safe & transpose-native wrapper around `torch._grouped_mm` for `[E, N, K]` weights:
      - `x`:    `(M, K)` token activations sorted by expert ID
      - `w`:    `(E, N, K)` standard linear layout `(num_experts, out_features, in_features)`
      - `offs`: `(E,)` int32 cumulative token end offsets on CUDA

    Storing `[E, N, K]` eliminates weight transpositions on `dX = dY @ W` in backward while computing
    `dW = dY^T @ X` directly into `[E, N, K]`.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        x_bf = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(dtype=torch.bfloat16).contiguous()
        w_bf = w if (w.dtype == torch.bfloat16 and w.is_contiguous()) else w.to(dtype=torch.bfloat16).contiguous()
        y = torch._grouped_mm(x_bf, w_bf.transpose(-2, -1), offs=offs)
        ctx.save_for_backward(x_bf, w_bf, offs)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = w.dtype
        return y if x.dtype == torch.bfloat16 else y.to(dtype=x.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_bf, w_bf, offs = ctx.saved_tensors
        dy_bf = dy if (dy.dtype == torch.bfloat16 and dy.is_contiguous()) else dy.to(dtype=torch.bfloat16).contiguous()
        dx_bf = torch._grouped_mm(dy_bf, w_bf, offs=offs)
        dw_bf = torch._grouped_mm(dy_bf.transpose(0, 1), x_bf, offs=offs)
        dx = dx_bf if ctx.x_dtype == torch.bfloat16 else dx_bf.to(dtype=ctx.x_dtype)
        dw = dw_bf if ctx.w_dtype == torch.bfloat16 else dw_bf.to(dtype=ctx.w_dtype)
        return dx, dw, None


class PerLoopMoERouter(nn.Module):
    """
    Unshared Per-Loop Router (`MiMiMo`, arXiv:2612.13385) with DeepSeek-V3 auxiliary-loss-free
    load balancing, optional small router z-loss (`1e-4`), and Step-300 warm-clone support.

    When `share_slot0_during_warmup=True` and `warm_clone_loop0_routers()` has not been called yet,
    all recurrent loop passes route through `routers[0]` / `router_bias[0]` so every expert receives
    balanced gradient traffic prior to slot specialization.
    """

    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int = 2,
        num_slots: int = 3,
        *,
        init_std: float = 0.02,
        bias_update_rate: float = 1e-3,
        bias_clamp: float = 2.0,
        router_z_loss_weight: float = 1e-4,
        aux_loss_weight: float = 0.0,
        share_slot0_during_warmup: bool = False,
        sync_ddp_counts: bool = True,
    ) -> None:
        super().__init__()
        if top_k <= 0 or top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) must satisfy 1 <= top_k <= num_experts ({num_experts})")
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        self.dim = int(dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.num_slots = int(num_slots)
        self.bias_update_rate = float(bias_update_rate)
        self.bias_clamp = float(bias_clamp)
        self.router_z_loss_weight = float(router_z_loss_weight)
        self.aux_loss_weight = float(aux_loss_weight)
        self.share_slot0_during_warmup = bool(share_slot0_during_warmup)
        self.sync_ddp_counts = bool(sync_ddp_counts)
        self._routers_cloned = False
        self._skip_bias_update = False
        self.defer_bias_update = False

        self.routers = nn.ModuleList(
            [nn.Linear(self.dim, self.num_experts, bias=False) for _ in range(self.num_slots)]
        )
        for router in self.routers:
            nn.init.normal_(router.weight, mean=0.0, std=init_std)
            router.weight._no_muon = True  # type: ignore[attr-defined]

        self.register_buffer(
            "router_bias",
            torch.zeros(self.num_slots, self.num_experts, dtype=torch.float32),
        )
        self.register_buffer(
            "_routers_cloned_buf",
            torch.tensor(False, dtype=torch.bool),
        )
        self.register_buffer(
            "_pending_counts",
            torch.zeros(self.num_slots, self.num_experts, dtype=torch.float32),
            persistent=False,
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        buf_key = f"{prefix}_routers_cloned_buf"
        has_buf = buf_key in state_dict
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if not has_buf and buf_key in missing_keys:
            missing_keys.remove(buf_key)
        is_cloned = bool(self._routers_cloned_buf.item()) if has_buf else False
        self._routers_cloned = is_cloned
        if is_cloned:
            self.share_slot0_during_warmup = False

    def resolve_slot(self, slot_id: int) -> int:
        if self.share_slot0_during_warmup and not self._routers_cloned:
            return 0
        return int(slot_id) % self.num_slots

    def enable_loop0_warmup_sharing(self, enabled: bool = True) -> None:
        self.share_slot0_during_warmup = bool(enabled)
        if not enabled:
            self._routers_cloned = True
            self._routers_cloned_buf.fill_(True)

    @torch.no_grad()
    def warm_clone_loop0_routers(self, src_slot: int = 0) -> list[tuple[nn.Parameter, int | list[int] | None]]:
        """
        Copies `routers[src_slot]` weights and `router_bias[src_slot]` to all other loop slots and ends
        Loop-0 warmup sharing so Loops `0..R-1` specialize independently from Step ~300 onward.

        Returns `(param, None)` entries compatible with optimizer state reset helpers.
        """
        src = int(src_slot) % self.num_slots
        cloned: list[tuple[nn.Parameter, int | list[int] | None]] = []
        src_w = self.routers[src].weight
        src_b = self.router_bias[src]
        for dst in range(self.num_slots):
            if dst == src:
                continue
            self.routers[dst].weight.copy_(src_w)
            self.router_bias[dst].copy_(src_b)
            cloned.append((self.routers[dst].weight, None))
        self._routers_cloned = True
        self.share_slot0_during_warmup = False
        self._routers_cloned_buf.fill_(True)
        return cloned

    @torch.compiler.disable
    @torch.no_grad()
    def _update_bias_no_grad(self, slot: int, local_counts: torch.Tensor) -> torch.Tensor:
        if self._skip_bias_update:
            return local_counts.detach().float()
        local_f = local_counts.detach().float()
        if self.defer_bias_update:
            if self.bias_update_rate > 0.0:
                if self._pending_counts.device != local_f.device:
                    self._pending_counts = self._pending_counts.to(device=local_f.device, dtype=torch.float32)
                self._pending_counts[slot].add_(local_f)
            return local_f
        global_counts = local_f
        if (
            self.sync_ddp_counts
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            global_counts = global_counts.clone()
            dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
        raw_sum = global_counts.sum()
        has_toks = (raw_sum > 0.0).to(dtype=torch.float32)
        total_assigns = raw_sum.clamp_min(1.0)
        target_count = total_assigns / float(self.num_experts)
        if self.bias_update_rate > 0.0:
            err = target_count - global_counts
            self.router_bias[slot].add_(has_toks * self.bias_update_rate * torch.sign(err))
            self.router_bias[slot].clamp_(-self.bias_clamp, self.bias_clamp)
        return global_counts

    @torch.no_grad()
    def apply_pending_bias_updates(self, global_counts: torch.Tensor) -> None:
        if self.bias_update_rate <= 0.0:
            self._pending_counts.zero_()
            return
        for slot in range(self.num_slots):
            gc = global_counts[slot].to(device=self.router_bias.device, dtype=torch.float32)
            raw_sum = gc.sum()
            has_toks = (raw_sum > 0.0).to(dtype=torch.float32)
            target_count = raw_sum.clamp_min(1.0) / float(self.num_experts)
            self.router_bias[slot].add_(has_toks * self.bias_update_rate * torch.sign(target_count - gc))
            self.router_bias[slot].clamp_(-self.bias_clamp, self.bias_clamp)
        self._pending_counts.zero_()

    def forward(
        self,
        flat_x: torch.Tensor,
        slot_id: int = 0,
        *,
        collect_stats: bool = True,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, dict[str, float]]:
        """
        Routes flattened `(N, D)` tokens for `slot_id`:
          Returns `(topk_idx [N, K], chosen_weights [N, K], counts_i64 [E] | None, aux_loss scalar, stats)`.
        """
        slot = self.resolve_slot(slot_id)
        num_tokens = int(flat_x.shape[0])
        router_logits = self.routers[slot](flat_x).float()  # (N, E)
        scores = torch.sigmoid(router_logits)

        biased_scores = scores + self.router_bias[slot].unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (N, K)

        chosen_scores = torch.gather(scores, dim=-1, index=topk_idx)
        chosen_weights = chosen_scores / (chosen_scores.sum(dim=-1, keepdim=True) + 1e-6)
        chosen_weights = chosen_weights.to(dtype=flat_x.dtype)

        m_flat = token_mask.reshape(-1).to(device=flat_x.device, dtype=torch.bool) if token_mask is not None else None

        aux_loss = flat_x.new_zeros((), dtype=torch.float32)
        if self.training and num_tokens > 0:
            raw_counts_i64 = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts)
            if m_flat is not None:
                m_f = m_flat.to(dtype=torch.float32)
                valid_tok_count = m_f.sum()
                has_valid = (valid_tok_count > 0.0).to(dtype=torch.float32)
                w_assign = m_f.unsqueeze(1).expand(num_tokens, self.top_k).reshape(-1)
                masked_counts_f = torch.bincount(topk_idx.reshape(-1), weights=w_assign, minlength=self.num_experts)
                if self.bias_update_rate > 0.0:
                    self._update_bias_no_grad(slot, masked_counts_f)
                if self.router_z_loss_weight > 0.0:
                    z_sq = torch.logsumexp(router_logits, dim=-1).square()
                    z_loss = has_valid * ((z_sq * m_f).sum() / valid_tok_count.clamp_min(1.0))
                    aux_loss = aux_loss + self.router_z_loss_weight * z_loss
                if self.aux_loss_weight > 0.0:
                    probs = F.softmax(router_logits, dim=-1)
                    probs_mean = (probs * m_f.unsqueeze(-1)).sum(dim=0) / valid_tok_count.clamp_min(1.0)
                    frac = masked_counts_f / (valid_tok_count * float(self.top_k)).clamp_min(1.0)
                    aux_loss = aux_loss + (
                        has_valid * self.aux_loss_weight * float(self.num_experts) * (probs_mean * frac).sum()
                    )
            else:
                if self.bias_update_rate > 0.0:
                    self._update_bias_no_grad(slot, raw_counts_i64)
                if self.router_z_loss_weight > 0.0:
                    z_loss = torch.logsumexp(router_logits, dim=-1).square().mean()
                    aux_loss = aux_loss + self.router_z_loss_weight * z_loss
                if self.aux_loss_weight > 0.0:
                    probs = F.softmax(router_logits, dim=-1)
                    frac = raw_counts_i64.float() / max(1.0, float(num_tokens * self.top_k))
                    aux_loss = aux_loss + (
                        self.aux_loss_weight * float(self.num_experts) * (probs.mean(dim=0) * frac).sum()
                    )
            return topk_idx, chosen_weights, raw_counts_i64, aux_loss, {}

        is_capturing = (
            bool(flat_x.is_cuda and torch.cuda.is_current_stream_capturing())
            if not torch.compiler.is_compiling()
            else True
        )
        need_eval_counts = bool(collect_stats and not is_capturing and not torch.compiler.is_compiling() and num_tokens > 0)
        if not need_eval_counts:
            return topk_idx, chosen_weights, None, aux_loss, {}

        counts_i64 = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts)
        if m_flat is not None:
            m_f = m_flat.to(dtype=torch.float32)
            w_assign = m_f.unsqueeze(1).expand(num_tokens, self.top_k).reshape(-1)
            stat_counts_f = torch.bincount(topk_idx.reshape(-1), weights=w_assign, minlength=self.num_experts)
            active_toks = float(m_f.sum().item())
        else:
            stat_counts_f = counts_i64.float()
            active_toks = float(num_tokens)
        target = (active_toks * float(self.top_k)) / float(self.num_experts)
        stats: dict[str, float] = {
            f"moe_slot{slot}_max_load_ratio": float((stat_counts_f.max() / max(1.0, target)).item()),
            f"moe_slot{slot}_active_experts": float((stat_counts_f > 0).sum().item()),
        }
        return topk_idx, chosen_weights, counts_i64, aux_loss, stats


class SharedExpertTiedMoEFFN(nn.Module):
    """
    `MiMiMo`-Style Full-Width Expert-Tied Mixture-of-Experts FFN (`arXiv:2612.13385`):
      - One always-active Shared full-width SwiGLU expert (`dim -> d_ff_shared -> dim`) tied across loops
      - `E` routed full-width SwiGLU experts (`w_gate_up: [E, 2*d_ff_exp, dim]`, `w_down: [E, dim, d_ff_exp]`)
        tied across loops `r in {0..R-1}`, tagged `_is_batched_muon_expert = True` for batched 3D Muon
      - Unshared per-loop `PerLoopMoERouter` allowing Loop 1 / 2 / 3 specialization with Step-300 warm-clone.
    """

    def __init__(
        self,
        dim: int = 1280,
        d_ff_shared: int = 2688,
        d_ff_exp: int = 2432,
        num_experts: int = 8,
        top_k: int = 2,
        num_slots: int = 3,
        *,
        init_std: float = 0.02,
        effective_depth: int = 16,
        decouple_out_scale: bool = False,
        bias_update_rate: float = 1e-3,
        router_z_loss_weight: float = 1e-4,
        aux_loss_weight: float = 0.0,
        share_slot0_during_warmup: bool = False,
        sync_ddp_counts: bool = True,
    ) -> None:
        super().__init__()
        if d_ff_exp <= 0 or dim <= 0:
            raise ValueError("dim and d_ff_exp must be positive")
        self.dim = int(dim)
        self.d_ff_shared = int(d_ff_shared)
        self.d_ff_exp = int(d_ff_exp)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.num_slots = int(num_slots)

        out_std = init_std if decouple_out_scale else (init_std / math.sqrt(2.0 * max(1, effective_depth)))

        # 1. Shared Routed SwiGLU Expert Bank (tied across recurrent loops)
        self.w_gate_up = nn.Parameter(torch.empty(self.num_experts, 2 * self.d_ff_exp, self.dim))
        self.w_down = nn.Parameter(torch.empty(self.num_experts, self.dim, self.d_ff_exp))
        self.w_gate_up._is_batched_muon_expert = True  # type: ignore[attr-defined]
        self.w_gate_up._swiglu_concat_dim1 = True  # type: ignore[attr-defined]
        self.w_down._is_batched_muon_expert = True  # type: ignore[attr-defined]
        nn.init.normal_(self.w_gate_up, mean=0.0, std=init_std)
        nn.init.normal_(self.w_down, mean=0.0, std=out_std)

        # 2. Always-Active Full-Width Shared SwiGLU Expert (tied across loops)
        if self.d_ff_shared > 0:
            self.shared_gate_up: nn.Linear | None = nn.Linear(self.dim, 2 * self.d_ff_shared, bias=False)
            self.shared_gate_up.weight._swiglu_concat = True  # type: ignore[attr-defined]
            self.shared_down: nn.Linear | None = nn.Linear(self.d_ff_shared, self.dim, bias=False)
            nn.init.normal_(self.shared_gate_up.weight, mean=0.0, std=init_std)
            nn.init.normal_(self.shared_down.weight, mean=0.0, std=out_std)
        else:
            self.shared_gate_up = None
            self.shared_down = None

        # 3. Unshared Per-Loop Router
        self.router = PerLoopMoERouter(
            dim=self.dim,
            num_experts=self.num_experts,
            top_k=self.top_k,
            num_slots=self.num_slots,
            init_std=init_std,
            bias_update_rate=bias_update_rate,
            router_z_loss_weight=router_z_loss_weight,
            aux_loss_weight=aux_loss_weight,
            share_slot0_during_warmup=share_slot0_during_warmup,
            sync_ddp_counts=sync_ddp_counts,
        )

    def warm_clone_loop0_routers(self, src_slot: int = 0) -> list[tuple[nn.Parameter, int | list[int] | None]]:
        return self.router.warm_clone_loop0_routers(src_slot=src_slot)

    @staticmethod
    def _build_tma_aligned_routing(
        counts_i64: torch.Tensor,
        flat_expert_i32: torch.Tensor,
        order: torch.Tensor,
        num_experts: int,
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        """
        Builds zero-sync `16`-token TMA-aligned offsets (`deltas >= 16`, `offs % 16 == 0`) with
        static total height `m_pad` so Hopper `sm_90` `torch._grouped_mm` never receives empty or
        unaligned groups during backward.
        """
        m_raw = int(order.numel())
        e_cnt = int(num_experts)
        m_pad = ((m_raw + 16 * e_cnt + 15) // 16) * 16
        pad_c = torch.clamp(((counts_i64 + 15) // 16) * 16, min=16)
        slack = m_pad - pad_c.sum()
        pad_c_full = pad_c + F.pad(slack.view(1), (e_cnt - 1, 0))
        offs = pad_c_full.cumsum(dim=0).to(dtype=torch.int32)

        e_sorted = flat_expert_i32.index_select(0, order).to(dtype=torch.int64)
        raw_starts = counts_i64.cumsum(dim=0) - counts_i64
        pad_starts = pad_c_full.cumsum(dim=0) - pad_c_full
        within_exp = torch.arange(m_raw, device=order.device, dtype=torch.int64) - raw_starts.index_select(0, e_sorted)
        dst_pos = pad_starts.index_select(0, e_sorted) + within_exp
        return m_pad, offs, dst_pos

    @torch.compiler.disable
    def _dispatch_grouped_mm(
        self,
        flat_x: torch.Tensor,
        topk_idx: torch.Tensor,
        chosen_weights: torch.Tensor,
        counts_i64: torch.Tensor | None,
    ) -> torch.Tensor:
        if counts_i64 is None:
            counts_i64 = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts)
        num_tokens = int(flat_x.shape[0])
        flat_expert_i32 = topk_idx.to(dtype=torch.int32).reshape(-1)
        order = torch.argsort(flat_expert_i32)
        sorted_tokens = torch.div(order, self.top_k, rounding_mode="floor")

        m_pad, offs, dst_pos = self._build_tma_aligned_routing(
            counts_i64, flat_expert_i32, order, self.num_experts
        )

        x_bf = flat_x if flat_x.dtype == torch.bfloat16 else flat_x.to(dtype=torch.bfloat16)
        inp = x_bf.index_select(0, sorted_tokens)
        inp_pad = torch.zeros((m_pad, self.dim), device=flat_x.device, dtype=torch.bfloat16).index_copy(
            0, dst_pos, inp
        )
        proj_pad = _GroupedMMTransposedFn.apply(inp_pad, self.w_gate_up, offs)
        act_pad = _apply_swiglu_last(proj_pad)
        out_pad = _GroupedMMTransposedFn.apply(act_pad, self.w_down, offs)
        raw_exp_out = out_pad.index_select(0, dst_pos)

        if _HAS_MOE_TRITON and _TritonMoECombineFn is not None and self.top_k <= 16:
            order_i32 = order.to(dtype=torch.int32)
            inv_order = torch.empty_like(order_i32)
            inv_order.scatter_(
                0,
                order,
                torch.arange(order.numel(), device=flat_x.device, dtype=torch.int32),
            )
            return _TritonMoECombineFn.apply(
                raw_exp_out,
                chosen_weights.to(dtype=torch.bfloat16),
                inv_order.view(num_tokens, self.top_k),
                order_i32,
            ).to(dtype=flat_x.dtype)

        sorted_w = chosen_weights.reshape(-1, 1).index_select(0, order).to(dtype=raw_exp_out.dtype)
        out = torch.zeros_like(flat_x)
        out.index_add_(0, sorted_tokens, (raw_exp_out * sorted_w).to(dtype=out.dtype))
        return out

    def _dispatch_static_decode(
        self,
        flat_x: torch.Tensor,
        topk_idx: torch.Tensor,
        chosen_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        100% static-shape, zero-host-sync MoE dispatch for small-batch decode / rollouts (`N <= 64`):
        safe inside `torch.cuda.CUDAGraph` capture & `torch.compile`.
        """
        num_tokens = int(flat_x.shape[0])
        nk = num_tokens * self.top_k
        flat_idx = topk_idx.reshape(-1)
        compute_dtype = flat_x.dtype
        x_nk = (
            flat_x.unsqueeze(1)
            .expand(num_tokens, self.top_k, self.dim)
            .reshape(nk, 1, self.dim)
        )
        wu = self.w_gate_up.index_select(0, flat_idx)
        if wu.dtype != compute_dtype:
            wu = wu.to(dtype=compute_dtype)
        proj = torch.bmm(x_nk, wu.transpose(-2, -1)).squeeze(1)
        del wu
        act = _apply_swiglu_last(proj).unsqueeze(1)
        wd = self.w_down.index_select(0, flat_idx)
        if wd.dtype != compute_dtype:
            wd = wd.to(dtype=compute_dtype)
        exp_out = torch.bmm(act, wd.transpose(-2, -1)).squeeze(1).view(num_tokens, self.top_k, self.dim)
        w_nk = chosen_weights.to(dtype=exp_out.dtype).unsqueeze(-1)
        return (exp_out * w_nk).sum(dim=1)

    @torch.compiler.disable
    def _dispatch_sorted_slices(
        self,
        flat_x: torch.Tensor,
        topk_idx: torch.Tensor,
        chosen_weights: torch.Tensor,
        counts_i64: torch.Tensor | None,
    ) -> torch.Tensor:
        if counts_i64 is None:
            counts_i64 = torch.bincount(topk_idx.reshape(-1), minlength=self.num_experts)
        flat_expert_ids = topk_idx.reshape(-1)
        order = torch.argsort(flat_expert_ids)
        sorted_tokens = torch.div(order, self.top_k, rounding_mode="floor")
        sorted_weights = chosen_weights.reshape(-1, 1).index_select(0, order)

        out = torch.zeros_like(flat_x)
        expert_counts = counts_i64.tolist()
        offset = 0
        for exp_id, cnt in enumerate(expert_counts):
            if cnt == 0:
                continue
            tok_slice = sorted_tokens[offset : offset + cnt]
            w_slice = sorted_weights[offset : offset + cnt]
            inp = flat_x.index_select(0, tok_slice)
            wu = self.w_gate_up[exp_id]
            wd = self.w_down[exp_id]
            if wu.dtype != inp.dtype:
                wu = wu.to(dtype=inp.dtype)
                wd = wd.to(dtype=inp.dtype)
            proj = F.linear(inp, wu)
            act = _apply_swiglu_last(proj)
            exp_out = F.linear(act, wd) * w_slice.to(dtype=inp.dtype)
            out.index_add_(0, tok_slice, exp_out.to(dtype=out.dtype))
            offset += cnt
        return out

    def forward(
        self,
        x: torch.Tensor,
        slot_id: int = 0,
        *,
        force_slice_fallback: bool = False,
        collect_stats: bool = True,
        token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        bsz, seq_len, dim = x.shape
        num_tokens = bsz * seq_len
        if num_tokens == 0:
            return x.clone(), x.new_zeros((), dtype=torch.float32), {}

        flat_x = x.reshape(num_tokens, dim)
        topk_idx, chosen_weights, counts_i64, aux_loss, stats = self.router(
            flat_x, slot_id=slot_id, collect_stats=collect_stats, token_mask=token_mask
        )

        if (not self.training) and (not force_slice_fallback) and num_tokens <= 64:
            routed_flat = self._dispatch_static_decode(flat_x, topk_idx, chosen_weights)
        else:
            use_grouped_mm = (
                (not force_slice_fallback)
                and x.is_cuda
                and hasattr(torch, "_grouped_mm")
                and (x.dtype == torch.bfloat16 or torch.is_autocast_enabled("cuda"))
            )
            if use_grouped_mm:
                routed_flat = self._dispatch_grouped_mm(flat_x, topk_idx, chosen_weights, counts_i64)
            else:
                routed_flat = self._dispatch_sorted_slices(flat_x, topk_idx, chosen_weights, counts_i64)

        out = routed_flat.view(bsz, seq_len, dim)
        if self.shared_gate_up is not None and self.shared_down is not None:
            shared_act = _apply_swiglu_last(self.shared_gate_up(x))
            out = out + self.shared_down(shared_act)
        return out, aux_loss, stats

    def forward_reference(
        self,
        x: torch.Tensor,
        slot_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """
        Unvectorized per-expert loop reference implementation for exact differential unit testing.
        Does NOT mutate `router_bias`.
        """
        bsz, seq_len, dim = x.shape
        num_tokens = bsz * seq_len
        flat_x = x.reshape(num_tokens, dim)
        slot = self.router.resolve_slot(slot_id)
        logits = self.router.routers[slot](flat_x).float()
        scores = torch.sigmoid(logits)
        biased = scores + self.router.router_bias[slot].unsqueeze(0)
        _, topk_idx = torch.topk(biased, k=self.top_k, dim=-1)
        chosen_scores = torch.gather(scores, dim=-1, index=topk_idx)
        chosen_weights = (chosen_scores / (chosen_scores.sum(dim=-1, keepdim=True) + 1e-6)).to(dtype=x.dtype)

        routed_flat = torch.zeros_like(flat_x)
        for exp_id in range(self.num_experts):
            for k_idx in range(self.top_k):
                mask = topk_idx[:, k_idx] == exp_id
                if not bool(mask.any()):
                    continue
                inp = flat_x[mask]
                w_sel = chosen_weights[mask, k_idx : k_idx + 1]
                proj = F.linear(inp, self.w_gate_up[exp_id].to(dtype=inp.dtype))
                act = _apply_swiglu_last(proj)
                y = F.linear(act, self.w_down[exp_id].to(dtype=inp.dtype)) * w_sel
                routed_flat[mask] = routed_flat[mask] + y.to(dtype=routed_flat.dtype)

        out = routed_flat.view(bsz, seq_len, dim)
        if self.shared_gate_up is not None and self.shared_down is not None:
            shared_act = _apply_swiglu_last(self.shared_gate_up(x))
            out = out + self.shared_down(shared_act)
        return out, x.new_zeros((), dtype=torch.float32), {}


@dataclass(frozen=True)
class DiffLoopV2MoEBudgetConfig:
    """Architecture specification for parameter budget accounting of ~2.0B DiffLoopLM v2-MoE."""

    name: str
    vocab_size: int = 65_536
    dim: int = 1280
    n_heads: int = 10
    n_kv_heads: int = 2
    head_dim: int = 128
    tala_base_dim: int = 320
    tala_stage_dim: int = 96
    tala_rope_dim: int = 64
    begin_layers: int = 2
    middle_layers: int = 4
    num_loops: int = 3
    end_layers: int = 2
    ffn_hidden_dense: int = 3456
    d_ff_shared: int = 2688
    d_ff_exp: int = 2688
    num_experts: int = 26
    top_k: int = 2
    xtoken_bridge_rank: int = 256
    engram_tables: int = 2
    engram_table_size: int = 1_365_333
    engram_dim: int = 256


# True ~2.005B Total unique params (~1.305B GPU-resident + 0.699B Host-offloaded Engram, ~0.454B-0.601B Active @ R=2/3)
PRESET_MIMIMO_2B_26EXP = DiffLoopV2MoEBudgetConfig(
    name="mimimo_2b_26exp_true2b",
    d_ff_shared=2688,
    d_ff_exp=2688,
    num_experts=26,
    engram_tables=2,
    engram_table_size=1_365_333,
)

# 8-GPU-friendly multiple-of-8 variant (~1.969B Total unique, 1.269B GPU-resident + 0.700B Engram, ~0.462B-0.613B Active @ R=2/3)
PRESET_MIMIMO_2B_24EXP = DiffLoopV2MoEBudgetConfig(
    name="mimimo_2b_24exp_h100",
    d_ff_shared=2688,
    d_ff_exp=2816,
    num_experts=24,
    engram_tables=2,
    engram_table_size=1_367_188,
)

# Paper minimal 8-expert tied variant (0.530B unique GPU-resident + 0.699B Engram = 1.229B unique; 0.438B/0.578B Active @ R=2/3)
PRESET_MIMIMO_8EXP_EXACT = DiffLoopV2MoEBudgetConfig(
    name="mimimo_8exp_exact",
    d_ff_shared=2688,
    d_ff_exp=2432,
    num_experts=8,
    engram_tables=2,
    engram_table_size=1_365_333,
)


def estimate_diffloop_v2_moe_budget(cfg: DiffLoopV2MoEBudgetConfig) -> dict[str, Any]:
    """
    Computes exact unique, GPU-resident, host-offloaded Engram, and per-token active parameters
    for DiffLoopLM v2-MoE (`begin` + expert-tied `middle` x `R` + `end` + `Wide-128 Gated TALA-MLA`).
    """
    d = cfg.dim
    qh = cfg.n_heads + cfg.n_kv_heads
    kv = cfg.n_kv_heads
    hd = cfg.head_dim
    tb = cfg.tala_base_dim
    ts = cfg.tala_stage_dim
    tr = cfg.tala_rope_dim

    emb_tied = cfg.vocab_size * d
    tala_base = d * tb + tb

    attn_1slot = (
        d * (qh * hd)
        + d * (cfg.n_heads * hd)  # o_proj
        + d * (cfg.n_heads * hd)  # out_gate_proj (elem_sigmoid)
        + d * ts  # tala_stage_proj
        + tb * (kv * ((hd - tr) + hd))  # tala_base_kv
        + ts * (kv * ((hd - tr) + hd))  # tala_stage_kv
        + d * tr  # k_pe_proj
        + d * cfg.n_heads  # lambda_proj
        + d * qh  # forget_proj
        + 2 * d  # layer norms
    )
    attn_multi_slot = attn_1slot + (cfg.num_loops - 1) * (d * ts + d * tr + d * cfg.n_heads + d * qh + d)

    dense_ffn = 3 * d * cfg.ffn_hidden_dense
    stem_tail_params = (cfg.begin_layers + cfg.end_layers) * (attn_1slot + dense_ffn)
    middle_attn_params = cfg.middle_layers * attn_multi_slot

    shared_moe_params = cfg.middle_layers * (3 * d * cfg.d_ff_shared)
    routed_moe_params = cfg.middle_layers * cfg.num_experts * (3 * d * cfg.d_ff_exp)
    router_params = cfg.middle_layers * cfg.num_loops * d * cfg.num_experts

    xtoken_bridge_params = max(0, cfg.num_loops - 1) * (3 * d * cfg.xtoken_bridge_rank)
    engram_table_params = cfg.engram_tables * cfg.engram_table_size * cfg.engram_dim
    engram_proj_params = cfg.engram_tables * (d * cfg.engram_dim + cfg.engram_dim * d + d)
    mtp_params = (2 * d * d) + (2 * d)

    gpu_resident_unique = (
        emb_tied
        + tala_base
        + stem_tail_params
        + middle_attn_params
        + shared_moe_params
        + routed_moe_params
        + router_params
        + xtoken_bridge_params
        + engram_proj_params
        + mtp_params
    )
    total_unique = gpu_resident_unique + engram_table_params

    # Active FLOP-equivalent parameter executions per token across R=2 and R=3 passes
    per_mid_active = attn_1slot + (3 * d * cfg.d_ff_shared) + cfg.top_k * (3 * d * cfg.d_ff_exp) + (d * cfg.num_experts)
    active_r2 = emb_tied + tala_base + stem_tail_params + 2 * cfg.middle_layers * per_mid_active + engram_proj_params + (3 * d * cfg.xtoken_bridge_rank)
    active_r3 = emb_tied + tala_base + stem_tail_params + 3 * cfg.middle_layers * per_mid_active + engram_proj_params + xtoken_bridge_params

    return {
        "preset": cfg.name,
        "gpu_resident_unique_params": int(gpu_resident_unique),
        "engram_host_offloaded_params": int(engram_table_params),
        "total_unique_params": int(total_unique),
        "routed_moe_unique_params": int(routed_moe_params),
        "shared_moe_unique_params": int(shared_moe_params),
        "active_equiv_params_r2": int(active_r2),
        "active_equiv_params_r3": int(active_r3),
        "gpu_resident_billions": round(gpu_resident_unique / 1e9, 4),
        "engram_billions": round(engram_table_params / 1e9, 4),
        "total_billions": round(total_unique / 1e9, 4),
        "active_r2_billions": round(active_r2 / 1e9, 4),
        "active_r3_billions": round(active_r3 / 1e9, 4),
    }
