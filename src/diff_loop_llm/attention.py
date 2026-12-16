from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .config import DiffLoopConfig
from .fox_triton import fox_attention, fox_cumsum_last_dim
from .screening_triton import screening_attention, tanh_norm


def _fox_cumsum_and_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_f: torch.Tensor,
    doc_ids: torch.Tensor | None,
    row_alpha: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cum_c = fox_cumsum_last_dim(log_f.transpose(1, 2).contiguous())
    return fox_attention(q, k, v, cum_c, doc_ids=doc_ids, row_alpha=row_alpha), cum_c


def _fox_cached_cumc_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cum_c: torch.Tensor,
    doc_ids: torch.Tensor | None,
    row_alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    return fox_attention(q, k, v, cum_c, doc_ids=doc_ids, row_alpha=row_alpha)


class EOSMaskedCanonQK1d(nn.Module):
    """
    Address-Scoped `<EOS>`-Masked Causal Depthwise 3-Tap 1D Convolution (`r10d_canon_qk_r9a`):
      `x_qk = x + tanh(g_slot) * dw_conv3_eos_masked(x)`
    Strictly applied ONLY to inputs feeding `Q` and `K` projections (`V` and main residual stream `h_t`
    remain 100% unmixed!). Zero-initialized `gate` ensures exact identity at step 0 (`x_qk == x`),
    while `1/sqrt(3)` Kaiming conv weights give clean O(1) step-1 gradients to `gate`.
    Supports O(1) 2-token rolling `(prev1, prev2)` buffers for 100% CUDA-Graph-safe incremental decoding.
    """

    def __init__(self, config: DiffLoopConfig, num_slots: int = 1) -> None:
        super().__init__()
        self.dim = config.dim
        self.num_slots = max(1, num_slots)
        self.eos_token_id = config.eos_token_id
        self.use_eos_mask = bool(config.use_eos_doc_reset or config.use_hard_doc_mask)

        self.conv_weight = nn.Parameter(torch.empty(self.num_slots, 3, self.dim))
        self.conv_weight._no_muon = True  # type: ignore[attr-defined]
        self.gate = nn.Parameter(torch.zeros(self.num_slots, self.dim))
        self.gate._no_muon = True  # type: ignore[attr-defined]
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.conv_weight, mean=0.0, std=1.0 / math.sqrt(3.0))
        nn.init.zeros_(self.gate)

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        slot: int = 0,
        collect_stats: bool = False,
        start_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        s = slot % self.num_slots
        seq_len = x.shape[1]
        x0 = x
        x1 = F.pad(x[:, :-1, :], (0, 0, 1, 0)) if seq_len > 1 else torch.zeros_like(x)
        x2 = F.pad(x[:, :-2, :], (0, 0, 2, 0)) if seq_len > 2 else torch.zeros_like(x)

        if start_positions is not None:
            pos_t = torch.arange(seq_len, device=x.device).unsqueeze(0)
            sp = start_positions.to(device=x.device).unsqueeze(1)
            x1 = x1 * (pos_t >= (sp + 1)).unsqueeze(-1).to(dtype=x.dtype)
            x2 = x2 * (pos_t >= (sp + 2)).unsqueeze(-1).to(dtype=x.dtype)

        if self.use_eos_mask:
            is_eos = input_ids == self.eos_token_id  # (B, T)
            prev_is_eos = F.pad(is_eos[:, :-1], (1, 0), value=False) if seq_len > 1 else torch.zeros_like(is_eos)
            m1 = (~is_eos).unsqueeze(-1).to(dtype=x.dtype)
            m2 = ((~is_eos) & (~prev_is_eos)).unsqueeze(-1).to(dtype=x.dtype)
            x1 = x1 * m1
            x2 = x2 * m2

        w = self.conv_weight[s].to(dtype=x.dtype)
        conv_out = (
            x0 * w[0].view(1, 1, -1)
            + x1 * w[1].view(1, 1, -1)
            + x2 * w[2].view(1, 1, -1)
        )
        g_tanh = torch.tanh(self.gate[s].float()).to(dtype=x.dtype).view(1, 1, -1)
        x_qk = x + g_tanh * conv_out
        stats: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            stats["canon_qk_gate_abs"] = float(g_tanh.detach().float().abs().mean().item())
        return x_qk, stats

    def extract_tail_rolling_state(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        start_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extracts `(prev1, prev2)` `(B, 1, D)` after a prefill of `input_ids` `(B, T_p)`."""
        seq_len = x.shape[1]
        prev1 = x[:, -1:, :].clone()
        if seq_len >= 2:
            prev2 = x[:, -2:-1, :].clone()
            if start_positions is not None:
                prev2.mul_(((seq_len - 2) >= start_positions.to(device=x.device)).view(-1, 1, 1).to(dtype=x.dtype))
            if self.use_eos_mask:
                # If the last prefill token `T_p - 1` was `<EOS>`, lag-2 for the next decode token crossed `<EOS>`!
                keep2 = (input_ids[:, -1:] != self.eos_token_id).unsqueeze(-1).to(dtype=x.dtype)
                prev2.mul_(keep2)
        else:
            prev2 = torch.zeros_like(prev1)
        return prev1, prev2

    def step_decode(
        self,
        x_step: torch.Tensor,
        token_ids: torch.Tensor,
        prev1: torch.Tensor,
        prev2: torch.Tensor,
        slot: int = 0,
    ) -> torch.Tensor:
        """
        Single-token `(B, 1, D)` decode step updating `(prev1, prev2)` in-place (100% CUDA-Graph safe!).
        """
        s = slot % self.num_slots
        if self.use_eos_mask:
            keep = (token_ids != self.eos_token_id).unsqueeze(-1).to(dtype=x_step.dtype)
            prev1.mul_(keep)
            prev2.mul_(keep)

        w = self.conv_weight[s].to(dtype=x_step.dtype)
        conv_out = (
            x_step * w[0].view(1, 1, -1)
            + prev1 * w[1].view(1, 1, -1)
            + prev2 * w[2].view(1, 1, -1)
        )
        g_tanh = torch.tanh(self.gate[s].float()).to(dtype=x_step.dtype).view(1, 1, -1)
        x_qk = x_step + g_tanh * conv_out

        # Roll buffer: prev2 <- prev1, prev1 <- x_step
        prev2.copy_(prev1)
        prev1.copy_(x_step)
        return x_qk


class ShiftAddCanon1d(nn.Module):
    """
    Transpose-free strictly causal depthwise shift-add token mixer in contiguous (B, T, D) layout.
    Eliminates the non-contiguous `.transpose(1, 2)` memory copies of `nn.Conv1d`.
    """

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_lags = max(1, kernel_size - 1)
        self.lag_weights = nn.Parameter(torch.zeros(self.num_lags, dim))
        self.lag_weights._no_muon = True  # type: ignore[attr-defined]
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.lag_weights)
        with torch.no_grad():
            self.lag_weights[0].fill_(0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        padded = F.pad(x, (0, 0, self.num_lags, 0))
        acc = x
        for lag in range(1, self.num_lags + 1):
            w = self.lag_weights[lag - 1].to(dtype=x.dtype).view(1, 1, -1)
            start = self.num_lags - lag
            acc = acc + padded[:, start : start + seq_len, :] * w
        return acc


class CausalCanonConv1d(nn.Module):
    """Lightweight causal depthwise 1D convolution (Canon layer) for local token mixing."""

    def __init__(self, dim: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            groups=dim,
            bias=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[:, 0, -1] = 0.1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.kernel_size - 1, 0))
        out = self.conv(xt).transpose(1, 2)
        return x + out


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 10_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cached: torch.Tensor
        self._sin_cached: torch.Tensor
        self._seq_len_cached: int = 0
        self._build_cache(max_seq_len, inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("_cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("_sin_cached", emb.sin()[None, None, :, :], persistent=False)
        self._seq_len_cached = seq_len

    def apply(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        seq_len = x.shape[2]
        needed = start_pos + seq_len
        if needed > self._seq_len_cached or self._cos_cached.device != x.device:
            self._build_cache(max(needed, self._seq_len_cached * 2, 128), x.device)
        cos = self._cos_cached[:, :, start_pos:needed, :].float()
        sin = self._sin_cached[:, :, start_pos:needed, :].float()
        half = x.shape[-1] // 2
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        rotated = torch.cat((-x2, x1), dim=-1)
        return (xf * cos + rotated * sin).to(dtype=x.dtype)

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        super()._apply(fn, recurse=recurse)
        target_dev = self.inv_freq.device
        if (
            self.inv_freq.dtype != torch.float32
            or self._cos_cached.dtype != torch.float32
            or self._sin_cached.dtype != torch.float32
            or self._cos_cached.device != target_dev
        ):
            inv_freq = 1.0 / (
                self.theta
                ** (torch.arange(0, self.head_dim, 2, device=target_dev, dtype=torch.float32) / self.head_dim)
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self._build_cache(max(self._seq_len_cached, 1), target_dev)
        return self


def _inv_sigmoid(y: float) -> float:
    y = min(max(y, 1e-4), 1.0 - 1e-4)
    return math.log(y / (1.0 - y))


def _inv_softplus(y: float) -> float:
    y = max(y, 1e-4)
    return math.log(math.expm1(y))


class LatentGMUMixer(nn.Module):
    """
    Per-Loop Latent-Memory Gated Memory Unit (SambaY / YOCO-inspired loop reuse).
    Decodes a compressed latent memory `c_mem` (extracted during Loop 0's Attention pass)
    using loop-independent gate & up-projections without re-running QKV/SDPA on later loops.
    """

    def __init__(self, config: DiffLoopConfig, num_reused_loops: int) -> None:
        super().__init__()
        self.dim = config.dim
        self.latent_dim = config.latent_gmu_dim
        self.num_reused_loops = max(1, num_reused_loops)
        out_std = (
            config.init_std
            if config.decouple_out_scale
            else (config.init_std / math.sqrt(2.0 * max(1, config.effective_depth)))
        )

        # Compress Loop-0 attention context into compact latent memory c_mem: (B, T, d_gmu)
        self.mem_down = nn.Linear(config.n_heads * config.head_dim, self.latent_dim, bias=False)
        self.mem_norm = nn.RMSNorm(self.latent_dim, eps=config.norm_eps)

        # Independent lightweight (W_gate, W_up) per subsequent loop pass -> breaks cross-loop collinearity
        self.gate_projs = nn.ModuleList(
            [nn.Linear(self.dim, self.latent_dim, bias=False) for _ in range(self.num_reused_loops)]
        )
        self.up_projs = nn.ModuleList(
            [nn.Linear(self.latent_dim, self.dim, bias=False) for _ in range(self.num_reused_loops)]
        )

        nn.init.normal_(self.mem_down.weight, mean=0.0, std=config.init_std)
        for gp, up in zip(self.gate_projs, self.up_projs):
            nn.init.normal_(gp.weight, mean=0.0, std=config.init_std)
            nn.init.normal_(up.weight, mean=0.0, std=out_std)

    def encode_memory(self, attn_context: torch.Tensor) -> torch.Tensor:
        # attn_context: (B, T, n_heads * head_dim)
        raw = self.mem_down(attn_context)
        return self.mem_norm(raw).to(dtype=attn_context.dtype)

    def forward_reuse(self, x: torch.Tensor, c_mem: torch.Tensor, reuse_idx: int) -> tuple[torch.Tensor, dict[str, float]]:
        idx = reuse_idx % self.num_reused_loops
        gate = torch.sigmoid(self.gate_projs[idx](x))
        gated = c_mem * gate.to(dtype=c_mem.dtype)
        out = self.up_projs[idx](gated)
        stats: dict[str, float] = {}
        if not torch.compiler.is_compiling():
            stats["gmu_gate_mean"] = float(gate.detach().float().mean().item())
        return out, stats


class DiffLatentGMUMixer(nn.Module):
    """
    Differential Latent-Memory Gated Memory Unit (Diff-Latent-GMU) for Interleaved Checkerboard Loops.
      1. Loop 0 compresses Differential Attention context into compact latent memory `c_mem` in R^{d_gmu}.
      2. Loop r >= 1 applies a loop-independent transpose-free causal 4-tap `ShiftAddCanon1d` in R^{d_gmu}
         for local spatial mixing, modulates it with a signed Differential Gate `(g^+ - lambda_gmu * g^-)`,
         stabilizes variance with `sub_norm`, and projects back to model `dim`.
    """

    def __init__(self, config: DiffLoopConfig, num_reused_loops: int) -> None:
        super().__init__()
        self.dim = config.dim
        self.latent_dim = config.latent_gmu_dim
        self.num_reused_loops = max(1, num_reused_loops)
        out_std = (
            config.init_std
            if config.decouple_out_scale
            else (config.init_std / math.sqrt(2.0 * max(1, config.effective_depth)))
        )

        self.mem_down = nn.Linear(config.n_heads * config.head_dim, self.latent_dim, bias=False)
        self.mem_norm = nn.RMSNorm(self.latent_dim, eps=config.norm_eps)

        self.latent_canons = nn.ModuleList(
            [ShiftAddCanon1d(self.latent_dim, config.canon_kernel_size) for _ in range(self.num_reused_loops)]
        )
        self.gate_projs = nn.ModuleList(
            [nn.Linear(self.dim, 2 * self.latent_dim, bias=False) for _ in range(self.num_reused_loops)]
        )
        self.gmu_lambda_logit = nn.Parameter(
            torch.full((self.num_reused_loops, self.latent_dim), _inv_sigmoid(config.diff_lgmu_lambda_init))
        )
        self.gmu_lambda_logit._no_muon = True  # type: ignore[attr-defined]
        self.sub_norms = nn.ModuleList(
            [nn.RMSNorm(self.latent_dim, eps=config.norm_eps) for _ in range(self.num_reused_loops)]
        )
        self.up_projs = nn.ModuleList(
            [nn.Linear(self.latent_dim, self.dim, bias=False) for _ in range(self.num_reused_loops)]
        )

        nn.init.normal_(self.mem_down.weight, mean=0.0, std=config.init_std)
        for gp, up in zip(self.gate_projs, self.up_projs):
            nn.init.normal_(gp.weight, mean=0.0, std=config.init_std)
            nn.init.normal_(up.weight, mean=0.0, std=out_std)

    def encode_memory(self, attn_context: torch.Tensor) -> torch.Tensor:
        raw = self.mem_down(attn_context)
        return self.mem_norm(raw).to(dtype=attn_context.dtype)

    def forward_reuse(self, x: torch.Tensor, c_mem: torch.Tensor, reuse_idx: int) -> tuple[torch.Tensor, dict[str, float]]:
        idx = reuse_idx % self.num_reused_loops
        c_local = self.latent_canons[idx](c_mem)
        g_pos, g_neg = torch.sigmoid(self.gate_projs[idx](x)).chunk(2, dim=-1)
        lam = torch.sigmoid(self.gmu_lambda_logit[idx]).view(1, 1, -1)
        g_diff = (g_pos.float() - lam.float() * g_neg.float()).to(dtype=c_local.dtype)
        gated = self.sub_norms[idx](c_local * g_diff).to(dtype=c_local.dtype)
        out = self.up_projs[idx](gated)
        stats: dict[str, float] = {}
        if not torch.compiler.is_compiling():
            stats["diff_lgmu_gate_mean"] = float(g_diff.detach().float().mean().item())
            stats["diff_lgmu_lambda_mean"] = float(lam.detach().float().mean().item())
        return out, stats


class UnifiedDiffAttention(nn.Module):
    """
    Unified Attention supporting:
      - `attn_mode`: 'gqa' | 'asym_diff' | 'sym_diff_v2' | 'screening' | 'diff_screening'
      - `kv_mode`:   'standard' | 'tala' (shared base latent + per-slot stage latent)
                     | 'memory_attn' (V = K_pre_rope + Norm(M[token_id]), zero dense V proj)
      - Optional `LatentGMUMixer` for loop passes >= 1 when `enable_latent_gmu=True`.
    """

    def __init__(
        self,
        config: DiffLoopConfig,
        layer_idx: int,
        num_slots: int = 1,
        enable_latent_gmu: bool = False,
        allow_canon: bool | None = None,
        gmu_mode: str = "none",
    ) -> None:
        super().__init__()
        self.config = config
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.group_size = config.kv_group_size
        self.head_dim = config.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.attn_mode = config.attn_mode
        self.kv_mode = config.kv_mode
        self.num_slots = num_slots
        self.layer_idx = layer_idx

        if self.attn_mode in {"gqa", "screening"}:
            self.q_per_kv = self.group_size
        elif self.attn_mode in {"asym_diff", "diff_screening"}:
            self.q_per_kv = self.group_size + 1
        elif self.attn_mode == "sym_diff_v2":
            self.q_per_kv = 2 * self.group_size
        else:
            raise ValueError(f"Unknown attn_mode: {self.attn_mode}")

        self.total_q_heads = self.n_kv_heads * self.q_per_kv
        use_canon = config.use_canon_conv if allow_canon is None else allow_canon
        if use_canon:
            self.canon: nn.Module | None = (
                ShiftAddCanon1d(config.dim, config.canon_kernel_size)
                if config.canon_impl == "shift_add"
                else CausalCanonConv1d(config.dim, config.canon_kernel_size)
            )
        else:
            self.canon = None
        self.canon_qk: EOSMaskedCanonQK1d | None = (
            EOSMaskedCanonQK1d(config, num_slots=num_slots) if config.use_canon_qk else None
        )
        self.is_loop_shared_mla = bool(config.use_loop_shared_mla and self.kv_mode == "tala_mla" and num_slots > 1)

        self.q_proj = nn.Linear(config.dim, self.total_q_heads * self.head_dim, bias=False)
        self.pe_dim = config.tala_rope_dim if self.kv_mode == "tala_mla" else 0
        self.nope_dim = self.head_dim - self.pe_dim
        self.tala_mla_kv_scale = (
            1.0 / (config.init_std * math.sqrt(config.tala_base_dim + config.tala_stage_dim))
            if self.kv_mode == "tala_mla"
            else 1.0
        )

        # KV parameterization: Standard vs TALA vs Query-Absorbable TALA-MLA vs Memory Attention
        self.tala_stage_norms: nn.ModuleList | None = None
        self.tala_base_kv_slots: nn.ModuleList | None = None
        self.tala_stage_kv_slots: nn.ModuleList | None = None
        self.k_pe_projs: nn.ModuleList | None = None
        self.k_pe_norms: nn.ModuleList | None = None
        self.pe_rope: RotaryEmbedding | None = None
        self.q_nope_norm: nn.Module | None = None
        self.q_pe_norm: nn.Module | None = None

        if self.kv_mode == "standard":
            self.k_proj: nn.Linear | None = nn.Linear(config.dim, self.kv_dim, bias=False)
            self.v_proj: nn.Linear | None = nn.Linear(config.dim, self.kv_dim, bias=False)
            self.tala_stage_projs = None
            self.tala_base_kv = None
            self.tala_stage_kv = None
            self.token_v_mem = None
            self.token_v_norm = None
        elif self.kv_mode == "tala":
            self.k_proj = None
            self.v_proj = None
            # Per-slot compact stage latent projection s_l^{(r)} in R^{d_stage}
            self.tala_stage_projs = nn.ModuleList(
                [nn.Linear(config.dim, config.tala_stage_dim, bias=False) for _ in range(num_slots)]
            )
            self.tala_base_kv = nn.Linear(config.tala_base_dim, 2 * self.kv_dim, bias=False)
            self.tala_stage_kv = nn.Linear(config.tala_stage_dim, 2 * self.kv_dim, bias=False)
            self.token_v_mem = None
            self.token_v_norm = None
        elif self.kv_mode == "tala_mla":
            self.k_proj = None
            self.v_proj = None
            write_slots = 1 if self.is_loop_shared_mla else num_slots
            # Pre-normalized stage latent -> strictly linear KV reconstruction for O(1) decode matrix absorption!
            self.tala_stage_projs = nn.ModuleList(
                [nn.Linear(config.dim, config.tala_stage_dim, bias=False) for _ in range(write_slots)]
            )
            self.tala_stage_norms = nn.ModuleList(
                [nn.RMSNorm(config.tala_stage_dim, eps=config.norm_eps) for _ in range(write_slots)]
            )
            mla_kv_out = self.n_kv_heads * (self.nope_dim + self.head_dim)
            k_nope_tot = self.n_kv_heads * self.nope_dim
            if self.is_loop_shared_mla:
                self.tala_base_kv = None
                self.tala_stage_kv = None
                self.tala_base_kv_slots = nn.ModuleList(
                    [nn.Linear(config.tala_base_dim, mla_kv_out, bias=False) for _ in range(num_slots)]
                )
                self.tala_stage_kv_slots = nn.ModuleList(
                    [nn.Linear(config.tala_stage_dim, mla_kv_out, bias=False) for _ in range(num_slots)]
                )
                for b_lin, s_lin in zip(self.tala_base_kv_slots, self.tala_stage_kv_slots):
                    b_lin.weight._muon_row_splits = (k_nope_tot, self.kv_dim)  # type: ignore[attr-defined]
                    s_lin.weight._muon_row_splits = (k_nope_tot, self.kv_dim)  # type: ignore[attr-defined]
                if config.tala_mla_weight_norm:
                    self.tala_mla_kv_gain: nn.Parameter | None = nn.Parameter(torch.ones(num_slots, mla_kv_out))
                    self.tala_mla_kv_gain._no_muon = True  # type: ignore[attr-defined]
                else:
                    self.tala_mla_kv_gain = None
            else:
                self.tala_base_kv = nn.Linear(config.tala_base_dim, mla_kv_out, bias=False)
                self.tala_stage_kv = nn.Linear(config.tala_stage_dim, mla_kv_out, bias=False)
                self.tala_base_kv.weight._muon_row_splits = (k_nope_tot, self.kv_dim)  # type: ignore[attr-defined]
                self.tala_stage_kv.weight._muon_row_splits = (k_nope_tot, self.kv_dim)  # type: ignore[attr-defined]
                if config.tala_mla_weight_norm:
                    self.tala_mla_kv_gain = nn.Parameter(torch.ones(mla_kv_out))
                    self.tala_mla_kv_gain._no_muon = True  # type: ignore[attr-defined]
                else:
                    self.tala_mla_kv_gain = None
            self.q_nope_norm = (
                nn.RMSNorm(self.nope_dim, eps=config.norm_eps) if config.use_qk_norm else nn.Identity()
            )
            if self.pe_dim > 0:
                self.k_pe_projs = nn.ModuleList(
                    [nn.Linear(config.dim, self.pe_dim, bias=False) for _ in range(write_slots)]
                )
                self.k_pe_norms = nn.ModuleList(
                    [
                        nn.RMSNorm(self.pe_dim, eps=config.norm_eps) if config.use_qk_norm else nn.Identity()
                        for _ in range(write_slots)
                    ]
                )
                self.q_pe_norm = (
                    nn.RMSNorm(self.pe_dim, eps=config.norm_eps) if config.use_qk_norm else nn.Identity()
                )
                self.pe_rope = RotaryEmbedding(
                    head_dim=self.pe_dim,
                    max_seq_len=max(config.context_length * 2, 4096),
                    theta=config.rope_theta,
                )
            self.token_v_mem = None
            self.token_v_norm = None
        elif self.kv_mode == "memory_attn":
            self.k_proj = nn.Linear(config.dim, self.kv_dim, bias=False)
            self.v_proj = None  # Replaced by token-indexed memory lookup!
            self.tala_stage_projs = None
            self.tala_base_kv = None
            self.tala_stage_kv = None
            self.token_v_mem = nn.Embedding(config.vocab_size, self.kv_dim)
            self.token_v_mem.weight._no_muon = True  # type: ignore[attr-defined]
            self.token_v_norm = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
        else:
            raise ValueError(f"Unknown kv_mode: {self.kv_mode}")

        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.dim, bias=False)
        if config.attn_output_gate == "elem_sigmoid":
            gate_dim = self.n_heads * self.head_dim
            self.out_gate_proj: nn.Linear | None = nn.Linear(config.dim, gate_dim, bias=False)
            self.out_gate_slot_bias: nn.Parameter | None = nn.Parameter(torch.zeros(num_slots, gate_dim))
            self.out_gate_slot_bias._no_muon = True  # type: ignore[attr-defined]
        elif config.attn_output_gate == "headwise_sigmoid":
            gate_dim = self.n_heads
            self.out_gate_proj = nn.Linear(config.dim, gate_dim, bias=False)
            self.out_gate_proj.weight._no_muon = True  # type: ignore[attr-defined]
            self.out_gate_slot_bias = nn.Parameter(torch.zeros(num_slots, gate_dim))
            self.out_gate_slot_bias._no_muon = True  # type: ignore[attr-defined]
        else:
            self.out_gate_proj = None
            self.out_gate_slot_bias = None
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.norm_eps) if config.use_qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.norm_eps) if config.use_qk_norm else nn.Identity()

        if self.attn_mode in {"screening", "diff_screening"}:
            self.v_unit_norm: nn.Module = nn.RMSNorm(self.head_dim, eps=config.norm_eps)
            init_rho = _inv_softplus(max(0.1, config.screening_slope_init - 0.5))
            self.screening_rho = nn.Parameter(torch.full((self.total_q_heads,), init_rho, dtype=torch.float32))
            self.screening_rho._no_muon = True  # type: ignore[attr-defined]
        else:
            self.v_unit_norm = nn.Identity()
            self.screening_rho = None

        if config.use_ssmax and self.attn_mode not in {"screening", "diff_screening"}:
            self.ssmax_scale: nn.Parameter | None = nn.Parameter(
                torch.full((self.total_q_heads, 1, 1), config.ssmax_init)
            )
            self.ssmax_scale._no_muon = True  # type: ignore[attr-defined]
        else:
            self.ssmax_scale = None

        if self.attn_mode in {"asym_diff", "sym_diff_v2", "diff_screening"}:
            # lambda_proj.weight intentionally stays in Muon by design (proven in Round 7 r7b)
            self.lambda_proj: nn.Linear | None = nn.Linear(config.dim, self.n_heads, bias=False)
            self.lambda_slot_bias: nn.Parameter | None = nn.Parameter(torch.empty(num_slots, self.n_heads))
            self.lambda_slot_bias._no_muon = True  # type: ignore[attr-defined]
            sub_eps = config.attn_subnorm_eps if config.attn_subnorm_eps > 0.0 else config.norm_eps
            self.sub_norm: nn.Module | None = (
                nn.Identity()
                if (self.attn_mode == "diff_screening" or not config.use_attn_subnorm)
                else nn.RMSNorm(self.head_dim, eps=sub_eps)
            )
        else:
            self.lambda_proj = None
            self.lambda_slot_bias = None
            self.sub_norm = None

        if config.use_fox and self.attn_mode not in {"screening", "diff_screening"}:
            # forget_proj.weight intentionally stays in Muon by design (proven in Round 7 r7b)
            fox_write_slots = 1 if self.is_loop_shared_mla else num_slots
            self.forget_proj: nn.Linear | None = nn.Linear(config.dim, self.total_q_heads, bias=False)
            self.forget_slot_bias: nn.Parameter | None = nn.Parameter(torch.empty(fox_write_slots, self.total_q_heads))
            self.forget_slot_bias._no_muon = True  # type: ignore[attr-defined]
            if config.use_row_fox_temp and num_slots > 1:
                self.row_fox_bias: nn.Parameter | None = nn.Parameter(torch.full((num_slots - 1, self.total_q_heads), 2.2))
                self.row_fox_bias._no_muon = True  # type: ignore[attr-defined]
                self.row_fox_weight: nn.Parameter | None = nn.Parameter(torch.zeros(num_slots - 1, self.total_q_heads))
                self.row_fox_weight._no_muon = True  # type: ignore[attr-defined]
            else:
                self.row_fox_bias = None
                self.row_fox_weight = None
        else:
            self.forget_proj = None
            self.forget_slot_bias = None
            self.row_fox_bias = None
            self.row_fox_weight = None

        resolved_gmu = "latent_gmu" if (enable_latent_gmu and gmu_mode == "none") else gmu_mode
        if resolved_gmu == "diff_lgmu" and num_slots > 1:
            self.latent_gmu: LatentGMUMixer | DiffLatentGMUMixer | None = DiffLatentGMUMixer(
                config, num_reused_loops=max(1, num_slots - 1)
            )
        elif resolved_gmu == "latent_gmu" and num_slots > 1:
            self.latent_gmu = LatentGMUMixer(config, num_reused_loops=max(1, num_slots - 1))
        else:
            self.latent_gmu = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.q_proj.weight, mean=0.0, std=self.config.init_std)
        if self.k_proj is not None:
            nn.init.normal_(self.k_proj.weight, mean=0.0, std=self.config.init_std)
        if self.v_proj is not None:
            nn.init.normal_(self.v_proj.weight, mean=0.0, std=self.config.init_std)
        if self.tala_stage_projs is not None:
            for sp in self.tala_stage_projs:
                nn.init.normal_(sp.weight, mean=0.0, std=self.config.init_std)
            if self.is_loop_shared_mla:
                assert self.tala_base_kv_slots is not None and self.tala_stage_kv_slots is not None
                for b_lin, s_lin in zip(self.tala_base_kv_slots, self.tala_stage_kv_slots):
                    nn.init.normal_(b_lin.weight, mean=0.0, std=self.config.init_std)
                    nn.init.normal_(s_lin.weight, mean=0.0, std=self.config.init_std)
            else:
                assert self.tala_base_kv is not None and self.tala_stage_kv is not None
                nn.init.normal_(self.tala_base_kv.weight, mean=0.0, std=self.config.init_std)
                nn.init.normal_(self.tala_stage_kv.weight, mean=0.0, std=self.config.init_std)
        if self.k_pe_projs is not None:
            for kp in self.k_pe_projs:
                nn.init.normal_(kp.weight, mean=0.0, std=self.config.init_std)
        if self.token_v_mem is not None:
            nn.init.normal_(self.token_v_mem.weight, mean=0.0, std=self.config.init_std)

        out_std = (
            self.config.init_std
            if self.config.decouple_out_scale
            else (self.config.init_std / math.sqrt(2.0 * max(1, self.config.effective_depth)))
        )
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=out_std)
        if self.out_gate_proj is not None and self.out_gate_slot_bias is not None:
            nn.init.normal_(self.out_gate_proj.weight, mean=0.0, std=self.config.init_std)
            nn.init.zeros_(self.out_gate_slot_bias)

        if self.lambda_proj is not None and self.lambda_slot_bias is not None:
            nn.init.zeros_(self.lambda_proj.weight)
            with torch.no_grad():
                for slot in range(self.num_slots):
                    eff_l = self.layer_idx + slot * self.config.middle_layers
                    init_val = self.config.diff_lambda_base - 0.6 * math.exp(-0.3 * eff_l)
                    init_val = min(max(init_val, 0.1), 0.85)
                    self.lambda_slot_bias[slot].fill_(_inv_sigmoid(init_val))

        if self.forget_proj is not None and self.forget_slot_bias is not None:
            nn.init.zeros_(self.forget_proj.weight)
            with torch.no_grad():
                half_lives = torch.logspace(math.log10(32.0), math.log10(1024.0), steps=self.q_per_kv)
                f0 = torch.exp(-math.log(2.0) / half_lives).clamp(0.8, 0.9995)
                group_logits = torch.log(f0 / (1.0 - f0))
                all_logits = group_logits.repeat(self.n_kv_heads)
                n_long = min(self.config.fox_long_horizon_heads, self.n_heads)
                if n_long > 0:
                    for lh_i in range(n_long):
                        kv_g = (self.layer_idx + lh_i) % self.n_kv_heads
                        sig_rank = (lh_i // self.n_kv_heads) % self.group_size
                        sig_idx = self.group_size - 1 - sig_rank
                        local_q = 2 * sig_idx if self.attn_mode == "sym_diff_v2" else sig_idx
                        head_i = kv_g * self.q_per_kv + local_q
                        all_logits[head_i] = all_logits[head_i] + 2.5
                for slot in range(self.forget_slot_bias.shape[0]):
                    self.forget_slot_bias[slot].copy_(all_logits)
        if self.row_fox_bias is not None and self.row_fox_weight is not None:
            nn.init.constant_(self.row_fox_bias, 2.2)
            nn.init.zeros_(self.row_fox_weight)

    def compute_row_fox_alpha(self, x_cur: torch.Tensor, x_prev_loop: torch.Tensor, slot: int) -> torch.Tensor:
        """
        Fable-Corrected Query-Row FoX Horizon Temperature (`r10e_delta_mla_rowfox_r123`):
          `delta_i = 1 - cos(sg(x_cur_i), sg(x_prev_loop_i))`
          `alpha_{b,h,i} = 0.30 + 0.70 * sigmoid(b_h^{(r)} + w_h^{(r)} * delta_{b,i})` in `(0.30, 1.0)`.
        Guarantees `alpha * (c_i - c_j) <= 0` everywhere and `alpha * (-80.0) < -24.0` across `<EOS>` boundaries!
        """
        assert self.row_fox_bias is not None and self.row_fox_weight is not None and slot >= 1
        r_idx = min(slot - 1, self.row_fox_bias.shape[0] - 1)
        delta = (
            1.0
            - F.cosine_similarity(x_cur.detach().float(), x_prev_loop.detach().float(), dim=-1, eps=1e-6)
        ).clamp(0.0, 2.0)  # (B, T)
        b_h = self.row_fox_bias[r_idx].float().view(1, self.total_q_heads, 1)
        w_h = self.row_fox_weight[r_idx].float().view(1, self.total_q_heads, 1)
        return 0.30 + 0.70 * torch.sigmoid(b_h + w_h * delta.unsqueeze(1))  # (B, H_q, T)

    def apply_output_gate(
        self,
        merged: torch.Tensor,
        x_in: torch.Tensor,
        slot: int,
        collect_stats: bool = False,
        stats: dict[str, float] | None = None,
        gate_proj_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.out_gate_proj is None or self.out_gate_slot_bias is None:
            return merged
        raw_g = self.out_gate_proj(x_in) if gate_proj_out is None else gate_proj_out
        gate_logits = raw_g + self.out_gate_slot_bias[slot].to(dtype=raw_g.dtype).view(1, 1, -1)
        gate = torch.sigmoid(gate_logits)
        if collect_stats and stats is not None and not torch.compiler.is_compiling():
            stats["attn_out_gate_mean"] = float(gate.detach().float().mean().item())
        if self.config.attn_output_gate == "headwise_sigmoid":
            bsz, seq_len, _ = merged.shape
            merged_h = merged.view(bsz, seq_len, self.n_heads, self.head_dim)
            return (merged_h * gate.to(dtype=merged.dtype).unsqueeze(-1)).reshape(bsz, seq_len, -1)
        return merged * gate.to(dtype=merged.dtype)

    def effective_tala_mla_kv_weights(self, slot: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_loop_shared_mla:
            assert self.tala_base_kv_slots is not None and self.tala_stage_kv_slots is not None
            s_idx = slot % len(self.tala_base_kv_slots)
            wb = self.tala_base_kv_slots[s_idx].weight
            ws = self.tala_stage_kv_slots[s_idx].weight
            if self.config.tala_mla_weight_norm:
                row_l2 = torch.sqrt(
                    wb.float().pow(2).sum(dim=-1, keepdim=True) + ws.float().pow(2).sum(dim=-1, keepdim=True) + 1e-8
                )
                gain = (
                    self.tala_mla_kv_gain[s_idx].float().unsqueeze(-1)
                    if self.tala_mla_kv_gain is not None
                    else 1.0
                )
                scale = (gain / row_l2).to(dtype=wb.dtype)
                return wb * scale, ws * scale
            return wb * self.tala_mla_kv_scale, ws * self.tala_mla_kv_scale

        assert self.tala_base_kv is not None and self.tala_stage_kv is not None
        wb = self.tala_base_kv.weight
        ws = self.tala_stage_kv.weight
        if self.config.tala_mla_weight_norm:
            row_l2 = torch.sqrt(
                wb.float().pow(2).sum(dim=-1, keepdim=True) + ws.float().pow(2).sum(dim=-1, keepdim=True) + 1e-8
            )
            gain = (
                self.tala_mla_kv_gain.float().unsqueeze(-1)
                if self.tala_mla_kv_gain is not None
                else 1.0
            )
            scale = (gain / row_l2).to(dtype=wb.dtype)
            return wb * scale, ws * scale
        return wb * self.tala_mla_kv_scale, ws * self.tala_mla_kv_scale

    def _compute_kv(
        self,
        x_in: torch.Tensor,
        input_ids: torch.Tensor,
        tala_base: torch.Tensor | None,
        slot: int,
        *,
        x_qk: torch.Tensor | None = None,
        shared_mla_latents: tuple[torch.Tensor, torch.Tensor | None] | None = None,
        precomputed_stage_raw: torch.Tensor | None = None,
        precomputed_kpe_raw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor | None] | None]:
        bsz, seq_len, _ = x_in.shape
        x_k_src = x_in if x_qk is None else x_qk
        if self.kv_mode == "standard":
            assert self.k_proj is not None and self.v_proj is not None
            k = self.k_proj(x_k_src).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x_in).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            return k, v, None

        if self.kv_mode == "tala":
            assert tala_base is not None and self.tala_stage_projs is not None
            assert self.tala_base_kv is not None and self.tala_stage_kv is not None
            stage_lat_v = self.tala_stage_projs[slot](x_in)
            if x_qk is None:
                kv_combined = self.tala_base_kv(tala_base) + self.tala_stage_kv(stage_lat_v)
                k_raw, v_raw = kv_combined.chunk(2, dim=-1)
            else:
                stage_lat_k = self.tala_stage_projs[slot](x_qk)
                wb_k, wb_v = self.tala_base_kv.weight.chunk(2, dim=0)
                ws_k, ws_v = self.tala_stage_kv.weight.chunk(2, dim=0)
                k_raw = F.linear(tala_base, wb_k) + F.linear(stage_lat_k, ws_k)
                v_raw = F.linear(tala_base, wb_v) + F.linear(stage_lat_v, ws_v)
            k = k_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            return k, v, None

        if self.kv_mode == "tala_mla":
            assert (
                tala_base is not None
                and self.tala_stage_projs is not None
                and self.tala_stage_norms is not None
            )
            wb, ws = self.effective_tala_mla_kv_weights(slot=slot)
            k_nope_dim_tot = self.n_kv_heads * self.nope_dim

            if self.is_loop_shared_mla and slot > 0 and shared_mla_latents is not None:
                s_v, k_pe_rot = shared_mla_latents
                s_k = s_v
                out_latents = shared_mla_latents
            else:
                w_slot = 0 if self.is_loop_shared_mla else slot
                s_raw_v = (
                    self.tala_stage_projs[w_slot](x_in)
                    if precomputed_stage_raw is None
                    else precomputed_stage_raw
                )
                s_v = self.tala_stage_norms[w_slot](s_raw_v).to(dtype=x_in.dtype)
                s_k = (
                    s_v
                    if x_qk is None
                    else self.tala_stage_norms[w_slot](self.tala_stage_projs[w_slot](x_qk)).to(dtype=x_in.dtype)
                )
                if self.pe_dim > 0:
                    assert self.k_pe_projs is not None and self.k_pe_norms is not None and self.pe_rope is not None
                    kp_raw = (
                        self.k_pe_projs[w_slot](x_k_src)
                        if (precomputed_kpe_raw is None or x_qk is not None)
                        else precomputed_kpe_raw
                    )
                    k_pe_1h = self.k_pe_norms[w_slot](kp_raw).to(dtype=x_in.dtype)
                    k_pe_rot = self.pe_rope.apply(k_pe_1h.unsqueeze(1))  # (B, 1, T, pe_dim)
                else:
                    k_pe_rot = None
                out_latents = (s_v, k_pe_rot) if self.is_loop_shared_mla else None

            if x_qk is None:
                kv_linear = F.linear(tala_base, wb.to(dtype=tala_base.dtype)) + F.linear(s_v, ws.to(dtype=s_v.dtype))
                k_nope_raw, v_raw = kv_linear.split([k_nope_dim_tot, self.kv_dim], dim=-1)
            else:
                wb_k, wb_v = wb.split([k_nope_dim_tot, self.kv_dim], dim=0)
                ws_k, ws_v = ws.split([k_nope_dim_tot, self.kv_dim], dim=0)
                k_nope_raw = F.linear(tala_base, wb_k.to(dtype=tala_base.dtype)) + F.linear(s_k, ws_k.to(dtype=s_k.dtype))
                v_raw = F.linear(tala_base, wb_v.to(dtype=tala_base.dtype)) + F.linear(s_v, ws_v.to(dtype=s_v.dtype))

            k_nope = k_nope_raw.view(bsz, seq_len, self.n_kv_heads, self.nope_dim).transpose(1, 2)
            v = v_raw.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if self.pe_dim > 0:
                assert k_pe_rot is not None
                k = torch.cat([k_nope, k_pe_rot.to(dtype=v.dtype).expand(bsz, self.n_kv_heads, seq_len, self.pe_dim)], dim=-1)
            else:
                k = k_nope
            return k, v, out_latents

        # memory_attn: V = K_norm_pre_rope + RMSNorm(M[token_id])
        assert self.k_proj is not None and self.token_v_mem is not None and self.token_v_norm is not None
        k = self.k_proj(x_k_src).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        mem = self.token_v_mem(input_ids).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        mem_normed = self.token_v_norm(mem).to(dtype=k.dtype)
        if x_qk is None:
            k_for_v = k
        else:
            k_for_v = self.k_proj(x_in).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_pre_normed = self.k_norm(k_for_v).to(dtype=k.dtype)
        v = k_pre_normed + mem_normed
        return k, v, None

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
        cur_block_xin: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
        slot = slot_id % self.num_slots

        # On recurrent passes >= 1 with Latent GMU enabled, bypass QKV & SDPA completely!
        if self.latent_gmu is not None and slot > 0 and cached_gmu_mem is not None:
            x_in = self.canon(x) if self.canon is not None else x
            out, gmu_stats = self.latent_gmu.forward_reuse(x_in, cached_gmu_mem, reuse_idx=slot - 1)
            return out, cached_gmu_mem, gmu_stats

        x_in = self.canon(x) if self.canon is not None else x
        kv_src = x_in if kv_x is None else (self.canon(kv_x) if self.canon is not None else kv_x)
        bsz, seq_len, _ = x_in.shape
        stats: dict[str, float] = {}

        if self.canon_qk is not None:
            x_qk, cqk_stats = self.canon_qk(
                x_in, input_ids, slot=slot, collect_stats=collect_stats, start_positions=start_positions
            )
            if collect_stats:
                stats.update(cqk_stats)
            kv_qk: torch.Tensor | None = (
                x_qk
                if kv_x is None
                else self.canon_qk(
                    kv_src, input_ids, slot=slot, collect_stats=False, start_positions=start_positions
                )[0]
            )
        else:
            x_qk = x_in
            kv_qk = None

        in_latents = (shared_mla_cache[0], shared_mla_cache[1]) if shared_mla_cache is not None else None
        pre_stage_raw: torch.Tensor | None = None
        pre_kpe_raw: torch.Tensor | None = None
        pre_forget_raw: torch.Tensor | None = None
        pre_lam_raw: torch.Tensor | None = None
        pre_gate_raw: torch.Tensor | None = None

        can_fuse_tala_mla_in = (
            kv_x is None
            and self.canon_qk is None
            and self.kv_mode == "tala_mla"
            and self.attn_mode not in {"screening", "diff_screening"}
        )
        if can_fuse_tala_mla_in:
            assert self.tala_stage_projs is not None
            if x_in.is_cuda and torch.is_autocast_enabled("cuda"):
                gemm_dt = torch.get_autocast_dtype("cuda")
            elif (not x_in.is_cuda) and torch.is_autocast_enabled("cpu"):
                gemm_dt = torch.get_autocast_dtype("cpu")
            else:
                gemm_dt = x_in.dtype

            reuse_shared_latents = bool(self.is_loop_shared_mla and slot > 0 and in_latents is not None)
            reuse_shared_cumc = bool(
                self.is_loop_shared_mla
                and slot > 0
                and shared_mla_cache is not None
                and shared_mla_cache[2] is not None
            )
            w_slot = 0 if self.is_loop_shared_mla else slot

            q_dim = self.total_q_heads * self.head_dim
            w_parts: list[torch.Tensor] = [self.q_proj.weight.to(dtype=gemm_dt)]
            split_sizes: list[int] = [q_dim]

            need_stage = not reuse_shared_latents
            if need_stage:
                w_parts.append(self.tala_stage_projs[w_slot].weight.to(dtype=gemm_dt))
                split_sizes.append(self.config.tala_stage_dim)

            need_kpe = need_stage and (self.pe_dim > 0)
            if need_kpe:
                assert self.k_pe_projs is not None
                w_parts.append(self.k_pe_projs[w_slot].weight.to(dtype=gemm_dt))
                split_sizes.append(self.pe_dim)

            need_forget = (self.forget_proj is not None and self.forget_slot_bias is not None) and (not reuse_shared_cumc)
            if need_forget:
                assert self.forget_proj is not None
                w_parts.append(self.forget_proj.weight.to(dtype=gemm_dt))
                split_sizes.append(self.total_q_heads)

            need_lam = self.lambda_proj is not None and self.lambda_slot_bias is not None
            if need_lam:
                assert self.lambda_proj is not None
                w_parts.append(self.lambda_proj.weight.to(dtype=gemm_dt))
                split_sizes.append(self.n_heads)

            need_gate = self.out_gate_proj is not None and self.out_gate_slot_bias is not None
            if need_gate:
                assert self.out_gate_proj is not None
                w_parts.append(self.out_gate_proj.weight.to(dtype=gemm_dt))
                split_sizes.append(self.out_gate_proj.out_features)

            w_cat = w_parts[0] if len(w_parts) == 1 else torch.cat(w_parts, dim=0)
            fused_out = F.linear(x_in.to(dtype=gemm_dt), w_cat)
            chunks = list(fused_out.split(split_sizes, dim=-1))
            c_idx = 0
            q_proj_out = chunks[c_idx]
            c_idx += 1
            if need_stage:
                pre_stage_raw = chunks[c_idx]
                c_idx += 1
            if need_kpe:
                pre_kpe_raw = chunks[c_idx]
                c_idx += 1
            if need_forget:
                pre_forget_raw = chunks[c_idx]
                c_idx += 1
            if need_lam:
                pre_lam_raw = chunks[c_idx]
                c_idx += 1
            if need_gate:
                pre_gate_raw = chunks[c_idx]
                c_idx += 1
            q = q_proj_out.reshape(bsz, seq_len, self.total_q_heads, self.head_dim).transpose(1, 2)
        else:
            q = self.q_proj(x_qk).view(bsz, seq_len, self.total_q_heads, self.head_dim).transpose(1, 2)

        k, v, out_latents = self._compute_kv(
            kv_src,
            input_ids,
            tala_base,
            slot,
            x_qk=kv_qk,
            shared_mla_latents=in_latents,
            precomputed_stage_raw=pre_stage_raw,
            precomputed_kpe_raw=pre_kpe_raw,
        )

        compute_dtype = v.dtype

        if self.attn_mode in {"screening", "diff_screening"}:
            assert self.screening_rho is not None
            # Unit-length L2 normalization bounds dot-product similarity strictly to [-1, 1]
            q_unit = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=compute_dtype)
            k_unit = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6).to(dtype=compute_dtype)
            q_rot = rope.apply(q_unit)
            k_rot = rope.apply(k_unit)
            v_n = self.v_unit_norm(v).to(dtype=compute_dtype)
            slope_r = F.softplus(self.screening_rho) + 0.5

            if not torch.compiler.is_compiling():
                stats["screen_slope_mean"] = float(slope_r.detach().mean().item())

            if self.attn_mode == "screening":
                attn_out = screening_attention(q_rot, k_rot, v_n, slope_r)  # (B, H, T, D)
                merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
                merged = self.apply_output_gate(merged, x_in, slot, collect_stats=collect_stats, stats=stats)
                new_mem = self.latent_gmu.encode_memory(merged) if self.latent_gmu is not None else None
                return self.o_proj(merged), new_mem, stats

            # diff_screening: subtract group common-mode screened sum in linear space BEFORE TanhNorm
            attn_all = screening_attention(q_rot, k_rot, v_n, slope_r, apply_tanh_norm=False)
            lam = torch.sigmoid(
                self.lambda_proj(x_in) + self.lambda_slot_bias[slot].view(1, 1, self.n_heads)  # type: ignore[misc]
            )
            if not torch.compiler.is_compiling():
                stats["diff_lambda_mean"] = float(lam.detach().float().mean().item())
            grouped = attn_all.view(bsz, self.n_kv_heads, self.q_per_kv, seq_len, self.head_dim)
            out_sig = grouped[:, :, : self.group_size, :, :]
            out_cm = grouped[:, :, self.group_size :, :, :]
            lam_g = lam.permute(0, 2, 1).view(bsz, self.n_kv_heads, self.group_size, seq_len, 1)
            diff = tanh_norm((out_sig - lam_g.to(dtype=out_sig.dtype) * out_cm).view(bsz, self.n_heads, seq_len, self.head_dim).transpose(1, 2))
            merged = diff.reshape(bsz, seq_len, self.n_heads * self.head_dim)
            merged = self.apply_output_gate(merged, x_in, slot, collect_stats=collect_stats, stats=stats)
            new_mem = self.latent_gmu.encode_memory(merged) if self.latent_gmu is not None else None
            return self.o_proj(merged), new_mem, stats

        # Softmax-based modes: gqa | asym_diff | sym_diff_v2
        if self.kv_mode == "tala_mla":
            assert self.q_nope_norm is not None
            if self.pe_dim > 0:
                assert self.q_pe_norm is not None and self.pe_rope is not None
                q_nope_raw, q_pe_raw = q.split([self.nope_dim, self.pe_dim], dim=-1)
                q_nope = self.q_nope_norm(q_nope_raw).to(dtype=compute_dtype)
                q_pe = self.pe_rope.apply(self.q_pe_norm(q_pe_raw).to(dtype=compute_dtype))
                q = torch.cat([q_nope, q_pe], dim=-1)
            else:
                q = self.q_nope_norm(q).to(dtype=compute_dtype)
            k = k.to(dtype=compute_dtype)
        else:
            q = self.q_norm(q).to(dtype=compute_dtype)
            k = self.k_norm(k).to(dtype=compute_dtype)
            q = rope.apply(q)
            k = rope.apply(k)

        if self.ssmax_scale is not None:
            pos_log = torch.log(
                torch.arange(2, seq_len + 2, device=q.device, dtype=torch.float32)
            ).view(1, 1, seq_len, 1)
            scale = (self.ssmax_scale.float() * pos_log).to(dtype=q.dtype)
            q = q * scale

        if doc_ids is None and self.config.use_hard_doc_mask:
            doc_ids = fox_cumsum_last_dim((input_ids == self.config.eos_token_id).to(torch.int32)).contiguous()

        row_alpha: torch.Tensor | None = None
        if self.row_fox_bias is not None and slot >= 1 and prev_loop_xin is not None:
            ref_cur = cur_block_xin if cur_block_xin is not None else x_in
            row_alpha = self.compute_row_fox_alpha(ref_cur, prev_loop_xin, slot=slot)
            if collect_stats and not torch.compiler.is_compiling():
                stats["row_fox_alpha_mean"] = float(row_alpha.detach().mean().item())

        cached_cum_c: torch.Tensor | None = None
        if self.forget_proj is not None and self.forget_slot_bias is not None:
            if self.is_loop_shared_mla and slot > 0 and shared_mla_cache is not None and shared_mla_cache[2] is not None:
                cached_cum_c = shared_mla_cache[2]
                attn_out = _fox_cached_cumc_attention(q, k, v, cached_cum_c, doc_ids, row_alpha=row_alpha)
            else:
                f_slot = 0 if self.is_loop_shared_mla else slot
                f_raw = self.forget_proj(x_in) if pre_forget_raw is None else pre_forget_raw
                log_f = F.logsigmoid(
                    f_raw.float() + self.forget_slot_bias[f_slot].float().view(1, 1, -1)
                )
                if collect_stats and not torch.compiler.is_compiling():
                    stats["fox_retain_mean"] = float(torch.exp(log_f.detach()).mean().item())
                if self.config.use_eos_doc_reset:
                    log_f = log_f + (-80.0) * (input_ids == self.config.eos_token_id).to(dtype=torch.float32).unsqueeze(-1)
                attn_out, cached_cum_c = _fox_cumsum_and_attention(q, k, v, log_f, doc_ids, row_alpha=row_alpha)
        else:
            if doc_ids is not None:
                k_attn = k.repeat_interleave(self.q_per_kv, dim=1) if self.q_per_kv > 1 else k
                v_attn = v.repeat_interleave(self.q_per_kv, dim=1) if self.q_per_kv > 1 else v
                causal = torch.tril(torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool))
                same_doc = doc_ids[:, None, :, None] == doc_ids[:, None, None, :]
                sdpa_mask = causal.unsqueeze(0).unsqueeze(0) & same_doc
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k_attn,
                    v_attn,
                    attn_mask=sdpa_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
            else:
                attn_out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=True,
                    enable_gqa=(self.q_per_kv > 1),
                )

        new_shared_mla: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None = (
            (out_latents[0], out_latents[1], cached_cum_c)
            if (self.is_loop_shared_mla and out_latents is not None)
            else None
        )

        if self.attn_mode == "gqa":
            merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
            merged = self.apply_output_gate(
                merged, x_in, slot, collect_stats=collect_stats, stats=stats, gate_proj_out=pre_gate_raw
            )
            new_mem = self.latent_gmu.encode_memory(merged) if self.latent_gmu is not None else None
            return self.o_proj(merged), (new_shared_mla if self.is_loop_shared_mla else new_mem), stats

        lam_in = self.lambda_proj(x_in) if pre_lam_raw is None else pre_lam_raw  # type: ignore[misc]
        lam = torch.sigmoid(
            lam_in.float() + self.lambda_slot_bias[slot].float().view(1, 1, self.n_heads)  # type: ignore[index]
        )
        if self.attn_mode == "asym_diff":
            grouped = attn_out.view(bsz, self.n_kv_heads, self.q_per_kv, seq_len, self.head_dim)
            out_sig = grouped[:, :, : self.group_size, :, :]
            out_cm = grouped[:, :, self.group_size :, :, :]
            lam_grouped = lam.permute(0, 2, 1).view(bsz, self.n_kv_heads, self.group_size, seq_len, 1)
            diff = out_sig - lam_grouped.to(dtype=out_sig.dtype) * out_cm
            diff = diff.view(bsz, self.n_heads, seq_len, self.head_dim).transpose(1, 2)
        else:
            paired = attn_out.view(bsz, self.n_heads, 2, seq_len, self.head_dim)
            out_sig = paired[:, :, 0, :, :]
            out_cm = paired[:, :, 1, :, :]
            lam_h = lam.permute(0, 2, 1).unsqueeze(-1)
            diff = (out_sig - lam_h.to(dtype=out_sig.dtype) * out_cm).transpose(1, 2)

        if collect_stats and not torch.compiler.is_compiling():
            stats["diff_lambda_mean"] = float(lam.detach().float().mean().item())

        normed = self.sub_norm(diff).to(dtype=compute_dtype)  # type: ignore[misc]
        merged = normed.reshape(bsz, seq_len, self.n_heads * self.head_dim)
        merged = self.apply_output_gate(
            merged, x_in, slot, collect_stats=collect_stats, stats=stats, gate_proj_out=pre_gate_raw
        )
        new_mem = self.latent_gmu.encode_memory(merged) if self.latent_gmu is not None else None
        return self.o_proj(merged), (new_shared_mla if self.is_loop_shared_mla else new_mem), stats
