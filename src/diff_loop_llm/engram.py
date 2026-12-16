from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import DiffLoopConfig


def _fused_rms_norm(norm: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    w = norm.weight
    if w is not None and w.dtype != x.dtype and x.dtype in (torch.bfloat16, torch.float16):
        return F.rms_norm(x, norm.normalized_shape, w.to(dtype=x.dtype), norm.eps)
    return norm(x).to(dtype=x.dtype)


# Large odd primes for deterministic multi-head multiplicative-XOR N-gram hashing
_HASH_PRIMES: tuple[tuple[int, int, int, int], ...] = (
    (1_000_003, 1_999_993, 3_999_971, 7_999_993),
    (1_299_709, 2_750_159, 5_142_293, 9_824_516_53),
    (1_548_586_3, 3_245_284_3, 6_786_796_7, 1_229_498_23),
    (2_038_074_743, 1_794_246_73, 4_997_968_7, 8_602_812_1),
)


class CausalEngram(nn.Module):
    """
    Conditional Memory via Scalable O(1) N-gram Lookup (DeepSeek Engram-style, upgraded with Arena B Engram v2).

    - Computes strictly causal local N-gram hashes (e.g., bigrams [x_{t-1}, x_t] and trigrams [x_{t-2}, x_{t-1}, x_t]),
      supporting rolling `prev_input_ids` `(B, max_order - 1)` (`-1`-initialized for pre-BOS slots) for bit-exact
      autoregressive `T=1` incremental decoding and CPU-pinned zero-VRAM table offload.
    - When `config.engram_v2_init == True`:
      1. Zero-inits `memory_table.weight` (tagged `_is_engram_table = True` for `wd=0, lr=adamw_lr * engram_lr_mult`)
         and initializes `out_proj.weight ~ Normal(0, 1/sqrt(engram_dim))` with context-only gate
         `2.0 * sigmoid(gate_proj_v2(h_norm(x)))` (`== 1.0` at Step 0), preserving exact Step-0 identity (`delta == 0`)
         while giving `memory_table.weight` full-rank non-zero gradients from Step 1.
      2. Aggregates across `M = len(orders) * num_hashes` hash heads via `sum * (1 / sqrt(M))` instead of `1 / M`
         mean, eliminating multi-hash gradient attenuation while respecting `<EOS>` document boundaries.
    """

    def __init__(self, config: DiffLoopConfig) -> None:
        super().__init__()
        self.config = config
        self.table_size = config.engram_table_size
        self.engram_dim = config.engram_dim
        self.num_hashes = config.engram_num_hashes
        self.orders = tuple(config.engram_orders)
        self.v2_init = bool(config.engram_v2_init)
        if self.num_hashes > len(_HASH_PRIMES):
            raise ValueError(f"engram_num_hashes can be at most {len(_HASH_PRIMES)}")

        self.max_order = max(self.orders)
        self.context_window = self.max_order - 1
        self.total_heads = len(self.orders) * self.num_hashes
        self.agg_scale = (
            (1.0 / math.sqrt(float(self.total_heads)))
            if self.v2_init
            else (1.0 / float(self.total_heads))
        )
        self.use_eos_mask = bool(config.use_eos_doc_reset or config.use_hard_doc_mask)

        # Reserve index 0 as boundary/BOS sentinel hash
        self.memory_table = nn.Embedding(self.table_size, self.engram_dim)
        self.memory_table.weight._no_muon = True  # type: ignore[attr-defined]
        if self.v2_init:
            self.memory_table.weight._is_engram_table = True  # type: ignore[attr-defined]

        self.h_norm = nn.RMSNorm(config.dim, eps=config.norm_eps)
        if self.v2_init:
            self.m_norm: nn.RMSNorm | None = None
            self.gate_proj: nn.Linear | None = None
            self.gate_proj_v2: nn.Linear | None = nn.Linear(config.dim, self.engram_dim, bias=True)
            self.gate_proj_v2.weight._no_muon = True  # type: ignore[attr-defined]
        else:
            self.m_norm = nn.RMSNorm(self.engram_dim, eps=config.norm_eps)
            self.gate_proj = nn.Linear(config.dim + self.engram_dim, self.engram_dim, bias=True)
            self.gate_proj.weight._no_muon = True  # type: ignore[attr-defined]
            self.gate_proj_v2 = None

        self.out_proj = nn.Linear(self.engram_dim, config.dim, bias=False)
        self.out_proj.weight._no_muon = True  # type: ignore[attr-defined]

        # Precompute vectorized `(max_order, M)` hash prime & offset tables (`0` on inactive lags `lag >= order`
        # so `acc ^ 0 == acc` computes all M hash heads simultaneously in 5 ATen ops instead of 65 Python loop ops!)
        p_rows: list[list[int]] = [[0] * self.total_heads for _ in range(self.max_order)]
        o_rows: list[list[int]] = [[0] * self.total_heads for _ in range(self.max_order)]
        col = 0
        for order in self.orders:
            for h_idx in range(self.num_hashes):
                primes = _HASH_PRIMES[h_idx]
                p_rows[0][col] = primes[0]
                for lag in range(1, order):
                    p_rows[lag][col] = primes[lag % len(primes)]
                    o_rows[lag][col] = lag * 9973
                col += 1
        self._prime_mat_cpu = torch.tensor(p_rows, dtype=torch.int64, device="cpu")
        self._offset_mat_cpu = torch.tensor(o_rows, dtype=torch.int64, device="cpu")
        self.register_buffer("_prime_mat_dev", self._prime_mat_cpu.clone(), persistent=False)
        self.register_buffer("_offset_mat_dev", self._offset_mat_cpu.clone(), persistent=False)

        # Optional zero-VRAM Host-RAM sparse/dense overlay Delta (`T_eff = T_0 + Delta`, EngramEdit)
        self._overlay_indices: torch.Tensor | None = None
        self._overlay_values: torch.Tensor | None = None
        self._overlay_dense: torch.Tensor | None = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.v2_init:
            assert self.gate_proj_v2 is not None
            nn.init.zeros_(self.memory_table.weight)
            nn.init.normal_(self.gate_proj_v2.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.gate_proj_v2.bias)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.engram_dim)))
        else:
            assert self.gate_proj is not None
            nn.init.normal_(self.memory_table.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.gate_proj.bias)
            # Legacy v1 zero-init residual injection
            nn.init.zeros_(self.out_proj.weight)

    def compute_indices_and_valid(
        self,
        input_ids: torch.Tensor,
        prev_input_ids: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Computes causal N-gram hash indices `(B, T, M)` in `[0, table_size - 1]` and optional `<EOS>` validity
        mask `(B, T, M)` (`bool`). When `prev_input_ids` `(B, max_order - 1)` is provided (`-1` for pre-BOS slots),
        chunked or single-token `T=1` calls match full-sequence hashing and `<EOS>` boundary resets bit-for-bit.
        """
        bsz, seq_len = input_ids.shape
        base_sentinel = self.config.vocab_size + 17
        ids_i64 = input_ids.to(torch.int64)
        k_win = self.context_window

        if prev_input_ids is not None:
            if prev_input_ids.shape != (bsz, k_win):
                raise ValueError(
                    f"Expected prev_input_ids shape ({bsz}, {k_win}), got {tuple(prev_input_ids.shape)}"
                )
            prev_i64 = prev_input_ids.to(device=input_ids.device, dtype=torch.int64)
            ext_ids = torch.cat((prev_i64, ids_i64), dim=1)  # (B, K + T)
            shifted: list[torch.Tensor] = [ids_i64 + 1]
            for lag in range(1, self.max_order):
                raw_lag = ext_ids[:, k_win - lag : k_win + seq_len - lag]
                shifted.append(
                    torch.where(raw_lag < 0, torch.full_like(raw_lag, base_sentinel + lag), raw_lag + 1)
                )
        else:
            ext_ids = None
            shifted = [ids_i64 + 1]
            has_starts = start_positions is not None
            sp_i64 = start_positions.to(device=input_ids.device, dtype=torch.int64).unsqueeze(1) if has_starts else None
            pos_1d = torch.arange(seq_len, device=input_ids.device, dtype=torch.int64).unsqueeze(0) if has_starts else None
            for lag in range(1, self.max_order):
                pad = torch.full(
                    (bsz, min(lag, seq_len)),
                    base_sentinel + lag,
                    device=input_ids.device,
                    dtype=torch.int64,
                )
                tail = (ids_i64[:, :-lag] + 1) if lag < seq_len else ids_i64[:, :0]
                lag_toks = torch.cat((pad, tail), dim=1)
                if has_starts and sp_i64 is not None and pos_1d is not None:
                    before_start = (pos_1d - lag) < sp_i64
                    lag_toks = torch.where(before_start, torch.full_like(lag_toks, base_sentinel + lag), lag_toks)
                shifted.append(lag_toks)

        if input_ids.device.type == "cpu":
            p_mat = self._prime_mat_cpu
            o_mat = self._offset_mat_cpu
        else:
            p_mat = self._prime_mat_dev if self._prime_mat_dev.device == input_ids.device else self._prime_mat_cpu.to(input_ids.device)
            o_mat = self._offset_mat_dev if self._offset_mat_dev.device == input_ids.device else self._offset_mat_cpu.to(input_ids.device)

        acc = shifted[0].unsqueeze(-1) * p_mat[0]  # (B, T, M)
        for lag in range(1, self.max_order):
            acc = torch.bitwise_xor(acc, shifted[lag].unsqueeze(-1) * p_mat[lag] + o_mat[lag])
        acc = torch.bitwise_xor(acc, torch.bitwise_right_shift(acc, 16))
        indices = torch.remainder(acc.abs(), int(self.table_size))  # (B, T, M)

        if not self.use_eos_mask:
            return indices, None

        eos_id = int(self.config.eos_token_id)
        if ext_ids is not None:
            not_eos_ext = ext_ids != eos_id  # (B, K + T), note `-1 != eos_id` is True for pre-BOS slots
            ord_masks: list[torch.Tensor] = []
            for order in self.orders:
                ord_valid = not_eos_ext[:, k_win : k_win + seq_len]
                for lag in range(1, order - 1):
                    ord_valid = ord_valid & not_eos_ext[:, k_win - lag : k_win + seq_len - lag]
                ord_masks.append(ord_valid.unsqueeze(-1).expand(bsz, seq_len, self.num_hashes))
            valid_m = torch.cat(ord_masks, dim=-1)
        else:
            # Pointwise lag-AND check (`O(1)` without `torch.cumsum`, avoiding Inductor's `SplitScan` bug at T>=2048):
            # an `order`-gram `[x_{t-(order-1)}, ..., x_t]` stays inside one document iff none of `x_{t-(order-2)}..x_t`
            # is `<EOS>` (since `<EOS>` starts a new document segment in `cumsum(input_ids == eos_id)`).
            not_eos = input_ids != eos_id  # (B, T)
            ord_masks = []
            for order in self.orders:
                ord_valid = not_eos
                for lag in range(1, order - 1):
                    lag_not_eos = (
                        F.pad(not_eos[:, :-lag], (lag, 0), value=True)
                        if lag < seq_len
                        else torch.ones_like(not_eos)
                    )
                    ord_valid = ord_valid & lag_not_eos
                ord_masks.append(ord_valid.unsqueeze(-1).expand(bsz, seq_len, self.num_hashes))
            valid_m = torch.cat(ord_masks, dim=-1)

        return indices, valid_m

    def _causal_ngram_indices(
        self,
        input_ids: torch.Tensor,
        prev_input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices, _ = self.compute_indices_and_valid(input_ids, prev_input_ids=prev_input_ids)
        return indices

    def has_overlay(self) -> bool:
        return (self._overlay_indices is not None and self._overlay_values is not None) or (
            self._overlay_dense is not None
        )

    def clear_overlay(self) -> None:
        self._overlay_indices = None
        self._overlay_values = None
        self._overlay_dense = None

    def overlay_vram_bytes(self) -> int:
        total = 0
        for t in (self._overlay_indices, self._overlay_values, self._overlay_dense):
            if t is not None and t.is_cuda:
                total += int(t.numel() * t.element_size())
        return total

    def set_overlay(
        self,
        indices_or_dense: torch.Tensor,
        values: torch.Tensor | None = None,
        *,
        pin_cpu: bool = True,
        dtype: torch.dtype | None = None,
    ) -> None:
        """
        Attaches a Host-RAM sparse `(indices, values)` or dense `Delta` overlay (`T_eff = T_0 + Delta`)
        without mutating frozen `memory_table.weight` and with 0.00 MiB GPU VRAM when kept on CPU.
        """
        target_dtype = self.memory_table.weight.dtype if dtype is None else dtype
        use_pin = bool(pin_cpu and torch.cuda.is_available())
        if values is None:
            dense = indices_or_dense.detach().to(device="cpu", dtype=target_dtype)
            if dense.shape != (self.table_size, self.engram_dim):
                raise ValueError(
                    f"Expected dense overlay shape ({self.table_size}, {self.engram_dim}), got {tuple(dense.shape)}"
                )
            if use_pin:
                dense = dense.pin_memory()
            self._overlay_dense = dense
            self._overlay_indices = None
            self._overlay_values = None
            return

        idx = indices_or_dense.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        val = values.detach().to(device="cpu", dtype=torch.float32).reshape(idx.numel(), self.engram_dim)
        if idx.numel() > 0:
            if (idx < 0).any() or (idx >= self.table_size).any():
                raise ValueError(f"Overlay indices must be in [0, {self.table_size})")
            uniq_idx, inv = torch.unique(idx, sorted=True, return_inverse=True)
            if uniq_idx.numel() != idx.numel():
                merged_val = torch.zeros((uniq_idx.numel(), self.engram_dim), dtype=torch.float32)
                merged_val.index_add_(0, inv, val)
                idx = uniq_idx
                val = merged_val
            else:
                order = torch.argsort(idx)
                idx = idx[order]
                val = val[order]
        val_cast = val.to(dtype=target_dtype)
        if use_pin:
            idx = idx.pin_memory()
            val_cast = val_cast.pin_memory()
        self._overlay_indices = idx
        self._overlay_values = val_cast
        self._overlay_dense = None

    @torch.compiler.disable
    def lookup_overlay(
        self,
        indices: torch.Tensor,
        *,
        out_dtype: torch.dtype,
        target_device: torch.device,
    ) -> torch.Tensor | None:
        if self._overlay_dense is not None:
            idx_ov = indices.detach().to(device=self._overlay_dense.device, dtype=torch.int64)
            vecs = F.embedding(idx_ov, self._overlay_dense)
            return vecs.to(device=target_device, dtype=out_dtype, non_blocking=(target_device.type == "cuda"))

        if self._overlay_indices is None or self._overlay_values is None:
            return None
        if self._overlay_indices.numel() == 0:
            return torch.zeros((*indices.shape, self.engram_dim), device=target_device, dtype=out_dtype)

        ov_dev = self._overlay_indices.device
        flat_idx = indices.detach().reshape(-1).to(device=ov_dev, dtype=torch.int64)
        pos = torch.searchsorted(self._overlay_indices, flat_idx)
        clamped = pos.clamp_max(self._overlay_indices.numel() - 1)
        hit = self._overlay_indices[clamped] == flat_idx
        gathered = self._overlay_values[clamped]
        masked = torch.where(hit.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return masked.view(*indices.shape, self.engram_dim).to(
            device=target_device, dtype=out_dtype, non_blocking=(target_device.type == "cuda")
        )

    def retrieve_embeddings(
        self,
        input_ids: torch.Tensor,
        *,
        out_dtype: torch.dtype,
        target_device: torch.device | None = None,
        prev_input_ids: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Gathers and aggregates N-gram rows into `(B, T, engram_dim)`. Transparently supports both on-device GPU
        tables and offloaded CPU-pinned tables (`memory_table.weight.device != input_ids.device`), as well as
        optional zero-VRAM Host-RAM `EngramEdit` overlays (`T_eff = T_0 + Delta`).
        """
        tbl_dev = self.memory_table.weight.device
        out_dev = input_ids.device if target_device is None else target_device
        ids_lookup = input_ids if input_ids.device == tbl_dev else input_ids.to(device=tbl_dev)
        prev_lookup = (
            None
            if prev_input_ids is None
            else (prev_input_ids if prev_input_ids.device == tbl_dev else prev_input_ids.to(device=tbl_dev))
        )

        sp_lookup = (
            None
            if start_positions is None
            else (start_positions if start_positions.device == tbl_dev else start_positions.to(device=tbl_dev))
        )
        indices, valid_m = self.compute_indices_and_valid(
            ids_lookup, prev_input_ids=prev_lookup, start_positions=sp_lookup
        )
        has_ov = self.has_overlay()
        if valid_m is not None:
            safe_indices = torch.where(valid_m, indices, torch.zeros_like(indices))
            mem_vecs = self.memory_table(safe_indices)
            if has_ov:
                ov_vecs = self.lookup_overlay(safe_indices, out_dtype=mem_vecs.dtype, target_device=mem_vecs.device)
                if ov_vecs is not None:
                    mem_vecs = mem_vecs + ov_vecs
            if self.v2_init:
                masked_f = mem_vecs.float() * valid_m.unsqueeze(-1).to(dtype=torch.float32)
                retrieved = (masked_f.sum(dim=2) * self.agg_scale).to(dtype=out_dtype)
            else:
                retrieved = (mem_vecs * valid_m.unsqueeze(-1).to(dtype=mem_vecs.dtype)).mean(dim=2).to(dtype=out_dtype)
        else:
            mem_vecs = self.memory_table(indices)
            if has_ov:
                ov_vecs = self.lookup_overlay(indices, out_dtype=mem_vecs.dtype, target_device=mem_vecs.device)
                if ov_vecs is not None:
                    mem_vecs = mem_vecs + ov_vecs
            if self.v2_init:
                retrieved = (mem_vecs.float().sum(dim=2) * self.agg_scale).to(dtype=out_dtype)
            else:
                retrieved = mem_vecs.mean(dim=2).to(dtype=out_dtype)

        if retrieved.device != out_dev:
            retrieved = retrieved.to(device=out_dev, dtype=out_dtype, non_blocking=True)
        return retrieved

    def forward_with_retrieved(
        self,
        x: torch.Tensor,
        retrieved: torch.Tensor,
        *,
        collect_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        h_n = _fused_rms_norm(self.h_norm, x)
        ret_cast = retrieved.to(dtype=x.dtype)
        if self.v2_init:
            assert self.gate_proj_v2 is not None
            gate = 2.0 * torch.sigmoid(self.gate_proj_v2(h_n))
            gated_mem = (gate * ret_cast.to(dtype=gate.dtype)).to(dtype=x.dtype)
            delta = self.out_proj(gated_mem).to(dtype=x.dtype)
        else:
            assert self.m_norm is not None and self.gate_proj is not None
            m_n = _fused_rms_norm(self.m_norm, ret_cast)
            gate = torch.sigmoid(self.gate_proj(torch.cat((h_n, m_n), dim=-1)))
            gated_mem = (gate * m_n.to(dtype=gate.dtype)).to(dtype=x.dtype)
            delta = self.out_proj(gated_mem).to(dtype=x.dtype)

        stats: dict[str, float] = {}
        if collect_stats and not torch.compiler.is_compiling():
            stats["engram_gate_mean"] = float(gate.detach().float().mean().item())
            stats["engram_out_rms"] = float(delta.detach().float().pow(2).mean().sqrt().item())

        return x + delta, stats

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        prev_input_ids: torch.Tensor | None = None,
        start_positions: torch.Tensor | None = None,
        precomputed_retrieved: torch.Tensor | None = None,
        collect_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if precomputed_retrieved is not None:
            retrieved = precomputed_retrieved
        else:
            retrieved = self.retrieve_embeddings(
                input_ids,
                out_dtype=x.dtype,
                target_device=x.device,
                prev_input_ids=prev_input_ids,
                start_positions=start_positions,
            )
        return self.forward_with_retrieved(x, retrieved, collect_stats=collect_stats)
