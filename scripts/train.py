from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict
import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import (  # noqa: E402
    DiffLoopConfig,
    DiffLoopLM,
    HybridMuonAdamW,
    PerLoopMoERouter,
    RotaryEmbedding,
    SharedExpertTiedMoEFFN,
    chunked_linear_ce,
    count_parameters,
    estimate_diff_loop_flops,
)


class SingleTokenMemmapDataset:
    """Thread-safe / single-file memmap token sampler compatible with PinnedBatchPrefetcher."""

    def __init__(self, tokens: np.ndarray | np.memmap, context_length: int) -> None:
        self.tokens = tokens
        self.max_start = len(tokens) - context_length - 1
        if self.max_start <= 0:
            raise ValueError(f"Token slice length ({len(tokens)}) is too small for context_length={context_length}")

    def sample_rows(
        self,
        chunk_len: int,
        batch_size: int,
        rng: np.random.Generator,
        out_buf: np.ndarray | None = None,
    ) -> np.ndarray:
        max_st = len(self.tokens) - chunk_len
        if max_st <= 0:
            raise ValueError(f"Token slice length ({len(self.tokens)}) < chunk_len={chunk_len}")
        starts = rng.integers(0, max_st, size=batch_size)
        if out_buf is not None:
            for b_i, s in enumerate(starts):
                s_i = int(s)
                out_buf[b_i] = self.tokens[s_i : s_i + chunk_len]
            return out_buf
        return np.stack([np.asarray(self.tokens[int(s) : int(s) + chunk_len], dtype=np.int64) for s in starts])


class StreamingShardDataset:
    """
    Dynamic `.uint16.bin` multi-shard reader for `prepare_2b_stream_shards.py`.
    Discovers new atomically-renamed shards on the fly while training is running and keeps an LRU
    memmap cache so all DDP ranks sample disjoint `(shard, offset)` windows with zero IPC locks.
    """

    def __init__(
        self,
        shards_dir: str | Path,
        min_chunk_len: int,
        *,
        wait_timeout_sec: float = 600.0,
        is_rank0: bool = True,
        max_open_handles: int = 16,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.min_chunk_len = int(min_chunk_len)
        self.wait_timeout_sec = float(wait_timeout_sec)
        self.is_rank0 = bool(is_rank0)
        self.max_open_handles = max(2, int(max_open_handles))
        self._handles: OrderedDict[Path, np.memmap] = OrderedDict()
        self._shard_entries: list[tuple[Path, int]] = []
        self._sample_calls = 0
        self.refresh(wait_if_empty=True)

    @staticmethod
    def _close_memmap(mm: np.memmap | None) -> None:
        if mm is None:
            return
        m_obj = getattr(mm, "_mmap", None)
        if m_obj is not None:
            try:
                m_obj.close()
            except Exception:
                pass

    def close(self) -> None:
        for mm in self._handles.values():
            self._close_memmap(mm)
        self._handles.clear()

    def refresh(self, *, wait_if_empty: bool = False) -> list[tuple[Path, int]]:
        t0 = time.time()
        last_log = -30.0
        while True:
            entries: list[tuple[Path, int]] = []
            if self.shards_dir.exists():
                for p in sorted(self.shards_dir.glob("shard_*.uint16.bin")):
                    try:
                        n_toks = os.path.getsize(p) // 2
                    except OSError:
                        continue
                    if n_toks > self.min_chunk_len + 1:
                        entries.append((p, n_toks))
            if entries or not wait_if_empty:
                active_set = {p for p, _ in entries}
                for stale_p in [k for k in self._handles if (k not in active_set) or (not k.exists())]:
                    self._close_memmap(self._handles.pop(stale_p, None))
                self._shard_entries = entries
                return entries
            elapsed = time.time() - t0
            if elapsed >= self.wait_timeout_sec:
                raise FileNotFoundError(
                    f"No valid shard_*.uint16.bin (> {self.min_chunk_len} tokens) found in {self.shards_dir} "
                    f"after {self.wait_timeout_sec:.1f}s"
                )
            if self.is_rank0 and (elapsed - last_log) >= 15.0:
                print(
                    json.dumps(
                        {"event": "waiting_for_shards", "shards_dir": str(self.shards_dir), "elapsed_sec": round(elapsed, 1)},
                        sort_keys=True,
                    ),
                    flush=True,
                )
                last_log = elapsed
            time.sleep(1.0)

    def _get_memmap(self, path: Path) -> np.memmap:
        mm = self._handles.get(path)
        if mm is not None:
            self._handles.move_to_end(path)
            return mm
        mm = np.memmap(path, dtype=np.uint16, mode="r")
        self._handles[path] = mm
        while len(self._handles) > self.max_open_handles:
            _, evicted_mm = self._handles.popitem(last=False)
            self._close_memmap(evicted_mm)
        return mm

    def total_tokens_available(self) -> int:
        return sum(n for _, n in self._shard_entries)

    def sample_rows(
        self,
        chunk_len: int,
        batch_size: int,
        rng: np.random.Generator,
        out_buf: np.ndarray | None = None,
    ) -> np.ndarray:
        self._sample_calls += 1
        if self._sample_calls % 32 == 0 or not self._shard_entries:
            self.refresh(wait_if_empty=False)

        dst = out_buf if out_buf is not None else np.empty((batch_size, chunk_len), dtype=np.int64)
        for b_i in range(batch_size):
            loaded = False
            for _attempt in range(8):
                if not self._shard_entries:
                    self.refresh(wait_if_empty=True)
                valid = [(p, n) for (p, n) in self._shard_entries if n > chunk_len]
                if not valid:
                    self.refresh(wait_if_empty=True)
                    valid = [(p, n) for (p, n) in self._shard_entries if n > chunk_len]
                if not valid:
                    raise RuntimeError(f"No shard in {self.shards_dir} has > {chunk_len} tokens")
                weights = np.asarray([max(0, n - chunk_len) for _, n in valid], dtype=np.float64)
                w_sum = float(weights.sum())
                if w_sum <= 0.0:
                    s_idx = int(rng.integers(0, len(valid)))
                else:
                    s_idx = int(rng.choice(len(valid), p=(weights / w_sum)))
                p, n_toks = valid[s_idx]
                start = int(rng.integers(0, n_toks - chunk_len))
                try:
                    mm = self._get_memmap(p)
                    dst[b_i] = mm[start : start + chunk_len]
                    loaded = True
                    break
                except (FileNotFoundError, OSError, ValueError):
                    self._close_memmap(self._handles.pop(p, None))
                    self.refresh(wait_if_empty=False)
            if not loaded:
                raise RuntimeError(f"Failed to sample chunk_len={chunk_len} from shards in {self.shards_dir}")
        return dst


class PinnedBatchPrefetcher:
    """
    Zero-stall double-buffered pinned-memory batch prefetcher for `.uint16.bin` memmaps & shard streams.
    Stages CPU slices into pre-allocated `pin_memory=True` int64 buffers and launches async
    `non_blocking=True` H2D copies onto a dedicated CUDA copy stream so batch sampling overlaps GPU compute.
    """

    def __init__(
        self,
        tokens: np.ndarray | np.memmap | SingleTokenMemmapDataset | StreamingShardDataset,
        context_length: int,
        batch_size: int,
        rng: np.random.Generator,
        device: str,
    ) -> None:
        if isinstance(tokens, (SingleTokenMemmapDataset, StreamingShardDataset)):
            self.source: SingleTokenMemmapDataset | StreamingShardDataset = tokens
        else:
            self.source = SingleTokenMemmapDataset(tokens, context_length)
        self.context_length = context_length
        self.batch_size = batch_size
        self.rng = rng
        self.device = device
        self.is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        if self.is_cuda:
            self.cpu_bufs = [
                torch.empty((batch_size, context_length + 1), dtype=torch.int64, pin_memory=True),
                torch.empty((batch_size, context_length + 1), dtype=torch.int64, pin_memory=True),
            ]
            self.copy_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
        else:
            self.cpu_bufs = []
            self.copy_stream = None
        self._slot = 0
        self._staged: torch.Tensor | None = None
        self._staged_key: tuple[int, int] | None = None

    def _stage_one(self, rng: np.random.Generator | None = None) -> torch.Tensor:
        use_rng = self.rng if rng is None else rng
        c_len = self.context_length + 1
        if not self.is_cuda:
            rows = self.source.sample_rows(c_len, self.batch_size, use_rng)
            return torch.from_numpy(rows).to(device=self.device)

        buf = self.cpu_bufs[self._slot]
        self._slot ^= 1
        np_view = buf.numpy()
        self.source.sample_rows(c_len, self.batch_size, use_rng, out_buf=np_view)
        assert self.copy_stream is not None
        with torch.cuda.stream(self.copy_stream):
            gpu_batch = buf.to(device=self.device, non_blocking=True)
        return gpu_batch

    def prefetch(self, rng: np.random.Generator | None = None, key: tuple[int, int] | None = None) -> None:
        if self.is_cuda and self._staged is None:
            self._staged = self._stage_one(rng=rng)
            self._staged_key = key

    def next_raw_chunk(
        self,
        rng: np.random.Generator | None = None,
        key: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        if not self.is_cuda:
            return self._stage_one(rng=rng)

        if self._staged is not None and (key is None or self._staged_key == key):
            cur = self._staged
        else:
            self._staged = self._stage_one(rng=rng)
            cur = self._staged
        assert self.copy_stream is not None
        torch.cuda.current_stream().wait_stream(self.copy_stream)
        cur.record_stream(torch.cuda.current_stream())
        self._staged = None
        self._staged_key = None
        return cur

    def next_batch(
        self,
        rng: np.random.Generator | None = None,
        key: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cur = self.next_raw_chunk(rng=rng, key=key)
        return cur[:, :-1], cur[:, 1:]


def sample_batch(
    tokens: np.ndarray | np.memmap,
    context_length: int,
    batch_size: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - context_length - 1
    if max_start <= 0:
        raise ValueError(f"Token slice length ({len(tokens)}) is too small for context_length={context_length}")
    starts = rng.integers(0, max_start, size=batch_size)
    rows = np.stack([np.asarray(tokens[s : s + context_length + 1], dtype=np.int64) for s in starts])
    batch = torch.from_numpy(rows).to(device=device, non_blocking=True)
    return batch[:, :-1], batch[:, 1:]


def lr_schedule_multiplier(
    step: int,
    max_steps: int,
    schedule: str,
    warmup_steps: int,
    cooldown_frac: float,
    min_lr_ratio: float,
    glide_min_mult: float = 0.35,
) -> float:
    if schedule == "constant":
        if warmup_steps > 0 and step <= warmup_steps:
            return step / float(warmup_steps)
        return 1.0

    if warmup_steps > 0 and step <= warmup_steps:
        return step / float(warmup_steps)

    if schedule == "wsd":
        cooldown_steps = max(1, int(round(max_steps * cooldown_frac)))
        decay_start = max(warmup_steps, max_steps - cooldown_steps)
        if step <= decay_start:
            return 1.0
        progress = min(1.0, max(0.0, (step - decay_start) / float(max(1, max_steps - decay_start))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    if schedule == "glide_wsd":
        cooldown_steps = max(1, int(round(max_steps * cooldown_frac)))
        decay_start = max(warmup_steps, max_steps - cooldown_steps)
        eff_glide = float(glide_min_mult)
        if step <= decay_start:
            if decay_start <= warmup_steps:
                return eff_glide
            g_prog = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, decay_start - warmup_steps))))
            cosine_g = 0.5 * (1.0 + math.cos(math.pi * g_prog))
            return eff_glide + (1.0 - eff_glide) * cosine_g
        c_prog = min(1.0, max(0.0, (step - decay_start) / float(max(1, max_steps - decay_start))))
        cosine_c = 0.5 * (1.0 + math.cos(math.pi * c_prog))
        return min_lr_ratio + (eff_glide - min_lr_ratio) * cosine_c

    if schedule == "linear":
        progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * max(0.0, 1.0 - progress)

    if schedule == "cosine":
        progress = (step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    raise ValueError(f"Unknown schedule: {schedule}")


@torch.no_grad()
def evaluate_slice(
    model: DiffLoopLM,
    tokens: np.ndarray | np.memmap,
    context_length: int,
    batch_size: int,
    eval_batches: int,
    seed: int,
    device: str,
    use_bf16_amp: bool = True,
    active_loops: int | None = None,
) -> float:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    amp_enabled = use_bf16_amp and device.startswith("cuda")
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    try:
        for _ in range(eval_batches):
            inp, tgt = sample_batch(tokens, context_length, batch_size, rng, device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                feat = model.forward_features(inp, active_loops=active_loops)
                loss = chunked_linear_ce(
                    feat,
                    model.lm_head.weight,
                    tgt,
                    chunk_size=model.config.ce_chunk_tokens,
                    cce_filter_eps=model.config.cce_filter_eps,
                )
            losses.append(float(loss.item()))
    finally:
        if was_training:
            model.train()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return float(np.mean(losses))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train DiffLoopLM on uint16 token cache or streaming shards (1xGPU & 8xH100 DDP).")
    p.add_argument("--token-bin", default="", help="Path to single .uint16.bin token cache (or use --data-shards-dir)")
    p.add_argument("--data-shards-dir", default="", help="Directory of dynamic shard_*.uint16.bin files (+ val_*.uint16.bin)")
    p.add_argument("--shard-wait-sec", type=float, default=600.0, help="Wait timeout for initial shard_0000.uint16.bin")
    p.add_argument("--output-dir", required=True, help="Directory for logs and checkpoints")
    p.add_argument("--preset", default="", choices=["", "diffloop_v2_moe_2b"], help="Architecture preset (overridden by explicit flags)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--master-dtype", default="fp32", choices=["fp32", "mixed_bf16", "bf16"], help="Master parameter storage precision")
    p.add_argument("--dist-backend", default="auto", choices=["auto", "nccl", "gloo"])
    p.add_argument("--dist-shard-muon", dest="dist_shard_muon", action="store_true", default=True)
    p.add_argument("--no-dist-shard-muon", dest="dist_shard_muon", action="store_false")
    p.add_argument("--init-from-checkpoint", default="", help="Warm-initialize model weights from Stage-1/prior checkpoint")

    # Architecture knobs
    p.add_argument("--vocab-size", type=int, default=32_000)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--n-kv-heads", type=int, default=3)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--begin-layers", type=int, default=2)
    p.add_argument("--middle-layers", type=int, default=4)
    p.add_argument("--num-loops", type=int, default=2)
    p.add_argument("--end-layers", type=int, default=2)
    p.add_argument("--checkpoint-loops", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true", help="Alias for --checkpoint-loops (saves VRAM on 32k sequences)")

    p.add_argument(
        "--attn-mode",
        default="asym_diff",
        choices=["gqa", "asym_diff", "sym_diff_v2", "screening", "diff_screening"],
    )
    p.add_argument("--no-qk-norm", action="store_true")
    p.add_argument("--rope-theta", type=float, default=None, help="RoPE base theta (defaults to 10000 for base configs or preset value)")
    p.add_argument("--use-ssmax", action="store_true")
    p.add_argument("--use-fox", action="store_true")
    p.add_argument("--fox-long-horizon-heads", type=int, default=0, help="+2.5 forget bias boost on N signal heads per block for 32k context")
    p.add_argument("--no-attn-subnorm", action="store_true")
    p.add_argument("--attn-subnorm-eps", type=float, default=0.0)
    p.add_argument(
        "--attn-output-gate",
        default="none",
        choices=["none", "headwise_sigmoid", "elem_sigmoid"],
    )
    p.add_argument("--use-canon-conv", action="store_true")
    p.add_argument("--canon-scope", default="all", choices=["all", "stem_only"])
    p.add_argument("--canon-impl", default="conv1d", choices=["conv1d", "shift_add"])
    p.add_argument("--kv-mode", default="standard", choices=["standard", "tala", "tala_mla", "memory_attn"])
    p.add_argument("--tala-base-dim", type=int, default=256)
    p.add_argument("--tala-stage-dim", type=int, default=64)
    p.add_argument("--tala-rope-dim", type=int, default=16)
    p.add_argument("--tala-mla-weight-norm", action="store_true")
    p.add_argument("--multi-exit-residuals", action="store_true")
    p.add_argument("--train-loop-choices", default="", help="Comma-separated loop counts sampled during training, e.g. '1,2,3'")
    p.add_argument("--train-loop-probs", default="", help="Comma-separated probabilities for --train-loop-choices, e.g. '0.25,0.50,0.25'")
    p.add_argument(
        "--loop-mixer-mode",
        default="full_attn",
        choices=["full_attn", "latent_gmu", "interleaved_diff_lgmu"],
    )
    p.add_argument("--latent-gmu-dim", type=int, default=320)
    p.add_argument("--diff-lgmu-lambda-init", type=float, default=0.3)

    p.add_argument(
        "--residual-mode",
        default="diff_attn_res",
        choices=[
            "standard",
            "attn_res",
            "diff_attn_res",
            "rd_cum_diff_mhar",
            "kimi_mhar",
            "diff_mhar_v2",
            "rd_dyn_diff_mhar",
        ],
    )
    p.add_argument("--diff-res-lambda-max", type=float, default=0.5)
    p.add_argument("--diff-res-lambda-init", type=float, default=0.15)
    p.add_argument("--mhar-groups", type=int, default=6)
    p.add_argument("--lr-key-div", type=int, default=4)
    p.add_argument("--dyn-query-rank", type=int, default=64)

    p.add_argument("--mlp-ratio", type=float, default=8.0 / 3.0)
    p.add_argument("--mlp-hidden-dim", type=int, default=0)
    p.add_argument("--mlp-activation", default="swiglu", choices=["swiglu", "relu2"])
    p.add_argument("--ffn-use-subnorm", action="store_true")
    p.add_argument("--middle-ffn-mode", default="dense", choices=["dense", "moe"])
    p.add_argument("--moe-activation", default="", choices=["", "swiglu", "relu2"])
    p.add_argument("--moe-use-subnorm", action="store_true")
    p.add_argument("--moe-num-experts", type=int, default=8)
    p.add_argument("--moe-top-k", type=int, default=2)
    p.add_argument("--moe-latent-dim", type=int, default=0)
    p.add_argument("--moe-expert-hidden-dim", type=int, default=0)
    p.add_argument("--moe-use-shared-expert", action="store_true")
    p.add_argument("--moe-shared-hidden-dim", type=int, default=0)
    p.add_argument("--moe-middle-only", action="store_true")
    p.add_argument("--moe-shared-ffn-dim", type=int, default=0)
    p.add_argument("--moe-expert-ffn-dim", type=int, default=0)
    p.add_argument("--moe-router-z-loss", type=float, default=1e-4)
    p.add_argument("--moe-bias-update-rate", type=float, default=-1.0)
    p.add_argument("--moe-share-slot0-during-warmup", action="store_true")

    p.add_argument("--use-engram", action="store_true")
    p.add_argument("--engram-scope", default="all_stem", choices=["first_stem", "second_stem", "all_stem"])
    p.add_argument("--engram-table-size", type=int, default=131_072)
    p.add_argument("--engram-dim", type=int, default=256)
    p.add_argument("--engram-num-hashes", type=int, default=2)
    p.add_argument("--engram-orders", default="2,3", help="Comma-separated causal N-gram orders, e.g. '2,3'")
    p.add_argument("--engram-v2-init", action="store_true", help="Zero-init table + non-zero out_proj + 1/sqrt(M) sum + context-only gate")
    p.add_argument("--engram-lr-mult", type=float, default=1.0, help="LR multiplier on adamw_lr for sparse Engram memory_table (wd=0, betas=(0.9,0.99))")

    p.add_argument("--use-recurloop-bridge", action="store_true")
    p.add_argument("--recurloop-decay-init", type=float, default=0.90)
    p.add_argument("--recurloop-fb-scale-init", type=float, default=0.05)
    p.add_argument("--use-xtoken-bridge", action="store_true")
    p.add_argument("--xtoken-bridge-rank", type=int, default=256)
    p.add_argument("--use-loop-mtp", action="store_true")
    p.add_argument("--mtp-mode", default="none", choices=["none", "hard", "soft"])
    p.add_argument("--loop-mtp-weight", type=float, default=0.15)
    p.add_argument("--use-hard-doc-mask", action="store_true")
    p.add_argument("--use-eos-doc-reset", action="store_true")
    p.add_argument("--eos-token-id", type=int, default=2)
    p.add_argument("--use-chunked-ce", action="store_true")
    p.add_argument("--ce-chunk-tokens", type=int, default=1024)
    p.add_argument(
        "--cce-filter-eps",
        type=float,
        default=0.0,
        help="Cut Cross-Entropy backward tile probability threshold eps (default 0.0 exact; >0 enables sparse filtering)",
    )
    p.add_argument("--decouple-out-scale", action="store_true")
    p.add_argument("--use-canon-qk", action="store_true", help="Address-Scoped <EOS>-masked 3-tap causal Canon-QK (V & residual stream unmixed)")
    p.add_argument("--use-loop-shared-mla", action="store_true", help="Loop-Shared Delta-MLA KV: loops r>=1 reuse Loop 0 (stage_kv, k_pe, cum_c) via per-slot W_uk/W_uv")
    p.add_argument("--use-row-fox-temp", action="store_true", help="Fable-Corrected Query-Row FoX decay temperature alpha_{i,h}^{(r)} in (0.30, 1.0)")
    p.add_argument("--varloop-distill", action="store_true")
    p.add_argument("--varloop-r1-kl-weight", type=float, default=0.15)
    p.add_argument("--varloop-r2-ce-weight", type=float, default=0.25)
    p.add_argument("--varloop-r2-kl-weight", type=float, default=0.25)
    p.add_argument("--late-varloop-curriculum", action="store_true")
    p.add_argument("--late-varloop-stage2-start", type=int, default=0, help="1-based step to warm-clone slot 1->2 and enter Stage 2 (0 = auto 75%% + 1)")
    p.add_argument("--late-varloop-stage2-mtp-weight", type=float, default=0.10)
    p.add_argument("--late-varloop-r3-ce-weight", type=float, default=0.45)
    p.add_argument("--late-varloop-r2-ce-weight", type=float, default=0.45)
    p.add_argument("--late-varloop-r1-ce-weight", type=float, default=0.10)
    p.add_argument("--late-varloop-r2-kl-weight", type=float, default=0.02)
    p.add_argument("--late-varloop-r1-kl-weight", type=float, default=0.02)
    p.add_argument(
        "--varloop-hybrid-prob",
        type=float,
        default=0.0,
        help=">0 enables 80/20 Hybrid Variable-Loop training: (1-p) stochastic single-exit R in {1,2,3} + p 3-exit aligned KL+CE",
    )
    p.add_argument(
        "--varloop-hybrid-loop-probs",
        default="0.15,0.50,0.35",
        help="Sampling probabilities for R={1,2,3} on stochastic single-exit steps in hybrid varloop mode",
    )
    p.add_argument(
        "--varloop-detached-r1",
        action="store_true",
        help="Arena B zero-pollution variable-loop: (1-p) R=2 + 0.20*CE_R1(detached) + SoftMTP; p R=3+R2+KL + 0.15*CE_R1(detached) + SoftMTP",
    )
    p.add_argument(
        "--varloop-detached-r3-prob",
        type=float,
        default=0.35,
        help="Fraction of post-warmup optimizer steps running full R=3+R=2+KL+detached-R1 pass when --varloop-detached-r1 is active",
    )
    p.add_argument(
        "--varloop-r1-every",
        type=int,
        default=1,
        help="Execute detached R=1 tail & CE every K optimizer steps (and during final cooldown); 1 = every step, recommended fast = 4",
    )
    p.add_argument(
        "--varloop-warm-clone-r3-step",
        type=int,
        default=0,
        help="1-based step (e.g. 300 = warmup_steps) to warm-clone slot 1->2 (including xtoken_bridge & R=3 readout) in --varloop-detached-r1 mode",
    )
    p.add_argument(
        "--varloop-warm-clone-all-step",
        type=int,
        default=0,
        help="1-based step to call warm_clone_loop0_to_all() (cloning slot-0 & Middle MoE routers to all slots)",
    )
    p.add_argument(
        "--tst-sandwich",
        action="store_true",
        help="Enables 3-stage TST v2 sandwich (0..10%% s=1 -> 10..35%% TST v2 [s=2, gamma=0.65] -> 35..100%% s=1)",
    )
    p.add_argument(
        "--tst-bag-size",
        type=int,
        default=1,
        help="Token Superposition Training (TST, arXiv:2605.06546) bag size s (1 = disabled; e.g. 2, 3, 4)",
    )
    p.add_argument(
        "--tst-frac",
        type=float,
        default=0.0,
        help="Fraction of max_steps to run TST Stage B before switching to s=1 recovery (e.g. 0.25)",
    )
    p.add_argument(
        "--tst-decay",
        type=float,
        default=0.65,
        help="TST v2 causal-frontier decay gamma in [0, 1] (input L2-norm w_k~gamma^(s-1-k), output L1-norm u_k~gamma^k)",
    )
    p.add_argument(
        "--tst-start-step",
        type=int,
        default=-1,
        help="Last Stage-A s=1 warmup step before TST Stage B begins (-1 = auto warmup_steps; 0 = start at step 1)",
    )

    # Optimizer & schedule
    p.add_argument("--optimizer", default="muonh", choices=["muonh", "muonh_v2", "muonh_true", "muon", "mona", "adamw"])
    p.add_argument("--sym-compat-optim", action="store_true")
    p.add_argument("--turbo-muon", action="store_true")
    p.add_argument("--cautious-wd", action="store_true")
    p.add_argument("--muon-split-concat", action="store_true")
    p.add_argument("--mona-alpha", type=float, default=0.2)
    p.add_argument("--muon-lr", type=float, default=0.012)
    p.add_argument("--muon-hyperball-lr", type=float, default=0.0, help="Calibrated spherical tangent step eta_sphere for muonh_true (0 = auto 0.0039)")
    p.add_argument("--muon-wd", type=float, default=0.01)
    p.add_argument("--adamw-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--schedule", default="cosine", choices=["cosine", "linear", "wsd", "glide_wsd", "constant"])
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--cooldown-frac", type=float, default=0.18)
    p.add_argument("--wsd-decay-frac", type=float, default=-1.0, help="Override WSD final decay fraction (default uses --cooldown-frac = 0.18)")
    p.add_argument("--glide-min-mult", type=float, default=0.35, help="Stage-1 cosine glide end LR multiplier before final cooldown in glide_wsd")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)

    # Training & evaluation protocol
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=12_208)
    p.add_argument(
        "--target-wall-hours",
        type=float,
        default=0.0,
        help="Optional target wall-clock hours; calibrates max_steps after --calibrate-end-step",
    )
    p.add_argument("--calibrate-start-step", type=int, default=25)
    p.add_argument("--calibrate-end-step", type=int, default=60)
    p.add_argument("--recalibrate-start-step", type=int, default=315)
    p.add_argument("--recalibrate-end-step", type=int, default=360)
    p.add_argument("--calibrate-min-steps", type=int, default=400)
    p.add_argument("--calibrate-max-steps", type=int, default=200_000)
    p.add_argument(
        "--tst-speed-ratio",
        type=float,
        default=0.85,
        help="Relative wall-time per step of TST steps vs s=1 steps when calibrating --target-wall-hours",
    )
    p.add_argument("--val-token-bin", default="", help="Optional separate disjoint validation .uint16.bin file")
    p.add_argument("--val-bytes-per-token", type=float, default=0.0, help="Optional UTF-8 bytes/token of val set to log val_holdout_bpb")
    p.add_argument(
        "--val-holdout-tokens",
        type=int,
        default=2_000_000,
        help="Tail tokens strictly excluded from training to prevent Engram/MoE memorization leakage (0 = legacy full-pool)",
    )
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-context-length", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-seed", type=int, default=20260629)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--resume-auto", action="store_true", help="Automatically resume from ckpt-latest.pt if present")
    p.add_argument("--compile-model", dest="compile_model", action="store_true", default=None, help="Compile Transformer/DiffLoop blocks with torch.compile (default ON for CUDA)")
    p.add_argument("--no-compile-model", dest="compile_model", action="store_false", help="Disable block-level torch.compile")
    p.add_argument("--torch-compile", default="none", choices=["none", "blocks", "model"])
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def _sync_model_from_rank0(model: torch.nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    with torch.no_grad():
        seen: set[int] = set()
        for p in model.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            if id(b) in seen:
                continue
            seen.add(id(b))
            if b.is_floating_point() or b.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool):
                dist.broadcast(b.data, src=0)


def _all_reduce_coalesced_grads(
    model: torch.nn.Module,
    world_size: int,
    bucket_bytes: int = 256 * 1024 * 1024,
) -> None:
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    backend = dist.get_backend()
    use_avg = backend == "nccl"
    op = dist.ReduceOp.AVG if use_avg else dist.ReduceOp.SUM

    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    engram_cast_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen: set[int] = set()
    for p in model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        if getattr(p, "_is_engram_table", False) and p.grad.dtype != torch.bfloat16:
            g_bf16 = p.grad.to(dtype=torch.bfloat16)
            engram_cast_pairs.append((p.grad, g_bf16))
            by_dtype.setdefault(torch.bfloat16, []).append(g_bf16)
        else:
            by_dtype.setdefault(p.grad.dtype, []).append(p.grad)

    def _flush(buf: list[torch.Tensor]) -> None:
        if not buf:
            return
        if len(buf) == 1:
            dist.all_reduce(buf[0], op=op)
            if not use_avg:
                buf[0].div_(float(world_size))
            return
        flat = torch._utils._flatten_dense_tensors(buf)
        dist.all_reduce(flat, op=op)
        if not use_avg:
            flat.div_(float(world_size))
        for g_src, g_dst in zip(torch._utils._unflatten_dense_tensors(flat, buf), buf):
            g_dst.copy_(g_src)

    for grads in by_dtype.values():
        bucket: list[torch.Tensor] = []
        cur_bytes = 0
        for g in grads:
            g_b = g.numel() * g.element_size()
            if bucket and (cur_bytes + g_b) > bucket_bytes:
                _flush(bucket)
                bucket.clear()
                cur_bytes = 0
            if g_b > bucket_bytes:
                dist.all_reduce(g, op=op)
                if not use_avg:
                    g.div_(float(world_size))
            else:
                bucket.append(g)
                cur_bytes += g_b
        _flush(bucket)
    for orig_g, red_bf16 in engram_cast_pairs:
        orig_g.copy_(red_bf16.to(dtype=orig_g.dtype))


def _apply_master_dtype(model: DiffLoopLM, device: str, master_dtype: str) -> None:
    if master_dtype == "fp32" or not device.startswith("cuda"):
        model.to(device=device, dtype=torch.float32)
        return
    keep_fp32_markers = (
        "norm",
        "router",
        "lambda",
        "forget",
        "bias",
        "scale",
        "xtoken",
        "recurloop",
        "loop_embedding",
        "engram.gate_proj",
        "canon",
    )
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if master_dtype == "bf16":
            want_bf16 = True
        else:
            want_bf16 = (
                bool(getattr(param, "_is_engram_table", False))
                or ("token_embedding" in name)
                or ("lm_head" in name)
                or (param.ndim >= 2 and param.numel() >= 1_000_000 and not any(m in name for m in keep_fp32_markers))
            )
        target_dt = torch.bfloat16 if want_bf16 else torch.float32
        if param.dtype != target_dt:
            param.data = param.data.to(dtype=target_dt)
    dev_obj = torch.device(device)
    model.to(device=dev_obj)
    for mod in model.modules():
        if isinstance(mod, RotaryEmbedding):
            if mod.inv_freq.dtype != torch.float32 or mod.inv_freq.device != dev_obj:
                mod.inv_freq.data = mod.inv_freq.data.to(device=dev_obj, dtype=torch.float32)
            mod._build_cache(max(mod._seq_len_cached, 128), dev_obj)
        if hasattr(mod, "router_bias") and isinstance(mod.router_bias, torch.Tensor):
            mod.router_bias.data = mod.router_bias.data.to(device=dev_obj, dtype=torch.float32)


def _resolve_model_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> DiffLoopConfig:
    if not args.preset:
        return DiffLoopConfig(
            vocab_size=args.vocab_size,
            dim=args.dim,
            n_heads=args.n_heads,
            n_kv_heads=args.n_kv_heads,
            head_dim=args.head_dim,
            context_length=args.context_length,
            begin_layers=args.begin_layers,
            middle_layers=args.middle_layers,
            num_loops=args.num_loops,
            end_layers=args.end_layers,
            checkpoint_loops=bool(args.checkpoint_loops or args.grad_checkpoint),
            attn_mode=args.attn_mode,
            use_qk_norm=not args.no_qk_norm,
            rope_theta=(10_000.0 if args.rope_theta is None else float(args.rope_theta)),
            use_ssmax=args.use_ssmax,
            use_fox=args.use_fox,
            fox_long_horizon_heads=args.fox_long_horizon_heads,
            use_attn_subnorm=not args.no_attn_subnorm,
            attn_subnorm_eps=args.attn_subnorm_eps,
            attn_output_gate=args.attn_output_gate,
            use_canon_conv=args.use_canon_conv,
            canon_scope=args.canon_scope,
            canon_impl=args.canon_impl,
            kv_mode=args.kv_mode,
            tala_base_dim=args.tala_base_dim,
            tala_stage_dim=args.tala_stage_dim,
            tala_rope_dim=args.tala_rope_dim,
            tala_mla_weight_norm=args.tala_mla_weight_norm,
            multi_exit_residuals=args.multi_exit_residuals,
            loop_mixer_mode=args.loop_mixer_mode,
            latent_gmu_dim=args.latent_gmu_dim,
            diff_lgmu_lambda_init=args.diff_lgmu_lambda_init,
            residual_mode=args.residual_mode,
            diff_res_lambda_max=args.diff_res_lambda_max,
            diff_res_lambda_init=args.diff_res_lambda_init,
            mhar_groups=args.mhar_groups,
            lr_key_div=args.lr_key_div,
            dyn_query_rank=args.dyn_query_rank,
            mlp_ratio=args.mlp_ratio,
            mlp_hidden_dim_override=args.mlp_hidden_dim,
            mlp_activation=args.mlp_activation,
            ffn_use_subnorm=args.ffn_use_subnorm,
            middle_ffn_mode=args.middle_ffn_mode,
            moe_activation=args.moe_activation,
            moe_use_subnorm=args.moe_use_subnorm,
            moe_num_experts=args.moe_num_experts,
            moe_top_k=args.moe_top_k,
            moe_latent_dim=args.moe_latent_dim,
            moe_expert_hidden_dim=args.moe_expert_hidden_dim,
            moe_use_shared_expert=args.moe_use_shared_expert,
            moe_shared_hidden_dim=args.moe_shared_hidden_dim,
            moe_middle_only=args.moe_middle_only,
            moe_shared_ffn_dim=args.moe_shared_ffn_dim,
            moe_expert_ffn_dim=args.moe_expert_ffn_dim,
            moe_router_z_loss=args.moe_router_z_loss,
            moe_bias_update_rate=args.moe_bias_update_rate,
            moe_share_slot0_during_warmup=args.moe_share_slot0_during_warmup,
            use_engram=args.use_engram,
            engram_scope=args.engram_scope,
            engram_table_size=args.engram_table_size,
            engram_dim=args.engram_dim,
            engram_num_hashes=args.engram_num_hashes,
            engram_orders=tuple(int(x.strip()) for x in args.engram_orders.split(",") if x.strip()),
            engram_v2_init=args.engram_v2_init,
            use_recurloop_bridge=args.use_recurloop_bridge,
            recurloop_decay_init=args.recurloop_decay_init,
            recurloop_fb_scale_init=args.recurloop_fb_scale_init,
            use_xtoken_bridge=args.use_xtoken_bridge,
            xtoken_bridge_rank=args.xtoken_bridge_rank,
            use_loop_mtp=args.use_loop_mtp,
            mtp_mode=args.mtp_mode,
            loop_mtp_weight=args.loop_mtp_weight,
            use_hard_doc_mask=args.use_hard_doc_mask,
            use_eos_doc_reset=args.use_eos_doc_reset,
            eos_token_id=args.eos_token_id,
            use_chunked_ce=args.use_chunked_ce,
            ce_chunk_tokens=args.ce_chunk_tokens,
            cce_filter_eps=args.cce_filter_eps,
            decouple_out_scale=args.decouple_out_scale,
            use_canon_qk=args.use_canon_qk,
            use_loop_shared_mla=args.use_loop_shared_mla,
            use_row_fox_temp=args.use_row_fox_temp,
        )

    ov: dict[str, object] = {}
    simple_map = {
        "vocab_size": "vocab_size",
        "dim": "dim",
        "n_heads": "n_heads",
        "n_kv_heads": "n_kv_heads",
        "head_dim": "head_dim",
        "context_length": "context_length",
        "begin_layers": "begin_layers",
        "middle_layers": "middle_layers",
        "num_loops": "num_loops",
        "end_layers": "end_layers",
        "rope_theta": "rope_theta",
        "fox_long_horizon_heads": "fox_long_horizon_heads",
        "moe_num_experts": "moe_num_experts",
        "moe_top_k": "moe_top_k",
        "moe_shared_ffn_dim": "moe_shared_ffn_dim",
        "moe_expert_ffn_dim": "moe_expert_ffn_dim",
        "moe_router_z_loss": "moe_router_z_loss",
        "moe_bias_update_rate": "moe_bias_update_rate",
        "engram_table_size": "engram_table_size",
        "engram_dim": "engram_dim",
        "ce_chunk_tokens": "ce_chunk_tokens",
        "cce_filter_eps": "cce_filter_eps",
        "loop_mtp_weight": "loop_mtp_weight",
        "mtp_mode": "mtp_mode",
        "xtoken_bridge_rank": "xtoken_bridge_rank",
    }
    for arg_k, cfg_k in simple_map.items():
        val = getattr(args, arg_k)
        if val is not None and val != parser.get_default(arg_k):
            ov[cfg_k] = val
    if args.checkpoint_loops or args.grad_checkpoint:
        ov["checkpoint_loops"] = True
    return DiffLoopConfig.diffloop_v2_moe_2b(**ov)


def _compute_total_grad_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    seen: set[int] = set()
    for p in model.parameters():
        if p.grad is None or id(p) in seen:
            continue
        seen.add(id(p))
        g_norm = float(p.grad.detach().float().norm(2).item())
        total_sq += g_norm * g_norm
    return math.sqrt(total_sq)


def _collect_2b_telemetry(
    model: DiffLoopLM,
    sample_ids: torch.Tensor | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    res = model.residuals
    lam_logit = getattr(res, "lambda_logit", None)
    if isinstance(lam_logit, torch.Tensor):
        lam_max = float(getattr(res, "lambda_max", 0.5))
        lams = lam_max * torch.sigmoid(lam_logit.detach().float())
        out["diff_attn_gain"] = round(float(((1.0 + lams) / (1.0 - lams).clamp_min(1e-6)).max().item()), 5)
    f_means = []
    for blk in (*model.begin, *model.middle, *model.end):
        fb = getattr(blk.attn, "forget_slot_bias", None)
        if isinstance(fb, torch.Tensor):
            f_means.append(float((1.0 - torch.sigmoid(fb.detach().float())).mean().item()))
    if f_means:
        out["fox_forget_mean"] = round(sum(f_means) / len(f_means), 5)

    if sample_ids is not None:
        was_training = model.training
        model.eval()
        try:
            ids_probe = sample_ids[:1, : min(256, int(sample_ids.shape[1]))]
            with torch.no_grad():
                x_emb = model.token_embedding(ids_probe)
                x_rms = torch.nn.functional.rms_norm(x_emb.float(), (model.config.dim,))
                ratios: list[float] = []
                for blk in model.middle:
                    if isinstance(blk.ffn, SharedExpertTiedMoEFFN):
                        r_dtype = blk.ffn.router.routers[0].weight.dtype
                        flat_x = x_rms.to(dtype=r_dtype).reshape(-1, model.config.dim)
                        for s_id in range(model.config.num_loops):
                            _, _, _, _, st = blk.ffn.router(flat_x, slot_id=s_id, collect_stats=True)
                            r_val = st.get(f"moe_slot{blk.ffn.router.resolve_slot(s_id)}_max_load_ratio")
                            if r_val is not None:
                                ratios.append(r_val)
                if ratios:
                    out["moe_max_load_ratio"] = round(max(ratios), 4)
        finally:
            if was_training:
                model.train()
    return out


def calibrate_target_max_steps(
    *,
    target_wall_hours: float,
    elapsed_from_start_sec: float,
    window_sec: float,
    window_steps: int,
    current_step: int,
    tst_enabled: bool,
    tst_frac: float,
    tst_speed_ratio: float = 0.85,
    min_steps: int = 400,
    max_steps_cap: int = 200_000,
    respect_wall_budget: bool = False,
) -> tuple[int, float, float]:
    """
    Computes calibrated `max_steps` from steady post-compile step timing `[calibrate_start, calibrate_end]`,
    accounting for elapsed warmup/compile wall time and TST vs `s=1` step time ratio.
    """
    s1_sec_per_step = max(1e-6, float(window_sec) / float(max(1, window_steps)))
    eff_tst_frac = float(tst_frac) if tst_enabled else 0.0
    eff_sec_per_step = s1_sec_per_step * ((1.0 - eff_tst_frac) + eff_tst_frac * float(tst_speed_ratio))
    remaining_sec = max(0.0, float(target_wall_hours) * 3600.0 - float(elapsed_from_start_sec))
    raw_steps = int(round(current_step + remaining_sec / eff_sec_per_step))
    lo = min(int(min_steps), int(max_steps_cap))
    hi = max(int(min_steps), int(max_steps_cap))
    if respect_wall_budget:
        lo = min(lo, max(int(current_step), int(raw_steps)))
    calibrated = max(lo, min(hi, raw_steps))
    return calibrated, 1.0 / s1_sec_per_step, eff_sec_per_step


def should_load_auto_resume(
    ckpt_obj: dict[str, Any],
    *,
    expected_parent: str,
    dim: int,
    context_length: int,
) -> tuple[bool, str]:
    cfg_d = ckpt_obj.get("config") or {}
    if isinstance(cfg_d, dict):
        ck_dim = cfg_d.get("dim")
        ck_ctx = cfg_d.get("context_length")
        if ck_dim is not None and int(ck_dim) != int(dim):
            return False, f"dim_mismatch ({ck_dim} != {dim})"
        if ck_ctx is not None and int(ck_ctx) != int(context_length):
            return False, f"context_length_mismatch ({ck_ctx} != {context_length})"
    ck_parent_raw = str(ckpt_obj.get("parent_checkpoint", "") or "")
    if not ck_parent_raw:
        legacy_p = str(((ckpt_obj.get("args") or {}).get("init_from_checkpoint")) or "")
        if legacy_p:
            ck_parent_raw = str(Path(legacy_p).resolve())
    if ck_parent_raw != expected_parent:
        return False, f"parent_checkpoint_mismatch ({ck_parent_raw} != {expected_parent})"
    return True, ""


def rotate_and_save_checkpoint(
    ckpt_obj: dict[str, Any],
    out_dir: Path,
    *,
    pid: int | None = None,
) -> tuple[Path, Path]:
    latest_ckpt = out_dir / "ckpt_latest.pt"
    prev_ckpt = out_dir / "ckpt_prev_good.pt"
    eff_pid = os.getpid() if pid is None else int(pid)
    tmp_ckpt = out_dir / f".ckpt_latest.pt.tmp.{eff_pid}"
    try:
        torch.save(ckpt_obj, tmp_ckpt)
    except Exception:
        try:
            tmp_ckpt.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if latest_ckpt.exists():
        os.replace(latest_ckpt, prev_ckpt)
    os.replace(tmp_ckpt, latest_ckpt)
    return latest_ckpt, prev_ckpt


def clip_and_guard_grads(
    model: torch.nn.Module,
    grad_clip: float,
    step: int,
    metrics_fp: Any,
    is_rank0: bool,
) -> float:
    try:
        if grad_clip > 0.0:
            return float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
            )
        grad_norm_val = _compute_total_grad_norm(model)
        if not math.isfinite(grad_norm_val):
            raise RuntimeError(f"Non-finite total gradient norm ({grad_norm_val}) at step {step}")
        return grad_norm_val
    except RuntimeError as grad_err:
        if is_rank0:
            abort_rec = {
                "event": "nonfinite_grad_abort",
                "step": step,
                "loss_nonfinite": True,
                "error": str(grad_err),
            }
            print(json.dumps(abort_rec, sort_keys=True), flush=True)
            metrics_fp.write(json.dumps(abort_rec, sort_keys=True) + "\n")
            metrics_fp.flush()
        raise


def _refresh_val_bins_map(
    shards_dir: Path,
    val_bins_map: dict[str, np.memmap],
    val_bin_sizes: dict[str, int],
    min_val_bytes: int,
) -> bool:
    updated = False
    for v_key, fname in (("ja", "val_ja.uint16.bin"), ("en", "val_en.uint16.bin"), ("code", "val_code_tool.uint16.bin")):
        vp = shards_dir / fname
        if not vp.exists():
            continue
        try:
            sz = vp.stat().st_size
        except OSError:
            continue
        if sz >= min_val_bytes and sz > val_bin_sizes.get(v_key, -1):
            val_bins_map[v_key] = np.memmap(vp, dtype=np.uint16, mode="r")
            val_bin_sizes[v_key] = sz
            updated = True
    return updated


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if not args.token_bin and not args.data_shards_dir:
        raise ValueError("Must specify either --token-bin or --data-shards-dir")
    if args.varloop_r1_every < 1:
        raise ValueError(f"--varloop-r1-every must be >= 1, got {args.varloop_r1_every}")
    tst_sandwich_auto_start = bool(args.tst_sandwich and args.tst_start_step < 0)
    if args.tst_sandwich:
        if args.tst_bag_size <= 1:
            args.tst_bag_size = 2
        if args.tst_frac <= 0.0:
            args.tst_frac = 0.25
        if args.tst_start_step < 0:
            args.tst_start_step = int(round(0.10 * args.max_steps))
    if args.tst_bag_size < 1:
        raise ValueError(f"--tst-bag-size must be >= 1, got {args.tst_bag_size}")
    if not (0.0 <= args.tst_frac <= 1.0):
        raise ValueError(f"--tst-frac must be in [0.0, 1.0], got {args.tst_frac}")
    if not (0.0 <= args.tst_decay <= 1.0):
        raise ValueError(f"--tst-decay must be in [0.0, 1.0], got {args.tst_decay}")
    if args.tst_start_step < -1:
        raise ValueError(f"--tst-start-step must be >= -1, got {args.tst_start_step}")
    if args.cce_filter_eps < 0.0:
        raise ValueError(f"--cce-filter-eps must be >= 0.0, got {args.cce_filter_eps}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    is_rank0 = rank == 0

    if is_distributed:
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
            backend = "nccl" if args.dist_backend == "auto" else args.dist_backend
        else:
            args.device = "cpu"
            backend = "gloo" if args.dist_backend == "auto" else args.dist_backend
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=180))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    cfg = _resolve_model_config(args, parser)

    use_bf16_amp = args.dtype == "bf16" and args.device.startswith("cuda")
    torch.manual_seed(args.seed)
    data_rng = np.random.default_rng(args.seed + rank * 100_003)

    val_bins_map: dict[str, np.memmap] = {}
    val_bin_sizes: dict[str, int] = {}
    shards_dir: Path | None = None
    full_tokens: np.memmap | None = None
    val_tokens: np.memmap | None = None
    min_val_bytes = (args.eval_context_length + 2) * 2
    if args.data_shards_dir:
        shards_dir = Path(args.data_shards_dir)
        train_ds: SingleTokenMemmapDataset | StreamingShardDataset = StreamingShardDataset(
            shards_dir,
            min_chunk_len=max(cfg.context_length, args.tst_bag_size * (cfg.context_length + 1) - 1),
            wait_timeout_sec=args.shard_wait_sec,
            is_rank0=is_rank0,
        )
        _refresh_val_bins_map(shards_dir, val_bins_map, val_bin_sizes, min_val_bytes)
        if args.val_token_bin:
            val_tokens = np.memmap(args.val_token_bin, dtype=np.uint16, mode="r")
        elif "ja" in val_bins_map:
            val_tokens = val_bins_map["ja"]
    else:
        full_tokens = np.memmap(args.token_bin, dtype=np.uint16, mode="r")
        if args.val_token_bin:
            train_tokens_arr = full_tokens[: -args.val_holdout_tokens] if args.val_holdout_tokens > 0 else full_tokens
            val_tokens = np.memmap(args.val_token_bin, dtype=np.uint16, mode="r")
        elif args.val_holdout_tokens > 0:
            if len(full_tokens) <= args.val_holdout_tokens + cfg.context_length * 2:
                raise ValueError("token-bin is too small for the requested --val-holdout-tokens")
            train_tokens_arr = full_tokens[: -args.val_holdout_tokens]
            val_tokens = full_tokens[-args.val_holdout_tokens :]
        else:
            train_tokens_arr = full_tokens
            val_tokens = full_tokens
        train_ds = SingleTokenMemmapDataset(train_tokens_arr, cfg.context_length)

    raw_model = DiffLoopLM(cfg)
    raw_model.set_deferred_moe_bias_update(True)
    _apply_master_dtype(raw_model, args.device, args.master_dtype)
    if args.init_from_checkpoint:
        init_ckpt = torch.load(args.init_from_checkpoint, map_location="cpu", weights_only=False)
        init_sd = init_ckpt["model"] if "model" in init_ckpt else init_ckpt
        raw_model.load_state_dict(init_sd, strict=True)
        _apply_master_dtype(raw_model, args.device, args.master_dtype)
        if is_rank0:
            print(
                json.dumps(
                    {
                        "event": "initialized_from_checkpoint",
                        "checkpoint": str(args.init_from_checkpoint),
                        "context_length": cfg.context_length,
                        "rope_theta": cfg.rope_theta,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    _sync_model_from_rank0(raw_model)

    param_summary = count_parameters(raw_model)
    flops_summary = estimate_diff_loop_flops(cfg)

    if args.optimizer in {"muonh", "muonh_v2", "muonh_true", "muon", "mona"}:
        optimizer: HybridMuonAdamW | torch.optim.AdamW = HybridMuonAdamW(
            raw_model,
            muon_lr=args.muon_lr,
            adamw_lr=args.adamw_lr,
            adamw_weight_decay=args.weight_decay,
            muon_weight_decay=args.muon_wd,
            hyperball=(args.optimizer in {"muonh", "muonh_v2", "muonh_true"}),
            hyperball_v2=(args.optimizer == "muonh_v2"),
            true_hyperball=(args.optimizer == "muonh_true"),
            muon_hyperball_lr=(args.muon_hyperball_lr if args.muon_hyperball_lr > 0.0 else None),
            mona_alpha=(args.mona_alpha if args.optimizer == "mona" else 0.0),
            sym_compat=args.sym_compat_optim,
            turbo_muon=args.turbo_muon,
            cautious_wd=args.cautious_wd,
            muon_split_concat=args.muon_split_concat,
            engram_lr_mult=args.engram_lr_mult,
            dist_shard=args.dist_shard_muon,
        )
    else:
        decay_p: dict[torch.dtype, list[torch.nn.Parameter]] = {}
        nodecay_p: dict[torch.dtype, list[torch.nn.Parameter]] = {}
        engram_tbl_p: dict[torch.dtype, list[torch.nn.Parameter]] = {}
        seen_p: set[int] = set()
        for p_name, param in raw_model.named_parameters():
            if not param.requires_grad or id(param) in seen_p:
                continue
            seen_p.add(id(param))
            if getattr(param, "_is_engram_table", False):
                engram_tbl_p.setdefault(param.dtype, []).append(param)
            elif param.ndim < 2 or "out_scale" in p_name or "bias" in p_name or "norm" in p_name:
                nodecay_p.setdefault(param.dtype, []).append(param)
            else:
                decay_p.setdefault(param.dtype, []).append(param)
        adam_grps: list[dict[str, object]] = []
        for plist in decay_p.values():
            adam_grps.append({"params": plist, "weight_decay": args.weight_decay, "base_lr": args.adamw_lr})
        for plist in nodecay_p.values():
            adam_grps.append({"params": plist, "weight_decay": 0.0, "base_lr": args.adamw_lr})
        for plist in engram_tbl_p.values():
            eng_lr = args.adamw_lr * args.engram_lr_mult
            adam_grps.append(
                {
                    "params": plist,
                    "weight_decay": 0.0,
                    "lr": eng_lr,
                    "base_lr": eng_lr,
                    "betas": (0.9, 0.99),
                }
            )
        optimizer = torch.optim.AdamW(
            adam_grps,
            lr=args.adamw_lr,
            betas=(0.9, 0.95),
            fused=args.device.startswith("cuda"),
        )

    start_step = 1
    stage2_cloned = False
    r3_warm_cloned = False
    all_warm_cloned = False
    wall_calibrated = False
    wall_recalibrated = False
    calibrated_max_steps: int | None = None
    cumulative_train_sec = 0.0
    resolved_cooldown_frac = args.wsd_decay_frac if args.wsd_decay_frac > 0.0 else args.cooldown_frac
    tst_enabled = args.tst_bag_size > 1 and args.tst_frac > 0.0

    def _recompute_schedule_bounds() -> tuple[int, int, int, int, int]:
        st2 = (
            args.late_varloop_stage2_start
            if args.late_varloop_stage2_start > 0
            else (int(round(0.75 * args.max_steps)) + 1)
        )
        cd_steps = max(1, int(round(args.max_steps * resolved_cooldown_frac)))
        r1_cd_start = max(args.warmup_steps, args.max_steps - cd_steps)
        if tst_enabled:
            if tst_sandwich_auto_start:
                t_start = int(round(0.10 * args.max_steps))
                if args.target_wall_hours > 0.0:
                    t_start = max(t_start, args.calibrate_end_step + 1)
            elif args.tst_start_step < 0:
                t_start = args.warmup_steps if args.warmup_steps < args.max_steps else 0
                if args.target_wall_hours > 0.0:
                    t_start = max(t_start, args.calibrate_end_step + 1)
            else:
                t_start = args.tst_start_step
            t_b_steps = int(round(args.tst_frac * args.max_steps))
            t_end = min(args.max_steps, t_start + t_b_steps)
        else:
            t_start = 0
            t_end = 0
        return st2, cd_steps, r1_cd_start, t_start, t_end

    resolved_stage2_start, cooldown_steps, r1_cooldown_start, tst_start_step, tst_end_step = _recompute_schedule_bounds()
    local_step_tokens = args.batch_size * cfg.context_length * args.grad_accum_steps
    step_tokens = local_step_tokens * world_size
    total_raw_tokens = 0
    expected_parent = str(Path(args.init_from_checkpoint).resolve()) if args.init_from_checkpoint else ""
    latest_ckpt = out_dir / "ckpt_latest.pt"
    prev_ckpt = out_dir / "ckpt_prev_good.pt"
    legacy_ckpt = out_dir / "ckpt-latest.pt"
    if args.resume_auto:
        for cand_ckpt in (latest_ckpt, prev_ckpt, legacy_ckpt):
            if not cand_ckpt.exists():
                continue
            try:
                ckpt = torch.load(cand_ckpt, map_location="cpu", weights_only=False)
            except Exception as load_err:
                if is_rank0:
                    print(
                        json.dumps(
                            {"event": "resume_corrupt_skipped", "checkpoint": str(cand_ckpt), "error": str(load_err)},
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                continue
            ok_res, res_reason = should_load_auto_resume(
                ckpt,
                expected_parent=expected_parent,
                dim=cfg.dim,
                context_length=cfg.context_length,
            )
            if not ok_res:
                if is_rank0:
                    print(
                        json.dumps(
                            {
                                "event": "resume_skipped_lineage_mismatch",
                                "checkpoint": str(cand_ckpt),
                                "reason": res_reason,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                continue
            raw_model.load_state_dict(ckpt["model"])
            _apply_master_dtype(raw_model, args.device, args.master_dtype)
            optimizer.load_state_dict(ckpt["optimizer"])
            if "rng_state" in ckpt and not is_distributed:
                data_rng.bit_generator.state = ckpt["rng_state"]
            start_step = int(ckpt["step"]) + 1
            stage2_cloned = bool(ckpt.get("stage2_cloned", False))
            r3_warm_cloned = bool(ckpt.get("r3_warm_cloned", False))
            all_warm_cloned = bool(ckpt.get("all_warm_cloned", False))
            wall_recalibrated = bool(ckpt.get("wall_recalibrated", False))
            if ckpt.get("calibrated_max_steps") is not None:
                calibrated_max_steps = int(ckpt["calibrated_max_steps"])
                args.max_steps = calibrated_max_steps
                wall_calibrated = True
            elif start_step > args.calibrate_end_step:
                wall_calibrated = True
            if start_step > args.recalibrate_end_step:
                wall_recalibrated = True
            resolved_stage2_start, cooldown_steps, r1_cooldown_start, tst_start_step, tst_end_step = _recompute_schedule_bounds()
            cumulative_train_sec = float(ckpt.get("cumulative_train_sec", 0.0))
            total_raw_tokens = int(ckpt.get("total_raw_tokens", (start_step - 1) * step_tokens))
            _sync_model_from_rank0(raw_model)
            if is_rank0:
                print(
                    json.dumps(
                        {
                            "event": "resumed",
                            "checkpoint": str(cand_ckpt),
                            "from_step": start_step - 1,
                            "stage2_cloned": stage2_cloned,
                            "r3_warm_cloned": r3_warm_cloned,
                            "all_warm_cloned": all_warm_cloned,
                            "cumulative_train_sec": round(cumulative_train_sec, 2),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            break

    use_block_compile = (
        args.device.startswith("cuda")
        if args.compile_model is None
        else bool(args.compile_model)
    )
    model: torch.nn.Module = raw_model
    if args.torch_compile == "model":
        model = torch.compile(raw_model)
    elif args.torch_compile == "blocks" or use_block_compile:
        raw_model.compile_blocks()

    if is_rank0:
        train_pool_toks = (
            train_ds.total_tokens_available()
            if isinstance(train_ds, StreamingShardDataset)
            else int(len(train_ds.tokens))
        )
        val_pool_toks = int(len(val_tokens)) if val_tokens is not None else 0
        with (out_dir / "run_config.json").open("w", encoding="utf-8") as fp:
            json.dump(
                {
                    "args": vars(args),
                    "model_config": asdict(cfg),
                    "parameters": param_summary,
                    "flops": flops_summary,
                    "world_size": world_size,
                    "train_pool_tokens": train_pool_toks,
                    "val_pool_tokens": val_pool_toks,
                },
                fp,
                indent=2,
                sort_keys=True,
            )

    loop_choices: list[int] | None = None
    loop_probs: np.ndarray | None = None
    if args.train_loop_choices:
        loop_choices = [int(x.strip()) for x in args.train_loop_choices.split(",") if x.strip()]
        if args.train_loop_probs:
            p_vals = [float(x.strip()) for x in args.train_loop_probs.split(",") if x.strip()]
            if len(p_vals) != len(loop_choices):
                raise ValueError("--train-loop-probs length must match --train-loop-choices")
            loop_probs = np.asarray(p_vals, dtype=np.float64)
            loop_probs = loop_probs / loop_probs.sum()

    hybrid_probs_arr: np.ndarray | None = None
    if args.varloop_hybrid_prob > 0.0:
        hp_vals = [float(x.strip()) for x in args.varloop_hybrid_loop_probs.split(",") if x.strip()]
        if len(hp_vals) != cfg.num_loops:
            raise ValueError(f"--varloop-hybrid-loop-probs length ({len(hp_vals)}) must equal --num-loops ({cfg.num_loops})")
        hybrid_probs_arr = np.asarray(hp_vals, dtype=np.float64)
        hybrid_probs_arr = hybrid_probs_arr / hybrid_probs_arr.sum()

    prefetcher = PinnedBatchPrefetcher(train_ds, cfg.context_length, args.batch_size, data_rng, args.device)
    tst_prefetcher = (
        PinnedBatchPrefetcher(
            train_ds,
            args.tst_bag_size * (cfg.context_length + 1) - 1,
            args.batch_size,
            data_rng,
            args.device,
        )
        if tst_end_step > tst_start_step
        else None
    )

    total_tokens = (start_step - 1) * step_tokens
    if total_raw_tokens == 0 and start_step > 1:
        total_raw_tokens = total_tokens
    window_tokens = 0
    window_raw_tokens = 0
    window_start = time.time()
    run_loop_wall_t0 = time.time()
    cal_window_sec = 0.0
    cal_window_steps = 0
    recal_window_sec = 0.0
    recal_window_steps = 0
    model.train()

    with (metrics_path.open("a", encoding="utf-8") if is_rank0 else open(os.devnull, "w")) as metrics_fp:
        step = start_step
        while step <= args.max_steps:
            if args.late_varloop_curriculum and step >= resolved_stage2_start and not stage2_cloned:
                cloned_targets = raw_model.warm_clone_loop_slot(src_slot=1, dst_slot=2)
                if isinstance(optimizer, HybridMuonAdamW):
                    optimizer.reset_param_slices_state(cloned_targets)
                else:
                    for p_c, row_sel in cloned_targets:
                        if p_c in optimizer.state:
                            if row_sel is None:
                                optimizer.state.pop(p_c, None)
                            else:
                                for val in optimizer.state[p_c].values():
                                    if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == p_c.shape[0]:
                                        val[row_sel] = 0
                _sync_model_from_rank0(raw_model)
                stage2_cloned = True
                if is_rank0:
                    print(
                        json.dumps(
                            {
                                "event": "late_varloop_stage2_warm_clone",
                                "step": step,
                                "src_slot": 1,
                                "dst_slot": 2,
                                "cloned_entries": len(cloned_targets),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )

            if (
                args.varloop_warm_clone_all_step > 0
                and step >= args.varloop_warm_clone_all_step
                and not all_warm_cloned
            ):
                cloned_all = raw_model.warm_clone_loop0_to_all(clone_r1_exit=False)
                if isinstance(optimizer, HybridMuonAdamW):
                    optimizer.reset_param_slices_state(cloned_all)
                else:
                    for p_c, row_sel in cloned_all:
                        if p_c in optimizer.state:
                            if row_sel is None:
                                optimizer.state.pop(p_c, None)
                            else:
                                for val in optimizer.state[p_c].values():
                                    if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == p_c.shape[0]:
                                        val[row_sel] = 0
                _sync_model_from_rank0(raw_model)
                all_warm_cloned = True
                r3_warm_cloned = True
                if is_rank0:
                    print(
                        json.dumps(
                            {
                                "event": "warm_clone_loop0_to_all",
                                "step": step,
                                "cloned_entries": len(cloned_all),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )

            if (
                args.varloop_detached_r1
                and args.varloop_warm_clone_r3_step > 0
                and step >= args.varloop_warm_clone_r3_step
                and not r3_warm_cloned
            ):
                cloned_r3 = raw_model.warm_clone_loop_slot(src_slot=1, dst_slot=2, clone_r1_exit=False)
                if isinstance(optimizer, HybridMuonAdamW):
                    optimizer.reset_param_slices_state(cloned_r3)
                else:
                    for p_c, row_sel in cloned_r3:
                        if p_c in optimizer.state:
                            if row_sel is None:
                                optimizer.state.pop(p_c, None)
                            else:
                                for val in optimizer.state[p_c].values():
                                    if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == p_c.shape[0]:
                                        val[row_sel] = 0
                _sync_model_from_rank0(raw_model)
                r3_warm_cloned = True
                if is_rank0:
                    print(
                        json.dumps(
                            {
                                "event": "varloop_warm_clone_r3",
                                "step": step,
                                "src_slot": 1,
                                "dst_slot": 2,
                                "cloned_entries": len(cloned_r3),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )

            mult = lr_schedule_multiplier(
                step,
                args.max_steps,
                args.schedule,
                args.warmup_steps,
                resolved_cooldown_frac,
                args.min_lr_ratio,
                args.glide_min_mult,
            )
            if isinstance(optimizer, HybridMuonAdamW):
                optimizer.set_lr_multiplier(mult)
            else:
                for g in optimizer.param_groups:
                    g["lr"] = float(g.get("base_lr", args.adamw_lr)) * mult

            should_log = args.log_every > 0 and (step == 1 or step % args.log_every == 0 or step == args.max_steps)
            raw_model._collect_diagnostics = should_log
            if args.device.startswith("cuda") and should_log:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()

            optimizer.zero_grad(set_to_none=True)
            ce_sum = 0.0
            mtp_sum = 0.0
            aux_sum = 0.0
            vl_extra: dict[str, float] = {}
            step_t0 = time.time()
            # Synchronized deterministic control RNG across all DDP ranks so active subgraphs match identically!
            ctrl_rng = np.random.default_rng([args.seed, step, 0])
            is_tst_step = tst_prefetcher is not None and (tst_start_step < step <= tst_end_step)
            can_sample_r3 = (
                (args.varloop_warm_clone_r3_step <= 0 and args.varloop_warm_clone_all_step <= 0)
                or step >= max(args.varloop_warm_clone_r3_step, args.varloop_warm_clone_all_step)
                or r3_warm_cloned
            )
            step_run_r3 = bool(
                not is_tst_step
                and args.varloop_detached_r1
                and can_sample_r3
                and (float(ctrl_rng.random()) < args.varloop_detached_r3_prob)
            )
            step_run_r1 = bool(
                args.varloop_r1_every <= 1
                or step == 1
                or (step % args.varloop_r1_every == 0)
                or (step > r1_cooldown_start)
                or (step == args.max_steps)
            )
            last_inp_for_diag: torch.Tensor | None = None

            for micro_idx in range(args.grad_accum_steps):
                micro_rng = np.random.default_rng([args.seed, step, micro_idx + 1])
                cur_data_rng = np.random.default_rng([args.seed, rank, step, micro_idx, 97])
                next_data_rng = (
                    np.random.default_rng([args.seed, rank, step, micro_idx + 1, 97])
                    if (micro_idx + 1 < args.grad_accum_steps)
                    else None
                )
                if is_tst_step:
                    assert tst_prefetcher is not None
                    raw_chunk = tst_prefetcher.next_raw_chunk(rng=cur_data_rng, key=(step, micro_idx))
                    if next_data_rng is not None:
                        tst_prefetcher.prefetch(rng=next_data_rng, key=(step, micro_idx + 1))
                    s_bag = args.tst_bag_size
                    raw_in_flat = raw_chunk[:, : s_bag * cfg.context_length]
                    target_bags = raw_chunk[:, s_bag:].view(args.batch_size, cfg.context_length, s_bag)
                    if should_log and last_inp_for_diag is None:
                        last_inp_for_diag = raw_in_flat[:, : cfg.context_length]
                    eff_mtp_weight = 0.0
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                        main_loss, vl_m = raw_model.forward_tst_losses(
                            raw_in_flat,
                            target_bags,
                            bag_size=s_bag,
                            tst_decay=args.tst_decay,
                        )
                        mtp_loss = main_loss.new_zeros((), dtype=torch.float32)
                    ce_for_log = vl_m.get("ce_primary", float(main_loss.detach().item())) if should_log else 0.0
                    if should_log:
                        for k_v, v_v in vl_m.items():
                            if k_v in {"tst_bag_size", "tst_decay"}:
                                vl_extra[k_v] = v_v
                            else:
                                vl_extra[k_v] = vl_extra.get(k_v, 0.0) + v_v / args.grad_accum_steps
                else:
                    inp, tgt = prefetcher.next_batch(rng=cur_data_rng, key=(step, micro_idx))
                    if next_data_rng is not None:
                        prefetcher.prefetch(rng=next_data_rng, key=(step, micro_idx + 1))
                    if should_log and last_inp_for_diag is None:
                        last_inp_for_diag = inp
                    step_loops = (
                        int(micro_rng.choice(loop_choices, p=loop_probs))
                        if loop_choices is not None
                        else None
                    )
                    eff_mtp_weight = cfg.loop_mtp_weight
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                        if args.varloop_detached_r1:
                            main_loss, mtp_loss, vl_m = raw_model.forward_detached_r1_varloop_losses(
                                inp,
                                tgt,
                                run_r3=step_run_r3,
                                run_r1=step_run_r1,
                                mtp_weight=eff_mtp_weight,
                            )
                            ce_for_log = vl_m.get("ce_primary", float(main_loss.detach().item())) if should_log else 0.0
                            if should_log:
                                for k_v, v_v in vl_m.items():
                                    if k_v == "detached_r1_active_loops":
                                        vl_extra[k_v] = v_v
                                    else:
                                        vl_extra[k_v] = vl_extra.get(k_v, 0.0) + v_v / args.grad_accum_steps
                        elif args.varloop_hybrid_prob > 0.0:
                            assert hybrid_probs_arr is not None
                            if float(micro_rng.random()) < args.varloop_hybrid_prob:
                                main_loss, mtp_loss, vl_m = raw_model.forward_late_varloop_stage2_losses(
                                    inp,
                                    tgt,
                                    r3_ce_weight=0.50,
                                    r2_ce_weight=0.35,
                                    r1_ce_weight=0.15,
                                    r2_kl_weight=0.03,
                                    r1_kl_weight=0.03,
                                    mtp_weight=eff_mtp_weight,
                                )
                                ce_for_log = vl_m.get("ce_r3", float(main_loss.detach().item())) if should_log else 0.0
                                if should_log:
                                    vl_extra["hybrid_aligned_step"] = 1.0
                                    for k_v, v_v in vl_m.items():
                                        vl_extra[k_v] = vl_extra.get(k_v, 0.0) + v_v / args.grad_accum_steps
                            else:
                                r_step = int(micro_rng.choice(np.arange(1, cfg.num_loops + 1), p=hybrid_probs_arr))
                                feat = model.forward_features(inp, active_loops=r_step)  # type: ignore[operator]
                                if r_step >= 2 and cfg.resolved_mtp_mode != "none":
                                    main_loss, mtp_loss = raw_model.forward_ntp_and_mtp_losses(feat, tgt)
                                else:
                                    main_loss = chunked_linear_ce(
                                        feat,
                                        raw_model.lm_head.weight,
                                        tgt,
                                        chunk_size=cfg.ce_chunk_tokens,
                                        cce_filter_eps=cfg.cce_filter_eps,
                                    )
                                    mtp_loss = feat.new_zeros((), dtype=torch.float32)
                                    eff_mtp_weight = 0.0
                                ce_for_log = float(main_loss.detach().item()) if should_log else 0.0
                                if should_log:
                                    vl_extra["hybrid_stoch_loops"] = float(r_step)
                        elif args.late_varloop_curriculum:
                            if step >= resolved_stage2_start:
                                eff_mtp_weight = args.late_varloop_stage2_mtp_weight
                                main_loss, mtp_loss, vl_m = raw_model.forward_late_varloop_stage2_losses(
                                    inp,
                                    tgt,
                                    r3_ce_weight=args.late_varloop_r3_ce_weight,
                                    r2_ce_weight=args.late_varloop_r2_ce_weight,
                                    r1_ce_weight=args.late_varloop_r1_ce_weight,
                                    r2_kl_weight=args.late_varloop_r2_kl_weight,
                                    r1_kl_weight=args.late_varloop_r1_kl_weight,
                                    mtp_weight=eff_mtp_weight,
                                )
                                ce_for_log = vl_m.get("ce_r3", float(main_loss.detach().item())) if should_log else 0.0
                                if should_log:
                                    vl_extra["curriculum_stage"] = 2.0
                                    for k_v, v_v in vl_m.items():
                                        vl_extra[k_v] = vl_extra.get(k_v, 0.0) + v_v / args.grad_accum_steps
                            else:
                                feat = model.forward_features(inp, active_loops=2)  # type: ignore[operator]
                                main_loss, mtp_loss = raw_model.forward_ntp_and_mtp_losses(feat, tgt)
                                ce_for_log = float(main_loss.detach().item()) if should_log else 0.0
                                if should_log:
                                    vl_extra["curriculum_stage"] = 1.0
                        elif args.varloop_distill:
                            main_loss, mtp_loss, vl_m = raw_model.forward_varloop_distill_losses(
                                inp,
                                tgt,
                                r1_kl_weight=args.varloop_r1_kl_weight,
                                r2_ce_weight=args.varloop_r2_ce_weight,
                                r2_kl_weight=args.varloop_r2_kl_weight,
                            )
                            ce_for_log = vl_m.get("ce_full", float(main_loss.detach().item())) if should_log else 0.0
                            if should_log:
                                for k_v, v_v in vl_m.items():
                                    vl_extra[k_v] = vl_extra.get(k_v, 0.0) + v_v / args.grad_accum_steps
                        elif cfg.resolved_mtp_mode != "none" or cfg.use_chunked_ce:
                            feat = model.forward_features(inp, active_loops=step_loops)  # type: ignore[operator]
                            main_loss, mtp_loss = raw_model.forward_ntp_and_mtp_losses(feat, tgt)
                            ce_for_log = float(main_loss.detach().item()) if should_log else 0.0
                        else:
                            logits = model(inp, active_loops=step_loops)
                            main_loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                            mtp_loss = logits.new_zeros((), dtype=torch.float32)
                            ce_for_log = float(main_loss.detach().item()) if should_log else 0.0
                aux_loss = raw_model.regularizer_loss()
                total_loss = main_loss + eff_mtp_weight * mtp_loss + aux_loss
                (total_loss / args.grad_accum_steps).backward()
                if should_log:
                    ce_sum += ce_for_log
                    mtp_sum += float(mtp_loss.detach().item())
                    aux_sum += float(aux_loss.detach().item())

            if is_distributed:
                _all_reduce_coalesced_grads(raw_model, world_size)

            grad_norm_val = clip_and_guard_grads(raw_model, args.grad_clip, step, metrics_fp, is_rank0)

            raw_model.step_moe_router_biases(sync_ddp=is_distributed)
            optimizer.step()

            if args.device.startswith("cuda") and should_log:
                torch.cuda.synchronize()

            step_elapsed = time.time() - step_t0
            cumulative_train_sec += step_elapsed
            if args.calibrate_start_step <= step <= args.calibrate_end_step:
                cal_window_sec += step_elapsed
                cal_window_steps += 1
            if args.recalibrate_start_step <= step <= args.recalibrate_end_step:
                recal_window_sec += step_elapsed
                recal_window_steps += 1
            step_raw_tokens = step_tokens * (args.tst_bag_size if is_tst_step else 1)
            total_tokens += step_tokens
            total_raw_tokens += step_raw_tokens
            window_tokens += step_tokens
            window_raw_tokens += step_raw_tokens

            if (
                args.target_wall_hours > 0.0
                and (not wall_calibrated)
                and step >= args.calibrate_end_step
                and cal_window_steps > 0
            ):
                old_max_steps = args.max_steps
                cal_elapsed = time.time() - run_loop_wall_t0
                cal_new_steps, cal_sps, cal_eff_sec = calibrate_target_max_steps(
                    target_wall_hours=args.target_wall_hours,
                    elapsed_from_start_sec=cal_elapsed,
                    window_sec=cal_window_sec,
                    window_steps=cal_window_steps,
                    current_step=step,
                    tst_enabled=tst_enabled,
                    tst_frac=args.tst_frac,
                    tst_speed_ratio=args.tst_speed_ratio,
                    min_steps=max(step, args.calibrate_min_steps),
                    max_steps_cap=args.calibrate_max_steps,
                    respect_wall_budget=True,
                )
                if is_distributed:
                    cal_t = torch.tensor([cal_new_steps], device=args.device, dtype=torch.int64)
                    dist.broadcast(cal_t, src=0)
                    cal_new_steps = int(cal_t.item())
                args.max_steps = cal_new_steps
                calibrated_max_steps = cal_new_steps
                wall_calibrated = True
                resolved_stage2_start, cooldown_steps, r1_cooldown_start, tst_start_step, tst_end_step = (
                    _recompute_schedule_bounds()
                )
                if is_rank0:
                    cal_rec = {
                        "event": "calibrated_max_steps",
                        "step": step,
                        "old_max_steps": old_max_steps,
                        "calibrated_max_steps": cal_new_steps,
                        "measured_steps_per_sec": round(cal_sps, 5),
                        "eff_sec_per_step": round(cal_eff_sec, 5),
                        "tst_start_step": tst_start_step,
                        "tst_end_step": tst_end_step,
                        "cooldown_steps": cooldown_steps,
                        "projected_compute_tokens": int(cal_new_steps * step_tokens),
                    }
                    print(json.dumps(cal_rec, sort_keys=True), flush=True)
                    metrics_fp.write(json.dumps(cal_rec, sort_keys=True) + "\n")
                    metrics_fp.flush()

            if (
                args.target_wall_hours > 0.0
                and (not wall_recalibrated)
                and args.recalibrate_end_step > args.calibrate_end_step
                and step >= args.recalibrate_end_step
                and recal_window_steps > 0
            ):
                old_max_steps_2 = args.max_steps
                recal_elapsed = time.time() - run_loop_wall_t0
                if tst_enabled and step < tst_end_step:
                    done_tst = max(0, min(step, tst_end_step) - tst_start_step)
                    tot_tst = max(0, int(round(args.tst_frac * max(step, args.max_steps))) - done_tst)
                    rem_est = max(1, args.max_steps - step)
                    rem_tst_frac = min(1.0, float(tot_tst) / float(rem_est))
                else:
                    rem_tst_frac = 0.0
                recal_new_steps, recal_sps, recal_eff_sec = calibrate_target_max_steps(
                    target_wall_hours=args.target_wall_hours,
                    elapsed_from_start_sec=recal_elapsed,
                    window_sec=recal_window_sec,
                    window_steps=recal_window_steps,
                    current_step=step,
                    tst_enabled=(rem_tst_frac > 0.0),
                    tst_frac=rem_tst_frac,
                    tst_speed_ratio=args.tst_speed_ratio,
                    min_steps=max(step, args.calibrate_min_steps),
                    max_steps_cap=args.calibrate_max_steps,
                    respect_wall_budget=True,
                )
                if is_distributed:
                    recal_t = torch.tensor([recal_new_steps], device=args.device, dtype=torch.int64)
                    dist.broadcast(recal_t, src=0)
                    recal_new_steps = int(recal_t.item())
                args.max_steps = recal_new_steps
                calibrated_max_steps = recal_new_steps
                wall_calibrated = True
                wall_recalibrated = True
                resolved_stage2_start, cooldown_steps, r1_cooldown_start, tst_start_step, tst_end_step = (
                    _recompute_schedule_bounds()
                )
                if is_rank0:
                    recal_rec = {
                        "event": "recalibrated_max_steps",
                        "step": step,
                        "old_max_steps": old_max_steps_2,
                        "calibrated_max_steps": recal_new_steps,
                        "measured_steps_per_sec": round(recal_sps, 5),
                        "eff_sec_per_step": round(recal_eff_sec, 5),
                        "tst_start_step": tst_start_step,
                        "tst_end_step": tst_end_step,
                        "cooldown_steps": cooldown_steps,
                        "projected_compute_tokens": int(recal_new_steps * step_tokens),
                    }
                    print(json.dumps(recal_rec, sort_keys=True), flush=True)
                    metrics_fp.write(json.dumps(recal_rec, sort_keys=True) + "\n")
                    metrics_fp.flush()

            if should_log:
                loss_avg = ce_sum / args.grad_accum_steps
                if is_distributed:
                    red_t = torch.tensor([loss_avg], device=args.device, dtype=torch.float32)
                    dist.all_reduce(red_t, op=dist.ReduceOp.SUM)
                    loss_avg = float(red_t.item()) / float(world_size)

                step_dt = step_elapsed
                win_dt = time.time() - window_start
                peak_mb = torch.cuda.max_memory_allocated() / 1024**2 if args.device.startswith("cuda") else 0.0
                tok_per_sec = window_tokens / win_dt if win_dt > 0 else 0.0
                raw_tok_per_sec = window_raw_tokens / win_dt if win_dt > 0 else 0.0
                rec: dict[str, object] = {
                    "step": step,
                    "tokens": total_tokens,
                    "tokens_done": total_tokens,
                    "raw_tokens": total_raw_tokens,
                    "raw_tokens_done": total_raw_tokens,
                    "tst_active": 1 if is_tst_step else 0,
                    "elapsed_train_sec": round(cumulative_train_sec, 3),
                    "lr_mult": round(mult, 6),
                    "loss": loss_avg,
                    "train_loss": loss_avg,
                    "aux_loss": aux_sum / args.grad_accum_steps,
                    "grad_norm": round(grad_norm_val, 5),
                    **({"mtp_loss": mtp_sum / args.grad_accum_steps} if (cfg.resolved_mtp_mode != "none" and not is_tst_step) else {}),
                    **vl_extra,
                    "step_tokens_per_sec": step_tokens / step_dt if step_dt > 0 else 0.0,
                    "window_tokens_per_sec": tok_per_sec,
                    "tok_per_sec": tok_per_sec,
                    "step_raw_tokens_per_sec": step_raw_tokens / step_dt if step_dt > 0 else 0.0,
                    "window_raw_tokens_per_sec": raw_tok_per_sec,
                    "raw_tok_per_sec": raw_tok_per_sec,
                    "peak_cuda_mb": peak_mb,
                }
                if is_rank0:
                    rec.update(raw_model.diagnostics())
                    rec.update(_collect_2b_telemetry(raw_model, last_inp_for_diag))
                    if cfg.use_engram and last_inp_for_diag is not None and "engram_out_rms" not in rec:
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                            rec.update(raw_model.collect_engram_diagnostics(last_inp_for_diag))

                    if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                        if shards_dir is not None:
                            _refresh_val_bins_map(shards_dir, val_bins_map, val_bin_sizes, min_val_bytes)
                            if (not args.val_token_bin) and ("ja" in val_bins_map):
                                val_tokens = val_bins_map["ja"]
                        eval_loops = (
                            2
                            if (args.late_varloop_curriculum and not stage2_cloned)
                            else (2 if (args.varloop_hybrid_prob > 0.0 or args.varloop_detached_r1) else None)
                        )
                        if val_bins_map:
                            for vk, v_arr in val_bins_map.items():
                                vl = evaluate_slice(
                                    raw_model,
                                    v_arr,
                                    args.eval_context_length,
                                    args.eval_batch_size,
                                    args.eval_batches,
                                    args.eval_seed,
                                    args.device,
                                    use_bf16_amp=use_bf16_amp,
                                    active_loops=eval_loops,
                                )
                                rec[f"val_loss_{vk}"] = vl
                            mix_w = {"ja": 0.45, "en": 0.25, "code": 0.30}
                            w_sum = sum(mix_w.get(k, 0.0) for k in val_bins_map)
                            if w_sum > 0.0:
                                rec["val_holdout_loss"] = sum(mix_w.get(k, 0.0) * float(rec[f"val_loss_{k}"]) for k in val_bins_map) / w_sum
                        elif val_tokens is not None:
                            val_loss = evaluate_slice(
                                raw_model,
                                val_tokens,
                                args.eval_context_length,
                                args.eval_batch_size,
                                args.eval_batches,
                                args.eval_seed,
                                args.device,
                                use_bf16_amp=use_bf16_amp,
                                active_loops=eval_loops,
                            )
                            rec["val_holdout_loss"] = val_loss
                            if args.val_bytes_per_token > 0.0:
                                rec["val_holdout_bpb"] = round((val_loss / math.log(2.0)) / args.val_bytes_per_token, 5)
                            if (args.varloop_hybrid_prob > 0.0 or args.varloop_detached_r1) and cfg.num_loops >= 3:
                                r_eval_batches = (
                                    args.eval_batches
                                    if args.varloop_detached_r1
                                    else max(8, args.eval_batches // 2)
                                )
                                for r_ev in (1, 3):
                                    rl = evaluate_slice(
                                        raw_model,
                                        val_tokens,
                                        args.eval_context_length,
                                        args.eval_batch_size,
                                        r_eval_batches,
                                        args.eval_seed,
                                        args.device,
                                        use_bf16_amp=use_bf16_amp,
                                        active_loops=r_ev,
                                    )
                                    rec[f"val_holdout_loss_r{r_ev}"] = rl
                                    if args.val_bytes_per_token > 0.0:
                                        rec[f"val_holdout_bpb_r{r_ev}"] = round((rl / math.log(2.0)) / args.val_bytes_per_token, 5)
                            elif args.late_varloop_curriculum and stage2_cloned:
                                rec["val_holdout_loss_r2"] = evaluate_slice(
                                    raw_model,
                                    val_tokens,
                                    args.eval_context_length,
                                    args.eval_batch_size,
                                    args.eval_batches,
                                    args.eval_seed,
                                    args.device,
                                    use_bf16_amp=use_bf16_amp,
                                    active_loops=2,
                                )
                            if full_tokens is not None and args.val_holdout_tokens > 0 and not args.val_token_bin:
                                rec["val_legacy_fullpool_loss"] = evaluate_slice(
                                    raw_model,
                                    full_tokens,
                                    args.eval_context_length,
                                    args.eval_batch_size,
                                    args.eval_batches,
                                    args.eval_seed,
                                    args.device,
                                    use_bf16_amp=use_bf16_amp,
                                    active_loops=eval_loops,
                                )

                    print(json.dumps(rec, sort_keys=True), flush=True)
                    metrics_fp.write(json.dumps(rec, sort_keys=True) + "\n")
                    metrics_fp.flush()
                if is_distributed:
                    dist.barrier()
                window_tokens = 0
                window_raw_tokens = 0
                window_start = time.time()

            if args.save_every > 0 and step % args.save_every == 0:
                save_t0 = time.time()
                if is_rank0:
                    ckpt_payload = {
                        "step": step,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "config": asdict(cfg),
                        "args": vars(args),
                        "parent_checkpoint": expected_parent,
                        "rng_state": data_rng.bit_generator.state,
                        "stage2_cloned": stage2_cloned,
                        "r3_warm_cloned": r3_warm_cloned,
                        "all_warm_cloned": all_warm_cloned,
                        "wall_recalibrated": wall_recalibrated,
                        "calibrated_max_steps": calibrated_max_steps,
                        "cumulative_train_sec": cumulative_train_sec,
                        "total_raw_tokens": total_raw_tokens,
                    }
                    rotate_and_save_checkpoint(ckpt_payload, out_dir)
                if is_distributed:
                    dist.barrier()
                # Exclude disk save stall from next throughput measurement window
                window_start += time.time() - save_t0

            step += 1

    if is_rank0:
        final_path = out_dir / f"model-final-step-{args.max_steps:08d}.pt"
        tmp_final = out_dir / f".model-final.pt.tmp.{os.getpid()}"
        torch.save(
            {
                "step": args.max_steps,
                "model": raw_model.state_dict(),
                "config": asdict(cfg),
                "args": vars(args),
                "parent_checkpoint": expected_parent,
                "parameters": param_summary,
                "flops": flops_summary,
            },
            tmp_final,
        )
        os.replace(tmp_final, final_path)
        comp_rec = {"event": "completed", "final_checkpoint": str(final_path), "step": args.max_steps}
        tmp_comp = out_dir / f".completed.json.tmp.{os.getpid()}"
        tmp_comp.write_text(json.dumps(comp_rec, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_comp, out_dir / "completed.json")
        print(json.dumps(comp_rec), flush=True)
    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
