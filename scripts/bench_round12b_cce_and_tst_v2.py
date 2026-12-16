from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_ad_showcase import evaluate_ja_1400tok_retrieval, evaluate_ja_ad_mqar  # noqa: E402
from diff_loop_llm.config import DiffLoopConfig  # noqa: E402
from diff_loop_llm.model import (  # noqa: E402
    DiffLoopLM,
    _ChunkedLinearCEFn,
    _ChunkedLinearDualCEFn,
    _ChunkedLinearMCEFn,
    chunked_linear_ce,
)
from diff_loop_llm.optim import HybridMuonAdamW  # noqa: E402
from diff_loop_llm.vocab_loss_triton import (  # noqa: E402
    compute_cce_active_tiles,
    triton_cce_ce_backward,
    triton_cce_ce_forward,
    triton_vocab_ce_bwd_inplace,
    triton_vocab_ce_fwd,
)
from eval_and_ablate import load_checkpoint  # noqa: E402


def _check_gpu_idle() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Round 12b GPU benchmarks.")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return
    self_pids = {os.getpid(), os.getppid()}
    external: list[str] = []
    for line in out.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",", 1)]
        if len(parts) == 2 and parts[1].lower().endswith("python.exe"):
            try:
                pid_val = int(parts[0])
            except ValueError:
                pid_val = -1
            if pid_val not in self_pids:
                external.append(s)
    if external:
        raise RuntimeError(f"External CUDA compute process(es) active on GPU; aborting: {external}")


def make_v2_config(*, cce_filter_eps: float = 1e-4) -> DiffLoopConfig:
    return DiffLoopConfig(
        vocab_size=65536,
        dim=960,
        n_heads=8,
        n_kv_heads=2,
        head_dim=128,
        context_length=2048,
        begin_layers=2,
        middle_layers=4,
        num_loops=3,
        end_layers=2,
        attn_mode="asym_diff",
        attn_output_gate="elem_sigmoid",
        attn_subnorm_eps=1e-4,
        rope_theta=100000.0,
        use_fox=True,
        use_eos_doc_reset=True,
        eos_token_id=2,
        kv_mode="tala_mla",
        tala_base_dim=256,
        tala_stage_dim=64,
        tala_rope_dim=32,
        tala_mla_weight_norm=True,
        residual_mode="diff_attn_res",
        multi_exit_residuals=True,
        mlp_hidden_dim_override=2080,
        mlp_activation="swiglu",
        middle_ffn_mode="dense",
        use_xtoken_bridge=True,
        xtoken_bridge_rank=256,
        use_engram=True,
        engram_v2_init=True,
        engram_scope="second_stem",
        engram_table_size=524288,
        engram_dim=256,
        engram_num_hashes=4,
        engram_orders=(2, 3),
        mtp_mode="soft",
        loop_mtp_weight=0.15,
        use_chunked_ce=True,
        ce_chunk_tokens=1024,
        cce_filter_eps=cce_filter_eps,
    )


def _make_optimizer(model: DiffLoopLM) -> HybridMuonAdamW:
    return HybridMuonAdamW(
        model,
        muon_lr=0.01,
        adamw_lr=3e-4,
        adamw_weight_decay=0.1,
        muon_weight_decay=0.018,
        hyperball=False,
        turbo_muon=True,
        cautious_wd=True,
        muon_split_concat=True,
        engram_lr_mult=10.0,
    )


def _time_fwd_bwd(fn_fwd, fn_bwd, warmup: int = 3, rep: int = 8) -> dict[str, float]:
    for _ in range(warmup):
        ctx = fn_fwd()
        fn_bwd(ctx)
    torch.cuda.synchronize()
    fwd_times: list[float] = []
    bwd_times: list[float] = []
    for _ in range(rep):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ctx = fn_fwd()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        fn_bwd(ctx)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1000.0)
        bwd_times.append((t2 - t1) * 1000.0)
    f_ms = float(np.median(fwd_times))
    b_ms = float(np.median(bwd_times))
    return {
        "fwd_ms": round(f_ms, 2),
        "bwd_ms": round(b_ms, 2),
        "total_ms": round(f_ms + b_ms, 2),
    }


def _liger_ce_fwd(z_g: torch.Tensor, w_g: torch.Tensor, targets: torch.Tensor, chunk_sz: int):
    n_rows = z_g.shape[0]
    lse = torch.empty((n_rows,), device=z_g.device, dtype=torch.float32)
    loss_rows = torch.empty((n_rows,), device=z_g.device, dtype=torch.float32)
    for start in range(0, n_rows, chunk_sz):
        end = min(n_rows, start + chunk_sz)
        logits_c = F.linear(z_g[start:end], w_g)
        triton_vocab_ce_fwd(logits_c, targets[start:end], lse[start:end], loss_rows[start:end], ignore_index=-100)
    return lse, loss_rows


def _liger_ce_bwd(
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    row_scales: torch.Tensor,
    chunk_sz: int,
):
    n_rows, dim = z_g.shape
    dz = torch.empty_like(z_g)
    dw_acc: torch.Tensor | None = None
    for start in range(0, n_rows, chunk_sz):
        end = min(n_rows, start + chunk_sz)
        z_c = z_g[start:end]
        logits_c = F.linear(z_c, w_g)
        triton_vocab_ce_bwd_inplace(logits_c, targets[start:end], lse[start:end], row_scales[start:end], ignore_index=-100)
        dz[start:end] = logits_c @ w_g
        if dw_acc is None:
            dw_acc = torch.mm(logits_c.T, z_c, out_dtype=torch.float32)
        else:
            dw_acc.add_(torch.matmul(logits_c.T, z_c))
    return dz, dw_acc


def _measure_cce_regime(
    name: str,
    z_g: torch.Tensor,
    w_g: torch.Tensor,
    targets: torch.Tensor,
    *,
    sort_by_lse: bool = False,
) -> dict[str, Any]:
    n_rows, vocab = z_g.shape[0], w_g.shape[0]
    if sort_by_lse:
        with torch.no_grad():
            _, lse_probe, _, _, _ = triton_cce_ce_forward(z_g, w_g, targets, ignore_index=-100)
            perm = torch.argsort(lse_probe)
            z_g = z_g[perm].contiguous()
            targets = targets[perm].contiguous()

    row_scales = torch.full((n_rows,), 1.0 / max(1, n_rows), device="cuda", dtype=torch.float32)
    with torch.no_grad():
        loss_rows, lse, min_lse, tile_max, tile_has_tgt = triton_cce_ce_forward(z_g, w_g, targets, ignore_index=-100)
        ce_val = float(loss_rows.mean().item())
        skip_map: dict[str, float] = {}
        for eps in (1e-4, 5e-4, 1e-3):
            act = compute_cce_active_tiles(min_lse, tile_max, tile_has_tgt, eps)
            skip_map[f"tile_skip_pct_eps_{eps:g}"] = round(100.0 * (1.0 - float(act.float().mean().item())), 2)
        del loss_rows, lse, min_lse, tile_max, tile_has_tgt

    # Peak VRAM helper
    def _measure_peak(fn) -> float:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        fn()
        torch.cuda.synchronize()
        return round((torch.cuda.max_memory_allocated() - base_alloc) / (1024.0**2), 2)

    # 1. Round 12 Liger Chunked (`chunk=1024`)
    liger_t = _time_fwd_bwd(
        lambda: _liger_ce_fwd(z_g, w_g, targets, 1024),
        lambda ctx: _liger_ce_bwd(z_g, w_g, targets, ctx[0], row_scales, 1024),
    )
    liger_t["peak_extra_mib"] = _measure_peak(
        lambda: _liger_ce_bwd(z_g, w_g, targets, _liger_ce_fwd(z_g, w_g, targets, 1024)[0], row_scales, 1024)
    )

    def _cce_fwd():
        loss_r, lse_c, ml_c, tm_c, th_c = triton_cce_ce_forward(z_g, w_g, targets, ignore_index=-100)
        return loss_r.mean(), lse_c, ml_c, tm_c, th_c

    def _cublas_fwd_with_tiles():
        # Measures true cuBLAS F.linear forward cost paired with sparse backward tiles
        lse_c, loss_r = _liger_ce_fwd(z_g, w_g, targets, 1024)
        return loss_r.mean(), lse_c

    # Time Pure Triton CCE (auto: sparse when skip >= 80% & peaked, else cached-LSE cuBLAS)
    cce_auto_t = _time_fwd_bwd(
        _cce_fwd,
        lambda ctx: triton_cce_ce_backward(
            z_g,
            w_g,
            targets,
            ctx[1],
            row_scales,
            ctx[2],
            ctx[3],
            ctx[4],
            filter_eps=1e-4,
            ignore_index=-100,
            chunk_size=1024,
            force_sparse=False,
            loss_mean_t=ctx[0],
        ),
    )
    cce_auto_t["peak_extra_mib"] = _measure_peak(
        lambda: (lambda c: triton_cce_ce_backward(
            z_g, w_g, targets, c[1], row_scales, c[2], c[3], c[4],
            filter_eps=1e-4, ignore_index=-100, chunk_size=1024, force_sparse=False, loss_mean_t=c[0],
        ))(_cce_fwd())
    )

    # Time Pure Triton CCE with force_sparse=True (True CCE Sparse Backward regardless of 80% threshold)
    cce_sparse_t = _time_fwd_bwd(
        _cce_fwd,
        lambda ctx: triton_cce_ce_backward(
            z_g,
            w_g,
            targets,
            ctx[1],
            row_scales,
            ctx[2],
            ctx[3],
            ctx[4],
            filter_eps=1e-4,
            ignore_index=-100,
            chunk_size=1024,
            force_sparse=True,
            loss_mean_t=ctx[0],
        ),
    )

    # Time cuBLAS Forward alone vs Pure Sparse Backward alone for comparison
    cublas_fwd_t = _time_fwd_bwd(_cublas_fwd_with_tiles, lambda _ctx: None)
    cublas_fwd_plus_sparse_bwd_ms = round(cublas_fwd_t["fwd_ms"] + cce_sparse_t["bwd_ms"], 2)

    return {
        "regime": name,
        "n_rows": n_rows,
        "vocab": vocab,
        "ce_loss": round(ce_val, 4),
        "sorted_by_lse": sort_by_lse,
        **skip_map,
        "round12_liger_chunked": liger_t,
        "true_cce_sparse": cce_sparse_t,
        "true_cce_auto_hybrid": cce_auto_t,
        "cublas_fwd_plus_sparse_bwd_ms": cublas_fwd_plus_sparse_bwd_ms,
        "speedup_auto_vs_liger": round(liger_t["total_ms"] / max(1e-6, cce_auto_t["total_ms"]), 3),
        "speedup_sparse_vs_liger": round(liger_t["total_ms"] / max(1e-6, cce_sparse_t["total_ms"]), 3),
        "fwd_speedup_triton_vs_cublas": round(liger_t["fwd_ms"] / max(1e-6, cce_auto_t["fwd_ms"]), 3),
    }


def benchmark_part_a_cce() -> dict[str, Any]:
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(1220)

    n_rows, dim, vocab = 8192, 960, 65536
    regimes: dict[str, Any] = {}

    # Regime 1: Cold Init (Loss ~ ln(65536) = 11.09)
    z_cold = torch.randn(n_rows, dim, device="cuda", dtype=torch.bfloat16)
    w_cold = (torch.randn(vocab, dim, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    t_cold = torch.randint(0, vocab, (n_rows,), device="cuda", dtype=torch.long)
    regimes["cold_init"] = _measure_cce_regime("cold_init", z_cold, w_cold, t_cold, sort_by_lse=False)
    del z_cold, w_cold, t_cold

    # Regime 2: Peaked Zipfian Synthetic (Loss ~ 3.5-4.2)
    ranks = torch.arange(1, vocab + 1, device="cuda", dtype=torch.float32)
    probs = ranks.pow(-1.12)
    probs = probs / probs.sum()
    t_zipf = torch.multinomial(probs, n_rows, replacement=True)
    w_zipf = torch.nn.functional.normalize(torch.randn(vocab, dim, device="cuda", dtype=torch.float32), dim=-1) * 5.2
    z_zipf = (0.72 * w_zipf[t_zipf] + 0.55 * torch.randn(n_rows, dim, device="cuda", dtype=torch.float32)).to(
        torch.bfloat16
    )
    w_zipf_bf = w_zipf.to(torch.bfloat16).contiguous()
    regimes["peaked_zipf_unsorted"] = _measure_cce_regime(
        "peaked_zipf_unsorted", z_zipf, w_zipf_bf, t_zipf, sort_by_lse=False
    )
    regimes["peaked_zipf_lse_sorted"] = _measure_cce_regime(
        "peaked_zipf_lse_sorted", z_zipf, w_zipf_bf, t_zipf, sort_by_lse=True
    )
    # Regime 2b: Clustered low-noise peaked Zipf (e.g. narrow/domain-grouped tokens inside 64-row blocks -> >90% skip)
    perm_t = torch.argsort(t_zipf)
    t_clust = t_zipf[perm_t].contiguous()
    w_clust_src = torch.nn.functional.normalize(torch.randn(vocab, dim, device="cuda", dtype=torch.float32), dim=-1) * 5.2
    z_clust = (w_clust_src[t_clust] + 0.12 * torch.randn(n_rows, dim, device="cuda", dtype=torch.float32)).to(
        torch.bfloat16
    ).contiguous()
    w_clust_bf = w_clust_src.to(torch.bfloat16).contiguous()
    regimes["peaked_zipf_clustered_high_skip"] = _measure_cce_regime(
        "peaked_zipf_clustered_high_skip", z_clust, w_clust_bf, t_clust, sort_by_lse=False
    )
    del ranks, probs, t_zipf, w_zipf, z_zipf, w_zipf_bf, perm_t, t_clust, w_clust_src, z_clust, w_clust_bf

    # Regime 3: Real 1.0B `diffloop_v2_engram_ja` checkpoint activations on `holdout_ja` (N=8192)
    ckpt_1b = ROOT / "runs" / "colab_ja_showcase_1b" / "runs" / "diffloop_v2_engram_ja" / "model-final-step-00015259.pt"
    ja_holdout = ROOT / "data" / "ja_showcase_1b" / "holdout_ja.uint16.bin"
    if ckpt_1b.exists() and ja_holdout.exists():
        m_1b = load_checkpoint(ckpt_1b, "cuda")
        m_1b.eval()
        toks = np.memmap(ja_holdout, dtype=np.uint16, mode="r")
        rng_np = np.random.default_rng(20261212)
        starts = rng_np.integers(0, len(toks) - 2049, size=4)
        rows_np = np.stack([np.asarray(toks[int(s) : int(s) + 2049], dtype=np.int64) for s in starts])
        batch_t = torch.from_numpy(rows_np).to(device="cuda")
        inp, tgt = batch_t[:, :-1], batch_t[:, 1:]
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            feat_real = m_1b.forward_features(inp, active_loops=2).reshape(n_rows, dim).to(torch.bfloat16).contiguous()
            w_real = m_1b.lm_head.weight.detach().to(torch.bfloat16).contiguous()
            tgt_real = tgt.reshape(n_rows).contiguous()
        del m_1b
        gc.collect()
        torch.cuda.empty_cache()
        regimes["real_1b_ja_unsorted"] = _measure_cce_regime(
            "real_1b_ja_unsorted", feat_real, w_real, tgt_real, sort_by_lse=False
        )
        regimes["real_1b_ja_lse_sorted"] = _measure_cce_regime(
            "real_1b_ja_lse_sorted", feat_real, w_real, tgt_real, sort_by_lse=True
        )
        del feat_real, w_real, tgt_real

    gc.collect()
    torch.cuda.empty_cache()

    # Full-Model Throughput Benchmark (DualCE, MCE s=2, MCE s=4, R2/R3 + compile_blocks)
    torch.manual_seed(123)
    cfg = make_v2_config(cce_filter_eps=1e-4)
    model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.float32)
    model.compile_blocks()
    opt = _make_optimizer(model)

    bsz, accum, seq_len = 4, 2, 2048
    step_toks = bsz * accum * seq_len
    inp = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)
    inp[:, 512] = 2
    inp[:, 1536] = 2
    tgt = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)

    tst_inputs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for s_bag in (2, 4):
        rc = torch.randint(3, cfg.vocab_size, (bsz, s_bag * (seq_len + 1)), device="cuda", dtype=torch.long)
        rc[:, 512] = 2
        tst_inputs[s_bag] = (rc[:, : s_bag * seq_len], rc[:, s_bag:].view(bsz, seq_len, s_bag))

    def _bench_full(step_fn, raw_mult: int = 1) -> dict[str, Any]:
        for _ in range(2):
            step_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        n_rep = 5
        t0 = time.perf_counter()
        for _ in range(n_rep):
            step_fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tok_s = (n_rep * step_toks) / dt
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
        d_out: dict[str, Any] = {
            "tokens_per_sec": round(tok_s, 1),
            "ms_per_microbatch": round((dt / (n_rep * accum)) * 1000.0, 2),
            "peak_vram_mib": round(peak_mib, 1),
        }
        if raw_mult > 1:
            d_out["raw_tokens_per_sec"] = round(tok_s * raw_mult, 1)
        return d_out

    def _std_step(r3: bool, r1: bool) -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ml, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=r3, run_r1=r1)
            ((ml + cfg.loop_mtp_weight * mtp_l) / accum).backward()
        opt.step()

    def _tst_step(s_bag: int) -> None:
        r_in, t_bags = tst_inputs[s_bag]
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ml, _ = model.forward_tst_losses(r_in, t_bags, bag_size=s_bag, tst_decay=0.65)
            (ml / accum).backward()
        opt.step()

    full_model: dict[str, Any] = {
        "R2_run_r1_true": _bench_full(lambda: _std_step(False, True)),
        "R2_run_r1_false": _bench_full(lambda: _std_step(False, False)),
        "R3_run_r1_true": _bench_full(lambda: _std_step(True, True)),
        "R3_run_r1_false": _bench_full(lambda: _std_step(True, False)),
        "TST_v2_s2_R2": _bench_full(lambda: _tst_step(2), raw_mult=2),
        "TST_v2_s4_R2": _bench_full(lambda: _tst_step(4), raw_mult=4),
    }
    for r1_tag, r1_freq in (("r1_every_1", 1.0), ("r1_every_4", 0.25)):
        t_r2 = (
            r1_freq / full_model["R2_run_r1_true"]["tokens_per_sec"]
            + (1.0 - r1_freq) / full_model["R2_run_r1_false"]["tokens_per_sec"]
        )
        t_r3 = (
            r1_freq / full_model["R3_run_r1_true"]["tokens_per_sec"]
            + (1.0 - r1_freq) / full_model["R3_run_r1_false"]["tokens_per_sec"]
        )
        full_model[f"effective_tok_s_p20_{r1_tag}"] = round(1.0 / (0.80 * t_r2 + 0.20 * t_r3), 1)

    r12_ref_p = ROOT / "runs" / "round12_train_speedup" / "speedup_and_tst_ab.json"
    if r12_ref_p.exists():
        r12_data = json.loads(r12_ref_p.read_text(encoding="utf-8"))
        full_model["round12_before_cce"] = r12_data.get("training_breakdown", {})

    # Standalone DualCE & MCE head comparisons (Round 12b CCE Auto vs Liger note: Liger uses F.linear fwd + triton_vocab_*_bwd)
    head_micro: dict[str, Any] = {}
    z_2h = torch.randn(n_rows, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    z_mh = torch.randn(n_rows - 4, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_h = torch.randn(vocab, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    t_h = torch.randint(0, vocab, (n_rows,), device="cuda", dtype=torch.long)
    tm_h = torch.randint(0, vocab, (n_rows - 4,), device="cuda", dtype=torch.long)
    b2_h = torch.randint(0, vocab, (n_rows, 2), device="cuda", dtype=torch.long)
    _, out_w2 = DiffLoopLM.compute_tst_bag_weights(2, 0.65, torch.device("cuda"))

    def _time_h(fn) -> float:
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 8
        for _ in range(n_rep):
            fn()
        torch.cuda.synchronize()
        return round(((time.perf_counter() - t0) / n_rep) * 1000.0, 2)

    def _run_dual():
        z_2h.grad = z_mh.grad = w_h.grad = None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            c, m = _ChunkedLinearDualCEFn.apply(z_2h, t_h, z_mh, tm_h, w_h, None, 1024, -100, 1e-4, False)
        (c + 0.15 * m).backward()

    def _run_mce_s2():
        z_2h.grad = w_h.grad = None
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            mc = _ChunkedLinearMCEFn.apply(z_2h, w_h, b2_h, 1024, -100, None, out_w2, 1e-4, False)
        mc.backward()

    head_micro["cce_DualCE_fwd_bwd_ms"] = _time_h(_run_dual)
    head_micro["cce_WeightedMCE_s2_fwd_bwd_ms"] = _time_h(_run_mce_s2)

    del model, opt, inp, tgt, tst_inputs, z_2h, z_mh, w_h, t_h, tm_h, b2_h
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "lm_head_cce_by_regime": regimes,
        "cce_head_micro": head_micro,
        "full_model_v2": full_model,
    }


def _calibrate_prod_step_sec(*, tst_bag_size: int) -> float:
    """Measure exact per-optimizer-step wall seconds at production batch=4, accum=8."""
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(123)
    cfg = make_v2_config(cce_filter_eps=1e-4)
    model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.float32)
    model.compile_blocks()
    opt = _make_optimizer(model)

    bsz, accum, seq_len = 4, 8, 2048
    is_tst = tst_bag_size > 1
    if is_tst:
        raw_chunk = torch.randint(3, cfg.vocab_size, (bsz, tst_bag_size * (seq_len + 1)), device="cuda", dtype=torch.long)
        raw_in_flat = raw_chunk[:, : tst_bag_size * seq_len]
        tgt_bags = raw_chunk[:, tst_bag_size:].view(bsz, seq_len, tst_bag_size)

        def _one_step(step_i: int) -> None:
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ml, _ = model.forward_tst_losses(raw_in_flat, tgt_bags, bag_size=tst_bag_size, tst_decay=0.65)
                (ml / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    else:
        inp = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)
        tgt = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)

        def _one_step(step_i: int) -> None:
            r3 = (step_i % 5 == 4)
            r1 = (step_i % 4 == 0)
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ml, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=r3, run_r1=r1)
                ((ml + cfg.loop_mtp_weight * mtp_l) / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    for i in range(4):
        _one_step(i)
    torch.cuda.synchronize()
    n_rep = 8
    t0 = time.perf_counter()
    for i in range(n_rep):
        _one_step(i)
    torch.cuda.synchronize()
    sec_per_step = (time.perf_counter() - t0) / n_rep

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return sec_per_step


def _load_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _evaluate_checkpoint_copy_recall(ckpt_path: Path, holdout_ja_bin: Path, tok: Tokenizer) -> dict[str, Any]:
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    m = load_checkpoint(ckpt_path, "cuda")
    m.eval()
    models_map = {"r1": (m, 1), "r2": (m, 2), "r3": (m, 3)}
    copy_1400 = evaluate_ja_1400tok_retrieval(models_map, holdout_ja_bin, tok, "cuda", num_trials=16)
    mqar = evaluate_ja_ad_mqar(models_map, holdout_ja_bin, tok, "cuda", distances=(256, 1024), num_trials=24, batch_size=4)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "ja_1400tok_copy": copy_1400,
        "ja_ad_mqar": mqar,
    }


def run_part_b_tst_v2_ab(out_dir: Path, budget_sec: float = 540.0, bag_size: int = 2) -> dict[str, Any]:
    _check_gpu_idle()
    sec_std = _calibrate_prod_step_sec(tst_bag_size=1)
    sec_tst = _calibrate_prod_step_sec(tst_bag_size=bag_size)

    # Account for ~30s cold compile warmup in standalone process + cooldown R=1 frequency (~2% avg overhead)
    sec_std_eff = sec_std * 1.03
    compile_pad = 30.0 if budget_sec >= 180.0 else 18.0
    eff_budget = max(45.0, budget_sec - compile_pad)
    steps_a = max(30, int(round(eff_budget / sec_std_eff)))
    # 3-stage sandwich: 10% s=1 warmup -> 25% TST v2 -> 65% s=1 recovery
    tst_frac = 0.25
    warmup_frac = 0.10
    steps_b = max(30, int(round(eff_budget / (tst_frac * sec_tst + (1.0 - tst_frac) * sec_std_eff))))

    pretrain_bin = ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin"
    holdout_ja_bin = ROOT / "data" / "ja_showcase_1b" / "holdout_ja.uint16.bin"
    tok_path = ROOT / "data" / "ja_showcase_1b" / "tokenizer.json"
    manifest_p = ROOT / "data" / "ja_showcase_1b" / "dataset_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    ja_bpt = float(manifest.get("holdouts", {}).get("ja", {}).get("utf8_bytes_per_token", 4.69857))
    tok = Tokenizer.from_file(str(tok_path))

    def _run_arm(name: str, max_steps: int, extra_flags: list[str]) -> dict[str, Any]:
        run_dir = out_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_f = run_dir / "metrics.jsonl"
        if metrics_f.exists():
            metrics_f.unlink()
        log_every = max(5, max_steps // 16)
        eval_every = 2 * log_every
        warmup_steps = max(4, int(round(warmup_frac * max_steps)))
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--token-bin", str(pretrain_bin),
            "--val-token-bin", str(holdout_ja_bin),
            "--val-bytes-per-token", f"{ja_bpt:.5f}",
            "--val-holdout-tokens", "0",
            "--output-dir", str(run_dir),
            "--vocab-size", "65536",
            "--dim", "960",
            "--n-heads", "8",
            "--n-kv-heads", "2",
            "--head-dim", "128",
            "--context-length", "2048",
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--num-loops", "3",
            "--end-layers", "2",
            "--attn-mode", "asym_diff",
            "--attn-output-gate", "elem_sigmoid",
            "--attn-subnorm-eps", "1e-4",
            "--rope-theta", "100000.0",
            "--use-fox",
            "--use-eos-doc-reset",
            "--eos-token-id", "2",
            "--kv-mode", "tala_mla",
            "--tala-base-dim", "256",
            "--tala-stage-dim", "64",
            "--tala-rope-dim", "32",
            "--tala-mla-weight-norm",
            "--residual-mode", "diff_attn_res",
            "--multi-exit-residuals",
            "--mlp-hidden-dim", "2080",
            "--mlp-activation", "swiglu",
            "--middle-ffn-mode", "dense",
            "--use-xtoken-bridge",
            "--xtoken-bridge-rank", "256",
            "--use-engram",
            "--engram-v2-init",
            "--engram-scope", "second_stem",
            "--engram-table-size", "524288",
            "--engram-dim", "256",
            "--engram-num-hashes", "4",
            "--engram-orders", "2,3",
            "--engram-lr-mult", "10.0",
            "--mtp-mode", "soft",
            "--loop-mtp-weight", "0.15",
            "--use-chunked-ce",
            "--ce-chunk-tokens", "1024",
            "--cce-filter-eps", "1e-4",
            "--varloop-detached-r1",
            "--varloop-detached-r3-prob", "0.20",
            "--varloop-r1-every", "4",
            "--optimizer", "muon",
            "--turbo-muon",
            "--cautious-wd",
            "--muon-split-concat",
            "--muon-lr", "0.01",
            "--muon-wd", "0.018",
            "--adamw-lr", "3e-4",
            "--weight-decay", "0.1",
            "--schedule", "glide_wsd",
            "--glide-min-mult", "0.35",
            "--wsd-decay-frac", "0.18",
            "--min-lr-ratio", "0.03",
            "--warmup-steps", str(warmup_steps),
            "--batch-size", "4",
            "--grad-accum-steps", "8",
            "--max-steps", str(max_steps),
            "--eval-every", str(eval_every),
            "--eval-context-length", "1024",
            "--eval-batch-size", "4",
            "--eval-batches", "32",
            "--eval-seed", "20260629",
            "--log-every", str(log_every),
            "--save-every", "0",
            "--compile-model",
            "--seed", "123",
            *extra_flags,
        ]
        print(f"[AB Round12b] Launching {name} (max_steps={max_steps}, warmup={warmup_steps}, extra={extra_flags})...", flush=True)
        t_wall0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        wall_sec = time.perf_counter() - t_wall0

        recs = _load_metrics(metrics_f)
        final_rec = recs[-1]
        eval_recs = [r for r in recs if "val_holdout_loss" in r]
        final_ckpt = run_dir / f"model-final-step-{max_steps:08d}.pt"
        copy_recall = _evaluate_checkpoint_copy_recall(final_ckpt, holdout_ja_bin, tok)
        return {
            "max_steps": max_steps,
            "warmup_steps": warmup_steps,
            "total_wall_sec_incl_eval": round(wall_sec, 2),
            "elapsed_train_sec": final_rec.get("elapsed_train_sec"),
            "tokens_forward": final_rec.get("tokens"),
            "raw_tokens_seen": final_rec.get("raw_tokens"),
            "mean_train_tok_s": round(
                float(final_rec["tokens"]) / max(1e-6, float(final_rec["elapsed_train_sec"])), 1
            ),
            "mean_raw_tok_s": round(
                float(final_rec["raw_tokens"]) / max(1e-6, float(final_rec["elapsed_train_sec"])), 1
            ),
            "final_val_holdout_loss_r1": final_rec.get("val_holdout_loss_r1"),
            "final_val_holdout_bpb_r1": final_rec.get("val_holdout_bpb_r1"),
            "final_val_holdout_loss_r2": final_rec.get("val_holdout_loss"),
            "final_val_holdout_bpb_r2": final_rec.get("val_holdout_bpb"),
            "final_val_holdout_loss_r3": final_rec.get("val_holdout_loss_r3"),
            "final_val_holdout_bpb_r3": final_rec.get("val_holdout_bpb_r3"),
            "copy_recall_sanity": copy_recall,
            "eval_trajectory": [
                {
                    "step": r["step"],
                    "elapsed_train_sec": r["elapsed_train_sec"],
                    "tokens": r["tokens"],
                    "raw_tokens": r["raw_tokens"],
                    "tst_active": r.get("tst_active", 0),
                    "val_holdout_loss_r2": r["val_holdout_loss"],
                    "val_holdout_bpb_r2": r.get("val_holdout_bpb"),
                    "val_holdout_loss_r1": r.get("val_holdout_loss_r1"),
                    "val_holdout_loss_r3": r.get("val_holdout_loss_r3"),
                }
                for r in eval_recs
            ],
        }

    arm_a = _run_arm("arm_a_s1_cce", steps_a, [])
    arm_b = _run_arm(
        "arm_b_tst_v2_sandwich",
        steps_b,
        ["--tst-bag-size", str(bag_size), "--tst-frac", str(tst_frac), "--tst-decay", "0.65", "--tst-start-step", "-1"],
    )

    delta_r2_nll = round(float(arm_b["final_val_holdout_loss_r2"]) - float(arm_a["final_val_holdout_loss_r2"]), 5)
    delta_r2_bpb = round(float(arm_b["final_val_holdout_bpb_r2"]) - float(arm_a["final_val_holdout_bpb_r2"]), 5)
    return {
        "budget_sec_target": budget_sec,
        "tst_config": {"bag_size": bag_size, "warmup_frac": warmup_frac, "tst_frac": tst_frac, "recovery_frac": 0.65, "tst_decay": 0.65},
        "calibrated_sec_per_step": {"s1_cce": round(sec_std, 4), "tst_v2_cce": round(sec_tst, 4)},
        "arm_a_s1_cce": arm_a,
        "arm_b_tst_v2_sandwich": arm_b,
        "delta_tst_minus_s1_r2_nll": delta_r2_nll,
        "delta_tst_minus_s1_r2_bpb": delta_r2_bpb,
        "winner": "Arm B (TST v2)" if delta_r2_nll < 0.0 else "Arm A (s=1 CCE)",
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Round 12b: True CCE & TST v2 Sandwich Equal-Wall-Clock Benchmark")
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "round12_train_speedup"))
    p.add_argument("--budget-sec", type=float, default=540.0)
    p.add_argument("--tst-bag-size", type=int, default=2)
    p.add_argument("--skip-part-a", action="store_true")
    p.add_argument("--skip-part-b", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "round12b_cce_and_tst_v2.json"

    report: dict[str, Any] = {}
    if out_json.exists() and (args.skip_part_a or args.skip_part_b):
        try:
            report = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    if not args.skip_part_a:
        print("=== Part A: True CCE Speedup Benchmark (Cold / Zipf / Real 1B JA + Full Model) ===", flush=True)
        report["part_a_cce"] = benchmark_part_a_cce()
        print(json.dumps(report["part_a_cce"], indent=2), flush=True)

    if not args.skip_part_b:
        print(f"=== Part B: TST v2 Sandwich Equal-Wall-Clock A/B ({args.budget_sec}s per arm, s={args.tst_bag_size}) ===", flush=True)
        report["part_b_tst_v2_ab"] = run_part_b_tst_v2_ab(
            out_dir / "round12b_ab", budget_sec=args.budget_sec, bag_size=args.tst_bag_size
        )

    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Round 12b results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
