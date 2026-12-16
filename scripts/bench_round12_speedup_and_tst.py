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
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import diff_loop_llm.model as model_mod
from diff_loop_llm.config import DiffLoopConfig
from diff_loop_llm.fox_triton import fox_attention, fox_prune_threshold
from diff_loop_llm.model import (
    DiffLoopLM,
    _ChunkedLinearDualCEFn,
    _ChunkedLinearKLCEFn,
    _ChunkedLinearMCEFn,
    _ChunkedLinearR3R2MTPFn,
    chunked_linear_ce,
)
from diff_loop_llm.optim import HybridMuonAdamW


def _check_gpu_idle() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Round 12 GPU benchmarks.")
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
        raise RuntimeError(f"External CUDA compute process(es) active on GPU; aborting for GPU etiquette: {external}")


def make_v2_config() -> DiffLoopConfig:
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


def run_profiler_audit(out_dir: Path, steps: int = 10) -> dict[str, Any]:
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(123)
    cfg = make_v2_config()
    model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.float32)
    model.compile_blocks()
    opt = _make_optimizer(model)

    bsz, seq_len, accum = 4, 2048, 2
    inp = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)
    inp[:, 512] = 2
    inp[:, 1536] = 2
    tgt = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)

    # Warmup compile for both R=2 and R=3
    for r3_flag in (False, True):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ml, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=r3_flag, run_r1=True)
            ((ml + cfg.loop_mtp_weight * mtp_l) / accum).backward()
        opt.step()
    torch.cuda.synchronize()

    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts, record_shapes=False, profile_memory=False) as prof:
        for st in range(steps):
            r3_flag = (st % 5 == 4)
            r1_flag = (st % 4 == 0)
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ml, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=r3_flag, run_r1=r1_flag)
                ((ml + cfg.loop_mtp_weight * mtp_l) / accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            prof.step()
    torch.cuda.synchronize()

    table_str = prof.key_averages().table(sort_by="cuda_time_total", row_limit=30)
    (out_dir / "profiler_top30.txt").write_text(table_str, encoding="utf-8")
    print(table_str, flush=True)

    events = sorted(prof.key_averages(), key=lambda e: e.device_time_total, reverse=True)[:30]
    top_ops = [
        {
            "key": e.key,
            "count": int(e.count),
            "cuda_time_total_ms": round(e.device_time_total / 1000.0, 3),
            "self_cuda_time_ms": round(e.self_device_time_total / 1000.0, 3),
            "cpu_time_total_ms": round(e.cpu_time_total / 1000.0, 3),
        }
        for e in events
    ]
    del model, opt, inp, tgt
    gc.collect()
    torch.cuda.empty_cache()
    return {"profile_steps": steps, "top_cuda_ops": top_ops}


def benchmark_lm_head_micro() -> dict[str, Any]:
    """Compare eager PyTorch vs fused Triton 65k-vocab CE/KL/MCE kernels on identical tensors."""
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(1206)
    bsz_tok, dim, vocab, chunk_sz = 8192, 960, 65536, 1024
    z3 = torch.randn(bsz_tok, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    z2 = torch.randn(bsz_tok, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    zm = torch.randn(bsz_tok - 4, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(vocab, dim, device="cuda", dtype=torch.float32, requires_grad=True)
    tgt = torch.randint(0, vocab, (bsz_tok,), device="cuda", dtype=torch.long)
    tgt_m = torch.randint(0, vocab, (bsz_tok - 4,), device="cuda", dtype=torch.long)
    bags = torch.randint(0, vocab, (bsz_tok, 4), device="cuda", dtype=torch.long)

    orig_flag = model_mod.HAS_VOCAB_TRITON
    out: dict[str, Any] = {}
    try:
        for flag, tag in ((False, "eager_pytorch"), (True, "triton_fused_vocab")):
            model_mod.HAS_VOCAB_TRITON = flag
            sub: dict[str, float] = {}

            def _bench(name: str, fn) -> float:
                for _ in range(2):
                    fn()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_rep = 8
                for _ in range(n_rep):
                    fn()
                torch.cuda.synchronize()
                return round(((time.perf_counter() - t0) / n_rep) * 1000.0, 2)

            def _dual() -> None:
                z2.grad = zm.grad = w.grad = None
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    c, m = _ChunkedLinearDualCEFn.apply(z2, tgt, zm, tgt_m, w, None, chunk_sz, -100)
                (c + 0.15 * m).backward()

            def _r3r2() -> None:
                z3.grad = z2.grad = zm.grad = w.grad = None
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    c3, c2, kl, m = _ChunkedLinearR3R2MTPFn.apply(
                        z3, z2, tgt, zm, tgt_m, w, None, True, True, chunk_sz, -100
                    )
                (0.5 * c3 + 0.5 * c2 + 0.15 * kl + 0.15 * m).backward()

            def _mce() -> None:
                z2.grad = w.grad = None
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mc = _ChunkedLinearMCEFn.apply(z2, w, bags, chunk_sz, -100, None)
                mc.backward()

            sub["DualCE_fwd_bwd_ms"] = _bench("dual", _dual)
            sub["R3R2MTP_fwd_bwd_ms"] = _bench("r3r2", _r3r2)
            sub["MCE_tst_fwd_bwd_ms"] = _bench("mce", _mce)
            out[tag] = sub
    finally:
        model_mod.HAS_VOCAB_TRITON = orig_flag

    out["speedup"] = {
        k: round(out["eager_pytorch"][k] / max(1e-6, out["triton_fused_vocab"][k]), 3)
        for k in ("DualCE_fwd_bwd_ms", "R3R2MTP_fwd_bwd_ms", "MCE_tst_fwd_bwd_ms")
    }
    del z3, z2, zm, w, tgt, tgt_m, bags
    gc.collect()
    torch.cuda.empty_cache()
    return out


def benchmark_fox_micro() -> dict[str, Any]:
    _check_gpu_idle()
    torch.manual_seed(1205)
    bsz, h_q, h_kv, seq_len, hd = 4, 10, 2, 2048, 128
    q = torch.randn(bsz, h_q, seq_len, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(bsz, h_kv, seq_len, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(bsz, h_kv, seq_len, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lf = torch.full((bsz, h_q, seq_len), -0.02, device="cuda", dtype=torch.float32)
    lf[:, :, 512] = -80.0
    lf[:, :, 1024] = -80.0
    lf[:, :, 1536] = -80.0
    c = torch.cumsum(lf, dim=-1).detach().requires_grad_(True)
    do = torch.randn_like(q)

    res: dict[str, Any] = {}
    for thresh, label in ((-1.0e9, "unpruned_full_loop"), (-24.0, "interval_bounds_exp2_pruned")):
        with fox_prune_threshold(thresh):
            for _ in range(5):
                q.grad = k.grad = v.grad = c.grad = None
                o = fox_attention(q, k, v, c, prefer_triton=True)
                (o * do).sum().backward()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_rep = 20
            for _ in range(n_rep):
                q.grad = k.grad = v.grad = c.grad = None
                o = fox_attention(q, k, v, c, prefer_triton=True)
                (o * do).sum().backward()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / n_rep
            res[label] = {"fwd_bwd_ms": round(dt * 1000.0, 3)}
    res["speedup_vs_unpruned"] = round(
        res["unpruned_full_loop"]["fwd_bwd_ms"] / max(1e-6, res["interval_bounds_exp2_pruned"]["fwd_bwd_ms"]),
        3,
    )
    del q, k, v, c, lf, do
    gc.collect()
    torch.cuda.empty_cache()
    return res


def benchmark_training_breakdown() -> dict[str, Any]:
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(123)
    cfg = make_v2_config()
    model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.float32)
    model.compile_blocks()
    opt = _make_optimizer(model)

    bsz, accum, seq_len = 4, 2, 2048
    step_toks = bsz * accum * seq_len
    inp = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)
    inp[:, 512] = 2
    inp[:, 1536] = 2
    tgt = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=torch.long)

    s_bag = 4
    raw_chunk = torch.randint(3, cfg.vocab_size, (bsz, s_bag * (seq_len + 1)), device="cuda", dtype=torch.long)
    raw_chunk[:, 512] = 2
    raw_chunk[:, 2048] = 2
    raw_chunk[:, 4096] = 2
    raw_chunk[:, 6144] = 2
    raw_in_flat = raw_chunk[:, : s_bag * seq_len]
    tgt_bags = raw_chunk[:, s_bag:].view(bsz, seq_len, s_bag)

    def _time_fn(label: str, step_fn, raw_mult: int = 1) -> dict[str, Any]:
        for _ in range(2):
            step_fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        n_timed = 5
        t0 = time.perf_counter()
        for _ in range(n_timed):
            step_fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tok_s = (n_timed * step_toks) / dt
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
        entry: dict[str, Any] = {
            "tokens_per_sec": round(tok_s, 1),
            "ms_per_microbatch": round((dt / (n_timed * accum)) * 1000.0, 2),
            "peak_vram_mib": round(peak_mib, 1),
        }
        if raw_mult > 1:
            entry["raw_tokens_per_sec"] = round(tok_s * raw_mult, 1)
        return entry

    def _step_std(run_r3: bool, run_r1: bool) -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ml, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=run_r3, run_r1=run_r1)
            ((ml + cfg.loop_mtp_weight * mtp_l) / accum).backward()
        opt.step()

    def _step_tst() -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                ml, _ = model.forward_tst_losses(raw_in_flat, tgt_bags, bag_size=s_bag)
            (ml / accum).backward()
        opt.step()

    out: dict[str, Any] = {}
    out["R2_run_r1_true"] = _time_fn("R2_run_r1_true", lambda: _step_std(False, True))
    out["R2_run_r1_false"] = _time_fn("R2_run_r1_false", lambda: _step_std(False, False))
    out["R3_run_r1_true"] = _time_fn("R3_run_r1_true", lambda: _step_std(True, True))
    out["R3_run_r1_false"] = _time_fn("R3_run_r1_false", lambda: _step_std(True, False))
    out["TST_s4_R2"] = _time_fn("TST_s4_R2", _step_tst, raw_mult=s_bag)

    # Effective blended throughput (p20 = 80% R=2 + 20% R=3; p35 = 65% R=2 + 35% R=3)
    for r1_tag, r1_freq in (("r1_every_1", 1.0), ("r1_every_4", 0.25)):
        t_r2 = (
            r1_freq / out["R2_run_r1_true"]["tokens_per_sec"]
            + (1.0 - r1_freq) / out["R2_run_r1_false"]["tokens_per_sec"]
        )
        t_r3 = (
            r1_freq / out["R3_run_r1_true"]["tokens_per_sec"]
            + (1.0 - r1_freq) / out["R3_run_r1_false"]["tokens_per_sec"]
        )
        out[f"effective_tok_s_p20_{r1_tag}"] = round(1.0 / (0.80 * t_r2 + 0.20 * t_r3), 1)
        out[f"effective_tok_s_p35_{r1_tag}"] = round(1.0 / (0.65 * t_r2 + 0.35 * t_r3), 1)

    # Load Round 11 baseline ("after" of Round 11 = "before" of Round 12)
    r11_bench_p = ROOT / "runs" / "round11_ja_precheck" / "kernel_fusion_bench.json"
    if r11_bench_p.exists():
        r11_data = json.loads(r11_bench_p.read_text(encoding="utf-8"))
        out["round11_before"] = r11_data.get("after", {}).get("training", {})

    del model, opt, inp, tgt, raw_chunk, raw_in_flat, tgt_bags
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _calibrate_step_sec(is_tst: bool) -> float:
    """Measure exact per-optimizer-step wall seconds at production batch=4, accum=8."""
    _check_gpu_idle()
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(123)
    cfg = make_v2_config()
    model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.float32)
    model.compile_blocks()
    opt = _make_optimizer(model)

    bsz, accum, seq_len = 4, 8, 2048
    if is_tst:
        s_bag = 4
        raw_chunk = torch.randint(3, cfg.vocab_size, (bsz, s_bag * (seq_len + 1)), device="cuda", dtype=torch.long)
        raw_in_flat = raw_chunk[:, : s_bag * seq_len]
        tgt_bags = raw_chunk[:, s_bag:].view(bsz, seq_len, s_bag)

        def _one_step(step_i: int) -> None:
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ml, _ = model.forward_tst_losses(raw_in_flat, tgt_bags, bag_size=s_bag)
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

    for i in range(5):
        _one_step(i)
    torch.cuda.synchronize()
    n_rep = 10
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


def run_ab_experiment(out_dir: Path, budget_sec: float = 240.0) -> dict[str, Any]:
    _check_gpu_idle()
    sec_std = _calibrate_step_sec(is_tst=False)
    sec_tst = _calibrate_step_sec(is_tst=True)

    # Adjust for cold compile warmup inside train_sec (~30s for s=1 first process, ~16s for TST->s=1)
    # and cooldown R=1 frequency (~39% overall R=1 rate vs 25% calibrated).
    sec_std_eff = sec_std * 1.04
    eff_budget_a = max(60.0, budget_sec - 30.0)
    eff_budget_b = max(60.0, budget_sec - 16.0)
    steps_a = max(20, int(round(eff_budget_a / sec_std_eff)))
    steps_b = max(20, int(round(eff_budget_b / (0.30 * sec_tst + 0.70 * sec_std_eff))))

    pretrain_bin = ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin"
    holdout_ja_bin = ROOT / "data" / "ja_showcase_1b" / "holdout_ja.uint16.bin"
    manifest_p = ROOT / "data" / "ja_showcase_1b" / "dataset_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    ja_bpt = float(manifest.get("holdouts", {}).get("ja", {}).get("utf8_bytes_per_token", 4.69857))

    def _launch_arm(name: str, max_steps: int, extra_flags: list[str]) -> dict[str, Any]:
        run_dir = out_dir / name
        run_dir.mkdir(parents=True, exist_ok=True)
        metrics_f = run_dir / "metrics.jsonl"
        if metrics_f.exists():
            metrics_f.unlink()
        log_every = max(5, max_steps // 12)
        eval_every = 3 * log_every
        warmup = max(5, int(round(0.15 * max_steps)))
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
            "--warmup-steps", str(warmup),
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
        print(f"[AB] Launching {name} (max_steps={max_steps}, extra={extra_flags})...", flush=True)
        t_wall0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        wall_sec = time.perf_counter() - t_wall0
        recs = _load_metrics(run_dir / "metrics.jsonl")
        final_rec = recs[-1]
        eval_recs = [r for r in recs if "val_holdout_loss" in r]
        return {
            "max_steps": max_steps,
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
            "final_val_holdout_loss_r2": final_rec.get("val_holdout_loss"),
            "final_val_holdout_bpb_r2": final_rec.get("val_holdout_bpb"),
            "final_val_holdout_loss_r1": final_rec.get("val_holdout_loss_r1"),
            "final_val_holdout_loss_r3": final_rec.get("val_holdout_loss_r3"),
            "final_val_holdout_bpb_r3": final_rec.get("val_holdout_bpb_r3"),
            "eval_trajectory": [
                {
                    "step": r["step"],
                    "elapsed_train_sec": r["elapsed_train_sec"],
                    "raw_tokens": r["raw_tokens"],
                    "tst_active": r.get("tst_active", 0),
                    "val_holdout_loss": r["val_holdout_loss"],
                    "val_holdout_bpb": r.get("val_holdout_bpb"),
                    "val_holdout_loss_r1": r.get("val_holdout_loss_r1"),
                    "val_holdout_loss_r3": r.get("val_holdout_loss_r3"),
                }
                for r in eval_recs
            ],
        }

    arm_a = _launch_arm("arm_a_fast_s1", steps_a, [])
    arm_b = _launch_arm("arm_b_tst_s4_frac30", steps_b, ["--tst-bag-size", "4", "--tst-frac", "0.30"])
    return {
        "budget_sec": budget_sec,
        "calibrated_sec_per_step_std": round(sec_std, 4),
        "calibrated_sec_per_step_tst": round(sec_tst, 4),
        "arm_a_fast_s1": arm_a,
        "arm_b_tst_s4_frac30": arm_b,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["profile", "bench", "ab", "all"], default="all")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "round12_train_speedup"))
    ap.add_argument("--budget-sec", type=float, default=240.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "speedup_and_tst_ab.json"
    payload: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    if args.mode in ("profile", "all"):
        payload["profiler"] = run_profiler_audit(out_dir)
        out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    if args.mode in ("bench", "all"):
        payload["fox_micro"] = benchmark_fox_micro()
        payload["lm_head_fusion_micro"] = benchmark_lm_head_micro()
        payload["training_breakdown"] = benchmark_training_breakdown()
        out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    if args.mode in ("ab", "all"):
        payload["ab_experiment"] = run_ab_experiment(out_dir, budget_sec=args.budget_sec)
        out_json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
