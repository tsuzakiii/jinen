from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diff_loop_llm.config import DiffLoopConfig
from diff_loop_llm.flops import count_parameters, estimate_diff_loop_flops
from diff_loop_llm.inference import IncrementalDecodeSession
from diff_loop_llm.model import DiffLoopLM


def _load_metrics_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return by_step
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if "step" in rec:
            by_step[int(rec["step"])] = rec
    return by_step


@torch.no_grad()
def benchmark_engram_offload_decode(
    ckpt_path: Path,
    val_bin_path: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = DiffLoopConfig(**raw["config"])
    val_tokens = np.memmap(val_bin_path, dtype=np.uint16, mode="r")

    results: dict[str, Any] = {
        "engram_table_shape": [cfg.engram_table_size, cfg.engram_dim],
        "engram_table_bf16_bytes": cfg.engram_table_size * cfg.engram_dim * 2,
        "engram_table_bf16_mb_decimal": round((cfg.engram_table_size * cfg.engram_dim * 2) / 1e6, 3),
        "engram_table_bf16_mib": round((cfg.engram_table_size * cfg.engram_dim * 2) / (1024.0**2), 3),
        "parity_and_vram": {},
        "decode_benchmarks": {},
    }

    # 1. Exact Model GPU VRAM & Parity comparison: `offload_engram_to_cpu=False` vs `True`
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_alloc = torch.cuda.memory_allocated()

    m_gpu = DiffLoopLM(cfg).to(device=device, dtype=torch.bfloat16)
    m_gpu.load_state_dict(raw["model"])
    m_gpu.eval()
    torch.cuda.synchronize()
    model_vram_with_table_bytes = torch.cuda.memory_allocated() - base_alloc

    prompt_p = torch.from_numpy(np.asarray(val_tokens[: 2 * 64], dtype=np.int64).reshape(2, 64)).to(device=device)
    step_toks = torch.from_numpy(np.asarray(val_tokens[128 : 128 + 2 * 16], dtype=np.int64).reshape(2, 16)).to(
        device=device
    )

    s_on_gpu = IncrementalDecodeSession(
        m_gpu,
        batch_size=2,
        max_seq_len=96,
        active_loops=2,
        dtype=torch.bfloat16,
        device=device,
        use_cuda_graph=True,
        offload_engram_to_cpu=False,
    )
    out_on_gpu = [s_on_gpu.prefill(prompt_p, last_token_only=True)]
    for t_i in range(step_toks.shape[1]):
        out_on_gpu.append(s_on_gpu.decode_step(step_toks[:, t_i : t_i + 1]).clone())
    cat_on_gpu = torch.cat(out_on_gpu, dim=1).cpu()
    del s_on_gpu, m_gpu
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    base_alloc_2 = torch.cuda.memory_allocated()
    m_off = DiffLoopLM(cfg).to(device=device, dtype=torch.bfloat16)
    m_off.load_state_dict(raw["model"])
    m_off.eval()
    # Offload table via IncrementalDecodeSession(..., offload_engram_to_cpu=True) and measure steady model VRAM
    s_off = IncrementalDecodeSession(
        m_off,
        batch_size=2,
        max_seq_len=96,
        active_loops=2,
        dtype=torch.bfloat16,
        device=device,
        use_cuda_graph=True,
        offload_engram_to_cpu=True,
    )
    cache_b = s_off.cache_bytes()["total_cache_bytes"]
    torch.cuda.synchronize()
    total_off_alloc = torch.cuda.memory_allocated() - base_alloc_2
    # Also measure pure model weights on GPU after session teardown (table remains on CPU pinned memory!)
    out_off = [s_off.prefill(prompt_p, last_token_only=True)]
    for t_i in range(step_toks.shape[1]):
        out_off.append(s_off.decode_step(step_toks[:, t_i : t_i + 1]).clone())
    cat_off = torch.cat(out_off, dim=1).cpu()
    del s_off
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    model_vram_offloaded_bytes = torch.cuda.memory_allocated() - base_alloc_2

    vram_saved_bytes = model_vram_with_table_bytes - model_vram_offloaded_bytes
    max_logit_diff = float((cat_on_gpu.float() - cat_off.float()).abs().max().item())
    results["parity_and_vram"] = {
        "model_gpu_vram_on_gpu_mib": round(model_vram_with_table_bytes / (1024.0**2), 3),
        "model_gpu_vram_offloaded_mib": round(model_vram_offloaded_bytes / (1024.0**2), 3),
        "gpu_vram_saved_mib": round(vram_saved_bytes / (1024.0**2), 3),
        "gpu_vram_saved_mb_decimal": round(vram_saved_bytes / 1e6, 3),
        "table_gpu_vram_when_offloaded_mib": 0.0,
        "session_b2_ctx96_total_vram_mib": round(total_off_alloc / (1024.0**2), 3),
        "session_b2_ctx96_kv_fox_cache_mib": round(cache_b / (1024.0**2), 3),
        "cuda_graph_on_vs_offload_max_abs_logit_diff": max_logit_diff,
    }

    # 2. Warmed-up CUDA-Graphed Latency & Throughput (`offload_engram_to_cpu=False` vs `True`)
    configs_to_bench = [
        ("B1_ctx512_R1", 1, 512, 1),
        ("B1_ctx512_R2", 1, 512, 2),
        ("B1_ctx512_R3", 1, 512, 3),
        ("B1_ctx2048_R2", 1, 2048, 2),
        ("B32_ctx1024_R2", 32, 1024, 2),
        ("B32_ctx4096_R2", 32, 4096, 2),
    ]
    del m_off
    gc.collect()
    torch.cuda.empty_cache()

    for offload_mode in (False, True):
        mode_key = "cpu_pinned_offload_0mb" if offload_mode else "gpu_resident_table"
        results["decode_benchmarks"][mode_key] = {}
        m_b = DiffLoopLM(cfg).to(device=device, dtype=torch.bfloat16)
        m_b.load_state_dict(raw["model"])
        m_b.eval()
        for tag, bsz, ctx_len, r_loops in configs_to_bench:
            warmup_steps = 32
            timed_steps = 64
            max_seq = ctx_len + warmup_steps + timed_steps + 8
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            sess = IncrementalDecodeSession(
                m_b,
                batch_size=bsz,
                max_seq_len=max_seq,
                active_loops=r_loops,
                dtype=torch.bfloat16,
                device=device,
                use_cuda_graph=True,
                offload_engram_to_cpu=offload_mode,
            )
            p_np = np.asarray(val_tokens[: bsz * ctx_len], dtype=np.int64).reshape(bsz, ctx_len)
            p_gpu = torch.from_numpy(p_np).to(device=device)
            logits = sess.prefill(p_gpu, last_token_only=True)
            cur_tok = logits.argmax(dim=-1)

            for _ in range(warmup_steps):
                logits = sess.decode_step(cur_tok)
                cur_tok = logits.argmax(dim=-1)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(timed_steps):
                logits = sess.decode_step(cur_tok)
                cur_tok = logits.argmax(dim=-1)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            peak_decode_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
            steady_alloc_mib = torch.cuda.memory_allocated() / (1024.0**2)
            ms_per_step = (elapsed / timed_steps) * 1000.0
            tok_per_sec = (bsz * timed_steps) / max(1e-9, elapsed)
            cb = sess.cache_bytes()

            results["decode_benchmarks"][mode_key][tag] = {
                "batch_size": bsz,
                "context_length": ctx_len,
                "active_loops": r_loops,
                "ms_per_step": round(ms_per_step, 3),
                "tokens_per_sec": round(tok_per_sec, 1),
                "steady_vram_mib": round(steady_alloc_mib, 2),
                "peak_decode_vram_mib": round(peak_decode_mib, 2),
                "pure_kv_bytes_per_tok": cb["kv_bytes_per_token"],
                "total_cache_bytes_per_tok": cb["total_bytes_per_token"],
            }
            del sess
            gc.collect()
            torch.cuda.empty_cache()

        del m_b
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Round 11 Arena B 1,800-step JA pre-verification & zero-VRAM offload benchmark.")
    ap.add_argument("--max-steps", type=int, default=1800)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument(
        "--out-root",
        default=str(ROOT / "runs" / "round11_ja_precheck"),
    )
    args = ap.parse_args()

    out_root = Path(args.out_root)
    run_dir = out_root / "r11a_engram_v2_xtoken_glide_ja"
    out_root.mkdir(parents=True, exist_ok=True)

    pretrain_bin = ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin"
    holdout_ja_bin = ROOT / "data" / "ja_showcase_1b" / "holdout_ja.uint16.bin"

    if not args.skip_train:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "train.py"),
            "--token-bin",
            str(pretrain_bin),
            "--val-token-bin",
            str(holdout_ja_bin),
            "--val-bytes-per-token",
            "4.69857",
            "--val-holdout-tokens",
            "0",
            "--output-dir",
            str(run_dir),
            "--vocab-size",
            "65536",
            "--dim",
            "960",
            "--n-heads",
            "8",
            "--n-kv-heads",
            "2",
            "--head-dim",
            "128",
            "--context-length",
            "2048",
            "--begin-layers",
            "2",
            "--middle-layers",
            "4",
            "--num-loops",
            "3",
            "--end-layers",
            "2",
            "--attn-mode",
            "asym_diff",
            "--attn-output-gate",
            "elem_sigmoid",
            "--attn-subnorm-eps",
            "1e-4",
            "--rope-theta",
            "100000.0",
            "--use-fox",
            "--use-eos-doc-reset",
            "--eos-token-id",
            "2",
            "--kv-mode",
            "tala_mla",
            "--tala-base-dim",
            "256",
            "--tala-stage-dim",
            "64",
            "--tala-rope-dim",
            "32",
            "--tala-mla-weight-norm",
            "--residual-mode",
            "diff_attn_res",
            "--multi-exit-residuals",
            "--mlp-hidden-dim",
            "2080",
            "--mlp-activation",
            "swiglu",
            "--middle-ffn-mode",
            "dense",
            "--use-xtoken-bridge",
            "--xtoken-bridge-rank",
            "256",
            "--use-engram",
            "--engram-v2-init",
            "--engram-scope",
            "second_stem",
            "--engram-table-size",
            "524288",
            "--engram-dim",
            "256",
            "--engram-num-hashes",
            "4",
            "--engram-orders",
            "2,3",
            "--engram-lr-mult",
            "10.0",
            "--mtp-mode",
            "soft",
            "--loop-mtp-weight",
            "0.15",
            "--use-chunked-ce",
            "--ce-chunk-tokens",
            "1024",
            "--varloop-detached-r1",
            "--varloop-detached-r3-prob",
            "0.20",
            "--optimizer",
            "muon",
            "--turbo-muon",
            "--cautious-wd",
            "--muon-split-concat",
            "--muon-lr",
            "0.01",
            "--muon-wd",
            "0.018",
            "--adamw-lr",
            "3e-4",
            "--weight-decay",
            "0.1",
            "--schedule",
            "glide_wsd",
            "--glide-min-mult",
            "0.35",
            "--wsd-decay-frac",
            "0.18",
            "--min-lr-ratio",
            "0.03",
            "--warmup-steps",
            "300",
            "--batch-size",
            "4",
            "--grad-accum-steps",
            "8",
            "--max-steps",
            str(args.max_steps),
            "--eval-every",
            "250",
            "--eval-context-length",
            "1024",
            "--eval-batch-size",
            "4",
            "--eval-batches",
            "32",
            "--eval-seed",
            "20260629",
            "--log-every",
            "50",
            "--save-every",
            "600",
            "--resume-auto",
            "--compile-model",
            "--seed",
            "123",
        ]
        subprocess.run(cmd, check=True)

    final_ckpt = run_dir / f"model-final-step-{args.max_steps:08d}.pt"
    if not final_ckpt.exists():
        raise FileNotFoundError(f"Expected final checkpoint not found: {final_ckpt}")

    # Evaluate Modern 12L and diffloop_r123_ja reference curves + r11a curve
    ref_base = _load_metrics_jsonl(
        ROOT / "runs" / "colab_ja_showcase_1b" / "runs" / "baseline_modern12l_gqa_adamw" / "metrics.jsonl"
    )
    ref_dl = _load_metrics_jsonl(
        ROOT / "runs" / "colab_ja_showcase_1b" / "runs" / "diffloop_r123_ja" / "metrics.jsonl"
    )
    r11_metrics = _load_metrics_jsonl(run_dir / "metrics.jsonl")

    comparison_steps = [250, 500, 750, 1000, 1250, 1500, 1750, args.max_steps]
    trajectory_table: list[dict[str, Any]] = []
    for st in comparison_steps:
        if st not in r11_metrics:
            continue
        m11 = r11_metrics[st]
        mb = ref_base.get(st, {})
        md = ref_dl.get(st, {})
        if "val_holdout_loss" not in m11:
            continue
        trajectory_table.append(
            {
                "step": st,
                "tokens_m": round((st * 65536) / 1e6, 2),
                "lr_mult": m11.get("lr_mult"),
                "modern12l_val_loss": mb.get("val_holdout_loss"),
                "diffloop_v1_r1_val_loss": md.get("val_holdout_loss_r1"),
                "diffloop_v1_r2_val_loss": md.get("val_holdout_loss"),
                "diffloop_v1_r3_val_loss": md.get("val_holdout_loss_r3"),
                "r11a_r1_val_loss": m11.get("val_holdout_loss_r1"),
                "r11a_r2_val_loss": m11.get("val_holdout_loss"),
                "r11a_r3_val_loss": m11.get("val_holdout_loss_r3"),
                "r11a_r2_val_bpb": m11.get("val_holdout_bpb"),
                "r11a_r3_val_bpb": m11.get("val_holdout_bpb_r3"),
                "engram_out_rms": m11.get("engram_out_rms"),
                "engram_gate_mean": m11.get("engram_gate_mean"),
                "engram_table_rms": m11.get("engram_table_rms"),
            }
        )

    engram_rms_trace = [
        {
            "step": st,
            "lr_mult": rec.get("lr_mult"),
            "engram_out_rms": rec.get("engram_out_rms"),
            "engram_gate_mean": rec.get("engram_gate_mean"),
            "engram_table_rms": rec.get("engram_table_rms"),
            "engram_table_max_abs": rec.get("engram_table_max_abs"),
        }
        for st, rec in sorted(r11_metrics.items())
        if "engram_out_rms" in rec
    ]

    # Accounting check at R=1, R=2, R=3
    raw_ckpt = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    cfg_r11 = DiffLoopConfig(**raw_ckpt["config"])
    m_cpu = DiffLoopLM(cfg_r11)
    param_counts = count_parameters(m_cpu)
    del m_cpu
    flops_by_r: dict[str, Any] = {}
    for r_l in (1, 2, 3):
        cfg_r = DiffLoopConfig(**{**raw_ckpt["config"], "num_loops": r_l})
        flops_by_r[f"R{r_l}"] = estimate_diff_loop_flops(cfg_r)

    offload_bench = benchmark_engram_offload_decode(final_ckpt, holdout_ja_bin, device="cuda")

    summary = {
        "run_name": "r11a_engram_v2_xtoken_glide_ja",
        "parameters": param_counts,
        "flops_by_loops": flops_by_r,
        "trajectory_comparison": trajectory_table,
        "engram_rms_trace": engram_rms_trace,
        "zero_vram_offload_benchmark": offload_bench,
    }
    summary_json_path = out_root / "round11_precheck_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    # Render Markdown summary report
    lines = [
        "# Round 11 Arena B Pre-Verification Report (`r11a_engram_v2_xtoken_glide_ja`)",
        "",
        "## 1. Japanese Validation Loss Trajectory (`0 .. 118.0M` Tokens)",
        "",
        "| Step | Tokens | `lr_mult` | `Modern 12L` | `diffloop_v1 (R1 / R2 / R3)` | **`r11a (R1 / R2 / R3)`** | `Δ(r11a R2 - Modern12L)` | `Δ(r11a R3 - v1 R2)` | `engram_out_rms` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in trajectory_table:
        m12 = row["modern12l_val_loss"]
        v1_r1, v1_r2, v1_r3 = row["diffloop_v1_r1_val_loss"], row["diffloop_v1_r2_val_loss"], row["diffloop_v1_r3_val_loss"]
        r11_r1, r11_r2, r11_r3 = row["r11a_r1_val_loss"], row["r11a_r2_val_loss"], row["r11a_r3_val_loss"]
        m12_s = f"{m12:.4f}" if m12 is not None else "—"
        v1_s = f"{v1_r1:.4f} / {v1_r2:.4f} / {v1_r3:.4f}" if v1_r2 is not None else "—"
        r11_s = f"**{r11_r1:.4f} / {r11_r2:.4f} / {r11_r3:.4f}**"
        d_m12 = f"{(r11_r2 - m12):+.4f}" if m12 is not None else "—"
        d_v1 = f"{(r11_r3 - v1_r2):+.4f}" if v1_r2 is not None else "—"
        erms = f"{row['engram_out_rms']:.4f}" if row["engram_out_rms"] is not None else "—"
        lines.append(
            f"| {row['step']} | {row['tokens_m']:.1f}M | {row['lr_mult']:.4f} | {m12_s} | {v1_s} | {r11_s} | {d_m12} | {d_v1} | {erms} |"
        )

    pv = offload_bench["parity_and_vram"]
    lines.extend(
        [
            "",
            "## 2. RTX 4090 Zero-Extra-VRAM CPU-Pinned Engram Offload & CUDA-Graph Decode",
            "",
            f"- Model GPU VRAM (`offload_engram_to_cpu=False`): `{pv['model_gpu_vram_on_gpu_mib']:.2f} MiB`",
            f"- Model GPU VRAM (`offload_engram_to_cpu=True`): **`{pv['model_gpu_vram_offloaded_mib']:.2f} MiB`** (`-{pv['gpu_vram_saved_mib']:.2f} MiB` = **`-{pv['gpu_vram_saved_mb_decimal']:.2f} MB`**, `0.00 MiB` table GPU VRAM)",
            f"- CUDA-Graph Logit Parity (`offload=False` vs `offload=True`): `max |Δ| = {pv['cuda_graph_on_vs_offload_max_abs_logit_diff']:.6f}`",
            "",
            "| Config | GPU-Resident Table (`ms/step`, `tok/s`, `steady MiB`) | CPU-Pinned `0 MB` Offload (`ms/step`, `tok/s`, `steady MiB`) | Pure KV (`B/tok`) | Total Cache (`B/tok`) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    db_gpu = offload_bench["decode_benchmarks"]["gpu_resident_table"]
    db_off = offload_bench["decode_benchmarks"]["cpu_pinned_offload_0mb"]
    for tag in db_gpu:
        g = db_gpu[tag]
        o = db_off[tag]
        lines.append(
            f"| `{tag}` | `{g['ms_per_step']:.2f} ms` / `{g['tokens_per_sec']:.0f} tok/s` / `{g['steady_vram_mib']:.1f} MiB` "
            f"| **`{o['ms_per_step']:.2f} ms` / `{o['tokens_per_sec']:.0f} tok/s` / `{o['steady_vram_mib']:.1f} MiB`** "
            f"| `{o['pure_kv_bytes_per_tok']}` | `{o['total_cache_bytes_per_tok']}` |"
        )

    (out_root / "round11_precheck_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "round11_precheck_complete", "summary_json": str(summary_json_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
