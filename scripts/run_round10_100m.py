from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import IncrementalDecodeSession  # noqa: E402
from eval_and_ablate import load_checkpoint, sample_batch  # noqa: E402


def _throughput_breakdown(metrics_path: Path) -> dict[str, float | None]:
    if not metrics_path.exists():
        return {"overall_tps": None}
    steady_vals: list[float] = []
    all_vals: list[float] = []
    for raw_line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        tps = rec.get("window_tokens_per_sec")
        if tps is None:
            continue
        val = float(tps)
        step = int(rec.get("step", 0))
        all_vals.append(val)
        if step > 1:
            steady_vals.append(val)
    chosen = steady_vals if steady_vals else all_vals
    return {
        "overall_tps": float(np.mean(chosen)) if chosen else None,
    }


@torch.no_grad()
def _evaluate_mtp_kv_and_throughput(
    ordered_ckpts: list[tuple[str, Path, int | None]],
    token_bin: Path,
    val_holdout_tokens: int = 2_000_000,
    num_batches: int = 16,
    batch_size: int = 2,
    context_length: int = 512,
    seed: int = 20260629,
) -> dict[str, dict[str, Any]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = device.startswith("cuda")
    full_tokens = np.memmap(token_bin, dtype=np.uint16, mode="r")
    val_tokens = full_tokens[-val_holdout_tokens:] if val_holdout_tokens > 0 else full_tokens

    rng = np.random.default_rng(seed)
    shared_inputs = [
        sample_batch(val_tokens, context_length, batch_size, rng, device)[0]
        for _ in range(num_batches)
    ]

    summary: dict[str, dict[str, Any]] = {}
    cached_path: Path | None = None
    cached_model = None

    try:
        for name, ckpt_path, act_loops in ordered_ckpts:
            metrics_path = ckpt_path.parent / "metrics.jsonl"
            tp_info = _throughput_breakdown(metrics_path)
            if cached_path != ckpt_path:
                if cached_model is not None:
                    del cached_model
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                cached_model = load_checkpoint(ckpt_path, device)
                cached_path = ckpt_path
            assert cached_model is not None
            has_mtp = cached_model.mtp_proj is not None
            spec_list: list[float] = []
            gt2_list: list[float] = []
            ntp1_list: list[float] = []

            if has_mtp:
                for inp in shared_inputs:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        acc = cached_model.evaluate_mtp_draft_acceptance(inp, active_loops=act_loops)
                    spec_list.append(acc["spec_accept_top1"])
                    gt2_list.append(acc["gt_2ahead_top1"])
                    ntp1_list.append(acc["ntp_top1_acc"])

            kv_bpt: int | None = None
            tot_bpt: int | None = None
            try:
                sess = IncrementalDecodeSession(
                    cached_model,
                    batch_size=1,
                    max_seq_len=64,
                    active_loops=act_loops,
                    dtype=(torch.bfloat16 if amp_enabled else torch.float32),
                    device=device,
                    use_cuda_graph=False,
                )
                cb = sess.cache_bytes()
                kv_bpt = int(cb["kv_bytes_per_token"])
                tot_bpt = int(cb["total_bytes_per_token"])
                del sess
            except Exception:
                pass

            mean_tps = tp_info["overall_tps"]
            summary[name] = {
                "has_mtp": has_mtp,
                "active_loops": cached_model.config.num_loops if act_loops is None else act_loops,
                "mtp_mode": cached_model.config.resolved_mtp_mode,
                "kv_bytes_per_token": kv_bpt,
                "total_cache_bytes_per_token": tot_bpt,
                "mean_window_tokens_per_sec": round(mean_tps, 1) if mean_tps is not None else None,
                "spec_accept_top1": round(float(np.mean(spec_list)), 5) if spec_list else None,
                "gt_2ahead_top1": round(float(np.mean(gt2_list)), 5) if gt2_list else None,
                "ntp_top1_acc": round(float(np.mean(ntp1_list)), 5) if ntp1_list else None,
            }
    finally:
        if cached_model is not None:
            del cached_model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return summary


def main() -> None:
    all_variants = [
        "r10a_nonloop_12l_r9stack",
        "r10b_nonloop_8l_r9stack",
        "r10c_wsd_hybrid_varloop_r123",
        "r10d_canon_qk_r9a",
        "r10e_delta_mla_rowfox_r123",
    ]
    p = argparse.ArgumentParser(
        description=(
            "Round 10 (5 Decisive Post-Round-9B Controls & Loop-Native Fusions + Repaired 6-Axis Holistic Audit v2): "
            "1. `r10a_nonloop_12l_r9stack` (Fair Iso-FLOP 12L Modern Non-Loop Baseline w/ 100%% r9a stack) "
            "2. `r10b_nonloop_8l_r9stack` (Fair Iso-Param 8L Modern Non-Loop Baseline w/ 100%% r9a stack) "
            "3. `r10c_wsd_hybrid_varloop_r123` (Peak-LR WSD 0.18 + Fast 80/20 Hybrid R={1,2,3}) "
            "4. `r10d_canon_qk_r9a` (Address-Scoped <EOS>-Masked Canon-QK: QK-only 3-tap conv, V & h_t unmixed) "
            "5. `r10e_delta_mla_rowfox_r123` (Loop-Shared Delta-MLA KV [2,368 B/tok invariant to R!] + Query-Row Temp FoX)."
        )
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round10_100m",
    )
    p.add_argument(
        "--round9-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round9_100m",
    )
    p.add_argument(
        "--fox-tala-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3a_100m\fox_tala\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--nonloop-12l-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round6_100m\nonloop_12l_isoflop\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--r7a-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round7_100m\r7a_wide128_gated_mla\model-final-step-00012208.pt",
    )
    p.add_argument("--steps", type=int, default=12_208)
    p.add_argument("--skip-holistic", action="store_true")
    p.add_argument("--smoke-eval", action="store_true", help="Fast lightweight eval settings for 3-step smoke verification")
    p.add_argument(
        "--variants",
        nargs="+",
        default=all_variants,
        choices=all_variants,
    )
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    r9_root = Path(args.round9_root)
    run_root.mkdir(parents=True, exist_ok=True)
    steps = int(args.steps)
    warmup = min(200, max(1, steps // 3))

    r9_common_stack = [
        "--vocab-size", "32000",
        "--dim", "960",
        "--n-heads", "8",
        "--n-kv-heads", "2",
        "--head-dim", "128",
        "--attn-mode", "asym_diff",
        "--rope-theta", "100000.0",
        "--use-fox",
        "--attn-subnorm-eps", "1e-4",
        "--attn-output-gate", "elem_sigmoid",
        "--kv-mode", "tala_mla",
        "--tala-base-dim", "256",
        "--tala-stage-dim", "64",
        "--tala-rope-dim", "32",
        "--tala-mla-weight-norm",
        "--residual-mode", "diff_attn_res",
        "--mlp-activation", "swiglu",
        "--mlp-hidden-dim", "2080",
        "--middle-ffn-mode", "dense",
        "--mtp-mode", "soft",
        "--loop-mtp-weight", "0.15",
        "--use-eos-doc-reset",
        "--use-chunked-ce",
        "--optimizer", "muon",
        "--turbo-muon",
        "--cautious-wd",
        "--muon-wd", "0.018",
        "--muon-split-concat",
        "--muon-lr", "0.01",
        "--adamw-lr", "3e-4",
        "--weight-decay", "0.1",
        "--warmup-steps", str(warmup),
        "--min-lr-ratio", "0.05",
        "--compile-model",
    ]

    variant_flags: dict[str, list[str]] = {
        "r10a_nonloop_12l_r9stack": [
            *r9_common_stack,
            "--begin-layers", "2",
            "--middle-layers", "8",
            "--end-layers", "2",
            "--num-loops", "1",
            "--schedule", "cosine",
        ],
        "r10b_nonloop_8l_r9stack": [
            *r9_common_stack,
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--end-layers", "2",
            "--num-loops", "1",
            "--schedule", "cosine",
        ],
        "r10c_wsd_hybrid_varloop_r123": [
            *r9_common_stack,
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--end-layers", "2",
            "--num-loops", "3",
            "--multi-exit-residuals",
            "--schedule", "wsd",
            "--wsd-decay-frac", "0.18",
            "--varloop-hybrid-prob", "0.20",
        ],
        "r10d_canon_qk_r9a": [
            *r9_common_stack,
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--end-layers", "2",
            "--num-loops", "2",
            "--use-canon-qk",
            "--schedule", "cosine",
        ],
        "r10e_delta_mla_rowfox_r123": [
            *r9_common_stack,
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--end-layers", "2",
            "--num-loops", "3",
            "--multi-exit-residuals",
            "--use-loop-shared-mla",
            "--use-row-fox-temp",
            "--schedule", "wsd",
            "--wsd-decay-frac", "0.18",
            "--varloop-hybrid-prob", "0.20",
        ],
    }

    # 1. Sequentially train missing Round 10 variants (strictly 1 GPU process at a time!)
    for name in args.variants:
        out_dir = run_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        final_ckpt = out_dir / f"model-final-step-{steps:08d}.pt"
        if not final_ckpt.exists():
            cmd = [
                sys.executable,
                str(repo_dir / "scripts" / "train.py"),
                "--token-bin", args.token_bin,
                "--output-dir", str(out_dir),
                "--batch-size", "4" if not args.smoke_eval else "2",
                "--grad-accum-steps", "1",
                "--context-length", "2048" if not args.smoke_eval else "256",
                "--max-steps", str(steps),
                "--val-holdout-tokens", "2000000",
                "--seed", "123",
                "--eval-seed", "20260629",
                "--eval-batches", "64" if not args.smoke_eval else "2",
                "--log-every", "200" if steps >= 200 else "1",
                "--eval-every", "2000" if steps >= 2000 else str(steps),
                "--save-every", "2000" if steps >= 2000 else str(max(1, steps)),
                "--resume-auto",
                *variant_flags[name],
            ]
            print(f"[Round 10 Launching {name}] {' '.join(cmd)}", flush=True)
            with (out_dir / "train_stdout.log").open("a", encoding="utf-8") as out_fp, (
                out_dir / "train_stderr.log"
            ).open("a", encoding="utf-8") as err_fp:
                subprocess.run(cmd, stdout=out_fp, stderr=err_fp, check=True)
            print(f"[Round 10 Completed {name}] -> {final_ckpt}", flush=True)

    # 2. Assemble Round 6-9B Flagship References + Round 10 Checkpoints
    ckpts: list[str] = []
    retrieval_ckpts: list[str] = []
    ordered_ckpt_specs: list[tuple[str, Path, int | None]] = []

    def _add_ckpt_entry(label: str, path: Path, loops: int | None = None) -> None:
        if not path.exists():
            return
        spec_str = f"{label}={path}@{loops}" if loops is not None else f"{label}={path}"
        ckpts.extend(["--checkpoint", spec_str])
        retrieval_ckpts.extend(["--checkpoint", spec_str])
        ordered_ckpt_specs.append((label, path, loops))

    r9_std_step = 12_208
    if not args.smoke_eval:
        _add_ckpt_entry("nonloop_12l_isoflop", Path(args.nonloop_12l_ckpt))
        _add_ckpt_entry("fox_tala", Path(args.fox_tala_ckpt))
        _add_ckpt_entry("r7a_wide128_gated_mla", Path(args.r7a_ckpt))
        _add_ckpt_entry("r9a_fused_turbo_base", r9_root / "r9a_fused_turbo_base" / f"model-final-step-{r9_std_step:08d}.pt")
        r9d_pt = r9_root / "r9d_distill_varloop_r123" / f"model-final-step-{r9_std_step:08d}.pt"
        for r_eval in (1, 2, 3):
            _add_ckpt_entry(f"r9d_distill_varloop_r123@{r_eval}", r9d_pt, r_eval)
        _add_ckpt_entry("r9e_additive_xtoken_bridge", r9_root / "r9e_additive_xtoken_bridge" / f"model-final-step-{r9_std_step:08d}.pt")
        r9i_pt = r9_root / "r9i_late_varloop_curriculum" / f"model-final-step-{r9_std_step:08d}.pt"
        for r_eval in (1, 2, 3):
            _add_ckpt_entry(f"r9i_late_varloop_curriculum@{r_eval}", r9i_pt, r_eval)

    for name in args.variants:
        final_ckpt = run_root / name / f"model-final-step-{steps:08d}.pt"
        if name in {"r10c_wsd_hybrid_varloop_r123", "r10e_delta_mla_rowfox_r123"}:
            for r_eval in (1, 2, 3):
                _add_ckpt_entry(f"{name}@{r_eval}", final_ckpt, r_eval)
        else:
            _add_ckpt_entry(name, final_ckpt)

    eval_batches_cnt = "4" if args.smoke_eval else "64"
    eval_holdout_json = run_root / "round10_eval_holdout.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_and_ablate.py"),
            "--token-bin", args.token_bin,
            "--val-holdout-tokens", "2000000",
            "--context-length", "512" if not args.smoke_eval else "256",
            "--batch-size", "2",
            "--eval-batches", eval_batches_cnt,
            "--seed", "20260629",
            "--out", str(eval_holdout_json),
            *ckpts,
        ],
        check=True,
    )

    eval_legacy_json = run_root / "round10_eval_legacy.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_and_ablate.py"),
            "--token-bin", args.token_bin,
            "--val-holdout-tokens", "0",
            "--context-length", "512" if not args.smoke_eval else "256",
            "--batch-size", "2",
            "--eval-batches", eval_batches_cnt,
            "--seed", "20260629",
            "--out", str(eval_legacy_json),
            *ckpts,
        ],
        check=True,
    )

    retrieval_json = run_root / "round10_retrieval_probe.json"
    ret_cmd = [
        sys.executable,
        str(repo_dir / "scripts" / "eval_fox_retrieval.py"),
        "--token-bin", args.token_bin,
        "--val-holdout-tokens", "2000000",
        "--out", str(retrieval_json),
        *retrieval_ckpts,
    ]
    subprocess.run(ret_cmd, check=True)

    mtp_tp_data = _evaluate_mtp_kv_and_throughput(
        ordered_ckpt_specs,
        Path(args.token_bin),
        val_holdout_tokens=2_000_000,
        num_batches=(2 if args.smoke_eval else 16),
        batch_size=2,
        context_length=(256 if args.smoke_eval else 512),
        seed=20260629,
    )

    hold_data = json.loads(eval_holdout_json.read_text(encoding="utf-8"))
    leg_by_name = {r["name"]: r for r in json.loads(eval_legacy_json.read_text(encoding="utf-8"))["results"]}
    ret_data = json.loads(retrieval_json.read_text(encoding="utf-8"))

    summary_payload = {
        "steps": steps,
        "holdout": hold_data,
        "legacy": json.loads(eval_legacy_json.read_text(encoding="utf-8")),
        "retrieval": ret_data,
        "mtp_kv_and_throughput": mtp_tp_data,
    }
    summary_json_path = run_root / "round10_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8")

    lines = [
        "# Round 10 Report (`Modern Non-Loop H0 Controls, WSD+Hybrid VarLoop, Canon-QK & Loop-Shared Delta-MLA + Row-FoX`)",
        "",
        "- **`r10a_nonloop_12l_r9stack`**: Fair Iso-FLOP (`352.6M` FLOPs, `145.0M` active params) 12-unique-layer Non-Loop Baseline carrying 100% of `r9a`'s stack (`Wide-128 Gated TALA-MLA + FoX [-80 EOS] + 1G Diff-AttnRes + Soft-MTP + Batched Turbo-Muon/CWD + Chunked-CE`).",
        "- **`r10b_nonloop_8l_r9stack`**: Fair Iso-Param (`106.9M` active params, `249.6M` FLOPs) 8-unique-layer Non-Loop Baseline carrying 100% of `r9a`'s stack.",
        "- **`r10c_wsd_hybrid_varloop_r123`**: `107.35M` `num_loops=3, multi_exit_residuals=True` trained with Peak-LR `WSD` (`wsd_decay_frac=0.18`) + `80/20` Hybrid Variable-Loop (`80%` single-sampled `R in {1:0.15, 2:0.50, 3:0.35}` + `20%` 3-exit aligned CE+KL+SoftMTP).",
        "- **`r10d_canon_qk_r9a`**: Address-Scoped `<EOS>`-Masked `Canon-QK` (`kernel_size=3`, zero-init `tanh(g)` gate) strictly on `Q` & `K` inputs (`V` and residual stream `h_t` 100% unmixed).",
        "- **`r10e_delta_mla_rowfox_r123`**: Loop-Shared `Delta-MLA` KV (Loops `r>=1` reuse Loop 0's `(stage_kv, k_pe, cum_c)` via per-slot `W_uk^(r), W_uv^(r)` -> **`2,368 B/tok` total cache invariant to `R`!**) + Fable-Corrected Query-Row `FoX` decay temperature `alpha_{i,h}^{(r)} in (0.30, 1.0)`.",
        "",
        "## 1. Main Iso-FLOP & Iso-Param Comparison Table (Overall & Post-`<EOS>` Clean-Boundary Holdout)",
        "",
        "| Model | Active Params | Total Params | Forward FLOPs/tok | Latent (`Total`) KV B/tok | Strict Holdout Loss | Post-`<EOS>` Loss | Doc-0 Loss | Holdout PPL | Legacy Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in hold_data["results"]:
        name = row["name"]
        l_row = leg_by_name[name]
        act_m = row["parameters"]["active_unique_params"] / 1e6
        tot_m = row["parameters"]["total_unique_params"] / 1e6
        f_m = row["flops"]["forward_flops_per_token_total"] / 1e6
        pe_loss = row.get("post_eos_loss", row["loss"])
        d0_loss = row.get("doc0_loss", row["loss"])
        mk = mtp_tp_data.get(name, {})
        kv_str = (
            f"**{mk['kv_bytes_per_token']:,}** (`{mk['total_cache_bytes_per_token']:,}`)"
            if mk.get("kv_bytes_per_token") is not None
            else "—"
        )
        lines.append(
            f"| **`{name}`** | {act_m:.2f}M | {tot_m:.2f}M | {f_m:.1f}M | {kv_str} | **{row['loss']:.5f}** | **{pe_loss:.5f}** | {d0_loss:.5f} | {row['ppl']:.2f} | {l_row['loss']:.5f} |"
        )

    lines.extend([
        "",
        "## 2. Paired Bootstrap 95% CI (Strict Holdout, Left minus Right)",
        "",
        "| Comparison | Mean Delta | 95% CI Low | 95% CI High |",
        "|---|---:|---:|---:|",
    ])
    for pw in hold_data["pairwise_bootstrap"]:
        d = pw["diff_left_minus_right"]
        lines.append(f"| `{pw['left']}` - `{pw['right']}` | {d['mean']:+.5f} | {d['ci95_low']:+.5f} | {d['ci95_high']:+.5f} |")

    lines.extend([
        "",
        "## 3. Loop Depth Scaling (`0L -> 1L -> 2L [-> 3L]`) & Internal Diagnostics",
        "",
        "| Model | Loop Truncation / Depth Scaling | Key Diagnostics |",
        "|---|---|---|",
    ])
    for row in hold_data["results"]:
        lt = row.get("loop_truncation", {})
        lt_str = " -> ".join(f"{k.split('_')[1]}L:{v:.4f}" for k, v in sorted(lt.items()))
        diag = row.get("diagnostics", {})
        diag_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(diag.items()))
        lines.append(f"| `{row['name']}` | {lt_str} | {diag_str} |")

    lines.extend([
        "",
        "## 4. Long-Context (`ctx=2048`) & 1,400-Token Exact Copy Retrieval",
        "",
        "| Model | `ctx=2048` `[0:256]` | `ctx=2048` `[1536:2048]` | Intra-Doc 1400-tok Copy Acc | Intra-Doc Copy NLL | Cross-EOS Copy Acc |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    pos_b = ret_data.get("ctx2048_position_buckets", {})
    copy_r = ret_data.get("long_range_copy_retrieval_1400tok", {})
    for m_name in pos_b:
        pb = pos_b[m_name]
        cr = copy_r.get(m_name, {})
        lines.append(
            f"| **`{m_name}`** | {pb.get('0_256', 0.0):.5f} | **{pb.get('1536_2048', 0.0):.5f}** | "
            f"**{100.0 * cr.get('intra_doc_1400tok_top1_acc', 0.0):.2f}%** | "
            f"{cr.get('intra_doc_1400tok_nll', 0.0):.4f} | "
            f"{100.0 * cr.get('cross_eos_1400tok_top1_acc', 0.0):.2f}% |"
        )

    lines.extend([
        "",
        "## 5. Self-Speculative 2-Token MTP Draft Acceptance & Training Throughput (`--compile-model`)",
        "",
        "| Model | MTP Mode | Mean `window_tokens_per_sec` | Self-Spec 2nd-Token Accept (`spec_accept_top1`) | Ground-Truth 2-Ahead Top-1 (`gt_2ahead_top1`) | NTP 1-Ahead Top-1 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for m_name, info in mtp_tp_data.items():
        tps_val = info.get("mean_window_tokens_per_sec")
        tps_str = f"{tps_val:,.1f} tok/s" if tps_val is not None else "—"
        if info.get("has_mtp"):
            spec_str = f"**{100.0 * float(info['spec_accept_top1']):.2f}%**"
            gt2_str = f"{100.0 * float(info['gt_2ahead_top1']):.2f}%"
            ntp1_str = f"{100.0 * float(info['ntp_top1_acc']):.2f}%"
        else:
            spec_str = "—"
            gt2_str = "—"
            ntp1_str = "—"
        lines.append(
            f"| **`{m_name}`** | `{info['mtp_mode']}` | {tps_str} | {spec_str} | {gt2_str} | {ntp1_str} |"
        )

    report_path = run_root / "round10_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)

    # 3. Run Repaired 6-Axis Holistic Audit v2 (`runs/round10_100m/holistic_eval_v2_report.md`)
    if not args.skip_holistic:
        holistic_ckpts: list[str] = []

        def _add_holistic(h_name: str, h_path: Path, loops: int | None = None) -> None:
            if not h_path.exists():
                return
            spec_s = f"{h_name}={h_path}@{loops}" if loops is not None else f"{h_name}={h_path}"
            holistic_ckpts.extend(["--checkpoint", spec_s])

        if not args.smoke_eval:
            _add_holistic("nonloop_12l_isoflop", Path(args.nonloop_12l_ckpt))
            _add_holistic("fox_tala", Path(args.fox_tala_ckpt))
            _add_holistic("r7a_wide128_gated_mla", Path(args.r7a_ckpt))
            _add_holistic("r9a_fused_turbo_base", r9_root / "r9a_fused_turbo_base" / f"model-final-step-{r9_std_step:08d}.pt")
            r9d_pt = r9_root / "r9d_distill_varloop_r123" / f"model-final-step-{r9_std_step:08d}.pt"
            for r_eval in (1, 2, 3):
                _add_holistic(f"r9d_varloop@{r_eval}", r9d_pt, r_eval)
            _add_holistic("r9e_xtoken_bridge", r9_root / "r9e_additive_xtoken_bridge" / f"model-final-step-{r9_std_step:08d}.pt")
            r9i_pt = r9_root / "r9i_late_varloop_curriculum" / f"model-final-step-{r9_std_step:08d}.pt"
            for r_eval in (1, 2, 3):
                _add_holistic(f"r9i_late_varloop@{r_eval}", r9i_pt, r_eval)

        for name in args.variants:
            final_ckpt = run_root / name / f"model-final-step-{steps:08d}.pt"
            if name in {"r10c_wsd_hybrid_varloop_r123", "r10e_delta_mla_rowfox_r123"}:
                for r_eval in (1, 2, 3):
                    _add_holistic(f"{name}@{r_eval}", final_ckpt, r_eval)
            else:
                _add_holistic(name, final_ckpt)

        holistic_json = run_root / "holistic_eval_v2.json"
        holistic_md = run_root / "holistic_eval_v2_report.md"
        hol_cmd = [
            sys.executable,
            str(repo_dir / "scripts" / "eval_holistic_suite.py"),
            "--token-bin", args.token_bin,
            "--val-holdout-tokens", "2000000",
            "--out-json", str(holistic_json),
            "--out-md", str(holistic_md),
            *holistic_ckpts,
        ]
        if args.smoke_eval:
            hol_cmd.extend([
                "--fresh-windows", "8",
                "--ood-max-tokens", "4096",
                "--reasoning-trials", "8",
                "--extrap-seqs", "2",
                "--extrap-length", "512",
                "--needle-trials", "4",
                "--needle-dist", "256",
                "--calib-batches", "2",
                "--gen-prompts", "8",
                "--gen-new-tokens", "16",
            ])
        subprocess.run(hol_cmd, check=True)


if __name__ == "__main__":
    main()
