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

from eval_and_ablate import load_checkpoint, sample_batch  # noqa: E402


def _mean_window_tokens_per_sec(metrics_path: Path) -> float | None:
    if not metrics_path.exists():
        return None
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
        all_vals.append(val)
        if int(rec.get("step", 0)) > 1:
            steady_vals.append(val)
    chosen = steady_vals if steady_vals else all_vals
    return float(np.mean(chosen)) if chosen else None


@torch.no_grad()
def _evaluate_mtp_and_throughput(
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
            mean_tps = _mean_window_tokens_per_sec(metrics_path)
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

            summary[name] = {
                "has_mtp": has_mtp,
                "active_loops": cached_model.config.num_loops if act_loops is None else act_loops,
                "mtp_mode": cached_model.config.resolved_mtp_mode,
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
        "r9a_fused_turbo_base",
        "r9b_dense_subnorm_relu2",
        "r9c_fixed_hyperball_muonh",
        "r9d_distill_varloop_r123",
        "r9e_additive_xtoken_bridge",
        "r9f_fused_latent_moe",
        "r9g_fixed_engram_32k",
    ]
    p = argparse.ArgumentParser(
        description=(
            "Round 9 (Full 7-Run Rescue & Systems-Fusion Iso-FLOP Suite): "
            "1. `r9a_fused_turbo_base` (3D-Batched Turbo-Muon + CWD wd=0.018 + Split-Concat + Chunked-CE + -80 FoX EOS Reset + EOS-Masked Soft-MTP) "
            "2. `r9b_dense_subnorm_relu2` (Dense SubNorm-ReLU^2 FFN H=3120, exact 0.00% matmul iso-FLOP) "
            "3. `r9c_fixed_hyperball_muonh` (3-Bug-Fixed MuonH-v2: Gates in AdamW + Decoupled Out-Scale + Per-Row Embedding Sphere) "
            "4. `r9d_distill_varloop_r123` (Single-Pass KL-Self-Distilled Variable-Loop R=1,2,3, evaluated @1, @2, @3) "
            "5. `r9e_additive_xtoken_bridge` (Purely Additive Low-Rank EOS-Masked Cross-Token Loop Bridge, R=256) "
            "6. `r9f_fused_latent_moe` (Router-Fixed wd=0 & Atomic-Free Triton-Combined Looped Shared+LatentMoE SubNorm-ReLU^2) "
            "7. `r9g_fixed_engram_32k` (Optimizer-Fixed Single-Table EOS-Masked Engram 32k x 256 on begin[0])."
        )
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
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
    p.add_argument(
        "--r8a-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round8_100m\r8a_hard_mtp_r7a\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--r8b-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round8_100m\r8b_soft_mtp_r7a\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=all_variants,
        choices=all_variants,
    )
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    steps = 12_208

    arch_stem = [
        "--dim", "960",
        "--n-heads", "8",
        "--n-kv-heads", "2",
        "--head-dim", "128",
        "--begin-layers", "2",
        "--middle-layers", "4",
        "--end-layers", "2",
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
        "--mtp-mode", "soft",
        "--loop-mtp-weight", "0.15",
        "--use-eos-doc-reset",
        "--use-chunked-ce",
        "--turbo-muon",
        "--muon-split-concat",
        "--muon-lr", "0.01",
        "--adamw-lr", "3e-4",
        "--weight-decay", "0.1",
        "--schedule", "cosine",
        "--warmup-steps", "200",
        "--min-lr-ratio", "0.05",
    ]

    muon_cwd_optim = [
        "--optimizer", "muon",
        "--cautious-wd",
        "--muon-wd", "0.018",
    ]

    dense_swiglu_2080 = [
        "--mlp-activation", "swiglu",
        "--mlp-hidden-dim", "2080",
        "--middle-ffn-mode", "dense",
    ]

    r9a_flags = [
        *arch_stem,
        "--num-loops", "2",
        *dense_swiglu_2080,
        *muon_cwd_optim,
    ]

    variant_flags: dict[str, list[str]] = {
        "r9a_fused_turbo_base": r9a_flags,
        "r9b_dense_subnorm_relu2": [
            *arch_stem,
            "--num-loops", "2",
            "--mlp-activation", "relu2",
            "--ffn-use-subnorm",
            "--mlp-hidden-dim", "3120",
            "--middle-ffn-mode", "dense",
            *muon_cwd_optim,
        ],
        "r9c_fixed_hyperball_muonh": [
            *arch_stem,
            "--num-loops", "2",
            *dense_swiglu_2080,
            "--optimizer", "muonh_v2",
            "--decouple-out-scale",
        ],
        "r9d_distill_varloop_r123": [
            *arch_stem,
            "--num-loops", "3",
            "--multi-exit-residuals",
            "--varloop-distill",
            *dense_swiglu_2080,
            *muon_cwd_optim,
        ],
        "r9e_additive_xtoken_bridge": [
            *r9a_flags,
            "--use-xtoken-bridge",
        ],
        "r9f_fused_latent_moe": [
            *arch_stem,
            "--num-loops", "2",
            "--mlp-activation", "swiglu",
            "--mlp-hidden-dim", "2080",
            "--middle-ffn-mode", "moe",
            "--moe-activation", "relu2",
            "--moe-use-subnorm",
            "--moe-num-experts", "16",
            "--moe-top-k", "4",
            "--moe-latent-dim", "480",
            "--moe-use-shared-expert",
            "--moe-shared-hidden-dim", "1040",
            *muon_cwd_optim,
        ],
        "r9g_fixed_engram_32k": [
            *r9a_flags,
            "--use-engram",
            "--engram-scope", "first_stem",
            "--engram-table-size", "32768",
            "--engram-dim", "256",
        ],
    }

    ckpts: list[str] = []
    retrieval_ckpts: list[str] = []
    ordered_ckpt_specs: list[tuple[str, Path, int | None]] = []

    for ref_name, ref_path in [
        ("fox_tala", args.fox_tala_ckpt),
        ("nonloop_12l_isoflop", args.nonloop_12l_ckpt),
        ("r7a_wide128_gated_mla", args.r7a_ckpt),
        ("r8a_hard_mtp_r7a", args.r8a_ckpt),
        ("r8b_soft_mtp_r7a", args.r8b_ckpt),
    ]:
        p_ref = Path(ref_path)
        if p_ref.exists():
            ckpts.extend(["--checkpoint", f"{ref_name}={p_ref}"])
            retrieval_ckpts.extend(["--checkpoint", f"{ref_name}={p_ref}"])
            ordered_ckpt_specs.append((ref_name, p_ref, None))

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
                "--batch-size", "4",
                "--grad-accum-steps", "1",
                "--context-length", "2048",
                "--max-steps", str(steps),
                "--val-holdout-tokens", "2000000",
                "--seed", "123",
                "--eval-seed", "20260629",
                "--log-every", "200",
                "--eval-every", "2000",
                "--save-every", "2000",
                "--resume-auto",
                *variant_flags[name],
            ]
            print(f"[Launching {name}] {' '.join(cmd)}", flush=True)
            with (out_dir / "train_stdout.log").open("a", encoding="utf-8") as out_fp, (
                out_dir / "train_stderr.log"
            ).open("a", encoding="utf-8") as err_fp:
                subprocess.run(cmd, stdout=out_fp, stderr=err_fp, check=True)

        if name == "r9d_distill_varloop_r123":
            for r_eval in (1, 2, 3):
                eval_tag = f"{name}@{r_eval}"
                spec_str = f"{eval_tag}={final_ckpt}@{r_eval}"
                ckpts.extend(["--checkpoint", spec_str])
                retrieval_ckpts.extend(["--checkpoint", spec_str])
                ordered_ckpt_specs.append((eval_tag, final_ckpt, r_eval))
        else:
            ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])
            retrieval_ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])
            ordered_ckpt_specs.append((name, final_ckpt, None))

    eval_holdout_json = run_root / "eval_holdout_compare.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_and_ablate.py"),
            "--token-bin", args.token_bin,
            "--val-holdout-tokens", "2000000",
            "--context-length", "512",
            "--batch-size", "2",
            "--eval-batches", "64",
            "--seed", "20260629",
            "--out", str(eval_holdout_json),
            *ckpts,
        ],
        check=True,
    )

    eval_legacy_json = run_root / "eval_legacy_compare.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_and_ablate.py"),
            "--token-bin", args.token_bin,
            "--val-holdout-tokens", "0",
            "--context-length", "512",
            "--batch-size", "2",
            "--eval-batches", "64",
            "--seed", "20260629",
            "--out", str(eval_legacy_json),
            *ckpts,
        ],
        check=True,
    )

    retrieval_json = run_root / "round9_retrieval_probe.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_fox_retrieval.py"),
            "--token-bin", args.token_bin,
            "--val-holdout-tokens", "2000000",
            "--out", str(retrieval_json),
            *retrieval_ckpts,
        ],
        check=True,
    )

    mtp_tp_data = _evaluate_mtp_and_throughput(
        ordered_ckpt_specs,
        Path(args.token_bin),
        val_holdout_tokens=2_000_000,
        num_batches=16,
        batch_size=2,
        context_length=512,
        seed=20260629,
    )
    mtp_tp_json = run_root / "round9_mtp_and_throughput.json"
    mtp_tp_json.write_text(json.dumps(mtp_tp_data, indent=2, sort_keys=True), encoding="utf-8")

    hold_data = json.loads(eval_holdout_json.read_text(encoding="utf-8"))
    leg_by_name = {r["name"]: r for r in json.loads(eval_legacy_json.read_text(encoding="utf-8"))["results"]}
    ret_data = json.loads(retrieval_json.read_text(encoding="utf-8"))

    lines = [
        "# Round 9 Report (`7-Run Rescue & Systems-Fusion Iso-FLOP Suite`)",
        "",
        "## 1. Main Iso-FLOP Comparison Table (Overall & Post-`<EOS>` Clean-Boundary Holdout)",
        "",
        "| Model | Active Inference Params | Total Unique Params | Forward FLOPs/tok | Strict Holdout Loss | Post-`<EOS>` Loss | Doc-0 Loss | Holdout PPL | Legacy Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in hold_data["results"]:
        name = row["name"]
        l_row = leg_by_name[name]
        act_m = row["parameters"]["active_unique_params"] / 1e6
        tot_m = row["parameters"]["total_unique_params"] / 1e6
        f_m = row["flops"]["forward_flops_per_token_total"] / 1e6
        pe_loss = row.get("post_eos_loss", row["loss"])
        d0_loss = row.get("doc0_loss", row["loss"])
        lines.append(
            f"| **`{name}`** | {act_m:.2f}M | {tot_m:.2f}M | {f_m:.1f}M | **{row['loss']:.5f}** | **{pe_loss:.5f}** | {d0_loss:.5f} | {row['ppl']:.2f} | {l_row['loss']:.5f} |"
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
        "## 5. Self-Speculative 2-Token MTP Draft Acceptance & Training Throughput",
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

    report_path = run_root / "round9_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
