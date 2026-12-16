from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Round 5 (Final Local Phase-1 Ablation — Shared Expert & Looped LatentMoE on Locked 1G Diff-AttnRes + FoX + TALA): "
            "1. `shared_full_moe_fox_tala` (1 Always-On Shared SwiGLU Expert + 8x2 Full-Width SubNorm-ReLU^2 Experts) vs "
            "2. `shared_latent_moe_fox_tala` (1 Shared Expert + Per-Loop 960<->480 Latent Bottleneck + 16x4 SubNorm-ReLU^2 Latent Experts)."
        )
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round5_100m",
    )
    p.add_argument(
        "--base-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\vs_hyperloop_100m_v2\arch_muon\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--fox-tala-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3a_100m\fox_tala\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--moe-swiglu-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3b_100m\moe_swiglu_fox_tala\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--moe-normrelu2-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3b_100m\moe_normrelu2_fox_tala\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=[
            "shared_full_moe_fox_tala",
            "shared_latent_moe_fox_tala",
        ],
        choices=[
            "shared_full_moe_fox_tala",
            "shared_latent_moe_fox_tala",
        ],
    )
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    steps = 12_208

    common_moe_fox_tala = [
        "--begin-layers", "2",
        "--middle-layers", "4",
        "--num-loops", "2",
        "--end-layers", "2",
        "--attn-mode", "asym_diff",
        "--use-fox",
        "--kv-mode", "tala",
        "--tala-base-dim", "384",
        "--tala-stage-dim", "96",
        "--residual-mode", "diff_attn_res",
        "--mlp-activation", "swiglu",
        "--mlp-ratio", str(8.0 / 3.0),
        "--middle-ffn-mode", "moe",
        "--moe-activation", "relu2",
        "--moe-use-subnorm",
        "--moe-use-shared-expert",
        "--moe-shared-hidden-dim", "1280",
        "--optimizer", "muon",
        "--muon-lr", "0.01",
        "--adamw-lr", "3e-4",
        "--schedule", "cosine",
        "--warmup-steps", "200",
        "--min-lr-ratio", "0.05",
    ]

    variant_flags: dict[str, list[str]] = {
        "shared_full_moe_fox_tala": [
            *common_moe_fox_tala,
            "--moe-num-experts", "8",
            "--moe-top-k", "2",
            "--moe-latent-dim", "0",
        ],
        "shared_latent_moe_fox_tala": [
            *common_moe_fox_tala,
            "--moe-num-experts", "16",
            "--moe-top-k", "4",
            "--moe-latent-dim", "480",
        ],
    }

    ckpts: list[str] = [
        "--checkpoint", f"base_arch_muon={args.base_ckpt}",
        "--checkpoint", f"fox_tala={args.fox_tala_ckpt}",
    ]
    if Path(args.moe_swiglu_ckpt).exists():
        ckpts.extend(["--checkpoint", f"moe_swiglu_fox_tala={args.moe_swiglu_ckpt}"])
    if Path(args.moe_normrelu2_ckpt).exists():
        ckpts.extend(["--checkpoint", f"moe_normrelu2_fox_tala={args.moe_normrelu2_ckpt}"])

    retrieval_ckpts: list[str] = [
        "--checkpoint", f"fox_tala={args.fox_tala_ckpt}",
    ]
    if Path(args.moe_normrelu2_ckpt).exists():
        retrieval_ckpts.extend(["--checkpoint", f"moe_normrelu2_fox_tala={args.moe_normrelu2_ckpt}"])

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
                "--dim", "960",
                "--n-heads", "15",
                "--n-kv-heads", "3",
                "--head-dim", "64",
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
        ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])
        retrieval_ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])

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

    retrieval_json = run_root / "round5_retrieval_probe.json"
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

    hold_data = json.loads(eval_holdout_json.read_text(encoding="utf-8"))
    leg_by_name = {r["name"]: r for r in json.loads(eval_legacy_json.read_text(encoding="utf-8"))["results"]}
    ret_data = json.loads(retrieval_json.read_text(encoding="utf-8"))

    lines = [
        "# Round 5 Report (`Shared Expert & Looped LatentMoE` on Locked `1G Diff-AttnRes + FoX + TALA`)",
        "",
        "## 1. Main Comparison Table",
        "",
        "| Model | Active Params | Total Params | Forward FLOPs/tok | Strict Holdout Loss (2M unseen) | Holdout PPL | Legacy Loss (`seed=20260629`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in hold_data["results"]:
        name = row["name"]
        l_row = leg_by_name[name]
        act_m = row["parameters"]["active_unique_params"] / 1e6
        tot_m = row["parameters"]["total_unique_params"] / 1e6
        f_m = row["flops"]["forward_flops_per_token_total"] / 1e6
        lines.append(
            f"| **`{name}`** | {act_m:.2f}M | {tot_m:.2f}M | {f_m:.1f}M | **{row['loss']:.5f}** | {row['ppl']:.2f} | {l_row['loss']:.5f} |"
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
        "## 3. Loop Truncation & Internal MoE / Residual Diagnostics",
        "",
        "| Model | Loop Truncation (`0 -> 1 -> 2`) | Key Diagnostics |",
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

    report_path = run_root / "round5_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
