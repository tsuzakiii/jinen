from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(
        description="Round 3A: Test Interleaved Diff-Latent-GMU, FoX Forget-Gate Attention, and Stem Engram+ShiftAddCanon on top of tala_muon (3.41126)."
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3a_100m",
    )
    p.add_argument(
        "--baseline-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round2_100m\tala_muon\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--prev-base-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\vs_hyperloop_100m_v2\arch_muon\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=[
            "interleaved_diff_lgmu_tala",
            "fox_tala",
            "engram_canon_tala",
        ],
        choices=[
            "interleaved_diff_lgmu_tala",
            "fox_tala",
            "engram_canon_tala",
        ],
    )
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    steps = 12_208

    common_tala_opt = [
        "--begin-layers", "2",
        "--middle-layers", "4",
        "--num-loops", "2",
        "--end-layers", "2",
        "--attn-mode", "asym_diff",
        "--kv-mode", "tala",
        "--tala-base-dim", "384",
        "--tala-stage-dim", "96",
        "--residual-mode", "diff_attn_res",
        "--mlp-activation", "swiglu",
        "--optimizer", "muon",
        "--muon-lr", "0.01",
        "--adamw-lr", "3e-4",
        "--schedule", "cosine",
        "--warmup-steps", "200",
        "--min-lr-ratio", "0.05",
    ]

    variant_flags: dict[str, list[str]] = {
        # 3A-1: Checkerboard Loop (even middle blocks use Diff-Latent-GMU + Latent ShiftAddCanon on Loop >= 1;
        # odd middle blocks run full TALA Diff-Attention). Saved 2 SDPA passes reinvested into mlp_hidden=2752 (~352.4M iso-FLOPs).
        "interleaved_diff_lgmu_tala": [
            *common_tala_opt,
            "--loop-mixer-mode", "interleaved_diff_lgmu",
            "--latent-gmu-dim", "320",
            "--diff-lgmu-lambda-init", "0.3",
            "--mlp-ratio", str(2752.0 / 960.0),
        ],
        # 3A-2: Data-dependent Forgetting Differential Attention (FoX) + TALA via custom native-GQA Triton Flash kernel
        "fox_tala": [
            *common_tala_opt,
            "--use-fox",
            "--mlp-ratio", str(8.0 / 3.0),
        ],
        # 3A-3: Stem O(1) N-gram Engram + Stem-only Transpose-Free ShiftAddCanon + TALA
        "engram_canon_tala": [
            *common_tala_opt,
            "--use-engram",
            "--engram-table-size", "131072",
            "--engram-dim", "256",
            "--engram-num-hashes", "2",
            "--use-canon-conv",
            "--canon-scope", "stem_only",
            "--canon-impl", "shift_add",
            "--mlp-ratio", str(8.0 / 3.0),
        ],
    }

    ckpts: list[str] = [
        "--checkpoint", f"base_arch_muon={args.prev_base_ckpt}",
        "--checkpoint", f"tala_muon={args.baseline_ckpt}",
    ]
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
                "--middle-ffn-mode", "dense",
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

    hold_data = json.loads(eval_holdout_json.read_text(encoding="utf-8"))
    leg_by_name = {r["name"]: r for r in json.loads(eval_legacy_json.read_text(encoding="utf-8"))["results"]}

    lines = [
        "# Round 3A Ablation Report (`Interleaved Diff-LGMU`, `FoX`, `Stem Engram+Canon` on `TALA`)",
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
            f"| **`{name}`** | {act_m:.1f}M | {tot_m:.1f}M | {f_m:.1f}M | **{row['loss']:.5f}** | {row['ppl']:.2f} | {l_row['loss']:.5f} |"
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
        "## 3. Loop Truncation & Internal Diagnostics",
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

    report_path = run_root / "round3a_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
