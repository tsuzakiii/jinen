from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


# Historical 100M FineWeb-Edu benchmarks from C:\ClaudeCode\hyperloop_ssm (eval_seed=20260629, ctx=512, 64 batches)
HYPERLOOP_REFS = [
    ("hyperloop_k3_dim768_baseline", 92.7, 329.2, 3.67700),
    ("mamba3_siso_l35_100m", 158.4, 358.3, 3.64183),
    ("hyperloop_k2_dim896_b2e2", 120.9, 340.9, 3.61444),
    ("hyperloop_k1_dim1088_b2e2", 170.0, 346.0, 3.61164),
    ("hyperloop_width_1024_k3", 152.9, 556.4, 3.56632),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Run strict 100M head-to-head comparison against hyperloop_ssm.")
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\vs_hyperloop_100m",
    )
    p.add_argument("--dim", type=int, default=960)
    p.add_argument("--n-heads", type=int, default=15)
    p.add_argument("--n-kv-heads", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--target-tokens", type=int, default=100_000_000)
    p.add_argument(
        "--variants",
        nargs="+",
        default=["arch_adamw", "arch_muonh", "arch_muon"],
        choices=["gqa_adamw", "asym_diff_stdres_adamw", "arch_adamw", "arch_muonh", "arch_muon"],
    )
    p.add_argument("--torch-compile", default="none", choices=["none", "blocks", "model"])
    p.add_argument("--extra-checkpoint", action="append", default=[], help="Optional extra name=path checkpoints to include in final report")
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    step_tokens = args.batch_size * args.context_length * args.grad_accum_steps
    steps = (args.target_tokens + step_tokens - 1) // step_tokens

    variant_flags: dict[str, list[str]] = {
        "gqa_adamw": [
            "--attn-mode", "gqa",
            "--residual-mode", "standard",
            "--optimizer", "adamw",
            "--adamw-lr", "3e-4",
            "--schedule", "constant",
            "--warmup-steps", "0",
        ],
        "asym_diff_stdres_adamw": [
            "--attn-mode", "asym_diff",
            "--residual-mode", "standard",
            "--optimizer", "adamw",
            "--adamw-lr", "3e-4",
            "--schedule", "constant",
            "--warmup-steps", "0",
        ],
        "arch_adamw": [
            "--attn-mode", "asym_diff",
            "--residual-mode", "diff_attn_res",
            "--optimizer", "adamw",
            "--adamw-lr", "3e-4",
            "--schedule", "constant",
            "--warmup-steps", "0",
        ],
        "arch_muonh": [
            "--attn-mode", "asym_diff",
            "--residual-mode", "diff_attn_res",
            "--optimizer", "muonh",
            "--muon-lr", "0.012",
            "--adamw-lr", "3e-4",
            "--schedule", "cosine",
            "--warmup-steps", "200",
            "--min-lr-ratio", "0.05",
        ],
        "arch_muon": [
            "--attn-mode", "asym_diff",
            "--residual-mode", "diff_attn_res",
            "--optimizer", "muon",
            "--muon-lr", "0.01",
            "--adamw-lr", "3e-4",
            "--schedule", "cosine",
            "--warmup-steps", "200",
            "--min-lr-ratio", "0.05",
        ],
    }

    ckpts: list[str] = []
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
                "--dim", str(args.dim),
                "--n-heads", str(args.n_heads),
                "--n-kv-heads", str(args.n_kv_heads),
                "--head-dim", "64",
                "--begin-layers", "2",
                "--middle-layers", "4",
                "--num-loops", "2",
                "--end-layers", "2",
                "--middle-ffn-mode", "dense",
                "--batch-size", str(args.batch_size),
                "--grad-accum-steps", str(args.grad_accum_steps),
                "--context-length", str(args.context_length),
                "--max-steps", str(steps),
                "--val-holdout-tokens", "2000000",
                "--seed", "123",
                "--eval-seed", "20260629",
                "--log-every", "200",
                "--eval-every", "2000",
                "--save-every", "2000",
                "--resume-auto",
                "--torch-compile", args.torch_compile,
                *variant_flags[name],
            ]
            print(f"[Launching {name}] {' '.join(cmd)}", flush=True)
            with (out_dir / "train_stdout.log").open("a", encoding="utf-8") as out_fp, (
                out_dir / "train_stderr.log"
            ).open("a", encoding="utf-8") as err_fp:
                subprocess.run(cmd, stdout=out_fp, stderr=err_fp, check=True)
        ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])

    for extra in args.extra_checkpoint:
        ckpts.extend(["--checkpoint", extra])

    # 1. Legacy full-pool eval (seed=20260629) for exact comparability with hyperloop_ssm reports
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

    # 2. Strict 2M unseen holdout eval + paired bootstrap CIs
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

    leg_data = json.loads(eval_legacy_json.read_text(encoding="utf-8"))
    hold_data = json.loads(eval_holdout_json.read_text(encoding="utf-8"))
    hold_by_name = {r["name"]: r for r in hold_data["results"]}

    lines = [
        "# 4-Stage Full Ablation vs `hyperloop_ssm` (100M Tokens, FineWeb-Edu)",
        "",
        "## 1. Main Comparison Table",
        "",
        "| Model | Params | Forward FLOPs/tok | Legacy Eval Loss (`seed=20260629`) | Strict Holdout Loss (2M unseen) | Holdout PPL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r_name, r_params, r_flops, r_loss in HYPERLOOP_REFS:
        lines.append(f"| *[Ref] `{r_name}`* | *{r_params:.1f}M* | *{r_flops:.1f}M* | *{r_loss:.5f}* | - | - |")
    for row in leg_data["results"]:
        name = row["name"]
        h_row = hold_by_name[name]
        p_m = row["parameters"]["total_unique_params"] / 1e6
        f_m = row["flops"]["forward_flops_per_token_total"] / 1e6
        lines.append(
            f"| **`{name}`** | {p_m:.1f}M | {f_m:.1f}M | **{row['loss']:.5f}** | **{h_row['loss']:.5f}** | {h_row['ppl']:.2f} |"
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
        "## 3. Loop Truncation Dissection (Strict Holdout)",
        "",
        "| Model | Keep 0 Loops | Keep 1 Loop | Keep 2 Loops (Full) | Loop-2 Gain |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in hold_data["results"]:
        tr = row.get("loop_truncation", {})
        k0 = tr.get("keep_0_loops_loss", float("nan"))
        k1 = tr.get("keep_1_loops_loss", float("nan"))
        k2 = tr.get("keep_2_loops_loss", float("nan"))
        lines.append(f"| `{row['name']}` | {k0:.5f} | {k1:.5f} | {k2:.5f} | {k2 - k1:+.5f} |")

    report_path = run_root / "vs_hyperloop_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
