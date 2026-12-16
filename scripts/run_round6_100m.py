from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Round 6 (Peer-Review Verification Suite): "
            "1. `nonloop_12l_isoflop` (External 12-unique-layer non-looped baseline, 145.6M params, 353M FLOPs) "
            "2. `gqa_fox_tala_leaveout` (Leave-one-out of AsymDiff: Standard GQA + FoX + TALA + 1G Diff-AttnRes) "
            "3. `tala_mla_nosubnorm_fox` (Query-Absorbable TALA-MLA 192/64/pe16 + Diff-V2 No-SubNorm) "
            "4. `varloop_r123_mla_fox` (Iso-compute Variable-Loop Multi-Exit R in {1,2,3}, E[R]=2.0, testing R=1->2->3 scaling)."
        )
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round6_100m",
    )
    p.add_argument(
        "--fox-tala-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3a_100m\fox_tala\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--std-res-ckpt",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round4b_100m\standard_res_fox_tala\model-final-step-00012208.pt",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=[
            "nonloop_12l_isoflop",
            "gqa_fox_tala_leaveout",
            "tala_mla_nosubnorm_fox",
            "varloop_r123_mla_fox",
        ],
        choices=[
            "nonloop_12l_isoflop",
            "gqa_fox_tala_leaveout",
            "tala_mla_nosubnorm_fox",
            "varloop_r123_mla_fox",
        ],
    )
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    steps = 12_208

    common_opt = [
        "--use-fox",
        "--residual-mode", "diff_attn_res",
        "--mlp-activation", "swiglu",
        "--mlp-ratio", str(8.0 / 3.0),
        "--middle-ffn-mode", "dense",
        "--optimizer", "muon",
        "--muon-lr", "0.01",
        "--adamw-lr", "3e-4",
        "--schedule", "cosine",
        "--warmup-steps", "200",
        "--min-lr-ratio", "0.05",
    ]

    variant_flags: dict[str, list[str]] = {
        "nonloop_12l_isoflop": [
            "--begin-layers", "4",
            "--middle-layers", "4",
            "--num-loops", "1",
            "--end-layers", "4",
            "--attn-mode", "asym_diff",
            "--kv-mode", "tala",
            "--tala-base-dim", "384",
            "--tala-stage-dim", "96",
            *common_opt,
        ],
        "gqa_fox_tala_leaveout": [
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--num-loops", "2",
            "--end-layers", "2",
            "--attn-mode", "gqa",
            "--kv-mode", "tala",
            "--tala-base-dim", "384",
            "--tala-stage-dim", "96",
            *common_opt,
        ],
        "tala_mla_nosubnorm_fox": [
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--num-loops", "2",
            "--end-layers", "2",
            "--attn-mode", "asym_diff",
            "--no-attn-subnorm",
            "--kv-mode", "tala_mla",
            "--tala-base-dim", "192",
            "--tala-stage-dim", "64",
            "--tala-rope-dim", "16",
            *common_opt,
        ],
        "varloop_r123_mla_fox": [
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--num-loops", "3",
            "--end-layers", "2",
            "--attn-mode", "asym_diff",
            "--no-attn-subnorm",
            "--kv-mode", "tala_mla",
            "--tala-base-dim", "192",
            "--tala-stage-dim", "64",
            "--tala-rope-dim", "16",
            "--multi-exit-residuals",
            "--train-loop-choices", "1,2,3",
            "--train-loop-probs", "0.25,0.50,0.25",
            *common_opt,
        ],
    }

    ckpts: list[str] = [
        "--checkpoint", f"fox_tala={args.fox_tala_ckpt}",
    ]
    if Path(args.std_res_ckpt).exists():
        ckpts.extend(["--checkpoint", f"standard_res_fox_tala={args.std_res_ckpt}"])

    retrieval_ckpts: list[str] = [
        "--checkpoint", f"fox_tala={args.fox_tala_ckpt}",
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
        if name == "varloop_r123_mla_fox":
            for r_eval in (1, 2, 3):
                ckpts.extend(["--checkpoint", f"{name}_R{r_eval}={final_ckpt}@{r_eval}"])
                retrieval_ckpts.extend(["--checkpoint", f"{name}_R{r_eval}={final_ckpt}@{r_eval}"])
        else:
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

    retrieval_json = run_root / "round6_retrieval_probe.json"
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
        "# Round 6 Report (`Peer-Review Verification: Non-Looped 12L vs GQA Leave-Out vs Absorbable TALA-MLA vs Variable-Loop R={1,2,3}`)",
        "",
        "## 1. Main Comparison Table",
        "",
        "| Model | Active Params | Total Params | Forward FLOPs/tok (at max R) | Strict Holdout Loss (2M unseen) | Holdout PPL | Legacy Loss (`seed=20260629`) |",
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
        "## 3. Loop Depth Scaling (`0L -> 1L -> 2L -> 3L`) & Internal Diagnostics",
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

    report_path = run_root / "round6_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
