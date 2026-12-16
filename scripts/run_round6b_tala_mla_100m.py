from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


def main() -> None:
    repo_dir = Path(__file__).resolve().parents[1]
    token_bin = r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin"
    run_root = repo_dir / "runs" / "round6_100m"
    run_root.mkdir(parents=True, exist_ok=True)
    steps = 12_208

    name = "tala_mla_wnorm_fox"
    out_dir = run_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"model-final-step-{steps:08d}.pt"

    if not final_ckpt.exists():
        cmd = [
            sys.executable,
            str(repo_dir / "scripts" / "train.py"),
            "--token-bin", token_bin,
            "--output-dir", str(out_dir),
            "--dim", "960",
            "--n-heads", "15",
            "--n-kv-heads", "3",
            "--head-dim", "64",
            "--begin-layers", "2",
            "--middle-layers", "4",
            "--num-loops", "2",
            "--end-layers", "2",
            "--attn-mode", "asym_diff",
            "--attn-subnorm-eps", "0.01",
            "--kv-mode", "tala_mla",
            "--tala-base-dim", "192",
            "--tala-stage-dim", "64",
            "--tala-rope-dim", "16",
            "--tala-mla-weight-norm",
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
        ]
        print(f"[Launching {name}] {' '.join(cmd)}", flush=True)
        with (out_dir / "train_stdout.log").open("a", encoding="utf-8") as out_fp, (
            out_dir / "train_stderr.log"
        ).open("a", encoding="utf-8") as err_fp:
            subprocess.run(cmd, stdout=out_fp, stderr=err_fp, check=True)

    fox_tala_ckpt = repo_dir / "runs" / "round3a_100m" / "fox_tala" / f"model-final-step-{steps:08d}.pt"
    nonloop_ckpt = run_root / "nonloop_12l_isoflop" / f"model-final-step-{steps:08d}.pt"
    old_mla_ckpt = run_root / "tala_mla_nosubnorm_fox" / f"model-final-step-{steps:08d}.pt"

    ckpts = [
        "--checkpoint", f"fox_tala={fox_tala_ckpt}",
        "--checkpoint", f"nonloop_12l_isoflop={nonloop_ckpt}",
        "--checkpoint", f"tala_mla_nosubnorm_fox={old_mla_ckpt}",
        "--checkpoint", f"tala_mla_wnorm_fox={final_ckpt}",
    ]

    hold_json = run_root / "eval_round6b_holdout.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_and_ablate.py"),
            "--token-bin", token_bin,
            "--val-holdout-tokens", "2000000",
            "--context-length", "512",
            "--batch-size", "2",
            "--eval-batches", "64",
            "--seed", "20260629",
            "--out", str(hold_json),
            *ckpts,
        ],
        check=True,
    )

    leg_json = run_root / "eval_round6b_legacy.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_and_ablate.py"),
            "--token-bin", token_bin,
            "--val-holdout-tokens", "0",
            "--context-length", "512",
            "--batch-size", "2",
            "--eval-batches", "64",
            "--seed", "20260629",
            "--out", str(leg_json),
            *ckpts,
        ],
        check=True,
    )

    ret_json = run_root / "round6b_retrieval_probe.json"
    subprocess.run(
        [
            sys.executable,
            str(repo_dir / "scripts" / "eval_fox_retrieval.py"),
            "--token-bin", token_bin,
            "--val-holdout-tokens", "2000000",
            "--out", str(ret_json),
            *ckpts,
        ],
        check=True,
    )

    hold_data = json.loads(hold_json.read_text(encoding="utf-8"))
    leg_by_name = {r["name"]: r for r in json.loads(leg_json.read_text(encoding="utf-8"))["results"]}
    ret_data = json.loads(ret_json.read_text(encoding="utf-8"))

    lines = [
        "# Round 6B Report (`Weight-Normalized TALA-MLA + Bounded SubNorm Verification`)",
        "",
        "| Model | Unique Params | Fwd FLOPs | Strict Holdout Loss | Holdout PPL | Legacy Loss | `ctx=2048` `[1536:2048]` | 1,400-tok Copy Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    pos_b = ret_data.get("ctx2048_position_buckets", {})
    copy_r = ret_data.get("long_range_copy_retrieval_1400tok", {})
    for row in hold_data["results"]:
        m = row["name"]
        l_row = leg_by_name[m]
        tot_m = row["parameters"]["total_unique_params"] / 1e6
        f_m = row["flops"]["forward_flops_per_token_total"] / 1e6
        c2k = pos_b.get(m, {}).get("1536_2048", 0.0)
        c_acc = 100.0 * copy_r.get(m, {}).get("intra_doc_1400tok_top1_acc", 0.0)
        lines.append(
            f"| **`{m}`** | {tot_m:.2f}M | {f_m:.1f}M | **{row['loss']:.5f}** | {row['ppl']:.2f} | {l_row['loss']:.5f} | **{c2k:.5f}** | **{c_acc:.2f}%** |"
        )
    lines.extend(["", "## Paired Bootstrap 95% CI (Left minus Right)", "", "| Comparison | Mean Delta | 95% CI Low | 95% CI High |", "|---|---:|---:|---:|"])
    for pw in hold_data["pairwise_bootstrap"]:
        d = pw["diff_left_minus_right"]
        lines.append(f"| `{pw['left']}` - `{pw['right']}` | {d['mean']:+.5f} | {d['ci95_low']:+.5f} | {d['ci95_high']:+.5f} |")

    rep_path = run_root / "round6b_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + rep_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
