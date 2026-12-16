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
    ordered_ckpts: list[tuple[str, Path]],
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
    for name, ckpt_path in ordered_ckpts:
        metrics_path = ckpt_path.parent / "metrics.jsonl"
        mean_tps = _mean_window_tokens_per_sec(metrics_path)
        model = load_checkpoint(ckpt_path, device)
        has_mtp = model.mtp_proj is not None
        spec_list: list[float] = []
        gt2_list: list[float] = []
        ntp1_list: list[float] = []

        if has_mtp:
            for inp in shared_inputs:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    acc = model.evaluate_mtp_draft_acceptance(inp)
                spec_list.append(acc["spec_accept_top1"])
                gt2_list.append(acc["gt_2ahead_top1"])
                ntp1_list.append(acc["ntp_top1_acc"])

        summary[name] = {
            "has_mtp": has_mtp,
            "mtp_mode": model.config.resolved_mtp_mode,
            "mean_window_tokens_per_sec": round(mean_tps, 1) if mean_tps is not None else None,
            "spec_accept_top1": round(float(np.mean(spec_list)), 5) if spec_list else None,
            "gt_2ahead_top1": round(float(np.mean(gt2_list)), 5) if gt2_list else None,
            "ntp_top1_acc": round(float(np.mean(ntp1_list)), 5) if ntp1_list else None,
        }
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return summary


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Round 8 (Dec 2026 Frontier Cumulative 1-Factor-at-a-Time Iso-FLOP Ablation Suite on r7a): "
            "1. `r8a_hard_mtp_r7a` (r7a Wide-128 Gated TALA-MLA + Hard-MTP lambda=0.15, keeping tied Embedding in Muon) "
            "2. `r8b_soft_mtp_r7a` (r7a + Soft-MTP exact KL-gradient recovery lambda=0.15, arXiv:2610.38331) "
            "3. `r8c_turbo_cwd_docmask_v8` (+ Turbo-Muon 4-Step AOL Polar Express + Cautious Weight Decay + "
            "Muon Split-Concat SwiGLU/(K_nope,V) + Hard doc_id Intra-Document Masking & Tile-Skipping)."
        )
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--run-root",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round8_100m",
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
        "--variants",
        nargs="+",
        default=[
            "r8a_hard_mtp_r7a",
            "r8b_soft_mtp_r7a",
            "r8c_turbo_cwd_docmask_v8",
        ],
        choices=[
            "r8a_hard_mtp_r7a",
            "r8b_soft_mtp_r7a",
            "r8c_turbo_cwd_docmask_v8",
        ],
    )
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    steps = 12_208

    base_r7a = [
        "--dim", "960",
        "--n-heads", "8",
        "--n-kv-heads", "2",
        "--head-dim", "128",
        "--begin-layers", "2",
        "--middle-layers", "4",
        "--num-loops", "2",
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
        "--mlp-hidden-dim", "2080",
        "--mlp-activation", "swiglu",
        "--middle-ffn-mode", "dense",
        "--optimizer", "muon",
        "--muon-lr", "0.01",
        "--adamw-lr", "3e-4",
        "--schedule", "cosine",
        "--warmup-steps", "200",
        "--min-lr-ratio", "0.05",
    ]

    variant_flags: dict[str, list[str]] = {
        "r8a_hard_mtp_r7a": [
            *base_r7a,
            "--mtp-mode", "hard",
            "--loop-mtp-weight", "0.15",
        ],
        "r8b_soft_mtp_r7a": [
            *base_r7a,
            "--mtp-mode", "soft",
            "--loop-mtp-weight", "0.15",
        ],
        "r8c_turbo_cwd_docmask_v8": [
            *base_r7a,
            "--mtp-mode", "soft",
            "--loop-mtp-weight", "0.15",
            "--turbo-muon",
            "--cautious-wd",
            "--muon-split-concat",
            "--use-hard-doc-mask",
        ],
    }

    ckpts: list[str] = []
    retrieval_ckpts: list[str] = []
    ordered_ckpt_pairs: list[tuple[str, Path]] = []

    for ref_name, ref_path in [
        ("fox_tala", args.fox_tala_ckpt),
        ("nonloop_12l_isoflop", args.nonloop_12l_ckpt),
        ("r7a_wide128_gated_mla", args.r7a_ckpt),
    ]:
        p_ref = Path(ref_path)
        if p_ref.exists():
            ckpts.extend(["--checkpoint", f"{ref_name}={p_ref}"])
            retrieval_ckpts.extend(["--checkpoint", f"{ref_name}={p_ref}"])
            ordered_ckpt_pairs.append((ref_name, p_ref))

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
        ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])
        retrieval_ckpts.extend(["--checkpoint", f"{name}={final_ckpt}"])
        ordered_ckpt_pairs.append((name, final_ckpt))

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

    retrieval_json = run_root / "round8_retrieval_probe.json"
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
        ordered_ckpt_pairs,
        Path(args.token_bin),
        val_holdout_tokens=2_000_000,
        num_batches=16,
        batch_size=2,
        context_length=512,
        seed=20260629,
    )
    mtp_tp_json = run_root / "round8_mtp_and_throughput.json"
    mtp_tp_json.write_text(json.dumps(mtp_tp_data, indent=2, sort_keys=True), encoding="utf-8")

    hold_data = json.loads(eval_holdout_json.read_text(encoding="utf-8"))
    leg_by_name = {r["name"]: r for r in json.loads(eval_legacy_json.read_text(encoding="utf-8"))["results"]}
    ret_data = json.loads(retrieval_json.read_text(encoding="utf-8"))

    lines = [
        "# Round 8 Report (`Hard-MTP vs Soft-MTP KL Recovery x Turbo-Muon AOL-4 x Cautious-WD x Hard Doc-Mask`)",
        "",
        "## 1. Main Iso-FLOP Comparison Table",
        "",
        "| Model | Active Inference Params | Total Unique Params | Forward FLOPs/tok | Strict Holdout Loss (2M unseen) | Holdout PPL | Legacy Loss (`seed=20260629`) |",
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
        "## 3. Loop Depth Scaling (`0L -> 1L -> 2L`) & Internal Diagnostics",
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

    report_path = run_root / "round8_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + report_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
