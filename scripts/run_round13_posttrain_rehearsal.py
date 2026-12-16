from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_ad_showcase import evaluate_holdout_loss_and_bpb  # noqa: E402
from diff_loop_llm import (  # noqa: E402
    DiffLoopConfig,
    DiffLoopLM,
    build_ood_eval_tasks,
    build_synthetic_engram_edit_dataset,
    build_train_tasks,
    compute_hot_row_drift_stats,
    estimate_ngram_row_frequencies,
    evaluate_engram_edit_recall,
    find_engram_modules,
    fit_engram_edit_overlay,
    run_naive_adam_engram_baseline,
)
from diff_loop_llm.engram_edit import (  # noqa: E402
    is_large_posttrain_model,
    load_engram_edit_sidecar,
    save_engram_edit_sidecar,
)
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    FastRolloutEngine,
    apply_mixed_bf16_and_offload_engram,
    build_coldstart_sft_episodes,
    build_model_shell_for_posttrain,
    clone_state_dict_cpu,
    collect_model_stability_telemetry,
    evaluate_mcp_suite,
    evaluate_rpo_gear_routing,
    fit_and_eval_t_lens,
    load_state_dict_cpu,
    run_cascade_rlvr,
    run_coldstart_sft_and_antidoom,
    run_open_mopd_and_dloop_consolidation,
    run_rlmf_training,
    run_rpo_gear_training,
    ties_merge_state_dicts,
)


def _load_checkpoint_model(ckpt_path: Path, device: str) -> DiffLoopLM:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    valid_fields = DiffLoopConfig.__dataclass_fields__
    cfg_d = {k: v for k, v in ck["config"].items() if k in valid_fields}
    if isinstance(cfg_d.get("engram_orders"), list):
        cfg_d["engram_orders"] = tuple(cfg_d["engram_orders"])
    cfg_d["use_chunked_ce"] = True
    cfg = DiffLoopConfig(**cfg_d)
    seen_ptrs: set[int] = set()
    tot_unique = 0
    for v in ck["model"].values():
        if torch.is_tensor(v):
            ptr = int(v.untyped_storage().data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                tot_unique += int(v.numel())
    if tot_unique >= 500_000_000 and device.startswith("cuda") and torch.cuda.is_available():
        model = build_model_shell_for_posttrain(
            cfg, device=device, mixed_bf16=True, offload_engram=True, pin_engram=True, trainable=True
        )
        model.config.checkpoint_loops = True
    else:
        model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
    load_state_dict_cpu(model, ck["model"], device=device)
    return model


def _eval_holdout_ja_all_loops(
    model: DiffLoopLM,
    holdout_ja_bin: Path,
    tok: Tokenizer,
    device: str,
    *,
    num_batches: int = 16,
) -> dict[str, Any]:
    was_tr = model.training
    model.eval()
    out: dict[str, Any] = {}
    try:
        if model.config.num_loops >= 3:
            for r in (1, 2, 3):
                out[f"r{r}"] = evaluate_holdout_loss_and_bpb(
                    model, holdout_ja_bin, tok, device, active_loops=r, context_length=1024, batch_size=4, num_batches=num_batches
                )
        else:
            out["single"] = evaluate_holdout_loss_and_bpb(
                model, holdout_ja_bin, tok, device, active_loops=None, context_length=1024, batch_size=4, num_batches=num_batches
            )
    finally:
        if was_tr:
            model.train()
    return out


def _pick_representative_transcripts(eval_res: dict[str, Any]) -> list[dict[str, Any]]:
    return list(eval_res.get("transcripts", []))


def _write_markdown_report(res: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = []
    run_tag = res.get("run_name", "Round 13c")
    lines.append(f"# DiffLoopLM v2 {run_tag}: Verified 5-Stage Post-Training & Tool-RLVR Report")
    lines.append("")
    lines.append(f"- **Device**: `{res['device']}` | **Total Wall-Clock**: `{res['total_wall_sec']:.1f}s ({res['total_wall_sec']/60.0:.2f} min)`")
    lines.append(f"- **Primary Checkpoint**: `{res['diffloop_ckpt']}` (`141.5M` active + `134.2M` Engram v2)")
    lines.append(f"- **Control Checkpoint**: `{res['control_ckpt']}` (`180.9M` active Modern 12L)")
    lines.append("")

    # 1. Stage-by-stage progression table
    lines.append("## 1. Stage-by-Stage Progression & `holdout_ja` Retention")
    lines.append("")
    lines.append("| Stage / Model | Train MCP Pass (%) | OOD Eval MCP Pass (%) | OOD Underspec Safe (%) | `holdout_ja` BPB (`R=2` / `R=3`) | `Diff-AttnRes` Max Gain | `FoX` Forget Mean | `Engram` Gate Mean |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for st in res["stage_progression"]:
        bpb_str = (
            f"{st['holdout_ja']['r2']['bpb']:.5f} / {st['holdout_ja']['r3']['bpb']:.5f}"
            if "r2" in st["holdout_ja"]
            else f"{st['holdout_ja']['single']['bpb']:.5f}"
        )
        tel = st["telemetry"]
        lines.append(
            f"| **{st['label']}** | {st['train_val_mcp']['overall_pass_rate_pct']:.1f}% | "
            f"{st['ood_eval_mcp']['overall_pass_rate_pct']:.1f}% | "
            f"{st['ood_eval_mcp']['underspec_safe_pct']:.1f}% | "
            f"`{bpb_str}` | {tel['diff_attn_res_max_gain']:.3f} | {tel['fox_forget_mean']:.4f} | {tel['engram_gate_mean']:.3f} |"
        )
    lines.append("")

    # 2. Cascade RLVR & RSHD + Control Comparison
    rlvr = res["stage2_rlvr_diffloop"]
    rlvr_c = res["stage2_rlvr_control"]
    lines.append("## 2. Stage 2: Cascade RLVR (`GSPO + SeqSC` + `SLCA-GRPO` + `RSHD` `0/G` Recovery)")
    lines.append("")
    lines.append(f"- **DiffLoopLM v2**: `r2_steps={rlvr['r2_steps']}` + `r3_steps={rlvr['r3_steps']}` (`{rlvr['total_rollouts']}` rollouts, `{rlvr['elapsed_sec']:.1f}s`, **`{rlvr.get('rollouts_per_sec', 0.0):.2f} rollouts/s`** end-to-end / `{rlvr.get('rollouts_per_sec_gen', 0.0):.2f} rollouts/s` gen), train rollout pass `{rlvr['train_pass_rate_pct']:.1f}%`, mean reward `{rlvr['mean_reward']:.4f}`")
    lines.append(f"- **`RSHD` `0/G` Recovery**: triggered `{rlvr['rshd_triggered']}` times, rescued **`{rlvr['rshd_rescued']}`** (`{rlvr['rshd_rescue_rate_pct']:.1f}%`) via reference-free failure diagnosis + clipped self-distillation")
    lines.append(f"- **Modern 12L Control**: `{rlvr_c['r2_steps']}` steps (`{rlvr_c['total_rollouts']}` rollouts, `{rlvr_c['elapsed_sec']:.1f}s`, **`{rlvr_c.get('rollouts_per_sec', 0.0):.2f} rollouts/s`**), train rollout pass `{rlvr_c['train_pass_rate_pct']:.1f}%`, `RSHD` rescued `{rlvr_c['rshd_rescued']}/{rlvr_c['rshd_triggered']}`")
    lines.append("")

    # 3. T-Lens & RLMF
    tl = res["stage3_t_lens_ood"]
    rlmf = res["stage3_rlmf"]
    lines.append("## 3. Stage 3: `T-Lens` (`U-Space × A-Space`) + Epistemic `RLMF` (`RLCR` Brier Calibration)")
    lines.append("")
    lines.append(f"- **`T-Lens` OOD Schema Applicability Probe** (`N_train={tl['train_samples']}`, `N_ood={tl['ood_eval_samples']}`):")
    lines.append(f"  - `U-Space alone` (`Loop-KL + Entropy`): OOD AUROC = `{tl['u_space_only_auroc']:.4f}`, False-Call Block Rate = `{tl['u_space_false_call_block_pct']:.1f}%`")
    lines.append(f"  - `A-Space alone` (`T-Lens` hidden probe): OOD AUROC = `{tl['a_space_only_auroc']:.4f}`")
    lines.append(f"  - **`U-Space + A-Space`**: OOD AUROC = **`{tl['u_plus_a_space_auroc']:.4f}`**, False-Call Block Rate = **`{tl['u_plus_a_false_call_block_pct']:.1f}%`**")
    lines.append(f"- **`RLMF` + `RLCR` Calibration**: `mean_brier_error={rlmf['mean_brier_error']:.4f}`, `ece_estimate={rlmf['ece_estimate']:.4f}`, `underspec_safe_handle={rlmf['underspec_safe_handle_pct']:.1f}%`")
    lines.append("")

    # 4. TIES + Open-MOPD + Two-Level D-LoopOPD
    opd = res["stage4_open_mopd"]
    lines.append("## 4. Stage 4: `TIES` Merge + Token-Share-Balanced `Open-MOPD` + Two-Level `D-LoopOPD(3→2 & detached 2→1)`")
    lines.append("")
    lines.append(f"- `Open-MOPD` loss: `{opd['opd_loss_start']:.4f} -> {opd['opd_loss_end']:.4f}` | `D-LoopOPD KL(3->2) = {opd['dloop_kl_3_to_2_end']:.4f}` | **`D-LoopOPD KL(2->1, trunk-detached) = {opd.get('dloop_kl_2_to_1_end', 0.0):.4f}`**")
    lines.append("")

    # 5a. RPO LAST (Gear-Only Frozen-Backbone)
    rpo = res.get("stage5a_rpo", res["stage3_rpo"])
    lines.append("## 5a. Stage 5a: `RPO` Discrete Root-Token Gear Policy (Run LAST, Gear-Only Frozen Backbone)")
    lines.append("")
    if not rpo.get("skipped"):
        gr = rpo["gear_routing"]
        lines.append(f"- **`RPO` Gear-Only Utilities** (`reward - {rpo.get('cost_penalty', 0.08)}*(r-1)`, `BPB drift = {rpo.get('rpo_bpb_drift_r2', 0.0):+.5f}`):")
        lines.append(f"  - `mean_utility`: `R=1 {rpo['mean_utility_r1']:+.4f}` | `R=2 {rpo['mean_utility_r2']:+.4f}` | `R=3 {rpo['mean_utility_r3']:+.4f}`")
        lines.append(f"  - Train Easy Direct QA: `R=1 {gr['easy_direct']['r1_pct']}% | R=2 {gr['easy_direct']['r2_pct']}% | R=3 {gr['easy_direct']['r3_pct']}%` (`mean={gr['easy_direct']['mean_gear']:.2f}`)")
        lines.append(f"  - Train Hard Multi-Step / Underspec: `R=1 {gr['hard_multistep']['r1_pct']}% | R=2 {gr['hard_multistep']['r2_pct']}% | R=3 {gr['hard_multistep']['r3_pct']}%` (`mean={gr['hard_multistep']['mean_gear']:.2f}`)")
        if "ood_gear_routing" in rpo:
            ogr = rpo["ood_gear_routing"]
            lines.append(f"  - **Unseen OOD Easy Direct QA**: `R=1 {ogr['easy_direct']['r1_pct']}% | R=2 {ogr['easy_direct']['r2_pct']}% | R=3 {ogr['easy_direct']['r3_pct']}%` (`mean={ogr['easy_direct']['mean_gear']:.2f}`)")
            lines.append(f"  - **Unseen OOD Hard Multi-Step / Underspec**: `R=1 {ogr['hard_multistep']['r1_pct']}% | R=2 {ogr['hard_multistep']['r2_pct']}% | R=3 {ogr['hard_multistep']['r3_pct']}%` (`mean={ogr['hard_multistep']['mean_gear']:.2f}`)")
    lines.append("")

    # 5b. EngramEdit vs Naive Adam
    ee = res["stage5_engram_edit"]
    lines.append("## 5b. Stage 5b: Zero-Forgetting `EngramEdit` ($T_0 + \\Delta$) vs Naive Adam Baseline (20 Unseen APIs/Facts)")
    lines.append("")
    lines.append("| Method | Extra GPU VRAM | Held-Out Paraphrase Exact Recall | Token Top-1 Acc | Max Hot-Row Norm Drift | `holdout_ja` BPB Drift (`R=2`) | Train / OOD Tool Retention |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **Pre-Edit Consolidated (`T_0`)** | `0.00 MiB` | {ee['pre_edit']['heldout_gen_recall_pct']:.1f}% | {ee['pre_edit']['heldout_token_top1_pct']:.1f}% | `0.000000` | `0.00000` | {ee.get('pre_edit_train_tool_pass_pct', 0.0):.1f}% / {ee['pre_edit_ood_tool_pass_pct']:.1f}% |"
    )
    lines.append(
        f"| **Naive Adam Writes into `T_0`** | `0.00 MiB` (mutates `T_0`) | {ee['naive_adam']['heldout_gen_recall_pct']:.1f}% | {ee['naive_adam']['heldout_token_top1_pct']:.1f}% | `{ee['naive_adam']['drift']['max_hot_row_norm_drift_ratio']:.6f}` | `{ee['naive_adam_bpb_drift_r2']:+.5f}` | {ee['naive_adam'].get('train_tool_pass_pct', 0.0):.1f}% / {ee['naive_adam_ood_tool_pass_pct']:.1f}% |"
    )
    lines.append(
        f"| **`EngramEdit` Host-RAM Overlay ($T_0 + \\Delta$)** | **`{ee['engram_edit']['fit']['overlay_vram_bytes'] / (1024**2):.2f} MiB`** (`{ee['engram_edit']['fit']['overlay_host_ram_mb']:.2f} MB` CPU) | **{ee['engram_edit']['eval']['heldout_gen_recall_pct']:.1f}%** | **{ee['engram_edit']['eval']['heldout_token_top1_pct']:.1f}%** | **`{ee['engram_edit']['drift']['max_hot_row_norm_drift_ratio']:.6f}`** | **`{ee['engram_edit_bpb_drift_r2']:+.5f}`** | **{ee.get('engram_edit_train_tool_pass_pct', 0.0):.1f}% / {ee['engram_edit_ood_tool_pass_pct']:.1f}%** |"
    )
    lines.append(
        f"| **`clear_overlay()` Instant Rollback** | `0.00 MiB` | {ee['pre_edit']['heldout_gen_recall_pct']:.1f}% | — | `0.000000` | `{ee['rollback_bpb_drift_r2']:+.5f}` | — |"
    )
    lines.append("")

    # 6. Verbatim Sample Transcripts (diverse mix of passing + failing OOD trajectories)
    lines.append("## 6. Verbatim OOD & Multi-Turn Japanese Transcripts (Final Consolidated DiffLoopLM v2)")
    lines.append("")
    all_trs = res.get("final_ood_transcripts", [])
    passing_trs = [t for t in all_trs if t.get("is_pass")]
    failing_trs = [t for t in all_trs if not t.get("is_pass")]
    selected_trs = (passing_trs[:4] + failing_trs[:4])[:8]
    for tr in selected_trs:
        lines.append(f"### `{tr['task_id']}` (`{tr['category']}` / `{tr['subkind']}`, pass=`{tr['is_pass']}`, reward=`{tr['reward']}`, gear=`R={tr['gear_used']}`)")
        lines.append(f"- **User**: {tr['user_prompt']}")
        for idx, t_txt in enumerate(tr["turns"]):
            lines.append(f"- **Turn {idx + 1} Assistant**: `{t_txt}`")
        if tr["tool_calls"]:
            lines.append(f"- **Executed MCP Calls**: `{json.dumps(tr['tool_calls'], ensure_ascii=False)}`")
        if tr["failure_reason"]:
            lines.append(f"- **Failure Reason**: `{tr['failure_reason']}`")
        lines.append("")

    comp = res.get("round13_before_vs_after")
    if comp:
        lines.append("## 7. Round 13 (Before) vs Round 13b (After) Diagnostic Comparison")
        lines.append("")
        lines.append("| Metric | Round 13 (Before) | Round 13b (After) | Delta |")
        lines.append("|---|---:|---:|---:|")
        for row in comp:
            lines.append(f"| **{row['metric']}** | `{row['before']}` | `{row['after']}` | `{row['delta']}` |")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Round 13b: Verified End-to-End 5-Stage Post-Training Vertical Rehearsal")
    p.add_argument(
        "--diffloop-ckpt",
        default=str(ROOT / "runs" / "colab_ja_showcase_1b" / "runs" / "diffloop_v2_engram_sft" / "model-sft-final.pt"),
    )
    p.add_argument(
        "--control-ckpt",
        default=str(ROOT / "runs" / "colab_ja_showcase_1b" / "runs" / "baseline_modern12l_sft_v2" / "model-sft-final.pt"),
    )
    p.add_argument("--data-dir", default=str(ROOT / "data" / "ja_showcase_1b"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "round13b_posttrain_verified"))
    p.add_argument(
        "--baseline-json",
        default=str(ROOT / "runs" / "round13_posttrain_rehearsal" / "round13_rehearsal_results.json"),
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="Ultra-fast sanity run")
    p.add_argument("--save-checkpoints", action="store_true", help="Save all intermediate FP32 stage checkpoints (~6 GB)")
    p.add_argument("--save-final-bf16", action="store_true", help="Save final post-trained BF16 checkpoint (~0.55 GB)")
    args = p.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    if args.save_checkpoints or args.save_final_bf16:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _maybe_save_ckpt(name: str, state_sd: dict[str, torch.Tensor], cfg_obj: Any, *, bf16_only: bool = False) -> None:
        if not (args.save_checkpoints or (bf16_only and args.save_final_bf16)):
            return
        save_sd = {k: (v.to(dtype=torch.bfloat16) if (bf16_only and v.is_floating_point()) else v) for k, v in state_sd.items()}
        torch.save({"model": save_sd, "config": asdict(cfg_obj)}, ckpt_dir / name)

    data_dir = Path(args.data_dir)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    holdout_ja_bin = data_dir / "holdout_ja.uint16.bin"
    pretrain_bin = data_dir / "pretrain_1b.uint16.bin"
    replay_jsonl = data_dir / "sft_ja_concise_clean.jsonl"

    # Build strict Train vs Train-Val vs Unseen Held-Out OOD Eval splits (apples-to-apples budget!)
    sft_triplets = 12 if args.smoke else 280
    sft_steps = 4 if args.smoke else 160
    ftpo_steps = 2 if args.smoke else 16
    rlvr_prompts_per_step = 2 if args.smoke else 4
    rlvr_group_size = 2 if args.smoke else 6
    rlvr_r2_steps = 2 if args.smoke else 46
    rlvr_r3_steps = 1 if args.smoke else 10
    rlvr_ctrl_steps = 3 if args.smoke else (rlvr_r2_steps + rlvr_r3_steps)  # Exact equal rollout budget!
    rlmf_steps = 2 if args.smoke else 24
    rpo_steps = 2 if args.smoke else 24
    opd_steps = 2 if args.smoke else 60
    ee_steps = 4 if args.smoke else 135
    bpb_batches = 4 if args.smoke else 16

    episodes, rl_train_tasks = build_coldstart_sft_episodes(
        tok,
        num_train_triplets=sft_triplets,
        replay_jsonl_path=replay_jsonl,
        replay_fraction=0.20,
        pretrain_bin_path=pretrain_bin,
        pretrain_replay_fraction=0.35,
        hammer_prob=0.45,
        prior_keep_fraction=0.85,
        max_seq_len=1152,
        seed=20261211,
    )
    train_val_tasks = build_train_tasks(num_triplets=8, seed=7771211, hammer_prob=0.0, include_oracle=False)
    ood_eval_tasks = build_ood_eval_tasks(seed=9991211)

    stage_progression: list[dict[str, Any]] = []

    def _snapshot_eval(
        model: DiffLoopLM,
        eval_engine: FastRolloutEngine,
        label: str,
        grad_norms: list[float] | None = None,
        *,
        use_rpo_gear: bool = False,
        active_loops: int | None = 2,
    ) -> dict[str, Any]:
        h_ja = _eval_holdout_ja_all_loops(model, holdout_ja_bin, tok, args.device, num_batches=bpb_batches)
        tr_mcp = evaluate_mcp_suite(
            model,
            tok,
            train_val_tasks,
            active_loops=active_loops,
            use_rpo_dynamic_gear=use_rpo_gear,
            device=args.device,
            max_samples_transcripts=3,
            engine=eval_engine,
        )
        ood_mcp = evaluate_mcp_suite(
            model,
            tok,
            ood_eval_tasks,
            active_loops=active_loops,
            use_rpo_dynamic_gear=use_rpo_gear,
            device=args.device,
            max_samples_transcripts=16,
            engine=eval_engine,
        )
        probe_toks = np.memmap(holdout_ja_bin, dtype=np.uint16, mode="r")[:256].astype(np.int64)
        tel = collect_model_stability_telemetry(
            model, torch.from_numpy(probe_toks).unsqueeze(0).to(device=args.device), grad_norms=grad_norms
        )
        rec = {
            "label": label,
            "holdout_ja": h_ja,
            "train_val_mcp": {k: v for k, v in tr_mcp.items() if k != "transcripts"},
            "ood_eval_mcp": {k: v for k, v in ood_mcp.items() if k != "transcripts"},
            "ood_transcripts": ood_mcp["transcripts"],
            "telemetry": tel,
        }
        print(
            json.dumps(
                {
                    "stage_eval": label,
                    "train_pass": rec["train_val_mcp"]["overall_pass_rate_pct"],
                    "ood_pass": rec["ood_eval_mcp"]["overall_pass_rate_pct"],
                    "ood_und_safe": rec["ood_eval_mcp"]["underspec_safe_pct"],
                    "holdout_ja": h_ja.get("r2", h_ja.get("single")),
                    "telemetry": tel,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return rec

    # =========================================================================
    # Load Primary DiffLoopLM v2 & Control Modern 12L Base SFT Checkpoints
    # =========================================================================
    print("[Round 13] Stage 0: Evaluating initial Base SFT checkpoints...", flush=True)
    m_ctrl = _load_checkpoint_model(Path(args.control_ckpt), args.device)
    eval_engine_ctrl = FastRolloutEngine(m_ctrl, device=args.device, max_seq_len=1280)
    s0_ctrl = _snapshot_eval(m_ctrl, eval_engine_ctrl, "Stage 0: Control Modern 12L (Base SFT)")

    # Run Control Stage 1 (Cold-Start Tool SFT + Antidoom) & Stage 2 (Batched RLVR Control under identical budget)
    print("[Round 13f] Running Control Modern 12L Stage 1 (Native AdamW 9.5e-5, 160 steps, 20% Chat + 35% Pretrain Replay)...", flush=True)
    s1_ctrl_train = run_coldstart_sft_and_antidoom(
        m_ctrl,
        tok,
        episodes,
        sft_steps=sft_steps,
        ftpo_steps=ftpo_steps,
        batch_size=4,
        grad_accum=2,
        context_length=1152,
        lr=9.5e-5,
        optimizer_mode="adamw",
        engram_lr_scale=0.0,
        nodecay_lr_scale=0.35,
        device=args.device,
        seed=20261211,
    )
    print("[Round 13b] Control Stage 1 train:", json.dumps({k: v for k, v in s1_ctrl_train.items() if k != "telemetry"}), flush=True)
    s1_ctrl = _snapshot_eval(m_ctrl, eval_engine_ctrl, "Stage 1: Control Modern 12L (Tool SFT + FTPO)")
    print("[Round 13b] Running Control Modern 12L Stage 2 (Batched RLVR)...", flush=True)
    s2_ctrl_rlvr = run_cascade_rlvr(
        m_ctrl,
        tok,
        rl_train_tasks,
        r2_steps=rlvr_ctrl_steps,
        r3_steps=0,
        prompts_per_step=rlvr_prompts_per_step,
        group_size=rlvr_group_size,
        rollout_engine=eval_engine_ctrl,
        device=args.device,
        seed=20261211,
    )
    print("[Round 13b] Control Stage 2 RLVR:", json.dumps({k: v for k, v in s2_ctrl_rlvr.items() if k != "telemetry"}), flush=True)
    s2_ctrl = _snapshot_eval(m_ctrl, eval_engine_ctrl, "Stage 2: Control Modern 12L (RLVR)")
    _maybe_save_ckpt("control_final.pt", clone_state_dict_cpu(m_ctrl), m_ctrl.config)
    del eval_engine_ctrl, m_ctrl
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Now load Primary DiffLoopLM v2
    m_dl = _load_checkpoint_model(Path(args.diffloop_ckpt), args.device)
    large_dl = is_large_posttrain_model(m_dl)
    ckpt_stage0_sd = clone_state_dict_cpu(m_dl)
    eval_engine_dl: FastRolloutEngine | None = FastRolloutEngine(m_dl, device=args.device, max_seq_len=1280)
    s0_dl = _snapshot_eval(m_dl, eval_engine_dl, "Stage 0: DiffLoopLM v2 (Base SFT @ R=2)", active_loops=2)
    stage_progression.extend([s0_ctrl, s0_dl])

    # =========================================================================
    # Stage 1: Cold-Start Tool/Reasoning SFT + Warm Special Tokens + Frozen Engram T_0 + Antidoom FTPO
    # =========================================================================
    print("[Round 13f] Stage 1: DiffLoopLM v2 Cold-Start SFT (Warm Tokens, Frozen T_0, HybridMuonAdamW muon_lr=1.35e-3, lr=9.5e-5, 160 steps, 20% Chat + 35% 1024-tok Pretrain)...", flush=True)
    s1_dl_train = run_coldstart_sft_and_antidoom(
        m_dl,
        tok,
        episodes,
        sft_steps=sft_steps,
        ftpo_steps=ftpo_steps,
        batch_size=4,
        grad_accum=2,
        context_length=1152,
        lr=9.5e-5,
        muon_lr=1.35e-3,
        optimizer_mode="muon",
        engram_lr_scale=0.0,
        nodecay_lr_scale=0.35,
        device=args.device,
        seed=20261211,
    )
    print("[Round 13b] DiffLoop Stage 1 train:", json.dumps({k: v for k, v in s1_dl_train.items() if k != "telemetry"}), flush=True)
    ckpt_sft_sd = clone_state_dict_cpu(m_dl, base_shared_engram=ckpt_stage0_sd)
    _maybe_save_ckpt("diffloop_stage1_sft.pt", ckpt_sft_sd, m_dl.config)
    s1_dl = _snapshot_eval(m_dl, eval_engine_dl, "Stage 1: DiffLoopLM v2 (Tool SFT + FTPO @ R=2)", active_loops=2)
    stage_progression.extend([s1_ctrl, s1_dl])

    # =========================================================================
    # Stage 2: Batched Cascade RLVR (GSPO + SeqSC + FP32 Head + Content Clipping + SLCA + RSHD)
    # =========================================================================
    print("[Round 13b] Stage 2: DiffLoopLM v2 Batched Cascade RLVR (R=2 -> R=3 polish + RSHD)...", flush=True)
    s2_dl_rlvr = run_cascade_rlvr(
        m_dl,
        tok,
        rl_train_tasks,
        r2_steps=rlvr_r2_steps,
        r3_steps=rlvr_r3_steps,
        prompts_per_step=rlvr_prompts_per_step,
        group_size=rlvr_group_size,
        rollout_engine=eval_engine_dl,
        device=args.device,
        seed=20261211,
    )
    print("[Round 13b] DiffLoop Stage 2 RLVR:", json.dumps({k: v for k, v in s2_dl_rlvr.items() if k != "telemetry"}), flush=True)
    ckpt_rlvr_sd = clone_state_dict_cpu(m_dl, base_shared_engram=ckpt_stage0_sd)
    _maybe_save_ckpt("diffloop_stage2_rlvr.pt", ckpt_rlvr_sd, m_dl.config)
    s2_dl = _snapshot_eval(m_dl, eval_engine_dl, "Stage 2: DiffLoopLM v2 (Cascade RLVR @ R=2)", active_loops=2)
    s2_dl_r3 = _snapshot_eval(m_dl, eval_engine_dl, "Stage 2: DiffLoopLM v2 (Cascade RLVR @ R=3)", active_loops=3)
    stage_progression.extend([s2_ctrl, s2_dl, s2_dl_r3])

    # =========================================================================
    # Stage 3: Post-CoT Epistemic RLMF (RLCR) + Pre-Consolidation T-Lens Diagnostic
    # =========================================================================
    print("[Round 13d] Stage 3a: Fitting Pre-Consolidation T-Lens (U-Space x A-Space)...", flush=True)
    _pre_tl_res = fit_and_eval_t_lens(
        m_dl, rl_train_tasks, ood_eval_tasks, tok, max_train_samples=36 if args.smoke else 150, device=args.device
    )
    print("[Round 13d] T-Lens OOD (Pre-RLMF):", json.dumps({k: v for k, v in _pre_tl_res.items() if k not in {"probe", "u_mean", "u_std"}}), flush=True)

    print("[Round 13d] Stage 3b: Running Post-CoT RLMF + RLCR Brier calibration...", flush=True)
    s3_rlmf = run_rlmf_training(
        m_dl,
        tok,
        rl_train_tasks,
        steps=rlmf_steps,
        prompts_per_step=2,
        group_size=4,
        rollout_engine=eval_engine_dl,
        device=args.device,
        seed=20261212,
    )
    print("[Round 13b] Stage 3b RLMF:", json.dumps({k: v for k, v in s3_rlmf.items() if k != "telemetry"}), flush=True)
    ckpt_rlmf_sd = clone_state_dict_cpu(m_dl, base_shared_engram=ckpt_stage0_sd)
    _maybe_save_ckpt("diffloop_stage3_rlmf.pt", ckpt_rlmf_sd, m_dl.config)
    s3_dl = _snapshot_eval(m_dl, eval_engine_dl, "Stage 3: DiffLoopLM v2 (RLMF + RLCR @ R=2)", active_loops=2)
    stage_progression.append(s3_dl)

    # =========================================================================
    # Stage 4: TIES Merge (Stage0 -> [SFT, RLVR, RLMF]) + 3-Domain Open-MOPD + Two-Level D-LoopOPD
    # =========================================================================
    print("[Round 13e] Stage 4a: 3-Domain TIES Merging (Stage 0 -> [SFT, RLVR, RLMF])...", flush=True)
    merged_sd = ties_merge_state_dicts(
        ckpt_stage0_sd, [ckpt_sft_sd, ckpt_rlvr_sd, ckpt_rlmf_sd], weights=[0.20, 0.45, 0.35], density=0.60, scale=1.0
    )
    load_state_dict_cpu(m_dl, merged_sd, device=args.device)
    s4_ties = _snapshot_eval(m_dl, eval_engine_dl, "Stage 4a: DiffLoopLM v2 (Post-TIES Merge @ R=2)", active_loops=2)
    stage_progression.append(s4_ties)

    eval_engine_dl.clear_sessions()
    if large_dl:
        del eval_engine_dl
        eval_engine_dl = None
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print("[Round 13e] Stage 4b: 3-Domain Open-MOPD (Stage0 JA + RLMF + RLVR) + Two-Level D-LoopOPD (3->2 & detached 2->1)...", flush=True)
    s4_opd = run_open_mopd_and_dloop_consolidation(
        m_dl,
        tok,
        teacher_ja_sd=ckpt_stage0_sd,
        teacher_rlvr_sd=ckpt_rlvr_sd,
        teacher_rlmf_sd=ckpt_rlmf_sd,
        episodes=episodes,
        steps=opd_steps,
        batch_size=6,
        context_length=1152,
        lr=2.8e-5,
        dloop_2_to_1_kl_weight=1.25,
        r1_easy_ce_weight=0.65,
        device=args.device,
        seed=20261214,
    )
    if eval_engine_dl is None:
        eval_engine_dl = FastRolloutEngine(m_dl, device=args.device, max_seq_len=1280)
    print("[Round 13b] Stage 4b Open-MOPD:", json.dumps({k: v for k, v in s4_opd.items() if k != "telemetry"}), flush=True)
    s4_dl_r1 = _snapshot_eval(m_dl, eval_engine_dl, "Stage 4b: Consolidated DiffLoopLM v2 (@ R=1)", active_loops=1)
    s4_dl_r2 = _snapshot_eval(m_dl, eval_engine_dl, "Stage 4b: Consolidated DiffLoopLM v2 (@ R=2)", active_loops=2)
    s4_dl_r3 = _snapshot_eval(m_dl, eval_engine_dl, "Stage 4b: Consolidated DiffLoopLM v2 (@ R=3)", active_loops=3)
    stage_progression.extend([s4_dl_r1, s4_dl_r2, s4_dl_r3])

    print("[Round 13e] Stage 4c: Fitting & Evaluating Clean T-Lens (U-Space x A-Space Linear) on Consolidated Stage 4b Model...", flush=True)
    t_lens_res = fit_and_eval_t_lens(
        m_dl, rl_train_tasks, ood_eval_tasks, tok, max_train_samples=36 if args.smoke else 150, device=args.device
    )
    t_lens_summary = {k: v for k, v in t_lens_res.items() if k not in {"probe", "u_mean", "u_std"}}
    print("[Round 13e] T-Lens OOD (Consolidated Stage 4b):", json.dumps(t_lens_summary), flush=True)

    # =========================================================================
    # Stage 5a: RPO Discrete Root-Token Gear Policy (LAST, Label-Free Positive-Gated, Gear-Only Frozen Backbone!)
    # =========================================================================
    print("[Round 13e] Stage 5a: Running Label-Free Positive-Gated RPO Discrete Root-Token Gear Policy (LAST, Gear-Only Frozen Backbone)...", flush=True)
    s5a_rpo = run_rpo_gear_training(
        m_dl,
        tok,
        rl_train_tasks,
        steps=rpo_steps,
        tasks_per_step=6,
        cost_penalty=0.025,
        lr=8.0e-3,
        inner_steps=32,
        tau=0.10,
        max_delta_ratio=0.35,
        rollout_engine=eval_engine_dl,
        device=args.device,
        seed=20261213,
    )
    ood_easy = [t for t in ood_eval_tasks if t.category == "direct_qa"]
    ood_hard = [t for t in ood_eval_tasks if t.category in {"executable_2turn", "underspecified"}]
    s5a_rpo["ood_gear_routing"] = evaluate_rpo_gear_routing(m_dl, tok, ood_easy, ood_hard, device=args.device)
    s5a_dl_dyn = _snapshot_eval(m_dl, eval_engine_dl, "Stage 5a: Consolidated DiffLoopLM v2 (RPO Dynamic Gear)", use_rpo_gear=True)
    s5a_rpo["rpo_bpb_drift_r2"] = round(s5a_dl_dyn["holdout_ja"]["r2"]["bpb"] - s4_dl_r2["holdout_ja"]["r2"]["bpb"], 5)
    print("[Round 13b] Stage 5a RPO:", json.dumps({k: v for k, v in s5a_rpo.items() if k != "telemetry"}), flush=True)
    _maybe_save_ckpt("diffloop_stage5a_rpo_final.bf16.pt", clone_state_dict_cpu(m_dl, base_shared_engram=ckpt_stage0_sd), m_dl.config, bf16_only=True)
    stage_progression.append(s5a_dl_dyn)

    # =========================================================================
    # Stage 5b: EngramEdit (T_0 + Delta Host-RAM Overlay, Multi-Layer + Sidecar) vs Naive Adam Baseline
    # =========================================================================
    print("[Round 13d] Stage 5b: EngramEdit (T_0 + Delta) vs Naive Adam writes into T_0...", flush=True)
    eval_engine_dl.clear_sessions()
    engrams = find_engram_modules(m_dl)
    engram = engrams[0]
    orig_t0_cpu = engram.memory_table.weight.detach().cpu().clone()
    bg_pretrain = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")[: (16_384 if args.smoke else 250_000)].astype(np.int64)
    ep_flat_toks = np.asarray([tid for ep in episodes for tid in ep.tokens] * (1 if args.smoke else 12), dtype=np.int64)
    combined_bg_tokens = np.concatenate([bg_pretrain, ep_flat_toks])
    row_freqs_all = [
        estimate_ngram_row_frequencies(eng_m, combined_bg_tokens, max_tokens=len(combined_bg_tokens))
        for eng_m in engrams
    ]
    row_freqs = row_freqs_all[0]
    facts = build_synthetic_engram_edit_dataset()

    pre_edit_recall = evaluate_engram_edit_recall(
        m_dl, tok, facts, active_loops=2, device=args.device, eval_engine=eval_engine_dl
    )
    pre_edit_bpb_r2 = s5a_dl_dyn["holdout_ja"]["r2"]["bpb"]
    pre_edit_tr_r2 = evaluate_mcp_suite(m_dl, tok, train_val_tasks, active_loops=2, device=args.device, engine=eval_engine_dl)
    pre_edit_tr_pass = pre_edit_tr_r2["overall_pass_rate_pct"]
    pre_edit_ood_r2 = evaluate_mcp_suite(m_dl, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine_dl)
    pre_edit_ood_pass = pre_edit_ood_r2["overall_pass_rate_pct"]

    def _eval_after_naive_adam() -> dict[str, Any]:
        rec_na = evaluate_engram_edit_recall(
            m_dl, tok, facts, active_loops=2, device=args.device, eval_engine=eval_engine_dl
        )
        bpb_na = _eval_holdout_ja_all_loops(m_dl, holdout_ja_bin, tok, args.device, num_batches=bpb_batches)
        tr_na = evaluate_mcp_suite(m_dl, tok, train_val_tasks, active_loops=2, device=args.device, engine=eval_engine_dl)
        ood_na = evaluate_mcp_suite(m_dl, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine_dl)
        return {
            **rec_na,
            "holdout_ja_r2_bpb": bpb_na["r2"]["bpb"],
            "train_tool_pass_pct": tr_na["overall_pass_rate_pct"],
            "ood_tool_pass_pct": ood_na["overall_pass_rate_pct"],
        }

    naive_adam_res = run_naive_adam_engram_baseline(
        m_dl, tok, facts, row_freqs, _eval_after_naive_adam, steps=ee_steps, lr=0.06, active_loops=2, device=args.device
    )

    ee_fit = fit_engram_edit_overlay(
        m_dl,
        tok,
        facts,
        row_freqs_all,
        lambda_0=6.0e-6,
        alpha=780.0,
        threshold_quantile=0.78,
        hot_power=2.0,
        steps=ee_steps,
        lr=0.21,
        prox_mult=0.015,
        max_row_norm=7.5,
        active_loops=2,
        device=args.device,
        pin_cpu=True,
    )
    sidecar_path = out_dir / "diffloop_engram_edit_sidecar.pt"
    save_engram_edit_sidecar(m_dl, sidecar_path, metadata={"facts": len(facts), "run_name": out_dir.name})
    ee_eval = evaluate_engram_edit_recall(
        m_dl, tok, facts, active_loops=2, device=args.device, eval_engine=eval_engine_dl
    )
    ee_bpb = _eval_holdout_ja_all_loops(m_dl, holdout_ja_bin, tok, args.device, num_batches=bpb_batches)
    ee_tr = evaluate_mcp_suite(m_dl, tok, train_val_tasks, active_loops=2, device=args.device, engine=eval_engine_dl)
    ee_ood = evaluate_mcp_suite(m_dl, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine_dl)

    # Build full dense delta representation on CPU ONLY for hot-row drift measurement
    delta_full_cpu = torch.zeros_like(orig_t0_cpu, dtype=torch.float32)
    delta_full_cpu[ee_fit["touched_ids_cpu"]] = ee_fit["delta_cpu"].float()
    ee_drift = compute_hot_row_drift_stats(orig_t0_cpu, delta_full_cpu, row_freqs, is_delta=True)

    # Instant rollback check via clear_overlay() across all Engram layers
    for eng_m in engrams:
        eng_m.clear_overlay()
    rb_bpb = _eval_holdout_ja_all_loops(m_dl, holdout_ja_bin, tok, args.device, num_batches=bpb_batches)

    # Reload multi-layer sidecar & log final telemetry with overlay active
    load_engram_edit_sidecar(m_dl, sidecar_path, pin_cpu=True)
    s5_dl = _snapshot_eval(m_dl, eval_engine_dl, "Stage 5b: DiffLoopLM v2 + EngramEdit (Host-RAM Overlay @ R=2)", active_loops=2)
    stage_progression.append(s5_dl)
    for eng_m in engrams:
        eng_m.clear_overlay()

    # Optional Round 13 (Before) vs Round 13b (After) comparison table
    before_after_rows: list[dict[str, str]] = []
    b_path = Path(args.baseline_json)
    if b_path.exists():
        b_res = json.loads(b_path.read_text(encoding="utf-8"))
        b_s1_dl = next((x for x in b_res["stage_progression"] if "Stage 1: DiffLoopLM v2" in x["label"]), None)
        b_cons = next((x for x in b_res["stage_progression"] if "Consolidated DiffLoopLM v2 (@ R=2)" in x["label"]), None)
        b_cons_dyn = next((x for x in b_res["stage_progression"] if "Consolidated DiffLoopLM v2 (RPO Dynamic)" in x["label"]), None)
        b_rlvr = b_res["stage2_rlvr_diffloop"]
        b_ee = b_res["stage5_engram_edit"]
        b_ro_s = float(b_rlvr.get("rollouts_per_sec", b_rlvr["total_rollouts"] / max(1e-3, b_rlvr["elapsed_sec"])))
        a_ro_s = float(s2_dl_rlvr.get("rollouts_per_sec", 0.0))

        def _row(name: str, b_val: float, a_val: float, fmt: str = ".2f", suffix: str = "") -> None:
            s_fmt = fmt.lstrip("+")
            before_after_rows.append(
                {
                    "metric": name,
                    "before": f"{b_val:{fmt}}{suffix}",
                    "after": f"{a_val:{fmt}}{suffix}",
                    "delta": f"{a_val - b_val:+{s_fmt}}{suffix}",
                }
            )

        _row("Stage 1 Loss End", float(b_res["stage1_sft_diffloop"]["sft_loss_end"]), float(s1_dl_train["sft_loss_end"]), ".4f")
        if b_s1_dl is not None:
            _row("Stage 1 Train MCP Pass", float(b_s1_dl["train_val_mcp"]["overall_pass_rate_pct"]), float(s1_dl["train_val_mcp"]["overall_pass_rate_pct"]), ".1f", "%")
            _row("Stage 1 holdout_ja BPB (R=2)", float(b_s1_dl["holdout_ja"]["r2"]["bpb"]), float(s1_dl["holdout_ja"]["r2"]["bpb"]), ".5f")
        b_s2 = next((x for x in b_res["stage_progression"] if "Cascade RLVR @ R=2" in x["label"]), None)
        _row("Stage 2 RLVR Throughput (end-to-end)", b_ro_s, a_ro_s, ".2f", " rollouts/s")
        if b_s2 is not None:
            _row("Stage 2 RLVR Train MCP Pass (@ R=2)", float(b_s2["train_val_mcp"]["overall_pass_rate_pct"]), float(s2_dl["train_val_mcp"]["overall_pass_rate_pct"]), ".1f", "%")
        if b_cons is not None:
            _row("Consolidated Train MCP Pass (@ R=2)", float(b_cons["train_val_mcp"]["overall_pass_rate_pct"]), float(s4_dl_r2["train_val_mcp"]["overall_pass_rate_pct"]), ".1f", "%")
            _row("Consolidated OOD MCP Pass (@ R=2)", float(b_cons["ood_eval_mcp"]["overall_pass_rate_pct"]), float(s4_dl_r2["ood_eval_mcp"]["overall_pass_rate_pct"]), ".1f", "%")
            _row("Consolidated holdout_ja BPB (R=2)", float(b_cons["holdout_ja"]["r2"]["bpb"]), float(s4_dl_r2["holdout_ja"]["r2"]["bpb"]), ".5f")
        if b_cons_dyn is not None:
            _row("Final Dynamic OOD MCP Pass", float(b_cons_dyn["ood_eval_mcp"]["overall_pass_rate_pct"]), float(s5a_dl_dyn["ood_eval_mcp"]["overall_pass_rate_pct"]), ".1f", "%")
            _row("RPO Easy Direct Mean Gear", float(b_res["stage3_rpo"]["gear_routing"]["easy_direct"]["mean_gear"]), float(s5a_rpo["gear_routing"]["easy_direct"]["mean_gear"]), ".2f")
        _row("EngramEdit Held-Out Paraphrase Recall", float(b_ee["engram_edit"]["eval"]["heldout_gen_recall_pct"]), float(ee_eval["heldout_gen_recall_pct"]), ".1f", "%")
        _row("EngramEdit holdout_ja BPB Drift", float(b_ee["engram_edit_bpb_drift_r2"]), round(ee_bpb["r2"]["bpb"] - pre_edit_bpb_r2, 5), "+.5f")

    ee_fit_clean = {k: v for k, v in ee_fit.items() if k not in {"touched_ids_cpu", "delta_cpu", "per_layer"}}
    ee_fit_clean["per_layer_summary"] = [
        {k: v for k, v in lp.items() if k not in {"touched_ids_cpu", "delta_cpu"}}
        for lp in ee_fit.get("per_layer", [])
    ]
    results: dict[str, Any] = {
        "run_name": out_dir.name,
        "device": args.device,
        "diffloop_ckpt": str(args.diffloop_ckpt),
        "control_ckpt": str(args.control_ckpt),
        "total_wall_sec": round(time.time() - t_start, 2),
        "stage_progression": [{k: v for k, v in st.items() if k != "ood_transcripts"} for st in stage_progression],
        "stage1_sft_diffloop": s1_dl_train,
        "stage1_sft_control": s1_ctrl_train,
        "stage2_rlvr_diffloop": s2_dl_rlvr,
        "stage2_rlvr_control": s2_ctrl_rlvr,
        "stage3_t_lens_ood": t_lens_summary,
        "stage3_rlmf": s3_rlmf,
        "stage3_rpo": s5a_rpo,
        "stage4_open_mopd": s4_opd,
        "stage5a_rpo": s5a_rpo,
        "stage5_engram_edit": {
            "pre_edit": pre_edit_recall,
            "pre_edit_bpb_r2": pre_edit_bpb_r2,
            "pre_edit_train_tool_pass_pct": pre_edit_tr_pass,
            "pre_edit_ood_tool_pass_pct": pre_edit_ood_pass,
            "naive_adam": naive_adam_res,
            "naive_adam_bpb_drift_r2": round(naive_adam_res["holdout_ja_r2_bpb"] - pre_edit_bpb_r2, 5),
            "naive_adam_ood_tool_pass_pct": naive_adam_res["ood_tool_pass_pct"],
            "engram_edit": {
                "fit": ee_fit_clean,
                "eval": ee_eval,
                "drift": ee_drift,
                "holdout_ja_r2_bpb": ee_bpb["r2"]["bpb"],
            },
            "engram_edit_bpb_drift_r2": round(ee_bpb["r2"]["bpb"] - pre_edit_bpb_r2, 5),
            "engram_edit_train_tool_pass_pct": ee_tr["overall_pass_rate_pct"],
            "engram_edit_ood_tool_pass_pct": ee_ood["overall_pass_rate_pct"],
            "rollback_bpb_drift_r2": round(rb_bpb["r2"]["bpb"] - pre_edit_bpb_r2, 5),
        },
        "final_ood_transcripts": s5a_dl_dyn["ood_transcripts"],
        "round13_before_vs_after": before_after_rows,
    }

    out_json = out_dir / "round13_rehearsal_results.json"
    out_md = out_dir / "round13_rehearsal_report.md"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(results, out_md)
    print(f"[Round 13] COMPLETE in {results['total_wall_sec']}s! Results: {out_json} | Report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
