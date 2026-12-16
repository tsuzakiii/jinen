from __future__ import annotations

import argparse
import gc
import json
import math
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

from diff_loop_llm.agentic_v4_env import (  # noqa: E402
    audit_texts_zero_leak,
    build_v4_rlvr_agentic_pool,
)
from diff_loop_llm.mcp_env import encode_chat_prompt  # noqa: E402
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    FastRolloutEngine,
    FinalLoopASEBuffer,
    clone_state_dict_cpu,
    evaluate_math_cot_suite,
    load_state_dict_cpu,
    load_v2_math_tasks,
    load_v2_tokenized_episodes,
    run_cascade_rlvr,
    run_coldstart_sft_and_antidoom,
    run_v31_ties_four_stream_mopd,
    ties_merge_state_dicts,
)
from run_2b_posttrain_v2_1 import _share_engram_ptrs_with_base  # noqa: E402
from run_2b_production_posttrain import (  # noqa: E402
    _eval_32k_long_context,
    _eval_holdouts_all_loops,
    _load_2b_checkpoint,
    _save_mixed_bf16_checkpoint,
    _verify_h100_base_integrity,
    _verify_tokenizer_parity,
)
from run_external_benchmark_v2_compare import (  # noqa: E402
    evaluate_diffloop_on_frozen_benchmark,
    merge_and_write_v2_benchmark,
)


def _load_restraint_rl_prompts(jsonl_path: Path) -> list[tuple[str, str, list[str]]]:
    if not jsonl_path.exists():
        return []
    out: list[tuple[str, str, list[str]]] = []
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        out.append((str(r["lang"]), str(r["user_prompt"]), list(r.get("keywords", []))))
    return out


def _sample_pretrain_1536_episodes(pretrain_bin: Path, *, num_episodes: int = 1200, context_length: int = 1536, seed: int = 20261509) -> list[Any]:
    from run_2b_posttrain_v3_1 import _sample_pretrain_1536_episodes as _sp  # noqa: E402

    return _sp(pretrain_bin, num_episodes=num_episodes, context_length=context_length, seed=seed)


def _write_v4_report_md(results: dict[str, Any], bench_merged: dict[str, Any] | None, out_md: Path) -> None:
    lines: list[str] = []
    lines.append(f"# DiffLoopLM v2-MoE (`1.970B`) — Post-Training V4 Agentic Report (`{results['run_name']}`)")
    lines.append("")
    lines.append(f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/60.0:.1f} min)`")
    lines.append(f"- **Base Checkpoint (Read-Only SHA256 verified)**: `{results['base_stage2_ckpt']}` | `IsReadOnly & SHA256 OK={all(v['is_readonly'] and v['verified'] for v in results['h100_base_integrity_post'].values())}`")
    lines.append(f"- **Zero Benchmark Contamination**: SFT leak audit = `{results['dataset_summary']['leak_count']}` leaks (`{results['dataset_summary']['audited_items']}` items), RLVR pool leak audit = `{results['rlvr_leak_audit']['leak_count']}` leaks (`{results['rlvr_leak_audit']['audited_items']}` items).")
    lines.append("")

    lines.append("## 1. Peak VRAM & Stage Compute Budget")
    for k, v in results.get("stage_peak_vram_gib", {}).items():
        lines.append(f"- `{k}`: **`{v:.3f} GiB`**")
    lines.append("")

    lines.append("## 2. Holdout Language Modeling & Long-Context (`32k` Passkey)")
    lines.append("")
    lines.append("| Checkpoint | `holdout_ja` BPB (`R=1 / R=2 / R=3`) | `val_ja_8k` (`R=2`) | `val_en_8k` (`R=2`) | `val_code_tool_8k` (`R=2`) | `32k` Passkey Top-1 (`R=2`) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in results.get("holdout_table", []):
        lbl = row["label"]
        ho = row["holdouts"]
        hj = ho["holdout_ja"]
        v8 = ho["val_8k"]
        pk32 = results.get("long_context_32k", {}).get(lbl, {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")
        pk_s = f"`{pk32:.1f}%`" if pk32 is not None else "N/A"
        lines.append(
            f"| **{lbl}** | `{hj['r1']['bpb_manifest_bpt']:.5f} / {hj['r2']['bpb_manifest_bpt']:.5f} / {hj['r3']['bpb_manifest_bpt']:.5f}` | "
            f"`{v8['val_ja_8k']['r2']['nll']:.5f}` | `{v8['val_en_8k']['r2']['nll']:.5f}` | `{v8['val_code_tool_8k']['r2']['nll']:.5f}` | {pk_s} |"
        )
    lines.append("")

    lines.append("## 3. `64`-Problem Held-Out Math CoT Progression")
    for lbl, mr in results.get("math_cot_comparison", {}).items():
        bs = mr.get("by_source", {})
        lines.append(
            f"- **{lbl}**: **`{mr['overall_acc_pct']:.1f}%`** "
            f"(`gsm8k_ja={bs.get('gsm8k_ja_test', {}).get('acc_pct', 0):.1f}%`, `gsm8k_en={bs.get('gsm8k_en_test', {}).get('acc_pct', 0):.1f}%`, "
            f"`prog_ja={bs.get('unseen_prog_ja', {}).get('acc_pct', 0):.1f}%`, Hygiene=`{mr['tag_hygiene_ok_pct']:.1f}%`)"
        )
    lines.append("")

    if bench_merged and "models" in bench_merged:
        lines.append("## 4. Frozen 64-Task External SLM Head-to-Head (`V3.1` vs `V4 @ R=2/R=3` vs Peers)")
        lines.append("")
        lines.append("| Model | Closed-Book (`A+C`) | Tool-Aug (`64` All) | `Δ (A+C -> +Tools)` | Cat A (`Know`) | Cat B (`bash`) | Cat C (`Quant`) | Cat D (`Comp`) | Restraint / False Call | Syntax Valid |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for md in bench_merged["models"].values():
            sm = md["summary"]
            lines.append(
                f"| **{md['display_name']}** | `{sm['closed_book_overall_pct']:.1f}%` | **`{sm['tools_overall_64_pct']:.1f}%`** | `{sm['delta_paired_AC_pp']:+.1f} pp` | "
                f"`{sm['closed_book_A_knowledge_pct']:.1f}%->{sm['tools_A_knowledge_pct']:.1f}%` | `{sm['tools_B_bash_pct']:.1f}%` | "
                f"`{sm['closed_book_C_quant_pct']:.1f}%->{sm['tools_C_quant_pct']:.1f}%` | `{sm['tools_D_composite_pct']:.1f}%` | "
                f"`{sm['tools_D_restraint_pass_pct']:.1f}% / {sm['false_call_rate_on_restraint_pct']:.1f}%` | `{sm['tool_call_syntax_validity_pct']:.1f}%` |"
            )
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="DiffLoopLM v2-MoE (1.970B) Post-Training V4 Agentic Pipeline + Frozen External Benchmark Verification")
    p.add_argument("--h100-dir", default=str(ROOT / "runs" / "diffloop_2b_h100"))
    p.add_argument("--ja-data-dir", default=str(ROOT / "data" / "ja_showcase_1b"))
    p.add_argument("--v4-data-dir", default=str(ROOT / "data" / "posttrain_v4"))
    p.add_argument("--v3-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v3"))
    p.add_argument("--v1-bench-json", default=str(ROOT / "runs" / "external_slm_benchmark_v1" / "benchmark_results.json"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v4_agentic"))
    p.add_argument("--bench-out-dir", default=str(ROOT / "runs" / "external_slm_benchmark_v2"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume-from-sft", action="store_true")
    p.add_argument("--resume-from-rlvr", action="store_true")
    p.add_argument("--skip-hash-check", action="store_true")
    p.add_argument("--sft-steps", type=int, default=960)
    p.add_argument("--ftpo-steps", type=int, default=60)
    p.add_argument("--sft-ctx", type=int, default=1792)
    p.add_argument("--rlvr-r2-steps", type=int, default=75)
    p.add_argument("--rlvr-r3-steps", type=int, default=55)
    p.add_argument("--opd-steps", type=int, default=110)
    args = p.parse_args()

    t_all = time.time()
    h100_dir = Path(args.h100_dir)
    ja_data_dir = Path(args.ja_data_dir)
    v4_data_dir = Path(args.v4_data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage2_ckpt = h100_dir / "ckpt_stage2_32k" / "model-final-step-00002140-mixed_bf16.pt"
    h100_tok_path = h100_dir / "tokenizer.json"
    colab_tok_path = ja_data_dir / "tokenizer.json"
    holdout_ja_bin = ja_data_dir / "holdout_ja.uint16.bin"
    pretrain_bin = ja_data_dir / "pretrain_1b.uint16.bin"
    val_bins = {
        "val_ja_8k": h100_dir / "ckpt_stage2_32k" / "val_ja.uint16.bin",
        "val_en_8k": h100_dir / "ckpt_stage2_32k" / "val_en.uint16.bin",
        "val_code_tool_8k": h100_dir / "ckpt_stage2_32k" / "val_code_tool.uint16.bin",
    }

    print("[2B PostTrain V4] Verifying H100 Base Immutability & Tokenizer Parity...", flush=True)
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))
    tok_parity = _verify_tokenizer_parity(h100_tok_path, colab_tok_path, h100_dir)
    tok = Tokenizer.from_file(str(h100_tok_path))

    ja_batches = 4 if args.smoke else 32
    val8k_batches = 2 if args.smoke else 16
    lc_batches = 1 if args.smoke else 4
    needle_trials = 2 if args.smoke else 6
    sft_steps = 4 if args.smoke else int(args.sft_steps)
    sft_ga = 1 if args.smoke else 4
    ftpo_steps = 4 if args.smoke else int(args.ftpo_steps)
    sft_ctx = int(args.sft_ctx)
    rl_r2 = 2 if args.smoke else int(args.rlvr_r2_steps)
    rl_r3 = 2 if args.smoke else int(args.rlvr_r3_steps)
    opd_steps = 4 if args.smoke else int(args.opd_steps)

    print("[2B PostTrain V4] Loading data/posttrain_v4/ & building 0-leak RLVR Agentic Sandbox Pool...", flush=True)
    episodes_all = load_v2_tokenized_episodes(v4_data_dir / "tokenized_sft_v4.pt")
    ftpo_surgical = torch.load(v4_data_dir / "ftpo_surgical_pairs_v4.pt", map_location="cpu", weights_only=False)
    ds_summary = json.loads((v4_data_dir / "dataset_summary_v4.json").read_text(encoding="utf-8"))
    assert ds_summary["leak_count"] == 0, f"V4 SFT dataset failed leak audit: {ds_summary}"

    if args.smoke:
        by_dk: dict[str, list[Any]] = {}
        for ep in episodes_all:
            by_dk.setdefault(ep.domain_kind, []).append(ep)
        episodes = [ep for lst in by_dk.values() for ep in lst[:16]]
        ftpo_surgical = ftpo_surgical[:8]
    else:
        episodes = episodes_all

    lc_npz = np.load(v4_data_dir / "long_ctx_8k_v4.npz")
    long_ctx_8k = (lc_npz["inps"], lc_npz["tgts"])
    rl_math_pool = load_v2_math_tasks(v4_data_dir / "rl_math_train_v4.jsonl")
    eval_math_64 = load_v2_math_tasks(v4_data_dir / "eval_math_cot_64.jsonl")
    eval_math_tasks = eval_math_64[:6] if args.smoke else eval_math_64
    rest_prompts = _load_restraint_rl_prompts(v4_data_dir / "restraint_rl_prompts_v4.jsonl")

    rlvr_agentic_pool = build_v4_rlvr_agentic_pool(
        num_total=(24 if args.smoke else 640),
        seed=20261521,
        restraint_pairs=rest_prompts,
    )
    rlvr_leak = audit_texts_zero_leak([(t.task_id, t.system_prompt + "\n" + t.user_prompt) for t in rlvr_agentic_pool])
    assert rlvr_leak["leak_count"] == 0, f"V4 RLVR pool failed zero-leak check: {rlvr_leak}"

    stage_peak_vram: dict[str, float] = {}
    holdout_table: list[dict[str, Any]] = []
    long_context_32k: dict[str, Any] = {}
    math_cot_comparison: dict[str, Any] = {}

    v3_json_p = Path(args.v3_dir) / "final_2b_evaluation_results.json"
    v3_results = json.loads(v3_json_p.read_text(encoding="utf-8")) if v3_json_p.exists() else None
    if v3_results and not args.smoke:
        for lbl in ("Stage-1 (4k) Base", "Stage-2 (32k) Base"):
            row = next((x for x in v3_results.get("holdout_table", []) if lbl in x.get("label", "")), None)
            if row:
                holdout_table.append(row)
            if lbl in v3_results.get("long_context_32k", {}):
                long_context_32k[lbl] = v3_results["long_context_32k"][lbl]
        if "Stage-2 (32k) Base (@ R=2)" in v3_results.get("math_cot_comparison", {}):
            math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = v3_results["math_cot_comparison"]["Stage-2 (32k) Base (@ R=2)"]

    print("[2B PostTrain V4] Loading Read-Only Stage-2 (32k) Base onto CUDA...", flush=True)
    model = _load_2b_checkpoint(stage2_ckpt, args.device, offload_engram=True, trainable=True, checkpoint_loops=True)
    ckpt_stage2_base_sd = clone_state_dict_cpu(model)

    # =========================================================================
    # Stage 1: Agentic Cold-Start SFT + Surgical Multi-Tool FTPO
    # =========================================================================
    p1_ckpt_path = out_dir / "ckpt_v4_sft.pt"
    if (args.resume_from_sft or args.resume_from_rlvr) and p1_ckpt_path.exists():
        print(f"[2B PostTrain V4] Resuming Stage 1 from {p1_ckpt_path}...", flush=True)
        ck1 = torch.load(p1_ckpt_path, map_location="cpu", weights_only=False)
        ckpt_v4_sft_sd = _share_engram_ptrs_with_base(ck1["model"], ckpt_stage2_base_sd)
        s1_res = ck1.get("train_metrics", {"resumed": True})
        del ck1
        load_state_dict_cpu(model, ckpt_v4_sft_sd, device=args.device)
        s1_info = {"path": str(p1_ckpt_path), "resumed": True}
    else:
        print(f"[2B PostTrain V4] Stage 1: Token-Free SFT ({sft_steps} steps @ ctx={sft_ctx}) + Surgical FTPO ({ftpo_steps} steps)...", flush=True)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        s1_res = run_coldstart_sft_and_antidoom(
            model,
            tok,
            episodes,
            sft_steps=sft_steps,
            ftpo_steps=ftpo_steps,
            batch_size=2,
            grad_accum=sft_ga,
            context_length=sft_ctx,
            lr=8.5e-5,
            muon_lr=1.15e-3,
            optimizer_mode="muon",
            engram_lr_scale=0.0,
            long_ctx_sequences=long_ctx_8k,
            long_ctx_every=(2 if args.smoke else 12),
            long_ctx_weight=0.45,
            use_gear_tokens=False,
            r1_domains=("ja_chat_replay", "pretrain_ja_replay", "tool_direct"),
            r1_loss_weight=0.10,
            extra_ftpo_pairs=ftpo_surgical,
            progress_every=(1 if args.smoke else 60),
            device=args.device,
            seed=20261511,
        )
        if args.device.startswith("cuda"):
            stage_peak_vram["stage1_sft_v4_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        ckpt_v4_sft_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s1_info = _save_mixed_bf16_checkpoint(
            model, p1_ckpt_path, step=1, stage="v4_sft", parent_checkpoint=str(stage2_ckpt),
            base_shared_engram=ckpt_stage2_base_sd, verify_reload_strict=False,
            extra={"train_metrics": {k: v for k, v in s1_res.items() if k != "telemetry"}},
        )

    # =========================================================================
    # Stage 2: Live Multi-Tool Sandbox GRPO (`max_turns=4`, `ASE`, `Clip-Cov`, `RSHD`)
    # =========================================================================
    p2_ckpt_path = out_dir / "ckpt_v4_rlvr.pt"
    if args.resume_from_rlvr and p2_ckpt_path.exists():
        print(f"[2B PostTrain V4] Resuming Stage 2 from {p2_ckpt_path}...", flush=True)
        ck2 = torch.load(p2_ckpt_path, map_location="cpu", weights_only=False)
        ckpt_v4_rlvr_sd = _share_engram_ptrs_with_base(ck2["model"], ckpt_stage2_base_sd)
        s2_res = ck2.get("train_metrics", {"resumed": True})
        del ck2
        load_state_dict_cpu(model, ckpt_v4_rlvr_sd, device=args.device)
        s2_info = {"path": str(p2_ckpt_path), "resumed": True}
    else:
        print(f"[2B PostTrain V4] Stage 2: Live Multi-Tool Sandbox GRPO (R=2:{rl_r2} -> R=3:{rl_r3}, max_turns=4, ASE + Clip-Cov 2%)...", flush=True)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        rl_engine = FastRolloutEngine(model, device=args.device, max_seq_len=2048)
        ase_buf = FinalLoopASEBuffer(max_size=64)
        try:
            s2_res = run_cascade_rlvr(
                model,
                tok,
                rlvr_agentic_pool,
                r2_steps=rl_r2,
                r3_steps=rl_r3,
                prompts_per_step=(2 if args.smoke else 4),
                group_size=(2 if args.smoke else 4),
                lr=1.2e-5,
                kl_beta=0.025,
                micro_batch_size=1,
                rollout_engine=rl_engine,
                math_tasks=rl_math_pool,
                math_fraction=0.14,
                math_max_turn_tokens=224,
                max_turns=4,
                max_turn_tokens=160,
                penalize_think_in_r1=False,
                use_gear_tokens=False,
                forbid_gear_tokens=True,
                clip_cov_frac=0.02,
                enable_ase=True,
                ase_buffer=ase_buf,
                ase_scale=0.06,
                progress_every=(1 if args.smoke else 15),
                device=args.device,
                seed=20261522,
            )
        finally:
            rl_engine.clear_sessions()
            del rl_engine
        if args.device.startswith("cuda"):
            stage_peak_vram["stage2_rlvr_v4_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        ckpt_v4_rlvr_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s2_info = _save_mixed_bf16_checkpoint(
            model, p2_ckpt_path, step=2, stage="v4_rlvr", parent_checkpoint=str(p1_ckpt_path),
            base_shared_engram=ckpt_stage2_base_sd, verify_reload_strict=False,
            extra={"train_metrics": {k: v for k, v in s2_res.items() if k != "telemetry"}},
        )

    # =========================================================================
    # Stage 3: TIES Merge (`[0.20 sft, 0.80 rlvr]`) + 4-Stream Top-64 Open-MOPD (15% Base)
    # =========================================================================
    print(f"[2B PostTrain V4] Stage 3: TIES ([0.20 sft, 0.80 rlvr], density=0.70) + 4-Stream Top-64 Open-MOPD ({opd_steps} steps)...", flush=True)
    ties_sd = ties_merge_state_dicts(
        ckpt_stage2_base_sd,
        [ckpt_v4_sft_sd, ckpt_v4_rlvr_sd],
        weights=[0.20, 0.80],
        density=0.70,
        scale=1.0,
    )
    load_state_dict_cpu(model, ties_sd, device=args.device)
    del ties_sd
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    base_pt_eps = _sample_pretrain_1536_episodes(pretrain_bin, num_episodes=(16 if args.smoke else 1000), context_length=sft_ctx, seed=20261509)
    ja_prose_eps = [e for e in episodes if e.domain_kind in {"ja_chat_replay", "tool_direct"} and e.think_char_len == 0 and len(e.tokens) <= 450]
    tool_eps = [e for e in episodes if e.domain_kind in {"tool_exec", "tool_underspec", "tool_direct"}]
    cot_eps = [e for e in episodes if e.domain_kind == "cot_reasoning"]
    if args.smoke:
        ja_prose_eps = (ja_prose_eps or episodes)[:16]
        tool_eps = (tool_eps or episodes)[:16]
        cot_eps = (cot_eps or episodes)[:16]

    s3_opd = run_v31_ties_four_stream_mopd(
        model,
        tok,
        teacher_base_sd=ckpt_stage2_base_sd,
        teacher_sft_sd=ckpt_v4_sft_sd,
        teacher_tool_sd=ckpt_v4_rlvr_sd,
        teacher_cot_sd=ckpt_v4_rlvr_sd,
        base_episodes=base_pt_eps,
        ja_prose_episodes=ja_prose_eps,
        tool_episodes=tool_eps,
        cot_episodes=cot_eps,
        spec_tool_pool=rlvr_agentic_pool,
        long_ctx_anchor=long_ctx_8k,
        steps=opd_steps,
        batch_size=(4 if args.smoke else 8),
        stream_counts=(1, 1, 1, 1) if args.smoke else (1, 2, 4, 1),  # 12.5% Base + 8k anchor (~15% total) preserves `<|im_end|>`!
        spec_a_rollouts_target=(8 if args.smoke else 160),
        context_length=sft_ctx,
        lr=1.8e-5,
        kl_weight=0.75,
        ce_weight=0.25,
        dloop_kl_weight=0.25,
        dloop_2_to_1_kl_weight=1.15,
        r1_easy_ce_weight=0.25,
        topk_distill=64,
        micro_batch_size=1,
        long_ctx_every=(2 if args.smoke else 10),
        long_ctx_weight=0.40,
        max_turns=4,
        max_turn_tokens=160,
        progress_every=(1 if args.smoke else 22),
        device=args.device,
        seed=20261531,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage3_v4_mopd_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del ckpt_v4_sft_sd, ckpt_v4_rlvr_sd
    gc.collect()

    s4_ckpt_path = out_dir / "ckpt_post4_consolidated_final.pt"
    s4_info = _save_mixed_bf16_checkpoint(
        model,
        s4_ckpt_path,
        step=4,
        stage="post4_consolidated_final_v4",
        parent_checkpoint=str(p2_ckpt_path),
        base_shared_engram=ckpt_stage2_base_sd,
        verify_reload_strict=True,
        extra={"train_metrics": {k: v for k, v in s3_opd.items() if k != "telemetry"}},
    )
    del ckpt_stage2_base_sd
    gc.collect()

    # =========================================================================
    # Stage 4: Holdouts, 32k Passkey, Math CoT & Frozen 64-Task External SLM Benchmark
    # =========================================================================
    print("[2B PostTrain V4] Stage 4: Evaluating holdouts, 32k Passkey & 64-problem Math CoT...", flush=True)
    s4_holdouts = _eval_holdouts_all_loops(
        model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
    )
    holdout_table.append({"label": "Post-4 V4 Consolidated Final", "holdouts": s4_holdouts})
    long_context_32k["Post-4 V4 Consolidated Final"] = _eval_32k_long_context(
        model, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=False
    )
    ev_engine = FastRolloutEngine(model, device=args.device, max_seq_len=2048)
    for r_l in (2, 3):
        math_cot_comparison[f"V4 Post-4 (@ R={r_l})"] = evaluate_math_cot_suite(
            model, tok, eval_math_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=ev_engine
        )
    ev_engine.clear_sessions()
    del ev_engine, model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print("[2B PostTrain V4] Running Frozen 64-Task External Benchmark (`V4 @ R=2 & @ R=3`)...", flush=True)
    v4_bench_models = evaluate_diffloop_on_frozen_benchmark(
        s4_ckpt_path,
        loops_list=(2, 3),
        repetition_penalty=1.0,
        needle_trials=needle_trials,
        device=args.device,
        sanity_only=args.smoke,
    )
    bench_merged: dict[str, Any] | None = None
    if not args.smoke and Path(args.v1_bench_json).exists():
        bench_merged = merge_and_write_v2_benchmark(
            v4_bench_models,
            v1_json_path=Path(args.v1_bench_json),
            out_dir=Path(args.bench_out_dir),
            repetition_penalty=1.0,
            device=args.device,
        )

    integrity_post = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))
    results: dict[str, Any] = {
        "run_name": out_dir.name,
        "device": args.device,
        "smoke": bool(args.smoke),
        "base_stage2_ckpt": str(stage2_ckpt),
        "tokenizer_parity": tok_parity,
        "dataset_summary": ds_summary,
        "rlvr_leak_audit": rlvr_leak,
        "h100_base_integrity_pre": integrity_pre,
        "h100_base_integrity_post": integrity_post,
        "total_wall_sec": round(time.time() - t_all, 2),
        "stage_peak_vram_gib": stage_peak_vram,
        "saved_checkpoints": {
            "ckpt_v4_sft": s1_info,
            "ckpt_v4_rlvr": s2_info,
            "ckpt_post4_consolidated_final": s4_info,
        },
        "stage1_sft": {k: v for k, v in s1_res.items() if k != "telemetry"},
        "stage2_rlvr": {k: v for k, v in s2_res.items() if k != "telemetry"},
        "stage3_mopd": {k: v for k, v in s3_opd.items() if k != "telemetry"},
        "holdout_table": holdout_table,
        "long_context_32k": long_context_32k,
        "math_cot_comparison": math_cot_comparison,
        "frozen_benchmark_v4_summaries": {k: v["summary"] for k, v in v4_bench_models.items()},
    }
    (out_dir / "final_2b_evaluation_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_v4_report_md(results, bench_merged, out_dir / "final_2b_evaluation_report.md")
    print(f"[2B PostTrain V4] COMPLETE in {results['total_wall_sec']:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
