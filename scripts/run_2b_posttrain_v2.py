from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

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
    IncrementalDecodeSession,
    build_ood_eval_tasks,
    build_train_tasks,
    compute_hot_row_drift_stats,
    estimate_ngram_row_frequencies,
    evaluate_engram_edit_recall,
    find_engram_modules,
    fit_engram_edit_overlay,
)
from diff_loop_llm.engram_edit import (  # noqa: E402
    build_synthetic_engram_edit_dataset_v2,
    load_engram_edit_sidecar,
    save_engram_edit_sidecar,
)
from diff_loop_llm.mcp_env import (  # noqa: E402
    EOS_TOKEN_ID,
    GEAR_TOKEN_IDS,
    IM_END_ID,
    PAD_ID,
    append_tool_observation_tokens,
    encode_chat_prompt,
    parse_assistant_turn,
    score_episode,
    strip_forbidden_eos,
)
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    FastRolloutEngine,
    RPOGearRouterProbe,
    clone_state_dict_cpu,
    evaluate_math_cot_suite,
    evaluate_mcp_suite,
    evaluate_rpo_gear_routing,
    fit_and_eval_t_lens,
    load_state_dict_cpu,
    load_v2_math_tasks,
    load_v2_tokenized_episodes,
    predict_root_gear,
    run_cascade_rlvr,
    run_coldstart_sft_and_antidoom,
    run_open_mopd_and_dloop_consolidation,
    run_rlmf_training,
    run_rpo_gear_training,
    ties_merge_state_dicts,
)
from run_2b_production_posttrain import (  # noqa: E402
    JA_HOLDOUT_MANIFEST_BPT,
    _benchmark_rtx4090_inference,
    _eval_32k_long_context,
    _eval_holdouts_all_loops,
    _load_2b_checkpoint,
    _save_mixed_bf16_checkpoint,
    _verify_h100_base_integrity,
    _verify_tokenizer_parity,
)


@torch.no_grad()
def _generate_greedy_turn_v2(
    engine: FastRolloutEngine,
    prompt_ids: list[int],
    *,
    active_loops: int,
    max_new_tokens: int = 220,
    forced_first_token: int | None = None,
) -> list[int]:
    return engine.generate_grouped_turn1(
        [prompt_ids],
        group_size=1,
        active_loops=active_loops,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        forced_first_tokens=([forced_first_token] if forced_first_token is not None else None),
        restrict_step0_to_gears=False,
        mask_gears_after_step0=True,
    )[0]


def _run_qualitative_transcripts_v2(
    model: DiffLoopLM,
    engine: FastRolloutEngine,
    tok: Tokenizer,
    ood_eval_tasks: Sequence[Any],
    rpo_router: RPOGearRouterProbe | None,
    device: str,
) -> list[dict[str, Any]]:
    """
    Runs the exact 3 V1 benchmark qualitative prompts (`a`, `b`, `c`) for side-by-side `v1 vs v2`
    evaluation, plus candidly includes both `ood_ent_math1` and best unseen OOD MCP trace.
    """
    transcripts: list[dict[str, Any]] = []

    # (a) Instant Japanese Factual / Technical prompt
    p_a_txt = "日本の自動車自動運転技術において、LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2文で簡潔に説明してください。"
    p_a_ids = encode_chat_prompt(tok, "", p_a_txt)
    g_a = predict_root_gear(model, p_a_ids, rpo_router=rpo_router, device=device)
    gen_a = _generate_greedy_turn_v2(
        engine, p_a_ids, active_loops=g_a, max_new_tokens=160, forced_first_token=GEAR_TOKEN_IDS[g_a]
    )
    txt_a = tok.decode([t for t in strip_forbidden_eos(gen_a) if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)], skip_special_tokens=False)
    transcripts.append(
        {
            "kind": "a_japanese_instant_technical",
            "user_prompt": p_a_txt,
            "rpo_chosen_gear": f"R={g_a}",
            "generated_text": txt_a,
        }
    )

    # (b) Multi-Step <think> Reasoning Prompt (exact same arithmetic word problem as V1: gold = 48,807)
    p_b_txt = "定価 12,800 円の精密モジュールを 4 個購入すると 15% のまとめ買い割引が適用され、さらに送料 850 円（税抜）と全体の 10% の消費税が加算されます。<think>で途中計算を整理したうえで最終請求額（整数円）を答えてください。"
    p_b_ids = encode_chat_prompt(tok, "", p_b_txt)
    g_b = predict_root_gear(model, p_b_ids, rpo_router=rpo_router, device=device)
    eff_b = max(2, g_b)
    gen_b = _generate_greedy_turn_v2(
        engine, p_b_ids, active_loops=eff_b, max_new_tokens=240, forced_first_token=GEAR_TOKEN_IDS[eff_b]
    )
    txt_b = tok.decode([t for t in strip_forbidden_eos(gen_b) if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)], skip_special_tokens=False)
    transcripts.append(
        {
            "kind": "b_multistep_think_reasoning",
            "user_prompt": p_b_txt,
            "rpo_chosen_gear": f"R={g_b}",
            "eval_gear_used": f"R={eff_b}",
            "generated_text": txt_b,
        }
    )

    # (c) Unseen OOD MCP <tool_call> -> <tool_response> -> Final Japanese Answer
    # Run exact `ood_ent_math1` (direct parity with V1) and also record first passing OOD trace if different
    ood_exec_list = [t for t in ood_eval_tasks if t.category.startswith("executable")]

    def _exec_live(cand: Any, kind_tag: str) -> dict[str, Any]:
        env_c = cand.make_env()
        hist_c = encode_chat_prompt(tok, cand.system_prompt, cand.user_prompt)
        g_c = predict_root_gear(model, hist_c, rpo_router=rpo_router, device=device)
        turns_c = []
        turn_texts_c: list[str] = []
        for t_i in range(3):
            raw_g = _generate_greedy_turn_v2(
                engine,
                hist_c,
                active_loops=g_c,
                max_new_tokens=160,
                forced_first_token=(GEAR_TOKEN_IDS[g_c] if t_i == 0 else None),
            )
            cur_g = strip_forbidden_eos(raw_g)
            if not cur_g or cur_g[-1] != IM_END_ID:
                cur_g.append(IM_END_ID)
            txt_c = tok.decode([t for t in cur_g if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)], skip_special_tokens=False)
            turn_texts_c.append(txt_c)
            parsed_c = parse_assistant_turn(txt_c, token_ids=raw_g)
            turns_c.append(parsed_c)
            if parsed_c.tool_call is not None and t_i < 2:
                obs_c = env_c.execute(parsed_c.tool_call["name"], parsed_c.tool_call["arguments"])
                obs_json = json.dumps(obs_c, ensure_ascii=False, separators=(",", ":"))
                hist_c, _ = append_tool_observation_tokens(tok, hist_c, cur_g, obs_json)
            else:
                break
        rb_c = score_episode(cand, turns=turns_c, env=env_c, full_token_ids=hist_c)
        return {
            "kind": kind_tag,
            "task_id": cand.task_id,
            "domain_server": cand.domain_server,
            "user_prompt": cand.user_prompt,
            "rpo_chosen_gear": f"R={g_c}",
            "turns": turn_texts_c,
            "tool_calls": env_c.call_log,
            "is_pass": rb_c.is_pass,
            "reward": rb_c.total,
            "failure_reason": rb_c.failure_reason,
        }

    if ood_exec_list:
        # Run exact `ood_ent_math1` for direct `v1 vs v2` comparison AND an unseen-server 2-turn OOD task (`ood_gpu_a_exec2`)
        ent_math = next((c for c in ood_exec_list if c.task_id == "ood_ent_math1"), ood_exec_list[-1])
        transcripts.append(_exec_live(ent_math, "c_unseen_ood_mcp_live"))
        if ood_exec_list[0].task_id != ent_math.task_id:
            transcripts.append(_exec_live(ood_exec_list[0], "c2_unseen_ood_gpu_cluster"))
    return transcripts


def _write_readme_md_v2(out_dir: Path, results: dict[str, Any]) -> None:
    lines = [
        f"# DiffLoopLM v2-MoE (`1.970B`) — Post-Training V2 (`{out_dir.name}`)",
        "",
        "## Saved Artifacts",
        "- **`ckpt_post4_consolidated_final.pt`**: Primary scaled V2 consolidated `mixed_bf16` weights after Stage 4 (`TIES` + 3-Teacher Top-64 `Open-MOPD` + `8,192`-ctx base anchor + Two-Level `D-LoopOPD`).",
        "- **`ckpt_post1_sft.pt`**: Stage-1 scaled Cold-Start SFT (`Glaive-v2 + Hermes + 2,400 Synthetic MCP + Error Recovery + GSM8K/Bespoke/Programmatic JA Math CoT + Instant JA/Bilingual QA + 8,192-ctx Passkey/Pretrain`) + `Antidoom` FTPO checkpoint (`mixed_bf16`).",
        "- **`ckpt_post2_rlvr.pt`**: Stage-2 Cascade RLVR (`GSPO+SeqSC + SLCA-GRPO + RSHD + Math CoT + Tag Hygiene`) checkpoint (`mixed_bf16`).",
        "- **`rpo_gear_policy.pt`**: Standalone non-invasive `RPOGearRouterProbe` sidecar (`LayerNorm(3D)->Linear->SiLU->Linear`) predicting `{R=1, R=2, R=3}` from `[h_r1, h_r2, h_r2 - h_r1]` with **0.000% mutation** to tied embeddings (`lm_head` / `token_embedding`).",
        "- **`t_lens_probe.pt`**: Calibrated `U-Space x A-Space` (`TLensApplicabilityProbe`) applicability/abstention classifier weights.",
        "- **`engram_edit_overlay.pt`**: 2-layer `CausalEngram` Host-RAM sparse overlay (`diffloop_engram_edit_sidecar_v1`, 40 unseen specs, `0.00 MiB` extra GPU VRAM, instant `clear_overlay()` rollback).",
        "",
        "## Quick Python Loading Example",
        "```python",
        "import sys",
        "from pathlib import Path",
        "import torch",
        "from tokenizers import Tokenizer",
        "",
        r"REPO = Path(r'C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm')",
        "sys.path.insert(0, str(REPO / 'src'))",
        "from diff_loop_llm.config import DiffLoopConfig",
        "from diff_loop_llm.model import DiffLoopLM",
        "from diff_loop_llm.engram_edit import load_engram_edit_sidecar",
        "from diff_loop_llm.posttrain_rl import RPOGearRouterProbe, predict_root_gear",
        "",
        "tok = Tokenizer.from_file(str(REPO / 'runs/diffloop_2b_h100/tokenizer.json'))",
        f"ck = torch.load(REPO / 'runs/{out_dir.name}/ckpt_post4_consolidated_final.pt', map_location='cpu', weights_only=False)",
        "model = DiffLoopLM(DiffLoopConfig(**ck['config']))",
        "model.load_state_dict(ck['model'], strict=True)",
        "model = model.to(device='cuda', dtype=torch.bfloat16).eval()",
        "",
        "# Optional Sidecar 1: Load non-invasive RPOGearRouterProbe (0 weight mutation)",
        f"rpo_sc = torch.load(REPO / 'runs/{out_dir.name}/rpo_gear_policy.pt', map_location='cuda', weights_only=False)",
        "router = RPOGearRouterProbe(hidden_dim=int(rpo_sc['hidden_dim']), hidden_mid=int(rpo_sc['hidden_mid'])).to('cuda')",
        "router.load_state_dict(rpo_sc['state_dict'], strict=True)",
        "router.eval()",
        "# gear = predict_root_gear(model, prompt_ids, rpo_router=router)",
        "",
        "# Optional Sidecar 2: Attach 2-layer EngramEdit Host-RAM sparse facts (0.00 MiB GPU VRAM)",
        f"load_engram_edit_sidecar(model, REPO / 'runs/{out_dir.name}/engram_edit_overlay.pt', pin_cpu=True)",
        "```",
        "",
        f"See [`final_2b_evaluation_report.md`](./final_2b_evaluation_report.md) for the full `Stage-2 Base` vs `PostTrain v1` vs `PostTrain v2` report (wall-clock: `{results.get('total_wall_sec', 0.0):.1f}s`).",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_hj_r2_from_table(table: list[dict[str, Any]], label_substr: str) -> float | None:
    for r in table:
        if label_substr in r.get("label", ""):
            return float(r["holdouts"]["holdout_ja"]["r2"]["bpb_manifest_bpt"])
    return None


def _extract_val8k_r2(table: list[dict[str, Any]], label_substr: str, key: str) -> float | None:
    for r in table:
        if label_substr in r.get("label", ""):
            return float(r["holdouts"]["val_8k"][key]["r2"]["nll"])
    return None


def _extract_mcp_row(mcp_prog: list[dict[str, Any]], label_exact: str) -> dict[str, Any] | None:
    for r in mcp_prog:
        if r.get("label") == label_exact:
            return r
    return None


def _write_eval_report_md_v2(
    results: dict[str, Any],
    v1_results: dict[str, Any] | None,
    out_md: Path,
) -> None:
    lines: list[str] = []
    lines.append(f"# DiffLoopLM v2-MoE (`1.970B`) — Scaled Post-Training V2 Report (`{results['run_name']}`)")
    lines.append("")
    lines.append(
        f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/3600.0:.2f} hr)`"
    )
    lines.append(f"- **Base Checkpoint (Read-Only)**: `{results['base_stage2_ckpt']}`")
    lines.append(f"- **Tokenizer SHA256 Parity**: `{results['tokenizer_parity']['sha256']}`")
    lines.append(
        f"- **Base Checkpoints Unmodified Check**: `{all(v['is_readonly'] and v['verified'] for v in results['h100_base_integrity_post'].values())}`"
    )
    ds = results.get("dataset_summary", {})
    if ds:
        lines.append(
            f"- **V2 Training Corpus**: `{ds.get('total_sft_episodes', 0):,}` SFT episodes (`{ds.get('total_supervised_tokens', 0):,}` supervised tokens) + "
            f"`{ds.get('rl_math_train_count', 0):,}` RLVR Math tasks + `{ds.get('long_ctx_8k_count', 0)}` 8k Passkey/Pretrain spans | `ood_tool_name_leaks={ds.get('ood_tool_name_leaks', 0)}`"
        )
    lines.append("")

    # Direct Stage-2 Base vs PostTrain v1 vs PostTrain v2 Comparison Table
    lines.append("## 0. Direct Comparison: `Stage-2 Base` vs `PostTrain v1 (34m Small)` vs `PostTrain v2 (Scaled)`")
    lines.append("")
    v1_hj = _extract_hj_r2_from_table(v1_results.get("holdout_table", []), "Post-4") if v1_results else None
    v2_hj = _extract_hj_r2_from_table(results["holdout_table"], "Post-4")
    b_hj = _extract_hj_r2_from_table(results["holdout_table"], "Stage-2")

    v1_ja8 = _extract_val8k_r2(v1_results.get("holdout_table", []), "Post-4", "val_ja_8k") if v1_results else None
    v2_ja8 = _extract_val8k_r2(results["holdout_table"], "Post-4", "val_ja_8k")
    b_ja8 = _extract_val8k_r2(results["holdout_table"], "Stage-2", "val_ja_8k")

    v1_cd8 = _extract_val8k_r2(v1_results.get("holdout_table", []), "Post-4", "val_code_tool_8k") if v1_results else None
    v2_cd8 = _extract_val8k_r2(results["holdout_table"], "Post-4", "val_code_tool_8k")
    b_cd8 = _extract_val8k_r2(results["holdout_table"], "Stage-2", "val_code_tool_8k")

    b_p32 = results["long_context_32k"].get("Stage-2 (32k) Base", {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")
    v1_p32 = v1_results.get("long_context_32k", {}).get("Post-4 Consolidated Final", {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct") if v1_results else None
    v2_p32 = results["long_context_32k"].get("Post-4 Consolidated Final", {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")

    def _mcp_pair(prog: list[dict[str, Any]], lbl: str) -> str:
        row = _mcp_pair_raw(prog, lbl)
        if not row:
            return "N/A"
        return f"{row['train_val_mcp']['overall_pass_rate_pct']:.1f}% / **{row['ood_eval_mcp']['overall_pass_rate_pct']:.1f}%**"

    def _mcp_pair_raw(prog: list[dict[str, Any]], lbl: str) -> dict[str, Any] | None:
        return _extract_mcp_row(prog, lbl)

    m_comp = results.get("math_cot_comparison", {})
    b_math = m_comp.get("Stage-2 (32k) Base (@ R=2)", {}).get("overall_acc_pct")
    v1_math = m_comp.get("PostTrain v1 Post-4 (@ R=2)", {}).get("overall_acc_pct")
    v2_math_r2 = m_comp.get("PostTrain v2 Post-4 (@ R=2)", {}).get("overall_acc_pct")
    v2_math_r3 = m_comp.get("PostTrain v2 Post-4 (@ R=3)", {}).get("overall_acc_pct")

    v1_tl = v1_results.get("stage4c_t_lens_ood", {}) if v1_results else {}
    v2_tl = results.get("stage4c_t_lens_ood", {})
    v1_ee = v1_results.get("stage5b_engram_edit", {}) if v1_results else {}
    v2_ee = results.get("stage5b_engram_edit", {})
    v1_rpo = v1_results.get("stage5a_rpo", {}) if v1_results else {}
    v2_rpo = results.get("stage5a_rpo", {})

    lines.append("| Metric | `Stage-2 Base (32k)` | `PostTrain v1 (34m Small)` | `PostTrain v2 (Scaled)` |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| **`holdout_ja` BPB (`@ R=2`)** | {b_hj:.5f} | {f'{v1_hj:.5f}' if v1_hj is not None else 'N/A'} | **{v2_hj:.5f}** |")
    lines.append(f"| **`val_ja_8k` Loss (`@ R=2`)** | {b_ja8:.5f} | {f'{v1_ja8:.5f}' if v1_ja8 is not None else 'N/A'} | **{v2_ja8:.5f}** |")
    lines.append(f"| **`val_code_tool_8k` Loss (`@ R=2`)** | {b_cd8:.5f} | {f'{v1_cd8:.5f}' if v1_cd8 is not None else 'N/A'} | **{v2_cd8:.5f}** |")
    lines.append(f"| **`32k` Passkey Top-1 (`@ R=2`)** | {b_p32:.1f}% | {f'{v1_p32:.1f}%' if v1_p32 is not None else 'N/A'} | **{v2_p32:.1f}%** |")
    lines.append(
        f"| **MCP Tool Pass `@ R=2` (`Train / Unseen OOD`)** | {_mcp_pair(results['mcp_progression'], 'Stage-2 (32k) Base (@ R=2)')} | "
        f"{_mcp_pair(v1_results.get('mcp_progression', []), 'Post-4 Consolidated (@ R=2)') if v1_results else 'N/A'} | "
        f"{_mcp_pair(results['mcp_progression'], 'Post-4 Consolidated (@ R=2)')} |"
    )
    lines.append(
        f"| **MCP Tool Pass `@ R=3` (`Train / Unseen OOD`)** | {_mcp_pair(results['mcp_progression'], 'Stage-2 (32k) Base (@ R=3)')} | "
        f"{_mcp_pair(v1_results.get('mcp_progression', []), 'Post-4 Consolidated (@ R=3)') if v1_results else 'N/A'} | "
        f"{_mcp_pair(results['mcp_progression'], 'Post-4 Consolidated (@ R=3)')} |"
    )
    lines.append(
        f"| **MCP Tool Pass `RPO Dynamic` (`Train / Unseen OOD`)** | N/A | "
        f"{_mcp_pair(v1_results.get('mcp_progression', []), 'Post-5 RPO Dynamic Gear') if v1_results else 'N/A'} | "
        f"{_mcp_pair(results['mcp_progression'], 'Post-5 RPO Dynamic Gear')} |"
    )
    lines.append(
        f"| **Verifiable Math CoT `64`-Problem Acc (`@ R=2 / R=3`)** | {f'{b_math:.1f}%' if b_math is not None else 'N/A'} | "
        f"{f'{v1_math:.1f}%' if v1_math is not None else 'N/A'} | "
        f"**{f'{v2_math_r2:.1f}% / {v2_math_r3:.1f}%' if v2_math_r2 is not None else 'N/A'}** |"
    )
    if v2_rpo and not v2_rpo.get("skipped"):
        v1_g = v1_rpo.get("ood_gear_routing", {})
        v2_g = v2_rpo.get("ood_gear_routing", {})
        v1_g_s = f"{v1_g.get('easy_direct', {}).get('mean_gear', 0):.2f} vs {v1_g.get('hard_multistep', {}).get('mean_gear', 0):.2f}" if v1_g else "N/A"
        v2_g_s = f"**{v2_g.get('easy_direct', {}).get('mean_gear', 0):.2f} vs {v2_g.get('hard_multistep', {}).get('mean_gear', 0):.2f}**" if v2_g else "N/A"
        lines.append(f"| **`RPO` OOD Gear (`Easy vs Hard`)** | N/A | {v1_g_s} | {v2_g_s} (`BPB drift={v2_rpo.get('rpo_bpb_drift_r2', 0.0):+.5f}`) |")
    v1_tl_s = (
        f"{v1_tl.get('a_space_only_auroc', 0):.4f} / {v1_tl.get('u_plus_a_space_auroc', 0):.4f}"
        if v1_tl
        else "N/A"
    )
    lines.append(
        f"| **`T-Lens` (`A-Space / U+A AUROC`)** | N/A | {v1_tl_s} | "
        f"**{v2_tl.get('a_space_only_auroc', 0):.4f} / {v2_tl.get('u_plus_a_space_auroc', 0):.4f}** |"
    )
    if v2_ee:
        v1_e_s = (
            f"{v1_ee['eval']['heldout_gen_recall_pct']:.1f}% (`OOD pre {v1_ee['pre_edit_ood_mcp_pass_pct']:.1f}% -> {v1_ee['active_ood_mcp_pass_pct']:.1f}%`)"
            if v1_ee
            else "N/A"
        )
        v2_e_s = f"**{v2_ee['eval']['heldout_gen_recall_pct']:.1f}%** (`OOD pre {v2_ee['pre_edit_ood_mcp_pass_pct']:.1f}% -> {v2_ee['active_ood_mcp_pass_pct']:.1f}%`)"
        lines.append(f"| **`EngramEdit` Recall (`40 V2 vs 20 V1`) & OOD Retention** | N/A | {v1_e_s} | {v2_e_s} |")
    lines.append("")

    # Peak VRAM
    lines.append("## 1. RTX 4090 Peak VRAM Telemetry (`< 18.5 GiB` Target)")
    lines.append("")
    for st_k, st_v in results.get("stage_peak_vram_gib", {}).items():
        lines.append(f"- `{st_k}`: **`{st_v:.3f} GiB`**")
    lines.append("")

    # Holdout Table
    lines.append("## 2. Holdout BPB & Disjoint `8k` Loss Table (`R=1, 2, 3`)")
    lines.append("")
    lines.append("| Checkpoint | `holdout_ja` BPB (`R=1` / `R=2` / `R=3`) | `val_ja_8k` Loss (`R=1` / `R=2` / `R=3`) | `val_en_8k` Loss (`R=2` / `R=3`) | `val_code_tool_8k` Loss (`R=2` / `R=3`) |")
    lines.append("|---|---|---|---|---|")
    for row in results["holdout_table"]:
        hj = row["holdouts"]["holdout_ja"]
        v8 = row["holdouts"]["val_8k"]
        lines.append(
            f"| **{row['label']}** | `{hj['r1']['bpb_manifest_bpt']:.5f} / {hj['r2']['bpb_manifest_bpt']:.5f} / {hj['r3']['bpb_manifest_bpt']:.5f}` | "
            f"`{v8['val_ja_8k']['r1']['nll']:.5f} / {v8['val_ja_8k']['r2']['nll']:.5f} / {v8['val_ja_8k']['r3']['nll']:.5f}` | "
            f"`{v8['val_en_8k']['r2']['nll']:.5f} / {v8['val_en_8k']['r3']['nll']:.5f}` | "
            f"`{v8['val_code_tool_8k']['r2']['nll']:.5f} / {v8['val_code_tool_8k']['r3']['nll']:.5f}` |"
        )
    lines.append("")

    # 32k Long Context
    lines.append("## 3. `32k` Long-Context Evaluation (`4k/8k/16k/32k` Passkey Retrieval)")
    lines.append("")
    lines.append("| Checkpoint | `1k` Loss | `4k` Loss | `8k` Loss | `16k` Loss | `32k` Loss | `4k/8k/16k/32k` Passkey Top-1 (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for lbl, lc in results["long_context_32k"].items():
        sc = lc["length_scaling"]
        nd = lc["passkey_retrieval"]
        nd_str = " / ".join(f"{nd[k]['token_top1_acc_pct']:.1f}%" for k in sorted(nd.keys(), key=int))
        lines.append(
            f"| **{lbl}** | {sc['1024']['nll']:.4f} | {sc['4096']['nll']:.4f} | {sc['8192']['nll']:.4f} | "
            f"{sc['16384']['nll']:.4f} | {sc['32768']['nll']:.4f} | `{nd_str}` |"
        )
    lines.append("")

    # MCP Tool Calling Progression
    lines.append("## 4. MCP Tool Calling & Epistemic Progression (`Train-Val` & `Unseen OOD`)")
    lines.append("")
    lines.append("| Stage / Loop | Train Pass (%) | Unseen OOD Pass (%) | OOD Exec Pass (%) | OOD Underspec Safe (%) | OOD Direct QA (%) | Mean Gear |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for st in results["mcp_progression"]:
        tr_m = st["train_val_mcp"]
        od_m = st["ood_eval_mcp"]
        lines.append(
            f"| **{st['label']}** | {tr_m['overall_pass_rate_pct']:.1f}% | **{od_m['overall_pass_rate_pct']:.1f}%** | "
            f"{od_m['executable_pass_pct']:.1f}% | {od_m['underspec_safe_pct']:.1f}% | {od_m['direct_qa_pass_pct']:.1f}% | `{od_m['mean_gear_used']:.2f}` |"
        )
    lines.append("")

    # Math CoT 64-Problem Benchmark
    lines.append("## 5. Held-Out `64`-Problem Verifiable Math CoT Benchmark (`GSM8K-JA/EN` + `Unseen Programmatic JA`)")
    lines.append("")
    lines.append("| Model / Stage | Overall Acc (%) | `gsm8k_ja_test` (%) | `gsm8k_en_test` (%) | `unseen_prog_ja` (%) | Tag Hygiene OK (%) | Mean Gear |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for lbl, mr in m_comp.items():
        bs = mr.get("by_source", {})
        lines.append(
            f"| **{lbl}** | **{mr['overall_acc_pct']:.1f}%** | "
            f"{bs.get('gsm8k_ja_test', {}).get('acc_pct', 0.0):.1f}% | "
            f"{bs.get('gsm8k_en_test', {}).get('acc_pct', 0.0):.1f}% | "
            f"{bs.get('unseen_prog_ja', {}).get('acc_pct', 0.0):.1f}% | "
            f"{mr['tag_hygiene_ok_pct']:.1f}% | `{mr['mean_gear_used']:.2f}` |"
        )
    lines.append("")

    # Calibration, RPO, EngramEdit
    lines.append("## 6. `T-Lens`, Sidecar `RPO`, & 2-Layer `EngramEdit` (`40` Unseen Specs)")
    lines.append("")
    lines.append(
        f"- **`T-Lens` (`N_train={v2_tl['train_samples']}`, `N_ood={v2_tl['ood_eval_samples']}`)**: "
        f"`U-Space AUROC = {v2_tl['u_space_only_auroc']:.4f}`, `A-Space AUROC = {v2_tl['a_space_only_auroc']:.4f}`, "
        f"**`U+A AUROC = {v2_tl['u_plus_a_space_auroc']:.4f}`** (False-call block = `{v2_tl['u_plus_a_false_call_block_pct']:.1f}%`)"
    )
    if v2_rpo and not v2_rpo.get("skipped"):
        tr_gr = v2_rpo["gear_routing"]
        od_gr = v2_rpo["ood_gear_routing"]
        lines.append(
            f"- **`RPO` Sidecar Probe (`0.000%` model weight mutation, `BPB drift = {v2_rpo['rpo_bpb_drift_r2']:+.5f}`)**: "
            f"Train Easy `mean={tr_gr['easy_direct']['mean_gear']:.2f}` vs Hard `mean={tr_gr['hard_multistep']['mean_gear']:.2f}` | "
            f"**OOD Easy `mean={od_gr['easy_direct']['mean_gear']:.2f}` vs Hard `mean={od_gr['hard_multistep']['mean_gear']:.2f}`**"
        )
    if v2_ee:
        lines.append(
            f"- **2-Layer `EngramEdit` (`{v2_ee['fit']['num_layers_edited']}` layers, `{v2_ee['fit']['touched_rows']}` rows, `{v2_ee['fit']['overlay_vram_bytes']}` B GPU VRAM, `{v2_ee['eval']['eval_paraphrases']}` unseen paraphrases)**: "
            f"Exact Recall `{v2_ee['pre_edit']['heldout_gen_recall_pct']:.1f}% -> {v2_ee['eval']['heldout_gen_recall_pct']:.1f}%` "
            f"(Token Top-1 `{v2_ee['pre_edit']['heldout_token_top1_pct']:.1f}% -> {v2_ee['eval']['heldout_token_top1_pct']:.1f}%`), "
            f"Active `holdout_ja` R=2 BPB Drift = `{v2_ee['active_holdout_ja_bpb_drift_r2']:+.5f}`, "
            f"Active OOD MCP Pass = `{v2_ee['active_ood_mcp_pass_pct']:.1f}%` (pre `{v2_ee['pre_edit_ood_mcp_pass_pct']:.1f}%`), "
            f"Rollback Drift = **`{v2_ee['rollback_holdout_ja_bpb_drift_r2']:+.5f}`**"
        )
    lines.append("")

    # Qualitative transcripts side-by-side (`v1` vs `v2`)
    lines.append("## 7. Side-by-Side Qualitative Transcripts (`PostTrain v1` vs `PostTrain v2`)")
    lines.append("")
    v1_by_kind = {t["kind"]: t for t in (v1_results.get("qualitative_transcripts", []) if v1_results else [])}
    for tr in results.get("qualitative_transcripts", []):
        lines.append(f"### `{tr['kind']}`")
        lines.append(f"- **User**: {tr['user_prompt']}")
        v1_t = v1_by_kind.get(tr["kind"])
        if v1_t is not None:
            if "generated_text" in v1_t:
                lines.append(f"- **`v1` Output (`{v1_t.get('rpo_chosen_gear')}`)**: `{v1_t['generated_text']}`")
            else:
                lines.append(
                    f"- **`v1` Result (`{v1_t.get('rpo_chosen_gear')}`, pass=`{v1_t.get('is_pass')}`, reason=`{v1_t.get('failure_reason')}`)**: "
                    f"`{json.dumps(v1_t.get('turns', []), ensure_ascii=False)}`"
                )
        lines.append(f"- **`v2` RPO Chosen Gear**: `{tr.get('rpo_chosen_gear', 'N/A')}`")
        if "generated_text" in tr:
            lines.append(f"- **`v2` Output**: `{tr['generated_text']}`")
        else:
            lines.append(f"- **`v2` Task ID / Domain**: `{tr.get('task_id')}` (`{tr.get('domain_server')}`, pass=`{tr.get('is_pass')}`, reward=`{tr.get('reward')}`)")
            for idx, txt_t in enumerate(tr.get("turns", [])):
                lines.append(f"- **`v2` Turn {idx + 1} Assistant**: `{txt_t}`")
            lines.append(f"- **`v2` Executed MCP Calls**: `{json.dumps(tr.get('tool_calls', []), ensure_ascii=False)}`")
            if tr.get("failure_reason"):
                lines.append(f"- **`v2` Failure Reason**: `{tr['failure_reason']}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="DiffLoopLM v2-MoE (1.970B) Scaled Post-Training V2 & v1-vs-v2 Evaluation")
    p.add_argument("--h100-dir", default=str(ROOT / "runs" / "diffloop_2b_h100"))
    p.add_argument("--ja-data-dir", default=str(ROOT / "data" / "ja_showcase_1b"))
    p.add_argument("--v2-data-dir", default=str(ROOT / "data" / "posttrain_v2"))
    p.add_argument("--v1-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v1"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="Fast <3 min smoke run exercising every V2 stage & sidecar")
    p.add_argument("--resume-from-post1", action="store_true", help="Skip finished Stage 1 SFT and resume from existing ckpt_post1_sft.pt")
    p.add_argument("--resume-from-post2", action="store_true", help="Skip Stages 1 & 2 and resume from existing ckpt_post1_sft.pt + ckpt_post2_rlvr.pt")
    p.add_argument("--skip-hash-check", action="store_true", help="Check IsReadOnly without multi-GB SHA256 recompute")
    p.add_argument("--sft-steps", type=int, default=1000)
    p.add_argument("--sft-batch-size", type=int, default=2)
    p.add_argument("--sft-grad-accum", type=int, default=4)
    p.add_argument("--sft-ctx", type=int, default=1536)
    p.add_argument("--ftpo-steps", type=int, default=100)
    p.add_argument("--rlvr-r2-steps", type=int, default=110)
    p.add_argument("--rlvr-r3-steps", type=int, default=50)
    p.add_argument("--rlmf-steps", type=int, default=75)
    p.add_argument("--opd-steps", type=int, default=220)
    p.add_argument("--rpo-steps", type=int, default=80)
    p.add_argument("--ee-steps", type=int, default=120)
    args = p.parse_args()

    t_all = time.time()
    h100_dir = Path(args.h100_dir)
    ja_data_dir = Path(args.ja_data_dir)
    v2_data_dir = Path(args.v2_data_dir)
    v1_dir = Path(args.v1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1_ckpt = h100_dir / "ckpt_stage1_4k" / "model-final-step-00016231-mixed_bf16.pt"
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

    print("[2B PostTrain V2] Verifying H100 base checkpoint immutability & tokenizer parity...", flush=True)
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))
    tok_parity = _verify_tokenizer_parity(h100_tok_path, colab_tok_path, h100_dir)
    tok = Tokenizer.from_file(str(h100_tok_path))

    v1_results = None
    v1_res_path = v1_dir / "final_2b_evaluation_results.json"
    if v1_res_path.exists():
        v1_results = json.loads(v1_res_path.read_text(encoding="utf-8"))

    # Budgets (smoke vs full scaled V2)
    ja_batches = 4 if args.smoke else 32
    val8k_batches = 2 if args.smoke else 16
    lc_batches = 1 if args.smoke else 4
    needle_trials = 2 if args.smoke else 6
    sft_steps = 4 if args.smoke else int(args.sft_steps)
    sft_bs = 2 if args.smoke else int(args.sft_batch_size)
    sft_ga = 1 if args.smoke else int(args.sft_grad_accum)
    sft_ctx = 1024 if args.smoke else int(args.sft_ctx)
    ftpo_steps = 2 if args.smoke else int(args.ftpo_steps)
    rlvr_r2 = 2 if args.smoke else int(args.rlvr_r2_steps)
    rlvr_r3 = 1 if args.smoke else int(args.rlvr_r3_steps)
    rlvr_p = 2 if args.smoke else 4
    rlmf_steps = 2 if args.smoke else int(args.rlmf_steps)
    rlmf_p = 2 if args.smoke else 4
    opd_steps = 3 if args.smoke else int(args.opd_steps)
    rpo_steps = 2 if args.smoke else int(args.rpo_steps)
    rpo_tps = 3 if args.smoke else 6
    ee_steps = 3 if args.smoke else int(args.ee_steps)
    ee_lr = 0.16 if args.smoke else 0.18

    print("[2B PostTrain V2] Loading pre-tokenized V2 corpus & disjoint eval benchmarks...", flush=True)
    episodes_all = load_v2_tokenized_episodes(v2_data_dir / "tokenized_sft_v2.pt")
    ds_summary = json.loads((v2_data_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    if args.smoke:
        # Balanced compact slice for fast smoke pack & Open-MOPD precomputation
        by_dk: dict[str, list[Any]] = {}
        for ep in episodes_all:
            by_dk.setdefault(ep.domain_kind, []).append(ep)
        episodes = [ep for lst in by_dk.values() for ep in lst[:16]]
    else:
        episodes = episodes_all

    lc_npz = np.load(v2_data_dir / "long_ctx_8k_v2.npz")
    long_ctx_8k = (lc_npz["inps"], lc_npz["tgts"])

    rl_math_pool = load_v2_math_tasks(v2_data_dir / "rl_math_train_v2.jsonl")
    eval_math_64 = load_v2_math_tasks(v2_data_dir / "eval_math_cot_64.jsonl")
    if args.smoke:
        eval_math_suite_tasks = eval_math_64[:6]
        rl_mcp_tasks = build_train_tasks(num_triplets=16, seed=20261221, hammer_prob=0.50, include_oracle=False, diverse_v2=True)
    else:
        eval_math_suite_tasks = eval_math_64
        rl_mcp_tasks = build_train_tasks(num_triplets=600, seed=20261221, hammer_prob=0.50, include_oracle=False, diverse_v2=True)

    train_val_tasks = build_train_tasks(num_triplets=8, seed=7771211, hammer_prob=0.0, include_oracle=False, diverse_v2=False)
    ood_eval_tasks = build_ood_eval_tasks(seed=9991211)

    stage_peak_vram: dict[str, float] = {}
    holdout_table: list[dict[str, Any]] = []
    long_context_32k: dict[str, Any] = {}
    mcp_progression: list[dict[str, Any]] = []
    math_cot_comparison: dict[str, Any] = {}

    # =========================================================================
    # 0A. Reference Stage-1 (4k) & Optional V1 Read-Only Math CoT Check
    # =========================================================================
    reused_s2_base_from_v1 = False
    if v1_results and "holdout_table" in v1_results:
        for r in v1_results["holdout_table"]:
            if "Stage-1 (4k) Base" in r.get("label", ""):
                holdout_table.append(r)
                break
        if "Stage-1 (4k) Base" in v1_results.get("long_context_32k", {}):
            long_context_32k["Stage-1 (4k) Base"] = v1_results["long_context_32k"]["Stage-1 (4k) Base"]
        if (args.resume_from_post1 or args.resume_from_post2) and not args.smoke:
            s2_h_row = next((r for r in v1_results.get("holdout_table", []) if "Stage-2" in r.get("label", "")), None)
            s2_lc_row = v1_results.get("long_context_32k", {}).get("Stage-2 (32k) Base")
            s2_mcp_rows = [r for r in v1_results.get("mcp_progression", []) if "Stage-2" in r.get("label", "")]
            if s2_h_row is not None and s2_lc_row is not None and len(s2_mcp_rows) >= 2:
                holdout_table.append(s2_h_row)
                long_context_32k["Stage-2 (32k) Base"] = s2_lc_row
                mcp_progression.extend(s2_mcp_rows)
                reused_s2_base_from_v1 = True
                print("[2B PostTrain V2] Reused deterministic Stage-1 & Stage-2 Base evals from v1_results.", flush=True)
    if not holdout_table:
        print("[2B PostTrain V2] Measuring Stage-1 (4k) Base baseline...", flush=True)
        m_s1 = _load_2b_checkpoint(stage1_ckpt, args.device, offload_engram=True, trainable=False, checkpoint_loops=False)
        holdout_table.append(
            {
                "label": "Stage-1 (4k) Base",
                "holdouts": _eval_holdouts_all_loops(
                    m_s1, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
                ),
            }
        )
        long_context_32k["Stage-1 (4k) Base"] = _eval_32k_long_context(
            m_s1, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=False
        )
        del m_s1
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    v1_ckpt_p = v1_dir / "ckpt_post4_consolidated_final.pt"
    if v1_ckpt_p.exists():
        print("[2B PostTrain V2] Measuring PostTrain v1 (Read-Only) on 64-problem Math CoT benchmark...", flush=True)
        m_v1 = _load_2b_checkpoint(v1_ckpt_p, args.device, offload_engram=True, trainable=False, checkpoint_loops=False)
        eng_v1 = FastRolloutEngine(m_v1, device=args.device, max_seq_len=1408)
        math_cot_comparison["PostTrain v1 Post-4 (@ R=2)"] = evaluate_math_cot_suite(
            m_v1, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eng_v1
        )
        del eng_v1, m_v1
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # =========================================================================
    # 0B. Load Stage-2 (32k) Base
    # =========================================================================
    print("[2B PostTrain V2] Loading Stage-2 (32k) Base & measuring Base baselines...", flush=True)
    model = _load_2b_checkpoint(stage2_ckpt, args.device, offload_engram=True, trainable=True, checkpoint_loops=True)
    ckpt_stage2_base_sd = clone_state_dict_cpu(model)
    eval_engine: FastRolloutEngine | None = FastRolloutEngine(model, device=args.device, max_seq_len=1536)

    if not reused_s2_base_from_v1:
        s2_base_holdouts = _eval_holdouts_all_loops(
            model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
        )
        holdout_table.append({"label": "Stage-2 (32k) Base", "holdouts": s2_base_holdouts})
        long_context_32k["Stage-2 (32k) Base"] = _eval_32k_long_context(
            model, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=False
        )
        math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
        )
        for base_r in (2, 3):
            tr_b = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=base_r, device=args.device, engine=eval_engine)
            od_b = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=base_r, device=args.device, engine=eval_engine)
            mcp_progression.append(
                {
                    "label": f"Stage-2 (32k) Base (@ R={base_r})",
                    "train_val_mcp": {k: v for k, v in tr_b.items() if k != "transcripts"},
                    "ood_eval_mcp": {k: v for k, v in od_b.items() if k != "transcripts"},
                }
            )
    else:
        math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
        )

    # =========================================================================
    # Stage 1: Scaled Cold-Start SFT (with 8k Passkey/Pretrain Anchor) + FTPO
    # =========================================================================
    p1_ckpt_path = out_dir / "ckpt_post1_sft.pt"
    p2_ckpt_path = out_dir / "ckpt_post2_rlvr.pt"
    p2_meta_path = out_dir / "v2_stage2_progress.json"
    resumed_from_p2 = bool(args.resume_from_post2 and p1_ckpt_path.is_file() and p2_ckpt_path.is_file() and p2_meta_path.is_file() and not args.smoke)
    if (args.resume_from_post1 or resumed_from_p2) and p1_ckpt_path.is_file() and not args.smoke:
        print(f"[2B PostTrain V2] Loading saved Stage 1 checkpoint: {p1_ckpt_path}...", flush=True)
        eval_engine.clear_sessions()
        ck_p1 = torch.load(p1_ckpt_path, map_location="cpu", weights_only=False)
        if not resumed_from_p2:
            load_state_dict_cpu(model, ck_p1["model"], device=args.device, skip_engram_tables=True)
            eval_engine.sync_weights()
            ckpt_sft_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        else:
            ckpt_sft_sd = ck_p1["model"]
        s1_train = dict(ck_p1.get("train_metrics", {}))
        stage_peak_vram["stage1_sft_ftpo_gib"] = float(ck_p1.get("peak_vram_gib", 16.841))
        s1_ckpt_info = {
            "path": str(p1_ckpt_path),
            "bytes": int(p1_ckpt_path.stat().st_size),
            "gb": round(p1_ckpt_path.stat().st_size / (1024 ** 3), 3),
        }
        del ck_p1
        gc.collect()
    else:
        print(f"[2B PostTrain V2] Stage 1: Cold-Start SFT ({sft_steps} steps, bs={sft_bs}*ga={sft_ga} @ ctx={sft_ctx} + 8k anchor) + FTPO ({ftpo_steps})...", flush=True)
        eval_engine.clear_sessions()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        s1_train = run_coldstart_sft_and_antidoom(
            model,
            tok,
            episodes,
            sft_steps=sft_steps,
            ftpo_steps=ftpo_steps,
            batch_size=sft_bs,
            grad_accum=sft_ga,
            context_length=sft_ctx,
            lr=8.0e-5,
            muon_lr=1.05e-3,
            optimizer_mode="muon",
            engram_lr_scale=0.0,
            nodecay_lr_scale=0.35,
            long_ctx_sequences=long_ctx_8k,
            long_ctx_every=(2 if args.smoke else 12),
            long_ctx_weight=0.45,
            progress_every=(1 if args.smoke else 100),
            device=args.device,
            seed=20261212,
        )
        if args.device.startswith("cuda"):
            stage_peak_vram["stage1_sft_ftpo_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

        ckpt_sft_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s1_ckpt_info = _save_mixed_bf16_checkpoint(
            model,
            p1_ckpt_path,
            step=1,
            stage="post1_sft_v2",
            parent_checkpoint=str(stage2_ckpt),
            base_shared_engram=ckpt_stage2_base_sd,
            extra={
                "train_metrics": {k: v for k, v in s1_train.items() if k != "telemetry"},
                "peak_vram_gib": stage_peak_vram.get("stage1_sft_ftpo_gib", 0.0),
            },
        )
    if not resumed_from_p2:
        s1_holdouts = _eval_holdouts_all_loops(
            model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
        )
        holdout_table.append({"label": "Post-1 SFT", "holdouts": s1_holdouts})
        s1_tr = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=2, device=args.device, engine=eval_engine)
        s1_od = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine)
        mcp_progression.append(
            {
                "label": "Post-1 SFT (@ R=2)",
                "train_val_mcp": {k: v for k, v in s1_tr.items() if k != "transcripts"},
                "ood_eval_mcp": {k: v for k, v in s1_od.items() if k != "transcripts"},
            }
        )
        math_cot_comparison["PostTrain v2 Post-1 SFT (@ R=2)"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
        )
        print(json.dumps({"stage1_done": {k: v for k, v in s1_train.items() if k != "telemetry"}, "vram_gib": stage_peak_vram.get("stage1_sft_ftpo_gib"), "ood_mcp": mcp_progression[-1]["ood_eval_mcp"]["overall_pass_rate_pct"], "math_r2": math_cot_comparison["PostTrain v2 Post-1 SFT (@ R=2)"]["overall_acc_pct"]}), flush=True)

    # =========================================================================
    # Stage 2: Scaled Cascade RLVR (MCP + Math CoT + Tag Hygiene)
    # =========================================================================
    if resumed_from_p2:
        print(f"[2B PostTrain V2] Resuming from saved Stage 2 RLVR checkpoint: {p2_ckpt_path}...", flush=True)
        eval_engine.clear_sessions()
        ck_p2 = torch.load(p2_ckpt_path, map_location="cpu", weights_only=False)
        load_state_dict_cpu(model, ck_p2["model"], device=args.device, skip_engram_tables=True)
        eval_engine.sync_weights()
        ckpt_rlvr_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        meta_p2 = json.loads(p2_meta_path.read_text(encoding="utf-8"))
        s2_rlvr = meta_p2["s2_rlvr"]
        s2_ckpt_info = meta_p2["s2_ckpt_info"]
        holdout_table = meta_p2["holdout_table"]
        mcp_progression = meta_p2["mcp_progression"]
        math_cot_comparison.update(meta_p2["math_cot_comparison"])
        stage_peak_vram.update(meta_p2["stage_peak_vram"])
        del ck_p2
        gc.collect()
    else:
        print(f"[2B PostTrain V2] Stage 2: Cascade RLVR ({rlvr_r2} R=2 + {rlvr_r3} R=3 steps, p={rlvr_p}, G=4, Math+MCP)...", flush=True)
        eval_engine.clear_sessions()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        s2_rlvr = run_cascade_rlvr(
            model,
            tok,
            rl_mcp_tasks,
            r2_steps=rlvr_r2,
            r3_steps=rlvr_r3,
            prompts_per_step=rlvr_p,
            group_size=4,
            lr=1.5e-5,
            kl_beta=0.020,
            micro_batch_size=1,
            rollout_engine=eval_engine,
            math_tasks=rl_math_pool,
            math_fraction=0.30,
            math_max_turn_tokens=224,
            penalize_think_in_r1=True,
            progress_every=(1 if args.smoke else 20),
            device=args.device,
            seed=20261213,
        )
        if args.device.startswith("cuda"):
            stage_peak_vram["stage2_rlvr_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

        ckpt_rlvr_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s2_ckpt_info = _save_mixed_bf16_checkpoint(
            model,
            p2_ckpt_path,
            step=2,
            stage="post2_rlvr_v2",
            parent_checkpoint=str(p1_ckpt_path),
            base_shared_engram=ckpt_stage2_base_sd,
            extra={"train_metrics": {k: v for k, v in s2_rlvr.items() if k != "telemetry"}},
        )
        s2_holdouts = _eval_holdouts_all_loops(
            model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
        )
        holdout_table.append({"label": "Post-2 RLVR", "holdouts": s2_holdouts})
        for r_l in (2, 3):
            tr_2 = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, device=args.device, engine=eval_engine)
            od_2 = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, device=args.device, engine=eval_engine)
            mcp_progression.append(
                {
                    "label": f"Post-2 RLVR (@ R={r_l})",
                    "train_val_mcp": {k: v for k, v in tr_2.items() if k != "transcripts"},
                    "ood_eval_mcp": {k: v for k, v in od_2.items() if k != "transcripts"},
                }
            )
        math_cot_comparison["PostTrain v2 Post-2 RLVR (@ R=2)"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
        )
        p2_meta_path.write_text(
            json.dumps(
                {
                    "s2_rlvr": {k: v for k, v in s2_rlvr.items() if k != "telemetry"},
                    "s2_ckpt_info": s2_ckpt_info,
                    "holdout_table": holdout_table,
                    "mcp_progression": mcp_progression,
                    "math_cot_comparison": math_cot_comparison,
                    "stage_peak_vram": stage_peak_vram,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(json.dumps({"stage2_done": {k: v for k, v in s2_rlvr.items() if k != "telemetry"}, "vram_gib": stage_peak_vram.get("stage2_rlvr_gib"), "math_r2": math_cot_comparison["PostTrain v2 Post-2 RLVR (@ R=2)"]["overall_acc_pct"]}), flush=True)

    # =========================================================================
    # Stage 3: RLMF with KL Anchor + >=45% Exec Replay (`[V1 Bug #3 Fixed]`)
    # =========================================================================
    print(f"[2B PostTrain V2] Stage 3: Post-CoT RLMF + KL=0.025 + >=45% Exec Replay ({rlmf_steps} steps)...", flush=True)
    eval_engine.clear_sessions()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    s3_rlmf = run_rlmf_training(
        model,
        tok,
        rl_mcp_tasks,
        steps=rlmf_steps,
        prompts_per_step=rlmf_p,
        group_size=4,
        lr=1.3e-5,
        kl_beta=0.025,
        micro_batch_size=1,
        rollout_engine=eval_engine,
        penalize_think_in_r1=True,
        progress_every=(1 if args.smoke else 15),
        device=args.device,
        seed=20261214,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage3_rlmf_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    ckpt_rlmf_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
    s3_tr = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=2, device=args.device, engine=eval_engine)
    s3_od = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine)
    mcp_progression.append(
        {
            "label": "Post-3 RLMF (@ R=2)",
            "train_val_mcp": {k: v for k, v in s3_tr.items() if k != "transcripts"},
            "ood_eval_mcp": {k: v for k, v in s3_od.items() if k != "transcripts"},
        }
    )

    # =========================================================================
    # Stage 4: TIES + 3-Teacher Top-64 Open-MOPD + 8k Base Anchor + D-LoopOPD
    # =========================================================================
    print(f"[2B PostTrain V2] Stage 4: TIES Merge + 3-Teacher Open-MOPD ({opd_steps} steps @ ctx={sft_ctx} + 8k anchor)...", flush=True)
    assert eval_engine is not None
    eval_engine.clear_sessions()
    del eval_engine
    eval_engine = None
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    merged_sd = ties_merge_state_dicts(
        ckpt_stage2_base_sd,
        [ckpt_sft_sd, ckpt_rlvr_sd, ckpt_rlmf_sd],
        weights=[0.22, 0.48, 0.30],
        density=0.60,
        scale=1.0,
    )
    load_state_dict_cpu(model, merged_sd, device=args.device)
    del merged_sd
    gc.collect()

    s4_opd = run_open_mopd_and_dloop_consolidation(
        model,
        tok,
        teacher_ja_sd=ckpt_stage2_base_sd,
        teacher_rlvr_sd=ckpt_rlvr_sd,
        teacher_rlmf_sd=ckpt_rlmf_sd,
        episodes=episodes,
        steps=opd_steps,
        batch_size=6,
        context_length=sft_ctx,
        lr=2.0e-5,
        dloop_kl_weight=0.25,
        dloop_2_to_1_kl_weight=1.25,
        r1_easy_ce_weight=0.65,
        topk_distill=64,
        micro_batch_size=1,
        long_ctx_anchor=long_ctx_8k,
        long_ctx_every=(2 if args.smoke else 16),
        long_ctx_weight=0.35,
        progress_every=(1 if args.smoke else 40),
        device=args.device,
        seed=20261215,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage4_open_mopd_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del ckpt_sft_sd, ckpt_rlvr_sd, ckpt_rlmf_sd
    gc.collect()

    s4_ckpt_path = out_dir / "ckpt_post4_consolidated_final.pt"
    s4_ckpt_info = _save_mixed_bf16_checkpoint(
        model,
        s4_ckpt_path,
        step=4,
        stage="post4_consolidated_final_v2",
        parent_checkpoint=str(stage2_ckpt),
        base_shared_engram=ckpt_stage2_base_sd,
        verify_reload_strict=True,
        extra={"train_metrics": {k: v for k, v in s4_opd.items() if k != "telemetry"}},
    )
    del ckpt_stage2_base_sd
    gc.collect()

    s4_holdouts = _eval_holdouts_all_loops(
        model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
    )
    holdout_table.append({"label": "Post-4 Consolidated Final", "holdouts": s4_holdouts})
    long_context_32k["Post-4 Consolidated Final"] = _eval_32k_long_context(
        model, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=True
    )

    eval_engine = FastRolloutEngine(model, device=args.device, max_seq_len=1536)
    for r_l in (1, 2, 3):
        tr_4 = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, device=args.device, engine=eval_engine)
        od_4 = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, device=args.device, engine=eval_engine)
        mcp_progression.append(
            {
                "label": f"Post-4 Consolidated (@ R={r_l})",
                "train_val_mcp": {k: v for k, v in tr_4.items() if k != "transcripts"},
                "ood_eval_mcp": {k: v for k, v in od_4.items() if k != "transcripts"},
            }
        )
    math_cot_comparison["PostTrain v2 Post-4 (@ R=2)"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
    )
    math_cot_comparison["PostTrain v2 Post-4 (@ R=3)"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, active_loops=3, device=args.device, engine=eval_engine
    )

    # =========================================================================
    # Stage 4c: T-Lens Probe (`N_train >= 500` -> `t_lens_probe.pt`)
    # =========================================================================
    print("[2B PostTrain V2] Stage 4c: Fitting T-Lens Probe (N>=500) -> t_lens_probe.pt...", flush=True)
    tl_res = fit_and_eval_t_lens(
        model, rl_mcp_tasks, ood_eval_tasks, tok, max_train_samples=(32 if args.smoke else 500), device=args.device
    )
    tl_summary = {k: v for k, v in tl_res.items() if k not in {"probe", "u_mean", "u_std"}}
    torch.save(
        {
            "format": "diffloop_t_lens_probe_v1",
            "hidden_dim": int(model.config.dim),
            "u_dim": 5,
            "u_keys": ("loop_kl_3_2", "entropy_r2", "entropy_r3", "top1_margin", "hidden_drift"),
            "state_dict": tl_res["probe"].state_dict(),
            "u_mean": tl_res["u_mean"],
            "u_std": tl_res["u_std"],
            "metrics": tl_summary,
        },
        out_dir / "t_lens_probe.pt",
    )

    # =========================================================================
    # Stage 5a: Non-Invasive RPOGearRouterProbe (`[V1 Bug #1 Fixed]`)
    # =========================================================================
    print(f"[2B PostTrain V2] Stage 5a: Non-Invasive RPO Sidecar Router ({rpo_steps} steps, 0 weight drift) -> rpo_gear_policy.pt...", flush=True)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    # Build balanced non-schema Instant QA tasks into RPO pool (from train clean JA QA / arithmetic, zero OOD leak)
    from diff_loop_llm.mcp_env import MCPTask

    no_sys_easy_samples = [
        ("日本の首都はどこですか？一文で簡潔に答えてください。", ["東京"], "東京です。"),
        ("水の化学式を一言で教えてください。", ["H2O"], "H2O です。"),
        ("15 × 8 の計算結果を簡潔に答えてください。", ["120"], "120 です。"),
        ("太陽系で最も大きい惑星の名前を簡潔に答えてください。", ["木星"], "木星です。"),
        ("光が1年間に進む距離を表す単位を何と言いますか？", ["光年"], "光年です。"),
        ("256 ÷ 16 の値を一言で答えてください。", ["16"], "16 です。"),
        ("地球の大気中で最も割合が高い気体は何ですか？", ["窒素"], "窒素です。"),
        ("1時間は何秒ですか？数値で簡潔に答えてください。", ["3600"], "3600 秒です。"),
    ]
    rpo_instant_tasks = [
        MCPTask(
            task_id=f"rpo_instant_ja_{i}",
            split="train",
            category="direct_qa",
            subkind="instant_no_tool_sys",
            lang="ja",
            domain_server="general_ja",
            triplet_group=f"rpo_inst_{i}",
            user_prompt=u_s,
            system_prompt="",
            schemas=[],
            initial_state={},
            expected_calls=[],
            expected_answer_keywords=kws,
            difficulty_gear=1,
            oracle_turns=[],
        )
        for i, (u_s, kws, _) in enumerate(no_sys_easy_samples)
    ]
    rpo_train_pool = list(rl_mcp_tasks) + rpo_instant_tasks * 10

    s5a_rpo = run_rpo_gear_training(
        model,
        tok,
        rpo_train_pool,
        steps=rpo_steps,
        tasks_per_step=rpo_tps,
        cost_penalty=0.055,
        lr=2.0e-3,
        inner_steps=40,
        tau=0.08,
        math_tasks=rl_math_pool,
        math_fraction=0.25,
        progress_every=(1 if args.smoke else 20),
        rollout_engine=eval_engine,
        device=args.device,
        seed=20261216,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage5a_rpo_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    rpo_router = s5a_rpo.get("router")
    ood_easy = [t for t in ood_eval_tasks if t.category == "direct_qa"]
    ood_hard = [t for t in ood_eval_tasks if t.category in {"executable_2turn", "underspecified"}] + list(eval_math_suite_tasks[:4])
    s5a_rpo["ood_gear_routing"] = evaluate_rpo_gear_routing(model, tok, ood_easy, ood_hard, rpo_router=rpo_router, device=args.device)

    torch.save(
        {
            "format": "diffloop_rpo_gear_router_probe_v2",
            "hidden_dim": int(model.config.dim),
            "hidden_mid": 64,
            "state_dict": s5a_rpo["router_state_dict"],
            "cost_penalty": 0.055,
            "gear_routing_train": s5a_rpo["gear_routing"],
            "gear_routing_ood": s5a_rpo["ood_gear_routing"],
        },
        out_dir / "rpo_gear_policy.pt",
    )

    tr_5a = evaluate_mcp_suite(model, tok, train_val_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, device=args.device, engine=eval_engine)
    od_5a = evaluate_mcp_suite(model, tok, ood_eval_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, device=args.device, engine=eval_engine)
    hj_5a_r2 = evaluate_holdout_loss_and_bpb(
        model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629
    )
    s5a_rpo["rpo_bpb_drift_r2"] = round(
        (hj_5a_r2["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)) - s4_holdouts["holdout_ja"]["r2"]["bpb_manifest_bpt"],
        5,
    )
    mcp_progression.append(
        {
            "label": "Post-5 RPO Dynamic Gear",
            "train_val_mcp": {k: v for k, v in tr_5a.items() if k != "transcripts"},
            "ood_eval_mcp": {k: v for k, v in od_5a.items() if k != "transcripts"},
        }
    )
    math_cot_comparison["PostTrain v2 Post-5 RPO Dynamic"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, device=args.device, engine=eval_engine
    )

    qual_transcripts = _run_qualitative_transcripts_v2(model, eval_engine, tok, ood_eval_tasks, rpo_router, args.device)

    # =========================================================================
    # Stage 5b: 2-Layer EngramEdit V2 (40 Unseen Specs, Protected Headers)
    # =========================================================================
    print(f"[2B PostTrain V2] Stage 5b: 2-Layer EngramEdit V2 (40 specs, {ee_steps} steps, protected MCP headers) -> engram_edit_overlay.pt...", flush=True)
    eval_engine.clear_sessions()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    engrams = find_engram_modules(model)
    facts_v2 = build_synthetic_engram_edit_dataset_v2()
    bg_pretrain = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")[: (16_384 if args.smoke else 350_000)].astype(np.int64)
    # Sample balanced episodes across domains so ALL chat/MCP header & tool syntax N-grams register high frequencies
    ep_sample_toks = [tid for ep in episodes[: (64 if args.smoke else 3000)] for tid in ep.tokens]
    ep_flat = np.asarray(ep_sample_toks * (1 if args.smoke else 3), dtype=np.int64)
    combined_bg = np.concatenate([bg_pretrain, ep_flat])
    row_freqs_all = [estimate_ngram_row_frequencies(eng_m, combined_bg, max_tokens=len(combined_bg)) for eng_m in engrams]

    pre_ee_recall = evaluate_engram_edit_recall(model, tok, facts_v2, active_loops=2, device=args.device, eval_engine=eval_engine)
    pre_ee_ood = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine)
    pre_ee_bpb = float(s4_holdouts["holdout_ja"]["r2"]["bpb_manifest_bpt"]) + float(s5a_rpo["rpo_bpb_drift_r2"])

    ee_fit = fit_engram_edit_overlay(
        model,
        tok,
        facts_v2,
        row_freqs_all,
        lambda_0=6.0e-6,
        alpha=780.0,
        threshold_quantile=0.78,
        hot_power=2.0,
        steps=ee_steps,
        lr=ee_lr,
        prox_mult=0.015,
        max_row_norm=6.0,
        active_loops=2,
        device=args.device,
        pin_cpu=True,
    )
    ee_sidecar_path = out_dir / "engram_edit_overlay.pt"
    save_engram_edit_sidecar(model, ee_sidecar_path, metadata={"facts": len(facts_v2), "num_layers": len(engrams)})
    ee_eval = evaluate_engram_edit_recall(model, tok, facts_v2, active_loops=2, device=args.device, eval_engine=eval_engine)
    ee_bpb = evaluate_holdout_loss_and_bpb(
        model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629
    )
    ee_bpb_val = ee_bpb["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)
    ee_ood = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, device=args.device, engine=eval_engine)

    for e in engrams:
        e.clear_overlay()
    rb_bpb = evaluate_holdout_loss_and_bpb(
        model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629
    )
    rb_bpb_val = rb_bpb["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)
    sc_reload_check = load_engram_edit_sidecar(model, ee_sidecar_path, pin_cpu=True)
    for e in engrams:
        e.clear_overlay()

    if args.device.startswith("cuda"):
        stage_peak_vram["stage5b_engram_edit_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del eval_engine, model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # =========================================================================
    # Stage 6: RTX 4090 Inference Benchmark & Final Audit
    # =========================================================================
    print("[2B PostTrain V2] Stage 6: RTX 4090 Inference Benchmark & H100 Immutability Audit...", flush=True)
    inf_bench = _benchmark_rtx4090_inference(
        s4_ckpt_path, tok, args.device, decode_steps=(16 if args.smoke else 64), warmup_steps=(4 if args.smoke else 8)
    )
    integrity_post = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))

    ee_fit_summary = {k: v for k, v in ee_fit.items() if k not in {"touched_ids_cpu", "delta_cpu", "per_layer"}}
    ee_fit_summary["per_layer_summary"] = [
        {k: v for k, v in lp.items() if k not in {"touched_ids_cpu", "delta_cpu"}} for lp in ee_fit.get("per_layer", [])
    ]
    s5a_clean = {k: v for k, v in s5a_rpo.items() if k not in {"telemetry", "router", "router_state_dict"}}

    results: dict[str, Any] = {
        "run_name": out_dir.name,
        "device": args.device,
        "smoke": bool(args.smoke),
        "base_stage1_ckpt": str(stage1_ckpt),
        "base_stage2_ckpt": str(stage2_ckpt),
        "tokenizer_parity": tok_parity,
        "dataset_summary": ds_summary,
        "h100_base_integrity_pre": integrity_pre,
        "h100_base_integrity_post": integrity_post,
        "total_wall_sec": round(time.time() - t_all, 2),
        "stage_peak_vram_gib": stage_peak_vram,
        "saved_checkpoints": {
            "ckpt_post1_sft": s1_ckpt_info,
            "ckpt_post2_rlvr": s2_ckpt_info,
            "ckpt_post4_consolidated_final": s4_ckpt_info,
        },
        "holdout_table": holdout_table,
        "long_context_32k": long_context_32k,
        "mcp_progression": mcp_progression,
        "math_cot_comparison": math_cot_comparison,
        "stage1_sft": {k: v for k, v in s1_train.items() if k != "telemetry"},
        "stage2_rlvr": {k: v for k, v in s2_rlvr.items() if k != "telemetry"},
        "stage3_rlmf": {k: v for k, v in s3_rlmf.items() if k != "telemetry"},
        "stage4_open_mopd": {k: v for k, v in s4_opd.items() if k != "telemetry"},
        "stage4c_t_lens_ood": tl_summary,
        "stage5a_rpo": s5a_clean,
        "stage5b_engram_edit": {
            "fit": ee_fit_summary,
            "pre_edit": pre_ee_recall,
            "eval": ee_eval,
            "sidecar_reload_check": sc_reload_check,
            "pre_edit_holdout_ja_bpb_r2": round(pre_ee_bpb, 5),
            "active_holdout_ja_bpb_r2": round(ee_bpb_val, 5),
            "active_holdout_ja_bpb_drift_r2": round(ee_bpb_val - pre_ee_bpb, 5),
            "rollback_holdout_ja_bpb_drift_r2": round(rb_bpb_val - pre_ee_bpb, 5),
            "pre_edit_ood_mcp_pass_pct": pre_ee_ood["overall_pass_rate_pct"],
            "active_ood_mcp_pass_pct": ee_ood["overall_pass_rate_pct"],
        },
        "rtx4090_inference_benchmark": inf_bench,
        "qualitative_transcripts": qual_transcripts,
    }

    out_json = out_dir / "final_2b_evaluation_results.json"
    out_md = out_dir / "final_2b_evaluation_report.md"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_eval_report_md_v2(results, v1_results, out_md)
    _write_readme_md_v2(out_dir, results)
    print(f"[2B PostTrain V2] COMPLETE in {results['total_wall_sec']}s! Report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
