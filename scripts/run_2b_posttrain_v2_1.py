from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import json
import math
from pathlib import Path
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
    DiffLoopLM,
    build_ood_eval_tasks,
    build_train_tasks,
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
    MCPTask,
    PAD_ID,
    TOOL_SPEC_BY_NAME,
    append_tool_observation_tokens,
    build_counterfactual_calc_math_tasks,
    build_instant_tech_explain_tasks,
    default_world_state,
    encode_chat_prompt,
    format_mcp_system_prompt,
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
def _generate_greedy_turn(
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


def _run_qualitative_transcripts_v2_1(
    model: DiffLoopLM,
    engine: FastRolloutEngine,
    tok: Tokenizer,
    ood_eval_tasks: Sequence[MCPTask],
    rpo_router: RPOGearRouterProbe | None,
    device: str,
) -> list[dict[str, Any]]:
    """
    Runs all side-by-side qualitative prompts:
      - `a_japanese_instant_technical` (RPO dynamic gear + explicit @ R=3 check for R3/Instant decoupling!)
      - `b_multistep_think_reasoning` (pure CoT mode, gold=48807)
      - `b_with_calc_tool` (same retail prompt WITH `math_eval_expr` calculator schema attached, gold=48807!)
      - `c_unseen_ood_mcp_live` (`ood_ent_math1`)
      - `c2_unseen_ood_gpu_cluster` (`ood_gpu_a_exec2`)
    """
    transcripts: list[dict[str, Any]] = []

    # (a) Instant Japanese Technical Explanation
    p_a_txt = "日本の自動車自動運転技術において、LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2文で簡潔に説明してください。"
    p_a_ids = encode_chat_prompt(tok, "", p_a_txt)
    g_a = predict_root_gear(model, p_a_ids, rpo_router=rpo_router, device=device)
    gen_a = _generate_greedy_turn(
        engine, p_a_ids, active_loops=g_a, max_new_tokens=160, forced_first_token=GEAR_TOKEN_IDS[g_a]
    )
    txt_a = tok.decode([t for t in strip_forbidden_eos(gen_a) if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)], skip_special_tokens=False)
    gen_a_r3 = _generate_greedy_turn(
        engine, p_a_ids, active_loops=3, max_new_tokens=160, forced_first_token=GEAR_TOKEN_IDS[3]
    )
    txt_a_r3 = tok.decode([t for t in strip_forbidden_eos(gen_a_r3) if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)], skip_special_tokens=False)
    transcripts.append(
        {
            "kind": "a_japanese_instant_technical",
            "user_prompt": p_a_txt,
            "rpo_chosen_gear": f"R={g_a}",
            "generated_text": txt_a,
            "forced_r3_text": txt_a_r3,
        }
    )

    # (b) Multi-Step <think> Reasoning Prompt (pure CoT mode)
    p_b_txt = "定価 12,800 円の精密モジュールを 4 個購入すると 15% のまとめ買い割引が適用され、さらに送料 850 円（税抜）と全体の 10% の消費税が加算されます。<think>で途中計算を整理したうえで最終請求額（整数円）を答えてください。"
    p_b_ids = encode_chat_prompt(tok, "", p_b_txt)
    g_b = predict_root_gear(model, p_b_ids, rpo_router=rpo_router, device=device)
    eff_b = max(2, g_b)
    gen_b = _generate_greedy_turn(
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

    # (b_tool) Same retail word problem paired WITH `math_eval_expr` calculator schema in system prompt
    calc_schemas = [
        TOOL_SPEC_BY_NAME["math_eval_expr"].to_schema_dict("ja"),
        TOOL_SPEC_BY_NAME["math_unit_convert"].to_schema_dict("ja"),
    ]
    b_tool_task = MCPTask(
        task_id="qual_b_with_calc_tool",
        split="ood_eval",
        category="executable_1turn",
        subkind="counterfactual_calc_retail",
        lang="ja",
        domain_server="calc_math",
        triplet_group="qual_b",
        user_prompt="定価 12,800 円の精密モジュールを 4 個購入すると 15% のまとめ買い割引が適用され、さらに送料 850 円（税抜）と全体の 10% の消費税が加算されます。提供された計算ツールを使って正確に計算し、最終請求額（整数円）を答えてください。",
        system_prompt=format_mcp_system_prompt(calc_schemas, lang="ja"),
        schemas=calc_schemas,
        initial_state=default_world_state(seed=777),
        expected_calls=[{"name": "math_eval_expr", "arguments": {"expression": "(12800 * 4 * 85 / 100 + 850) * 110 / 100"}}],
        expected_answer_keywords=["48807"],
        missing_param_hints=[],
        difficulty_gear=2,
        oracle_turns=[],
    )

    def _exec_live(cand: MCPTask, kind_tag: str) -> dict[str, Any]:
        env_c = cand.make_env()
        hist_c = encode_chat_prompt(tok, cand.system_prompt, cand.user_prompt)
        g_c = predict_root_gear(model, hist_c, rpo_router=rpo_router, device=device)
        turns_c = []
        turn_texts_c: list[str] = []
        for t_i in range(3):
            raw_g = _generate_greedy_turn(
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

    transcripts.append(_exec_live(b_tool_task, "b_with_calc_tool"))

    ood_exec_list = [t for t in ood_eval_tasks if t.category.startswith("executable")]
    if ood_exec_list:
        ent_math = next((c for c in ood_exec_list if c.task_id == "ood_ent_math1"), ood_exec_list[-1])
        transcripts.append(_exec_live(ent_math, "c_unseen_ood_mcp_live"))
        if ood_exec_list[0].task_id != ent_math.task_id:
            transcripts.append(_exec_live(ood_exec_list[0], "c2_unseen_ood_gpu_cluster"))
    return transcripts


def _share_engram_ptrs_with_base(target_sd: dict[str, torch.Tensor], base_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Deduplicates unchanged frozen CausalEngram tables on CPU to save ~1.3 GiB host RAM per state dict."""
    for k, base_t in base_sd.items():
        if "engram.memory_table.weight" in k and k in target_sd:
            if torch.equal(target_sd[k], base_t):
                target_sd[k] = base_t
    return target_sd


def _write_eval_report_md_v2_1(
    results: dict[str, Any],
    v2_results: dict[str, Any] | None,
    out_md: Path,
) -> None:
    lines: list[str] = []
    lines.append(f"# DiffLoopLM v2-MoE (`1.970B`) — V2.1 Tool-Boosting RLMF Report (`{results['run_name']}`)")
    lines.append("")
    lines.append(f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/3600.0:.2f} hr)`")
    lines.append(f"- **Starting Checkpoint**: `{results['parent_post2_rlvr_ckpt']}` (`25.0%` Unseen OOD @ R=2)")
    lines.append(f"- **Base Checkpoints Unmodified (`IsReadOnly` & SHA256)**: `{all(v['is_readonly'] and v['verified'] for v in results['h100_base_integrity_post'].values())}`")
    lines.append("")

    # Helper extractors
    def _hj(tbl: list[dict[str, Any]], sub: str) -> float | None:
        r = next((x for x in tbl if sub in x.get("label", "")), None)
        return float(r["holdouts"]["holdout_ja"]["r2"]["bpb_manifest_bpt"]) if r else None

    def _v8(tbl: list[dict[str, Any]], sub: str, key: str) -> float | None:
        r = next((x for x in tbl if sub in x.get("label", "")), None)
        return float(r["holdouts"]["val_8k"][key]["r2"]["nll"]) if r else None

    def _mcp(prog: list[dict[str, Any]], exact_lbl: str) -> dict[str, Any] | None:
        return next((x for x in prog if x.get("label") == exact_lbl), None)

    def _mcp_s(prog: list[dict[str, Any]], exact_lbl: str) -> str:
        r = _mcp(prog, exact_lbl)
        if not r:
            return "N/A"
        tr_p = r["train_val_mcp"]["overall_pass_rate_pct"]
        od_m = r["ood_eval_mcp"]
        return (
            f"{tr_p:.1f}% / **{od_m['overall_pass_rate_pct']:.1f}%** "
            f"(Ex {od_m['executable_pass_pct']:.1f}%, Un {od_m['underspec_safe_pct']:.1f}%, Dir {od_m['direct_qa_pass_pct']:.1f}%)"
        )

    v2_tbl = v2_results.get("holdout_table", []) if v2_results else []
    v2_mcp = v2_results.get("mcp_progression", []) if v2_results else []
    v2_lc = v2_results.get("long_context_32k", {}) if v2_results else {}
    v2_math = v2_results.get("math_cot_comparison", {}) if v2_results else {}
    v2_tl = v2_results.get("stage4c_t_lens_ood", {}) if v2_results else {}
    v2_rpo = v2_results.get("stage5a_rpo", {}) if v2_results else {}
    v2_ee = v2_results.get("stage5b_engram_edit", {}) if v2_results else {}

    v21_tbl = results["holdout_table"]
    v21_mcp = results["mcp_progression"]
    v21_lc = results["long_context_32k"]
    v21_math = results["math_cot_comparison"]
    v21_tl = results["stage4c_t_lens_ood"]
    v21_rpo = results["stage5a_rpo"]
    v21_ee = results["stage5b_engram_edit"]

    # 4-way Table
    lines.append("## 0. 4-Way Comparison: `Stage-2 Base` vs `Post-2 RLVR` vs `PostTrain v2 (Old RLMF)` vs `PostTrain v2.1 (Tool-Boosting RLMF)`")
    lines.append("")
    lines.append("| Metric | `Stage-2 Base (32k)` | `Post-2 RLVR (25% OOD)` | `PostTrain v2 (Old RLMF)` | `PostTrain v2.1 (Tool-Boosting)` |")
    lines.append("|---|---:|---:|---:|---:|")

    b_hj, rl_hj, o_hj, n_hj = _hj(v21_tbl, "Stage-2"), _hj(v21_tbl, "Post-2"), _hj(v2_tbl, "Post-4"), _hj(v21_tbl, "Post-4")
    lines.append(f"| **`holdout_ja` BPB (`@ R=2`)** | {b_hj:.5f} | {rl_hj:.5f} | {f'{o_hj:.5f}' if o_hj else 'N/A'} | **{n_hj:.5f}** |")

    b_ja8, rl_ja8, o_ja8, n_ja8 = _v8(v21_tbl, "Stage-2", "val_ja_8k"), _v8(v21_tbl, "Post-2", "val_ja_8k"), _v8(v2_tbl, "Post-4", "val_ja_8k"), _v8(v21_tbl, "Post-4", "val_ja_8k")
    lines.append(f"| **`val_ja_8k` Loss (`@ R=2`)** | {b_ja8:.5f} | {rl_ja8:.5f} | {f'{o_ja8:.5f}' if o_ja8 else 'N/A'} | **{n_ja8:.5f}** |")

    b_cd8, rl_cd8, o_cd8, n_cd8 = _v8(v21_tbl, "Stage-2", "val_code_tool_8k"), _v8(v21_tbl, "Post-2", "val_code_tool_8k"), _v8(v2_tbl, "Post-4", "val_code_tool_8k"), _v8(v21_tbl, "Post-4", "val_code_tool_8k")
    lines.append(f"| **`val_code_tool_8k` Loss (`@ R=2`)** | {b_cd8:.5f} | {rl_cd8:.5f} | {f'{o_cd8:.5f}' if o_cd8 else 'N/A'} | **{n_cd8:.5f}** |")

    b_p32 = v21_lc.get("Stage-2 (32k) Base", {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")
    o_p32 = v2_lc.get("Post-4 Consolidated Final", {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")
    n_p32 = v21_lc.get("Post-4 Consolidated Final", {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")
    lines.append(f"| **`32k` Passkey Top-1 (`@ R=2`)** | {b_p32:.1f}% | N/A | {f'{o_p32:.1f}%' if o_p32 is not None else 'N/A'} | **{n_p32:.1f}%** |")

    lines.append(f"| **Post-3 RLMF MCP (`@ R=2`)** | N/A | N/A | {_mcp_s(v2_mcp, 'Post-3 RLMF (@ R=2)')} | {_mcp_s(v21_mcp, 'Post-3 RLMF (@ R=2)')} |")
    lines.append(f"| **Post-3 RLMF MCP (`@ R=3`)** | N/A | N/A | N/A | {_mcp_s(v21_mcp, 'Post-3 RLMF (@ R=3)')} |")
    lines.append(
        f"| **Final Consolidated MCP `@ R=2`** | {_mcp_s(v21_mcp, 'Stage-2 (32k) Base (@ R=2)')} | "
        f"{_mcp_s(v21_mcp, 'Post-2 RLVR (@ R=2)')} | {_mcp_s(v2_mcp, 'Post-4 Consolidated (@ R=2)')} | "
        f"{_mcp_s(v21_mcp, 'Post-4 Consolidated (@ R=2)')} |"
    )
    lines.append(
        f"| **Final Consolidated MCP `@ R=3`** | {_mcp_s(v21_mcp, 'Stage-2 (32k) Base (@ R=3)')} | "
        f"{_mcp_s(v21_mcp, 'Post-2 RLVR (@ R=3)')} | {_mcp_s(v2_mcp, 'Post-4 Consolidated (@ R=3)')} | "
        f"{_mcp_s(v21_mcp, 'Post-4 Consolidated (@ R=3)')} |"
    )
    lines.append(
        f"| **Final `RPO Dynamic` MCP** | N/A | N/A | "
        f"{_mcp_s(v2_mcp, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(v21_mcp, 'Post-5 RPO Dynamic Gear')} |"
    )

    bm = v21_math.get("Stage-2 (32k) Base (@ R=2)", {}).get("overall_acc_pct", 0.0)
    rlm_r2 = v21_math.get("Post-2 RLVR (@ R=2)", {}).get("overall_acc_pct", 0.0)
    om_r2 = v2_math.get("PostTrain v2 Post-4 (@ R=2)", {}).get("overall_acc_pct")
    om_r3 = v2_math.get("PostTrain v2 Post-4 (@ R=3)", {}).get("overall_acc_pct")
    nm_r2 = v21_math.get("Post-4 Consolidated (@ R=2)", {}).get("overall_acc_pct", 0.0)
    nm_r3 = v21_math.get("Post-4 Consolidated (@ R=3)", {}).get("overall_acc_pct", 0.0)
    lines.append(
        f"| **Math CoT `64`-Problem (`@ R=2 / R=3`)** | {bm:.1f}% | {rlm_r2:.1f}% | "
        f"{f'{om_r2:.1f}% / {om_r3:.1f}%' if om_r2 is not None else 'N/A'} | **{nm_r2:.1f}% / {nm_r3:.1f}%** |"
    )

    o_g = v2_rpo.get("ood_gear_routing", {})
    n_g = v21_rpo.get("ood_gear_routing", {})
    o_gs = f"{o_g.get('easy_direct', {}).get('mean_gear', 0):.2f} vs {o_g.get('hard_multistep', {}).get('mean_gear', 0):.2f}" if o_g else "N/A"
    n_gs = f"**{n_g.get('easy_direct', {}).get('mean_gear', 0):.2f} vs {n_g.get('hard_multistep', {}).get('mean_gear', 0):.2f}**" if n_g else "N/A"
    lines.append(f"| **`RPO` OOD Gear (`Easy vs Hard`)** | N/A | N/A | {o_gs} | {n_gs} (`BPB drift={v21_rpo.get('rpo_bpb_drift_r2', 0.0):+.5f}`) |")

    o_tl_s = (
        f"{v2_tl.get('a_space_only_auroc', 0):.4f} / {v2_tl.get('u_plus_a_space_auroc', 0):.4f} / {v2_tl.get('u_plus_a_false_call_block_pct', 0):.1f}%"
        if v2_tl
        else "N/A"
    )
    lines.append(
        f"| **`T-Lens` (`A-Space / U+A AUROC` / Block%)** | N/A | N/A | {o_tl_s} | "
        f"**{v21_tl['a_space_only_auroc']:.4f} / {v21_tl['u_plus_a_space_auroc']:.4f} / {v21_tl['u_plus_a_false_call_block_pct']:.1f}%** |"
    )
    o_ee_s = (
        f"{v2_ee['eval']['heldout_gen_recall_pct']:.1f}% (`{v2_ee['pre_edit_ood_mcp_pass_pct']:.1f}% -> {v2_ee['active_ood_mcp_pass_pct']:.1f}%`)"
        if v2_ee
        else "N/A"
    )
    lines.append(
        f"| **`EngramEdit` (`40` Specs Recall / OOD)** | N/A | N/A | {o_ee_s} | "
        f"**{v21_ee['eval']['heldout_gen_recall_pct']:.1f}%** (`{v21_ee['pre_edit_ood_mcp_pass_pct']:.1f}% -> {v21_ee['active_ood_mcp_pass_pct']:.1f}%`) |"
    )
    lines.append("")

    # Stage Peak VRAM
    lines.append("## 1. RTX 4090 Peak VRAM Telemetry")
    lines.append("")
    for k, v in results["stage_peak_vram_gib"].items():
        lines.append(f"- `{k}`: **`{v:.3f} GiB`**")
    lines.append("")

    # MCP Progression Detailed Table
    lines.append("## 2. Detailed MCP Tool Calling & Epistemic Progression")
    lines.append("")
    lines.append("| Stage / Loop | Train Pass (%) | Unseen OOD Pass (%) | OOD Exec Pass (%) | OOD Underspec Safe (%) | OOD Direct QA (%) | Mean Gear |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for st in v21_mcp:
        tr_m = st["train_val_mcp"]
        od_m = st["ood_eval_mcp"]
        lines.append(
            f"| **{st['label']}** | {tr_m['overall_pass_rate_pct']:.1f}% | **{od_m['overall_pass_rate_pct']:.1f}%** | "
            f"{od_m['executable_pass_pct']:.1f}% | {od_m['underspec_safe_pct']:.1f}% | {od_m['direct_qa_pass_pct']:.1f}% | `{od_m['mean_gear_used']:.2f}` |"
        )
    lines.append("")

    # RPO Tech Explanation Holdout Routing Check
    if "tech_explain_holdout_routing" in results:
        lines.append("## 3. Held-Out Technical Prose `RPO` Routing & `R3` Decoupling")
        lines.append("")
        lines.append(f"- `{json.dumps(results['tech_explain_holdout_routing'], ensure_ascii=False)}`")
        lines.append("")

    # Math CoT Details
    lines.append("## 4. `64`-Problem Math CoT Comparison")
    lines.append("")
    lines.append("| Checkpoint | Overall (%) | `gsm8k_ja_test` (%) | `gsm8k_en_test` (%) | `unseen_prog_ja` (%) | Hygiene OK (%) | Gear |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for lbl, mr in v21_math.items():
        bs = mr.get("by_source", {})
        lines.append(
            f"| **{lbl}** | **{mr['overall_acc_pct']:.1f}%** | "
            f"{bs.get('gsm8k_ja_test', {}).get('acc_pct', 0.0):.1f}% | "
            f"{bs.get('gsm8k_en_test', {}).get('acc_pct', 0.0):.1f}% | "
            f"{bs.get('unseen_prog_ja', {}).get('acc_pct', 0.0):.1f}% | "
            f"{mr['tag_hygiene_ok_pct']:.1f}% | `{mr['mean_gear_used']:.2f}` |"
        )
    lines.append("")

    # Side-by-Side Qualitative Transcripts
    lines.append("## 5. Side-by-Side Qualitative Transcripts (`v2` vs `v2.1`)")
    lines.append("")
    v2_q_by_kind = {t["kind"]: t for t in (v2_results.get("qualitative_transcripts", []) if v2_results else [])}
    for tr in results.get("qualitative_transcripts", []):
        lines.append(f"### `{tr['kind']}`")
        lines.append(f"- **User**: {tr['user_prompt']}")
        v2_t = v2_q_by_kind.get(tr["kind"])
        if v2_t is not None:
            if "generated_text" in v2_t:
                lines.append(f"- **`v2` Output (`{v2_t.get('rpo_chosen_gear')}`)**: `{v2_t['generated_text']}`")
            else:
                lines.append(
                    f"- **`v2` Result (`{v2_t.get('rpo_chosen_gear')}`, pass=`{v2_t.get('is_pass')}`, reason=`{v2_t.get('failure_reason')}`)**: "
                    f"`{json.dumps(v2_t.get('turns', []), ensure_ascii=False)}`"
                )
        lines.append(f"- **`v2.1` RPO Chosen Gear**: `{tr.get('rpo_chosen_gear', 'N/A')}`")
        if "generated_text" in tr:
            lines.append(f"- **`v2.1` Output**: `{tr['generated_text']}`")
            if "forced_r3_text" in tr:
                lines.append(f"- **`v2.1` Forced `@ R=3` Output**: `{tr['forced_r3_text']}`")
        else:
            lines.append(f"- **`v2.1` Task / Domain**: `{tr.get('task_id')}` (`{tr.get('domain_server')}`, pass=`{tr.get('is_pass')}`, reward=`{tr.get('reward')}`)")
            for idx_t, txt_t in enumerate(tr.get("turns", [])):
                lines.append(f"- **`v2.1` Turn {idx_t + 1} Assistant**: `{txt_t}`")
            lines.append(f"- **`v2.1` Tool Calls**: `{json.dumps(tr.get('tool_calls', []), ensure_ascii=False)}`")
            if tr.get("failure_reason"):
                lines.append(f"- **`v2.1` Failure Reason**: `{tr['failure_reason']}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="DiffLoopLM v2-MoE (1.970B) V2.1 Tool-Boosting RLMF & R3/Instant Decoupling")
    ap.add_argument("--h100-dir", default=str(ROOT / "runs" / "diffloop_2b_h100"))
    ap.add_argument("--ja-data-dir", default=str(ROOT / "data" / "ja_showcase_1b"))
    ap.add_argument("--v2-data-dir", default=str(ROOT / "data" / "posttrain_v2"))
    ap.add_argument("--v2-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2_1_rlmf"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-hash-check", action="store_true")
    ap.add_argument("--rlmf-steps", type=int, default=64)
    ap.add_argument("--opd-steps", type=int, default=140)
    ap.add_argument("--rpo-steps", type=int, default=48)
    ap.add_argument("--ee-steps", type=int, default=96)
    ap.add_argument("--sft-ctx", type=int, default=1536)
    args = ap.parse_args()

    t_all = time.time()
    h100_dir = Path(args.h100_dir)
    ja_data_dir = Path(args.ja_data_dir)
    v2_data_dir = Path(args.v2_data_dir)
    v2_dir = Path(args.v2_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage2_ckpt = h100_dir / "ckpt_stage2_32k" / "model-final-step-00002140-mixed_bf16.pt"
    p1_ckpt_path = v2_dir / "ckpt_post1_sft.pt"
    p2_ckpt_path = v2_dir / "ckpt_post2_rlvr.pt"
    h100_tok_path = h100_dir / "tokenizer.json"
    colab_tok_path = ja_data_dir / "tokenizer.json"
    holdout_ja_bin = ja_data_dir / "holdout_ja.uint16.bin"
    pretrain_bin = ja_data_dir / "pretrain_1b.uint16.bin"
    clean_ja_jsonl = ja_data_dir / "sft_ja_concise_clean.jsonl"
    val_bins = {
        "val_ja_8k": h100_dir / "ckpt_stage2_32k" / "val_ja.uint16.bin",
        "val_en_8k": h100_dir / "ckpt_stage2_32k" / "val_en.uint16.bin",
        "val_code_tool_8k": h100_dir / "ckpt_stage2_32k" / "val_code_tool.uint16.bin",
    }

    print("[2B PostTrain V2.1] Verifying H100 base checkpoint immutability & tokenizer parity...", flush=True)
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))
    tok_parity = _verify_tokenizer_parity(h100_tok_path, colab_tok_path, h100_dir)
    tok = Tokenizer.from_file(str(h100_tok_path))

    v2_results = None
    v2_res_path = v2_dir / "final_2b_evaluation_results.json"
    if v2_res_path.exists():
        v2_results = json.loads(v2_res_path.read_text(encoding="utf-8"))

    ja_batches = 4 if args.smoke else 32
    val8k_batches = 2 if args.smoke else 16
    lc_batches = 1 if args.smoke else 4
    needle_trials = 2 if args.smoke else 6
    sft_ctx = 1024 if args.smoke else int(args.sft_ctx)
    rlmf_steps = 2 if args.smoke else int(args.rlmf_steps)
    rlmf_p = 2 if args.smoke else 4
    opd_steps = 3 if args.smoke else int(args.opd_steps)
    rpo_steps = 2 if args.smoke else int(args.rpo_steps)
    rpo_tps = 3 if args.smoke else 6
    ee_steps = 3 if args.smoke else int(args.ee_steps)
    ee_lr = 0.16 if args.smoke else 0.18

    print("[2B PostTrain V2.1] Loading V2 tokenized corpus & constructing Tool-Boosting RLMF pools...", flush=True)
    episodes_all = load_v2_tokenized_episodes(v2_data_dir / "tokenized_sft_v2.pt")
    if args.smoke:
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
    eval_math_suite_tasks = eval_math_64[:6] if args.smoke else eval_math_64

    rl_mcp_tasks = build_train_tasks(
        num_triplets=(16 if args.smoke else 600),
        seed=20261221,
        hammer_prob=0.50,
        include_oracle=False,
        diverse_v2=True,
    )
    cf_calc_tasks = build_counterfactual_calc_math_tasks(
        num_tasks=(8 if args.smoke else 120),
        seed=20261225,
        hammer_prob=0.35,
    )
    tech_all = build_instant_tech_explain_tasks(
        clean_ja_jsonl,
        max_tasks=(16 if args.smoke else 220),
        seed=20261226,
    )
    # Disjoint train/holdout split for RPO technical explanation verification
    tech_train_tasks = tech_all[: (12 if args.smoke else 180)]
    tech_holdout_tasks = tech_all[(12 if args.smoke else 180) :]

    rlmf_task_pool = list(rl_mcp_tasks) + list(cf_calc_tasks) + list(tech_train_tasks)

    train_val_tasks = build_train_tasks(num_triplets=8, seed=7771211, hammer_prob=0.0, include_oracle=False, diverse_v2=False)
    ood_eval_tasks = build_ood_eval_tasks(seed=9991211)

    stage_peak_vram: dict[str, float] = {}
    holdout_table: list[dict[str, Any]] = []
    long_context_32k: dict[str, Any] = {}
    mcp_progression: list[dict[str, Any]] = []
    math_cot_comparison: dict[str, Any] = {}

    # Seed reference baselines directly from saved V2 baselines (or measure cleanly in smoke mode)
    if v2_results and not args.smoke:
        for lbl in ("Stage-1 (4k) Base", "Stage-2 (32k) Base", "Post-1 SFT", "Post-2 RLVR"):
            r_h = next((x for x in v2_results.get("holdout_table", []) if x.get("label") == lbl), None)
            if r_h:
                holdout_table.append(r_h)
        for lc_lbl in ("Stage-1 (4k) Base", "Stage-2 (32k) Base"):
            if lc_lbl in v2_results.get("long_context_32k", {}):
                long_context_32k[lc_lbl] = v2_results["long_context_32k"][lc_lbl]
        for mp_lbl in ("Stage-2 (32k) Base (@ R=2)", "Stage-2 (32k) Base (@ R=3)", "Post-2 RLVR (@ R=2)", "Post-2 RLVR (@ R=3)"):
            r_m = next((x for x in v2_results.get("mcp_progression", []) if x.get("label") == mp_lbl), None)
            if r_m:
                mcp_progression.append(r_m)
        if "Stage-2 (32k) Base (@ R=2)" in v2_results.get("math_cot_comparison", {}):
            math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = v2_results["math_cot_comparison"]["Stage-2 (32k) Base (@ R=2)"]
        if "PostTrain v2 Post-2 RLVR (@ R=2)" in v2_results.get("math_cot_comparison", {}):
            math_cot_comparison["Post-2 RLVR (@ R=2)"] = v2_results["math_cot_comparison"]["PostTrain v2 Post-2 RLVR (@ R=2)"]

    # Load frozen Stage-2 Base state_dict on CPU (base anchor & T_0 sharing)
    print("[2B PostTrain V2.1] Loading Stage-2 Base CPU reference & ckpt_post2_rlvr.pt onto CUDA...", flush=True)
    ck_s2_base = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)
    ckpt_stage2_base_sd = ck_s2_base["model"]
    if "token_embedding.weight" in ckpt_stage2_base_sd and "lm_head.weight" in ckpt_stage2_base_sd:
        # Ensure clean CPU bf16/fp32 tensors matching _load_2b_checkpoint
        pass
    del ck_s2_base
    gc.collect()

    ck_p1 = torch.load(p1_ckpt_path, map_location="cpu", weights_only=False)
    ckpt_sft_sd = _share_engram_ptrs_with_base(ck_p1["model"], ckpt_stage2_base_sd)
    del ck_p1
    gc.collect()

    model = _load_2b_checkpoint(p2_ckpt_path, args.device, offload_engram=True, trainable=True, checkpoint_loops=True)
    ckpt_rlvr_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
    eval_engine: FastRolloutEngine | None = FastRolloutEngine(model, device=args.device, max_seq_len=1536)

    if args.smoke:
        s2_hold = _eval_holdouts_all_loops(model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches)
        holdout_table.append({"label": "Stage-2 (32k) Base", "holdouts": s2_hold})
        holdout_table.append({"label": "Post-2 RLVR", "holdouts": s2_hold})
        long_context_32k["Stage-2 (32k) Base"] = _eval_32k_long_context(
            model, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=False
        )
        for rl_l in (2, 3):
            tr_rl = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=rl_l, device=args.device, engine=eval_engine)
            od_rl = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=rl_l, device=args.device, engine=eval_engine)
            mcp_progression.append(
                {
                    "label": f"Post-2 RLVR (@ R={rl_l})",
                    "train_val_mcp": {k: v for k, v in tr_rl.items() if k != "transcripts"},
                    "ood_eval_mcp": {k: v for k, v in od_rl.items() if k != "transcripts"},
                }
            )
        math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
        )
        math_cot_comparison["Post-2 RLVR (@ R=2)"] = math_cot_comparison["Stage-2 (32k) Base (@ R=2)"]

    # =========================================================================
    # Stage 3: Tool-Boosting Metacognitive RLMF (`R=2` & `R=3`)
    # =========================================================================
    print(f"[2B PostTrain V2.1] Stage 3: Tool-Boosting Metacognitive RLMF ({rlmf_steps} steps @ R=2 & R=3, kl=0.03)...", flush=True)
    eval_engine.clear_sessions()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    s3_rlmf = run_rlmf_training(
        model,
        tok,
        rlmf_task_pool,
        steps=rlmf_steps,
        prompts_per_step=rlmf_p,
        group_size=4,
        lr=1.2e-5,
        kl_beta=0.03,
        micro_batch_size=1,
        rollout_engine=eval_engine,
        penalize_think_in_r1=True,
        reward_mode="metacognitive",
        loop_schedule=(2, 3),
        enable_rshd_recovery=True,
        progress_every=(1 if args.smoke else 8),
        device=args.device,
        seed=20261230,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage3_rlmf_v2_1_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    ckpt_rlmf_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
    p3_ckpt_path = out_dir / "ckpt_post3_rlmf.pt"
    s3_ckpt_info = _save_mixed_bf16_checkpoint(
        model,
        p3_ckpt_path,
        step=3,
        stage="post3_rlmf_v2_1",
        parent_checkpoint=str(p2_ckpt_path),
        base_shared_engram=ckpt_stage2_base_sd,
        verify_reload_strict=False,
        extra={"train_metrics": {k: v for k, v in s3_rlmf.items() if k != "telemetry"}},
    )

    for r_l in (2, 3):
        tr_3 = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, device=args.device, engine=eval_engine)
        od_3 = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, device=args.device, engine=eval_engine)
        mcp_progression.append(
            {
                "label": f"Post-3 RLMF (@ R={r_l})",
                "train_val_mcp": {k: v for k, v in tr_3.items() if k != "transcripts"},
                "ood_eval_mcp": {k: v for k, v in od_3.items() if k != "transcripts"},
            }
        )
    math_cot_comparison["Post-3 RLMF (@ R=2)"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
    )
    print(
        json.dumps(
            {
                "stage3_done": {k: v for k, v in s3_rlmf.items() if k != "telemetry"},
                "post3_r2_ood": mcp_progression[-2]["ood_eval_mcp"]["overall_pass_rate_pct"],
                "post3_r3_ood": mcp_progression[-1]["ood_eval_mcp"]["overall_pass_rate_pct"],
                "vram_gib": stage_peak_vram.get("stage3_rlmf_v2_1_gib"),
            }
        ),
        flush=True,
    )

    # =========================================================================
    # Stage 4: TIES [0.12, 0.48, 0.40] + Balanced-Gear 3-Teacher Open-MOPD + 8k Anchor
    # =========================================================================
    print(f"[2B PostTrain V2.1] Stage 4: TIES [0.12, 0.48, 0.40] + Balanced-Gear Open-MOPD ({opd_steps} steps @ ctx={sft_ctx})...", flush=True)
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
        weights=[0.12, 0.48, 0.40],
        density=0.60,
        scale=1.0,
    )
    load_state_dict_cpu(model, merged_sd, device=args.device)
    del merged_sd, ckpt_sft_sd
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
        long_ctx_every=(2 if args.smoke else 12),
        long_ctx_weight=0.35,
        rebalance_ja_gears=True,
        include_exec_in_rlmf_teacher=True,
        progress_every=(1 if args.smoke else 35),
        device=args.device,
        seed=20261231,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage4_open_mopd_v2_1_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del ckpt_rlvr_sd, ckpt_rlmf_sd
    gc.collect()

    s4_ckpt_path = out_dir / "ckpt_post4_consolidated_final.pt"
    s4_ckpt_info = _save_mixed_bf16_checkpoint(
        model,
        s4_ckpt_path,
        step=4,
        stage="post4_consolidated_final_v2_1",
        parent_checkpoint=str(p3_ckpt_path),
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
    math_cot_comparison["Post-4 Consolidated (@ R=2)"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, active_loops=2, device=args.device, engine=eval_engine
    )
    math_cot_comparison["Post-4 Consolidated (@ R=3)"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, active_loops=3, device=args.device, engine=eval_engine
    )

    # Stage 4c: T-Lens
    print("[2B PostTrain V2.1] Stage 4c: Fitting T-Lens Probe (N>=500) -> t_lens_probe.pt...", flush=True)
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
    # Stage 5a: Diversified Technical-Prose RPOGearRouterProbe
    # =========================================================================
    print(f"[2B PostTrain V2.1] Stage 5a: Diversified Technical-Prose RPO Sidecar ({rpo_steps} steps)...", flush=True)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    no_sys_easy_samples = [
        ("日本の首都はどこですか？一文で簡潔に答えてください。", ["東京"]),
        ("水の化学式を一言で教えてください。", ["H2O"]),
        ("15 × 8 の計算結果を簡潔に答えてください。", ["120"]),
        ("太陽系で最も大きい惑星の名前を簡潔に答えてください。", ["木星"]),
        ("光が1年間に進む距離を表す単位を何と言いますか？", ["光年"]),
        ("256 ÷ 16 の値を一言で答えてください。", ["16"]),
        ("地球の大気中で最も割合が高い気体は何ですか？", ["窒素"]),
        ("1時間は何秒ですか？数値で簡潔に答えてください。", ["3600"]),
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
            missing_param_hints=[],
            difficulty_gear=1,
            oracle_turns=[],
        )
        for i, (u_s, kws) in enumerate(no_sys_easy_samples)
    ]
    # Diversify Easy pool with real multi-clause Japanese technical explanations alongside trivia & PROVE direct_qa
    rpo_train_pool = list(rl_mcp_tasks) + list(cf_calc_tasks) + rpo_instant_tasks * 10 + tech_train_tasks * 2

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
        progress_every=(1 if args.smoke else 16),
        rollout_engine=eval_engine,
        device=args.device,
        seed=20270101,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage5a_rpo_v2_1_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    rpo_router = s5a_rpo.get("router")
    ood_easy = [t for t in ood_eval_tasks if t.category == "direct_qa"]
    ood_hard = [t for t in ood_eval_tasks if t.category in {"executable_2turn", "underspecified"}] + list(eval_math_suite_tasks[:4])
    s5a_rpo["ood_gear_routing"] = evaluate_rpo_gear_routing(model, tok, ood_easy, ood_hard, rpo_router=rpo_router, device=args.device)
    tech_holdout_routing = evaluate_rpo_gear_routing(
        model, tok, tech_holdout_tasks[:16], ood_hard, rpo_router=rpo_router, device=args.device
    )

    torch.save(
        {
            "format": "diffloop_rpo_gear_router_probe_v2",
            "hidden_dim": int(model.config.dim),
            "hidden_mid": 64,
            "state_dict": s5a_rpo["router_state_dict"],
            "cost_penalty": 0.055,
            "gear_routing_train": s5a_rpo["gear_routing"],
            "gear_routing_ood": s5a_rpo["ood_gear_routing"],
            "tech_explain_holdout_routing": tech_holdout_routing,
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
    math_cot_comparison["Post-5 RPO Dynamic"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, device=args.device, engine=eval_engine
    )

    qual_transcripts = _run_qualitative_transcripts_v2_1(model, eval_engine, tok, ood_eval_tasks, rpo_router, args.device)

    # =========================================================================
    # Stage 5b: 2-Layer EngramEdit V2 (40 Unseen Specs, Protected MCP Headers)
    # =========================================================================
    print(f"[2B PostTrain V2.1] Stage 5b: 2-Layer EngramEdit V2 (40 specs, {ee_steps} steps)...", flush=True)
    eval_engine.clear_sessions()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    engrams = find_engram_modules(model)
    facts_v2 = build_synthetic_engram_edit_dataset_v2()
    bg_pretrain = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")[: (16_384 if args.smoke else 350_000)].astype(np.int64)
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
        stage_peak_vram["stage5b_engram_edit_v2_1_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del eval_engine, model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # =========================================================================
    # Stage 6: Final Inference Speed Check & H100 Immutability Audit
    # =========================================================================
    print("[2B PostTrain V2.1] Stage 6: Inference Benchmark & H100 Immutability Audit...", flush=True)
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
        "base_stage2_ckpt": str(stage2_ckpt),
        "parent_post2_rlvr_ckpt": str(p2_ckpt_path),
        "tokenizer_parity": tok_parity,
        "h100_base_integrity_pre": integrity_pre,
        "h100_base_integrity_post": integrity_post,
        "total_wall_sec": round(time.time() - t_all, 2),
        "stage_peak_vram_gib": stage_peak_vram,
        "saved_checkpoints": {
            "ckpt_post3_rlmf": s3_ckpt_info,
            "ckpt_post4_consolidated_final": s4_ckpt_info,
        },
        "holdout_table": holdout_table,
        "long_context_32k": long_context_32k,
        "mcp_progression": mcp_progression,
        "math_cot_comparison": math_cot_comparison,
        "stage3_rlmf": {k: v for k, v in s3_rlmf.items() if k != "telemetry"},
        "stage4_open_mopd": {k: v for k, v in s4_opd.items() if k != "telemetry"},
        "stage4c_t_lens_ood": tl_summary,
        "stage5a_rpo": s5a_clean,
        "tech_explain_holdout_routing": tech_holdout_routing,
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
    _write_eval_report_md_v2_1(results, v2_results, out_md)
    (out_dir / "README.md").write_text(
        f"# DiffLoopLM v2-MoE (`1.970B`) — V2.1 Tool-Boosting RLMF (`{out_dir.name}`)\n\n"
        f"- **`ckpt_post3_rlmf.pt`**: Tool-Boosting Metacognitive `RLMF` (`R=2` & `R=3`) checkpoint starting from `diffloop_2b_posttrain_v2/ckpt_post2_rlvr.pt`.\n"
        f"- **`ckpt_post4_consolidated_final.pt`**: `TIES [0.12, 0.48, 0.40]` + Balanced-Gear 3-Teacher `Open-MOPD` + `8k` anchor consolidated weights.\n"
        f"- **`t_lens_probe.pt` / `rpo_gear_policy.pt` / `engram_edit_overlay.pt`**: Calibrated sidecars.\n\n"
        f"See [`final_2b_evaluation_report.md`](./final_2b_evaluation_report.md).\n",
        encoding="utf-8",
    )
    print(f"[2B PostTrain V2.1] COMPLETE in {results['total_wall_sec']}s! Report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
