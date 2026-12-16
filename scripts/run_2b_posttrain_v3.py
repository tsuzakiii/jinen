from __future__ import annotations

import argparse
from copy import deepcopy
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
    IM_END_ID,
    MCPTask,
    PAD_ID,
    TOOL_SPEC_BY_NAME,
    append_tool_observation_tokens,
    apply_hammer_mask,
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
    FinalLoopASEBuffer,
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
    run_rlmf_training,
    run_rpo_gear_training,
    run_true_on_policy_mopd,
)
from run_2b_posttrain_v2_1 import _share_engram_ptrs_with_base  # noqa: E402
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


def _load_calc_word_prob_eval_tasks(jsonl_path: Path, seed: int = 20269888) -> list[MCPTask]:
    rng = random.Random(seed)
    st_base = default_world_state(seed=777)
    tasks: list[MCPTask] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        schemas = [
            TOOL_SPEC_BY_NAME["math_eval_expr"].to_schema_dict("ja"),
            TOOL_SPEC_BY_NAME["math_unit_convert"].to_schema_dict("ja"),
            TOOL_SPEC_BY_NAME["note_search"].to_schema_dict("ja"),
        ]
        exp_calls = [{"name": "math_eval_expr", "arguments": {"expression": str(r["expression"])}}]
        a2r_t: dict[str, str] = {}
        a2r_a: dict[str, dict[str, str]] = {}
        if bool(r.get("use_hammer", False)):
            schemas, exp_calls, a2r_t, a2r_a = apply_hammer_mask(schemas, exp_calls, rng)
        rng.shuffle(schemas)
        gold_v = float(r["gold_answer"])
        gold_kw = str(int(round(gold_v))) if abs(gold_v - round(gold_v)) < 1e-6 else str(gold_v)
        tasks.append(
            MCPTask(
                task_id=str(r["task_id"]),
                split="ood_eval",
                category="executable_1turn",
                subkind="counterfactual_calc_word_prob",
                lang="ja",
                domain_server="calc_math",
                triplet_group=str(r["task_id"]),
                user_prompt=str(r["user_prompt"]),
                system_prompt=format_mcp_system_prompt(schemas, lang="ja"),
                schemas=schemas,
                initial_state=deepcopy(st_base),
                expected_calls=exp_calls,
                expected_answer_keywords=[gold_kw],
                missing_param_hints=[],
                alias_to_real_tool=a2r_t,
                alias_to_real_args=a2r_a,
                difficulty_gear=3,
                oracle_turns=[],
            )
        )
    return tasks


def _load_opd_ja_prompts(jsonl_path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        u = str(r.get("user_prompt", "")).strip()
        if u:
            out.append((str(r.get("system_prompt", "")).strip(), u))
    return out


@torch.no_grad()
def _generate_greedy_turn_v3(
    engine: FastRolloutEngine,
    prompt_ids: list[int],
    *,
    active_loops: int,
    tok: Tokenizer,
    max_new_tokens: int = 220,
) -> list[int]:
    return engine.generate_grouped_turn1(
        [prompt_ids],
        group_size=1,
        active_loops=active_loops,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        restrict_step0_to_gears=False,
        mask_gears_after_step0=True,
        mask_gears_all_steps=True,
        tok=tok,
    )[0]


def _run_qualitative_transcripts_v3(
    model: DiffLoopLM,
    engine: FastRolloutEngine,
    tok: Tokenizer,
    ood_eval_tasks: Sequence[MCPTask],
    rpo_router: RPOGearRouterProbe | None,
    device: str,
    *,
    enforce_tool_think_r2_guard: bool = False,
) -> list[dict[str, Any]]:
    """
    Token-free qualitative suite (`0` `<|thought_r*|>` tokens emitted!) across all 5 prompts:
      - `a_japanese_instant_technical` (`RPO` dynamic + explicit `@ R=3` check)
      - `b_multistep_think_reasoning`
      - `b_with_calc_tool` (same retail problem with calculator schema attached)
      - `c_unseen_ood_mcp_live` (`ood_ent_math1`)
      - `c2_unseen_ood_gpu_cluster` (`ood_gpu_a_exec2`)
    """
    transcripts: list[dict[str, Any]] = []

    p_a_txt = "日本の自動車自動運転技術において、LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2文で簡潔に説明してください。"
    p_a_ids = encode_chat_prompt(tok, "", p_a_txt)
    g_a = predict_root_gear(
        model,
        p_a_ids,
        rpo_router=rpo_router,
        enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
        user_prompt=p_a_txt,
        tok=tok,
        device=device,
    )
    gen_a = _generate_greedy_turn_v3(engine, p_a_ids, active_loops=g_a, tok=tok, max_new_tokens=160)
    txt_a = tok.decode([t for t in strip_forbidden_eos(gen_a) if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)], skip_special_tokens=False)
    gen_a_r3 = _generate_greedy_turn_v3(engine, p_a_ids, active_loops=3, tok=tok, max_new_tokens=160)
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

    p_b_txt = "定価 12,800 円の精密モジュールを 4 個購入すると 15% のまとめ買い割引が適用され、さらに送料 850 円（税抜）と全体の 10% の消費税が加算されます。<think>で途中計算を整理したうえで最終請求額（整数円）を答えてください。"
    p_b_ids = encode_chat_prompt(tok, "", p_b_txt)
    g_b = predict_root_gear(
        model,
        p_b_ids,
        rpo_router=rpo_router,
        enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
        user_prompt=p_b_txt,
        tok=tok,
        device=device,
    )
    eff_b = max(2, g_b)
    gen_b = _generate_greedy_turn_v3(engine, p_b_ids, active_loops=eff_b, tok=tok, max_new_tokens=240)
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
        difficulty_gear=3,
        oracle_turns=[],
    )

    def _exec_live(cand: MCPTask, kind_tag: str) -> dict[str, Any]:
        env_c = cand.make_env()
        hist_c = encode_chat_prompt(tok, cand.system_prompt, cand.user_prompt)
        g_c = predict_root_gear(
            model,
            hist_c,
            rpo_router=rpo_router,
            enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
            system_prompt=cand.system_prompt,
            user_prompt=cand.user_prompt,
            schemas=cand.schemas,
            tok=tok,
            device=device,
        )
        turns_c = []
        turn_texts_c: list[str] = []
        for t_i in range(3):
            raw_g = _generate_greedy_turn_v3(engine, hist_c, active_loops=g_c, tok=tok, max_new_tokens=160)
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
        rb_c = score_episode(cand, turns=turns_c, env=env_c, full_token_ids=hist_c, forbid_gear_tokens=True)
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


def _write_readme_md_v3(out_dir: Path, results: dict[str, Any]) -> None:
    lines = [
        f"# DiffLoopLM v2-MoE (`1.970B`) — Post-Training V3 (`{out_dir.name}`)",
        "",
        "## V3 Architecture Highlights",
        "- **Token-Free Depth Routing**: `<|thought_r1..3|>` text tokens abolished (`0` prefix tokens); `active_loops in {1,2,3}` controlled purely by `RPOGearRouterProbe`.",
        "- **Parallel Self-GRPO Specialists**: `ckpt_v3_spec_tool.pt` (Tool/Metacognitive 2:1:1 + `ASE` + `Clip-Cov`) and `ckpt_v3_spec_cot.pt` (Verified Math CoT + `ASE` + `Clip-Cov`) branched independently from `ckpt_v3_sft.pt`.",
        "- **True On-Policy Multi-Teacher OPD**: Student starts from `ckpt_v3_sft.pt` (NOT TIES), generates multi-turn rollouts across 2 refresh rounds, and optimizes Reverse-KL + Top-64 Teacher KL (`0` CE dilution on Specialists) + Two-Level `D-LoopOPD (3->2->1)` + `8k` Base Passkey anchor.",
        "- **Live `T-Lens` Pre-Call Gate & Rare-Entity 2-Layer `EngramEdit`**: Leave-One-Server-Out calibrated `<tool_call>` gate (`t_lens_probe.pt`) + rare-content-token-anchored sparse Host-RAM overlay (`engram_edit_overlay.pt`, `0.00 MiB` VRAM).",
        "",
        "## Saved Artifacts",
        "- `ckpt_post4_consolidated_final.pt` (`mixed_bf16`, primary consolidated weights)",
        "- `ckpt_v3_sft.pt`, `ckpt_v3_spec_tool.pt`, `ckpt_v3_spec_cot.pt`",
        "- `rpo_gear_policy.pt`, `t_lens_probe.pt`, `engram_edit_overlay.pt`",
        "",
        f"See [`final_2b_evaluation_report.md`](./final_2b_evaluation_report.md) (total wall-clock: `{results.get('total_wall_sec', 0.0):.1f}s`).",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_eval_report_md_v3(
    results: dict[str, Any],
    v1_results: dict[str, Any] | None,
    v2_results: dict[str, Any] | None,
    v21_results: dict[str, Any] | None,
    out_md: Path,
) -> None:
    lines: list[str] = []
    lines.append(f"# DiffLoopLM v2-MoE (`1.970B`) — Post-Training V3 Evaluation Report (`{results['run_name']}`)")
    lines.append("")
    lines.append(f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/3600.0:.2f} hr)`")
    lines.append(f"- **Base Checkpoint (Read-Only)**: `{results['base_stage2_ckpt']}`")
    lines.append(f"- **Tokenizer SHA256 Parity**: `{results['tokenizer_parity']['sha256']}`")
    lines.append(f"- **H100 Base Immutability (`IsReadOnly` & SHA256)**: `{all(v['is_readonly'] and v['verified'] for v in results['h100_base_integrity_post'].values())}`")
    ds = results.get("dataset_summary", {})
    if ds:
        lines.append(
            f"- **V3 Corpus (`0` gear tokens)**: `{ds.get('total_sft_episodes', 0):,}` SFT episodes (`{ds.get('total_supervised_tokens', 0):,}` sup toks) "
            f"| `calc_deleg={ds.get('sources', {}).get('calc_delegation_word_prob', 0)}` | `ood_leaks={ds.get('ood_tool_name_leaks', 0)}` | `fox_violations={ds.get('fox_violations', 0)}`"
        )
    lines.append("")

    def _hj(res_d: dict[str, Any] | None, sub: str) -> float | None:
        if not res_d:
            return None
        row = next((x for x in res_d.get("holdout_table", []) if sub in x.get("label", "")), None)
        return float(row["holdouts"]["holdout_ja"]["r2"]["bpb_manifest_bpt"]) if row else None

    def _v8(res_d: dict[str, Any] | None, sub: str, k: str) -> float | None:
        if not res_d:
            return None
        row = next((x for x in res_d.get("holdout_table", []) if sub in x.get("label", "")), None)
        return float(row["holdouts"]["val_8k"][k]["r2"]["nll"]) if row else None

    def _p32(res_d: dict[str, Any] | None, lbl: str) -> float | None:
        if not res_d:
            return None
        return res_d.get("long_context_32k", {}).get(lbl, {}).get("passkey_retrieval", {}).get("32768", {}).get("token_top1_acc_pct")

    def _mcp_s(res_d: dict[str, Any] | None, exact_lbl: str) -> str:
        if not res_d:
            return "N/A"
        row = next((x for x in res_d.get("mcp_progression", []) if x.get("label") == exact_lbl), None)
        if not row:
            return "N/A"
        tr_p = row["train_val_mcp"]["overall_pass_rate_pct"]
        od_m = row["ood_eval_mcp"]
        return f"{tr_p:.1f}% / **{od_m['overall_pass_rate_pct']:.1f}%** (Ex {od_m['executable_pass_pct']:.1f}%, Un {od_m['underspec_safe_pct']:.1f}%, Dir {od_m['direct_qa_pass_pct']:.1f}%)"

    def _fval(x: float | None, fmt: str = ".5f", suffix: str = "") -> str:
        return f"{format(x, fmt)}{suffix}" if x is not None else "N/A"

    lines.append("## 0. 5-Way Comparison: `Stage-2 Base` vs `V1` vs `V2` vs `V2.1` vs `V3`")
    lines.append("")
    lines.append("| Metric | `Stage-2 Base` | `V1` | `V2` | `V2.1` | `V3 (Token-Free + Spec-OPD)` |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| **`holdout_ja` BPB (`@ R=2`)** | {_fval(_hj(results, 'Stage-2'))} | {_fval(_hj(v1_results, 'Post-4'))} | {_fval(_hj(v2_results, 'Post-4'))} | {_fval(_hj(v21_results, 'Post-4'))} | **{_fval(_hj(results, 'Post-4'))}** |")
    lines.append(f"| **`val_ja_8k` Loss (`@ R=2`)** | {_fval(_v8(results, 'Stage-2', 'val_ja_8k'))} | {_fval(_v8(v1_results, 'Post-4', 'val_ja_8k'))} | {_fval(_v8(v2_results, 'Post-4', 'val_ja_8k'))} | {_fval(_v8(v21_results, 'Post-4', 'val_ja_8k'))} | **{_fval(_v8(results, 'Post-4', 'val_ja_8k'))}** |")
    lines.append(f"| **`val_code_tool_8k` Loss (`@ R=2`)** | {_fval(_v8(results, 'Stage-2', 'val_code_tool_8k'))} | {_fval(_v8(v1_results, 'Post-4', 'val_code_tool_8k'))} | {_fval(_v8(v2_results, 'Post-4', 'val_code_tool_8k'))} | {_fval(_v8(v21_results, 'Post-4', 'val_code_tool_8k'))} | **{_fval(_v8(results, 'Post-4', 'val_code_tool_8k'))}** |")
    lines.append(f"| **`32k` Passkey Top-1 (`@ R=2`)** | {_fval(_p32(results, 'Stage-2 (32k) Base'), '.1f', '%')} | {_fval(_p32(v1_results, 'Post-4 Consolidated Final'), '.1f', '%')} | {_fval(_p32(v2_results, 'Post-4 Consolidated Final'), '.1f', '%')} | {_fval(_p32(v21_results, 'Post-4 Consolidated Final'), '.1f', '%')} | **{_fval(_p32(results, 'Post-4 Consolidated Final'), '.1f', '%')}** |")
    lines.append(f"| **Consolidated MCP `@ R=2`** | {_mcp_s(results, 'Stage-2 (32k) Base (@ R=2)')} | {_mcp_s(v1_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(v2_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(v21_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(results, 'Post-4 Consolidated (@ R=2)')} |")
    lines.append(f"| **Consolidated MCP `@ R=3`** | {_mcp_s(results, 'Stage-2 (32k) Base (@ R=3)')} | {_mcp_s(v1_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(v2_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(v21_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(results, 'Post-4 Consolidated (@ R=3)')} |")
    lines.append(f"| **`RPO` Dynamic MCP (Ungated)** | N/A | {_mcp_s(v1_results, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(v2_results, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(v21_results, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(results, 'Post-5 RPO Dynamic Gear (Ungated)')} |")
    lines.append(f"| **`RPO + T-Lens Gated` MCP** | N/A | N/A | N/A | N/A | {_mcp_s(results, 'Post-5 RPO + T-Lens Gated')} |")

    m_comp = results.get("math_cot_comparison", {})
    lines.append(
        f"| **Math CoT `64`-Prob (`@ R=2 / R=3`)** | {_fval(m_comp.get('Stage-2 (32k) Base (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} | "
        f"{_fval(m_comp.get('PostTrain v1 Post-4 (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} | "
        f"{_fval(v2_results.get('math_cot_comparison', {}).get('PostTrain v2 Post-4 (@ R=2)', {}).get('overall_acc_pct') if v2_results else None, '.1f', '%')} | "
        f"{_fval(v21_results.get('math_cot_comparison', {}).get('Post-4 Consolidated (@ R=2)', {}).get('overall_acc_pct') if v21_results else None, '.1f', '%')} | "
        f"**{_fval(m_comp.get('Post-4 Consolidated (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} / {_fval(m_comp.get('Post-4 Consolidated (@ R=3)', {}).get('overall_acc_pct'), '.1f', '%')}** |"
    )

    cw = results.get("calc_word_prob_16_eval", {})
    lines.append(
        f"| **Calc-Tool Word-Prob `16` (`@ R=2 / R=3`)** | {_fval(cw.get('Stage-2 Base (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} | N/A | N/A | "
        f"{_fval(cw.get('V2.1 Post-4 (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} | "
        f"**{_fval(cw.get('V3 Post-4 (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} / {_fval(cw.get('V3 Post-4 (@ R=3)', {}).get('overall_pass_rate_pct'), '.1f', '%')}** |"
    )

    v3_tl = results.get("stage4c_t_lens_ood", {})
    v3_ee = results.get("stage5b_engram_edit", {})
    v3_rpo = results.get("stage5a_rpo", {})
    od_gr = v3_rpo.get("ood_gear_routing", {})
    lines.append(
        f"| **`RPO` OOD Gear (`Easy vs Tech vs Hard`)** | N/A | N/A | N/A | N/A | "
        f"**{od_gr.get('easy_direct', {}).get('mean_gear', 0):.2f} vs {results.get('tech_explain_holdout_routing', {}).get('easy_direct', {}).get('mean_gear', 0):.2f} vs {od_gr.get('hard_multistep', {}).get('mean_gear', 0):.2f}** |"
    )
    lines.append(
        f"| **`T-Lens` (`A / U+A AUROC`, Block@Calib)** | N/A | N/A | N/A | N/A | "
        f"**{v3_tl.get('a_space_only_auroc', 0):.4f} / {v3_tl.get('u_plus_a_space_auroc', 0):.4f}** (`{v3_tl.get('ood_false_call_block_at_calib_thresh_pct', 0):.1f}%` @ recall `{v3_tl.get('ood_recall_at_calib_thresh_pct', 0):.1f}%`) |"
    )
    lines.append(
        f"| **`EngramEdit` (`40` Specs Recall / OOD)** | N/A | N/A | N/A | N/A | "
        f"**{v3_ee['eval']['heldout_gen_recall_pct']:.1f}%** (`{v3_ee['pre_edit_ood_mcp_pass_pct']:.1f}% -> {v3_ee['active_ood_mcp_pass_pct']:.1f}%`) |"
    )
    lines.append("")

    lines.append("## 1. RTX 4090 Peak VRAM Telemetry & Stage Metrics")
    lines.append("")
    for k, v in results.get("stage_peak_vram_gib", {}).items():
        lines.append(f"- `{k}`: **`{v:.3f} GiB`**")
    lines.append(f"- `Specialist A ASE Stats`: `{json.dumps(results['stage2a_spec_tool'].get('ase_stats', {}))}` | `clip_cov_frac={results['stage2a_spec_tool'].get('clip_cov_frac')}`")
    lines.append(f"- `Specialist B ASE Stats`: `{json.dumps(results['stage2b_spec_cot'].get('ase_stats', {}))}` | `clip_cov_frac={results['stage2b_spec_cot'].get('clip_cov_frac')}`")
    lines.append(f"- `True On-Policy OPD`: `{json.dumps({k: v for k, v in results['stage3_true_opd'].items() if k != 'telemetry'})}`")
    lines.append("")

    lines.append("## 2. Stage-by-Stage MCP Progression (`Train-Val` & `Unseen OOD`)")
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

    lines.append("## 3. `64`-Problem Math CoT & `16`-Problem Calculator Word-Problem Comparison")
    lines.append("")
    lines.append("| Model / Stage | Math CoT Overall (%) | `gsm8k_ja_test` (%) | `gsm8k_en_test` (%) | `unseen_prog_ja` (%) | Hygiene OK (%) | Gear |")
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
    lines.append("### `16`-Problem Held-Out Word-Problem Calculator Delegation (`eval_calc_word_prob_16.jsonl`)")
    for lbl, cwr in cw.items():
        lines.append(f"- **{lbl}**: Pass = **`{cwr['overall_pass_rate_pct']:.1f}%`**, Tool Name Acc = `{cwr['tool_name_acc_pct']:.1f}%`, Arg Exact = `{cwr['arg_exact_acc_pct']:.1f}%`, Mean Gear = `{cwr['mean_gear_used']:.2f}`")
    lines.append("")

    lines.append("## 4. Holdout BPB & `32k` Long-Context Scaling")
    lines.append("")
    for row in results["holdout_table"]:
        hj = row["holdouts"]["holdout_ja"]
        v8 = row["holdouts"]["val_8k"]
        lines.append(
            f"- **{row['label']}**: `holdout_ja` R1/R2/R3 = `{hj['r1']['bpb_manifest_bpt']:.5f} / {hj['r2']['bpb_manifest_bpt']:.5f} / {hj['r3']['bpb_manifest_bpt']:.5f}` | "
            f"`val_ja_8k` R2 = `{v8['val_ja_8k']['r2']['nll']:.5f}` | `val_code_tool_8k` R2 = `{v8['val_code_tool_8k']['r2']['nll']:.5f}`"
        )
    for lbl, lc in results["long_context_32k"].items():
        nd = lc["passkey_retrieval"]
        nd_str = " / ".join(f"{nd[k]['token_top1_acc_pct']:.1f}%" for k in sorted(nd.keys(), key=int))
        lines.append(f"- **32k Passkey `{lbl}` (`4k/8k/16k/32k`)**: `{nd_str}`")
    lines.append("")

    lines.append("## 5. Side-by-Side Qualitative Transcripts (`v2.1` vs `v3`)")
    lines.append("")
    v21_q = {t["kind"]: t for t in (v21_results.get("qualitative_transcripts", []) if v21_results else [])}
    for tr in results.get("qualitative_transcripts", []):
        lines.append(f"### `{tr['kind']}`")
        lines.append(f"- **User**: {tr['user_prompt']}")
        old_t = v21_q.get(tr["kind"])
        if old_t is not None:
            if "generated_text" in old_t:
                lines.append(f"- **`v2.1` Output (`{old_t.get('rpo_chosen_gear')}`)**: `{old_t['generated_text']}`")
            else:
                lines.append(
                    f"- **`v2.1` Result (`{old_t.get('rpo_chosen_gear')}`, pass=`{old_t.get('is_pass')}`, reason=`{old_t.get('failure_reason')}`)**: "
                    f"`{json.dumps(old_t.get('turns', []), ensure_ascii=False)}`"
                )
        lines.append(f"- **`v3` RPO Chosen Gear**: `{tr.get('rpo_chosen_gear', 'N/A')}`")
        if "generated_text" in tr:
            lines.append(f"- **`v3` Output**: `{tr['generated_text']}`")
            if "forced_r3_text" in tr:
                lines.append(f"- **`v3` Forced `@ R=3` Output**: `{tr['forced_r3_text']}`")
        else:
            lines.append(f"- **`v3` Task / Domain**: `{tr.get('task_id')}` (`{tr.get('domain_server')}`, pass=`{tr.get('is_pass')}`, reward=`{tr.get('reward')}`)")
            for idx_t, txt_t in enumerate(tr.get("turns", [])):
                lines.append(f"- **`v3` Turn {idx_t + 1} Assistant**: `{txt_t}`")
            lines.append(f"- **`v3` Executed MCP Calls**: `{json.dumps(tr.get('tool_calls', []), ensure_ascii=False)}`")
            if tr.get("failure_reason"):
                lines.append(f"- **`v3` Failure Reason**: `{tr['failure_reason']}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="DiffLoopLM v2-MoE (1.970B) Post-Training V3 (Token-Free Depth + Parallel Self-GRPO Specialists + True On-Policy OPD + Live T-Lens Gate)")
    p.add_argument("--h100-dir", default=str(ROOT / "runs" / "diffloop_2b_h100"))
    p.add_argument("--ja-data-dir", default=str(ROOT / "data" / "ja_showcase_1b"))
    p.add_argument("--v3-data-dir", default=str(ROOT / "data" / "posttrain_v3"))
    p.add_argument("--v1-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v1"))
    p.add_argument("--v2-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2"))
    p.add_argument("--v21-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2_1_rlmf"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v3"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume-from-sft", action="store_true")
    p.add_argument("--resume-from-specialists", action="store_true")
    p.add_argument("--skip-hash-check", action="store_true")
    p.add_argument("--sft-steps", type=int, default=900)
    p.add_argument("--ftpo-steps", type=int, default=80)
    p.add_argument("--sft-ctx", type=int, default=1536)
    p.add_argument("--spec-tool-steps", type=int, default=95)
    p.add_argument("--spec-cot-steps", type=int, default=65)
    p.add_argument("--opd-steps", type=int, default=160)
    p.add_argument("--rpo-steps", type=int, default=72)
    p.add_argument("--ee-steps", type=int, default=100)
    args = p.parse_args()

    t_all = time.time()
    h100_dir = Path(args.h100_dir)
    ja_data_dir = Path(args.ja_data_dir)
    v3_data_dir = Path(args.v3_data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1_ckpt = h100_dir / "ckpt_stage1_4k" / "model-final-step-00016231-mixed_bf16.pt"
    stage2_ckpt = h100_dir / "ckpt_stage2_32k" / "model-final-step-00002140-mixed_bf16.pt"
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

    print("[2B PostTrain V3] Verifying H100 base checkpoint immutability & tokenizer parity...", flush=True)
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))
    tok_parity = _verify_tokenizer_parity(h100_tok_path, colab_tok_path, h100_dir)
    tok = Tokenizer.from_file(str(h100_tok_path))

    def _load_opt_json(d: Path) -> dict[str, Any] | None:
        p_j = d / "final_2b_evaluation_results.json"
        return json.loads(p_j.read_text(encoding="utf-8")) if p_j.exists() else None

    v1_results = _load_opt_json(Path(args.v1_dir))
    v2_results = _load_opt_json(Path(args.v2_dir))
    v21_results = _load_opt_json(Path(args.v21_dir))

    # Budgets (`--smoke` vs V3 full production)
    ja_batches = 4 if args.smoke else 32
    val8k_batches = 2 if args.smoke else 16
    lc_batches = 1 if args.smoke else 4
    needle_trials = 2 if args.smoke else 6
    sft_steps = 4 if args.smoke else int(args.sft_steps)
    sft_ga = 1 if args.smoke else 4
    ftpo_steps = 2 if args.smoke else int(args.ftpo_steps)
    sft_ctx = 1024 if args.smoke else int(args.sft_ctx)
    spec_tool_steps = 4 if args.smoke else int(args.spec_tool_steps)
    spec_cot_steps = 4 if args.smoke else int(args.spec_cot_steps)
    opd_steps = 4 if args.smoke else int(args.opd_steps)
    rpo_steps = 2 if args.smoke else int(args.rpo_steps)
    ee_steps = 3 if args.smoke else int(args.ee_steps)
    ee_lr = 0.16 if args.smoke else 0.18

    print("[2B PostTrain V3] Loading V3 tokenized corpus & evaluation suites...", flush=True)
    episodes_all = load_v2_tokenized_episodes(v3_data_dir / "tokenized_sft_v3.pt")
    ds_summary = json.loads((v3_data_dir / "dataset_summary_v3.json").read_text(encoding="utf-8"))
    if args.smoke:
        by_dk: dict[str, list[Any]] = {}
        for ep in episodes_all:
            by_dk.setdefault(ep.domain_kind, []).append(ep)
        episodes = [ep for lst in by_dk.values() for ep in lst[:16]]
    else:
        episodes = episodes_all

    lc_npz = np.load(v3_data_dir / "long_ctx_8k_v3.npz")
    long_ctx_8k = (lc_npz["inps"], lc_npz["tgts"])
    rl_math_pool = load_v2_math_tasks(v3_data_dir / "rl_math_train_v3.jsonl")
    eval_math_64 = load_v2_math_tasks(v3_data_dir / "eval_math_cot_64.jsonl")
    eval_math_suite_tasks = eval_math_64[:6] if args.smoke else eval_math_64
    eval_calc_wp_16 = _load_calc_word_prob_eval_tasks(v3_data_dir / "eval_calc_word_prob_16.jsonl")
    eval_calc_wp_tasks = eval_calc_wp_16[:4] if args.smoke else eval_calc_wp_16
    opd_ja_prompts = _load_opd_ja_prompts(v3_data_dir / "ja_chat_prompts_opd_v3.jsonl")

    rl_mcp_tasks = build_train_tasks(
        num_triplets=(16 if args.smoke else 650),
        seed=20261321,
        hammer_prob=0.50,
        include_oracle=False,
        diverse_v2=True,
        use_gear_tokens=False,
    )
    cf_calc_tasks = build_counterfactual_calc_math_tasks(
        num_tasks=(8 if args.smoke else 160),
        seed=20261325,
        hammer_prob=0.45,
        use_gear_tokens=False,
    )
    tech_all = build_instant_tech_explain_tasks(
        clean_ja_jsonl,
        max_tasks=(16 if args.smoke else 240),
        seed=20261326,
    )
    tech_train_tasks = tech_all[: (12 if args.smoke else 192)]
    tech_holdout_tasks = tech_all[(12 if args.smoke else 192) :]
    spec_tool_pool = list(rl_mcp_tasks) + list(cf_calc_tasks) + list(tech_train_tasks)

    train_val_tasks = build_train_tasks(
        num_triplets=8, seed=7771211, hammer_prob=0.0, include_oracle=False, diverse_v2=False, use_gear_tokens=False
    )
    ood_eval_tasks = build_ood_eval_tasks(seed=9991211)

    stage_peak_vram: dict[str, float] = {}
    holdout_table: list[dict[str, Any]] = []
    long_context_32k: dict[str, Any] = {}
    mcp_progression: list[dict[str, Any]] = []
    math_cot_comparison: dict[str, Any] = {}
    calc_word_prob_eval: dict[str, Any] = {}

    # Seed reference Stage-1 / Stage-2 baselines cleanly from saved V2.1/V2 results when full run
    reused_base = False
    ref_prev = v21_results or v2_results
    if ref_prev and not args.smoke:
        for lbl in ("Stage-1 (4k) Base", "Stage-2 (32k) Base"):
            row = next((x for x in ref_prev.get("holdout_table", []) if lbl in x.get("label", "")), None)
            if row:
                holdout_table.append(row)
            if lbl in ref_prev.get("long_context_32k", {}):
                long_context_32k[lbl] = ref_prev["long_context_32k"][lbl]
        for mp_lbl in ("Stage-2 (32k) Base (@ R=2)", "Stage-2 (32k) Base (@ R=3)"):
            r_m = next((x for x in ref_prev.get("mcp_progression", []) if x.get("label") == mp_lbl), None)
            if r_m:
                mcp_progression.append(r_m)
        if "Stage-2 (32k) Base (@ R=2)" in ref_prev.get("math_cot_comparison", {}):
            math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = ref_prev["math_cot_comparison"]["Stage-2 (32k) Base (@ R=2)"]
        if v2_results and "PostTrain v1 Post-4 (@ R=2)" in v2_results.get("math_cot_comparison", {}):
            math_cot_comparison["PostTrain v1 Post-4 (@ R=2)"] = v2_results["math_cot_comparison"]["PostTrain v1 Post-4 (@ R=2)"]
        reused_base = len(holdout_table) >= 2 and "Stage-2 (32k) Base" in long_context_32k and len(mcp_progression) >= 2

    # Measure V2.1 Read-Only on eval_calc_word_prob_16 for head-to-head comparison
    v21_ckpt_p = Path(args.v21_dir) / "ckpt_post4_consolidated_final.pt"
    if v21_ckpt_p.exists():
        print("[2B PostTrain V3] Measuring V2.1 (Read-Only) on 16-problem Calc Word-Problem Eval...", flush=True)
        m_v21 = _load_2b_checkpoint(v21_ckpt_p, args.device, offload_engram=True, trainable=False, checkpoint_loops=False)
        eng_v21 = FastRolloutEngine(m_v21, device=args.device, max_seq_len=1408)
        ev_c_v21 = evaluate_mcp_suite(m_v21, tok, eval_calc_wp_tasks, active_loops=2, device=args.device, engine=eng_v21)
        calc_word_prob_eval["V2.1 Post-4 (@ R=2)"] = {k: v for k, v in ev_c_v21.items() if k != "transcripts"}
        del eng_v21, m_v21
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Load Stage-2 (32k) Base onto CUDA & keep clean CPU snapshot for Stage 4 8k Passkey teacher + pointer sharing
    print("[2B PostTrain V3] Loading Stage-2 (32k) Base onto CUDA...", flush=True)
    model = _load_2b_checkpoint(stage2_ckpt, args.device, offload_engram=True, trainable=True, checkpoint_loops=True)
    ckpt_stage2_base_sd = clone_state_dict_cpu(model)
    eval_engine: FastRolloutEngine | None = FastRolloutEngine(model, device=args.device, max_seq_len=1536)

    ev_c_base = evaluate_mcp_suite(
        model, tok, eval_calc_wp_tasks, active_loops=2, use_gear_tokens=False, device=args.device, engine=eval_engine
    )
    calc_word_prob_eval["Stage-2 Base (@ R=2)"] = {k: v for k, v in ev_c_base.items() if k != "transcripts"}

    if not reused_base:
        s2_hold = _eval_holdouts_all_loops(
            model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
        )
        holdout_table.append({"label": "Stage-2 (32k) Base", "holdouts": s2_hold})
        long_context_32k["Stage-2 (32k) Base"] = _eval_32k_long_context(
            model, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=False
        )
        math_cot_comparison["Stage-2 (32k) Base (@ R=2)"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=2, use_gear_tokens=False, device=args.device, engine=eval_engine
        )
        for br in (2, 3):
            tr_b = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=br, use_gear_tokens=False, device=args.device, engine=eval_engine)
            od_b = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=br, use_gear_tokens=False, device=args.device, engine=eval_engine)
            mcp_progression.append(
                {
                    "label": f"Stage-2 (32k) Base (@ R={br})",
                    "train_val_mcp": {k: v for k, v in tr_b.items() if k != "transcripts"},
                    "ood_eval_mcp": {k: v for k, v in od_b.items() if k != "transcripts"},
                }
            )

    # =========================================================================
    # Stage 1: Token-Free Long-Tail SFT + Antidoom FTPO -> ckpt_v3_sft.pt
    # =========================================================================
    p1_ckpt_path = out_dir / "ckpt_v3_sft.pt"
    if (args.resume_from_sft or args.resume_from_specialists) and p1_ckpt_path.exists():
        print(f"[2B PostTrain V3] Resuming Stage 1 from existing {p1_ckpt_path}...", flush=True)
        ck1 = torch.load(p1_ckpt_path, map_location="cpu", weights_only=False)
        ckpt_v3_sft_sd = _share_engram_ptrs_with_base(ck1["model"], ckpt_stage2_base_sd)
        s1_res = ck1.get("train_metrics", {"resumed": True})
        del ck1
        load_state_dict_cpu(model, ckpt_v3_sft_sd, device=args.device)
        s1_ckpt_info = {"path": str(p1_ckpt_path), "resumed": True}
    else:
        print(f"[2B PostTrain V3] Stage 1: Token-Free SFT ({sft_steps} steps @ ctx={sft_ctx}) + Antidoom FTPO ({ftpo_steps} steps)...", flush=True)
        eval_engine.clear_sessions()
        del eval_engine
        eval_engine = None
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
            long_ctx_every=(2 if args.smoke else 10),
            long_ctx_weight=0.45,
            use_gear_tokens=False,
            r1_domains=("ja_chat_replay", "pretrain_ja_replay", "tool_direct"),
            r1_loss_weight=0.10,
            progress_every=(1 if args.smoke else 50),
            device=args.device,
            seed=20261311,
        )
        if args.device.startswith("cuda"):
            stage_peak_vram["stage1_sft_v3_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        ckpt_v3_sft_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s1_ckpt_info = _save_mixed_bf16_checkpoint(
            model, p1_ckpt_path, step=1, stage="v3_sft", parent_checkpoint=str(stage2_ckpt),
            base_shared_engram=ckpt_stage2_base_sd, verify_reload_strict=False,
            extra={"train_metrics": {k: v for k, v in s1_res.items() if k != "telemetry"}},
        )
        eval_engine = FastRolloutEngine(model, device=args.device, max_seq_len=1536)

    for r_l in (2, 3):
        tr_1 = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        od_1 = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        mcp_progression.append({"label": f"V3 Post-1 SFT (@ R={r_l})", "train_val_mcp": {k: v for k, v in tr_1.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_1.items() if k != "transcripts"}})
    math_cot_comparison["V3 Post-1 SFT (@ R=2)"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, active_loops=2, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine
    )
    ev_c_sft = evaluate_mcp_suite(model, tok, eval_calc_wp_tasks, active_loops=2, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
    calc_word_prob_eval["V3 Post-1 SFT (@ R=2)"] = {k: v for k, v in ev_c_sft.items() if k != "transcripts"}

    # =========================================================================
    # Stage 2a: Specialist A (Tool & Metacognitive GRPO + ASE + Clip-Cov)
    # =========================================================================
    p2a_ckpt_path = out_dir / "ckpt_v3_spec_tool.pt"
    if args.resume_from_specialists and p2a_ckpt_path.exists():
        print(f"[2B PostTrain V3] Resuming Specialist A from {p2a_ckpt_path}...", flush=True)
        ck2a = torch.load(p2a_ckpt_path, map_location="cpu", weights_only=False)
        spec_tool_sd = _share_engram_ptrs_with_base(ck2a["model"], ckpt_stage2_base_sd)
        s2a_res = ck2a.get("train_metrics", {"resumed": True})
        del ck2a
        load_state_dict_cpu(model, spec_tool_sd, device=args.device)
        s2a_ckpt_info = {"path": str(p2a_ckpt_path), "resumed": True}
    else:
        print(f"[2B PostTrain V3] Stage 2a: Specialist A Tool/Metacognitive GRPO ({spec_tool_steps} steps, ASE + Clip-Cov 2%)...", flush=True)
        assert eval_engine is not None
        eval_engine.clear_sessions()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ase_buf_tool = FinalLoopASEBuffer(max_size=64)
        s2a_res = run_rlmf_training(
            model,
            tok,
            spec_tool_pool,
            steps=spec_tool_steps,
            prompts_per_step=(2 if args.smoke else 4),
            group_size=(2 if args.smoke else 4),
            lr=1.2e-5,
            kl_beta=0.03,
            micro_batch_size=1,
            rollout_engine=eval_engine,
            penalize_think_in_r1=False,
            use_gear_tokens=False,
            forbid_gear_tokens=True,
            clip_cov_frac=0.02,
            enable_ase=True,
            ase_buffer=ase_buf_tool,
            ase_scale=0.06,
            batch_ratios=(0.50, 0.25, 0.25),
            reward_mode="metacognitive",
            loop_schedule=(2, 3),
            enable_rshd_recovery=True,
            progress_every=(1 if args.smoke else 15),
            device=args.device,
            seed=20261322,
        )
        if args.device.startswith("cuda"):
            stage_peak_vram["stage2a_spec_tool_v3_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        spec_tool_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s2a_ckpt_info = _save_mixed_bf16_checkpoint(
            model, p2a_ckpt_path, step=2, stage="v3_spec_tool", parent_checkpoint=str(p1_ckpt_path),
            base_shared_engram=ckpt_stage2_base_sd, verify_reload_strict=False,
            extra={"train_metrics": {k: v for k, v in s2a_res.items() if k != "telemetry"}},
        )

    for r_l in (2, 3):
        tr_2a = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        od_2a = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        mcp_progression.append({"label": f"V3 Spec-A Tool (@ R={r_l})", "train_val_mcp": {k: v for k, v in tr_2a.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_2a.items() if k != "transcripts"}})
    ev_c_spec = evaluate_mcp_suite(model, tok, eval_calc_wp_tasks, active_loops=3, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
    calc_word_prob_eval["V3 Spec-A Tool (@ R=3)"] = {k: v for k, v in ev_c_spec.items() if k != "transcripts"}

    # =========================================================================
    # Stage 2b: Specialist B (Math CoT GRPO + ASE + Clip-Cov) branched cleanly from ckpt_v3_sft!
    # =========================================================================
    p2b_ckpt_path = out_dir / "ckpt_v3_spec_cot.pt"
    if args.resume_from_specialists and p2b_ckpt_path.exists():
        print(f"[2B PostTrain V3] Resuming Specialist B from {p2b_ckpt_path}...", flush=True)
        ck2b = torch.load(p2b_ckpt_path, map_location="cpu", weights_only=False)
        spec_cot_sd = _share_engram_ptrs_with_base(ck2b["model"], ckpt_stage2_base_sd)
        s2b_res = ck2b.get("train_metrics", {"resumed": True})
        del ck2b
        load_state_dict_cpu(model, spec_cot_sd, device=args.device)
        s2b_ckpt_info = {"path": str(p2b_ckpt_path), "resumed": True}
    else:
        print(f"[2B PostTrain V3] Stage 2b: Resetting to ckpt_v3_sft & running Specialist B Math/CoT GRPO ({spec_cot_steps} steps)...", flush=True)
        assert eval_engine is not None
        eval_engine.clear_sessions()
        load_state_dict_cpu(model, ckpt_v3_sft_sd, device=args.device)
        eval_engine.sync_weights()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ase_buf_cot = FinalLoopASEBuffer(max_size=64)
        s2b_res = run_cascade_rlvr(
            model,
            tok,
            [],
            r2_steps=(2 if args.smoke else max(1, spec_cot_steps // 2)),
            r3_steps=(2 if args.smoke else max(1, spec_cot_steps - spec_cot_steps // 2)),
            prompts_per_step=(2 if args.smoke else 4),
            group_size=(2 if args.smoke else 4),
            lr=1.2e-5,
            kl_beta=0.03,
            micro_batch_size=1,
            rollout_engine=eval_engine,
            math_tasks=rl_math_pool,
            math_fraction=1.0,
            math_max_turn_tokens=256,
            penalize_think_in_r1=False,
            use_gear_tokens=False,
            forbid_gear_tokens=True,
            clip_cov_frac=0.02,
            enable_ase=True,
            ase_buffer=ase_buf_cot,
            ase_scale=0.06,
            progress_every=(1 if args.smoke else 15),
            device=args.device,
            seed=20261323,
        )
        if args.device.startswith("cuda"):
            stage_peak_vram["stage2b_spec_cot_v3_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        spec_cot_sd = clone_state_dict_cpu(model, base_shared_engram=ckpt_stage2_base_sd)
        s2b_ckpt_info = _save_mixed_bf16_checkpoint(
            model, p2b_ckpt_path, step=2, stage="v3_spec_cot", parent_checkpoint=str(p1_ckpt_path),
            base_shared_engram=ckpt_stage2_base_sd, verify_reload_strict=False,
            extra={"train_metrics": {k: v for k, v in s2b_res.items() if k != "telemetry"}},
        )

    for r_l in (2, 3):
        math_cot_comparison[f"V3 Spec-B CoT (@ R={r_l})"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine
        )

    # =========================================================================
    # Stage 3: True On-Policy Multi-Teacher OPD starting cleanly from ckpt_v3_sft!
    # =========================================================================
    print(f"[2B PostTrain V3] Stage 3: Reloading ckpt_v3_sft student -> True On-Policy Multi-Teacher OPD ({opd_steps} steps, 2 rounds)...", flush=True)
    assert eval_engine is not None
    eval_engine.clear_sessions()
    del eval_engine
    eval_engine = None
    load_state_dict_cpu(model, ckpt_v3_sft_sd, device=args.device)
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    s3_opd = run_true_on_policy_mopd(
        model,
        tok,
        teacher_sft_sd=ckpt_v3_sft_sd,
        teacher_tool_sd=spec_tool_sd,
        teacher_cot_sd=spec_cot_sd,
        teacher_base_sd=ckpt_stage2_base_sd,
        ja_prompts=opd_ja_prompts,
        tool_tasks=spec_tool_pool,
        math_tasks=rl_math_pool,
        long_ctx_anchor=long_ctx_8k,
        steps=opd_steps,
        batch_size=6,
        num_rounds=2,
        lr=2.0e-5,
        reverse_kl_weight=0.50,
        topk_kl_weight=0.50,
        dloop_kl_weight=0.25,
        dloop_2_to_1_kl_weight=1.15,
        r1_easy_ce_weight=0.0,
        ja_ce_weight=0.0,
        topk_distill=64,
        long_ctx_every=(2 if args.smoke else 10),
        long_ctx_weight=0.35,
        use_gear_tokens=False,
        forbid_gear_tokens=True,
        max_ja_tokens=180,
        max_turn_tokens=160,
        max_math_tokens=224,
        context_length=sft_ctx,
        micro_batch_size=1,
        max_rollouts_per_domain_per_round=(6 if args.smoke else 84),
        progress_every=(1 if args.smoke else 30),
        device=args.device,
        seed=20261331,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage3_true_opd_v3_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del spec_tool_sd, spec_cot_sd, ckpt_v3_sft_sd
    gc.collect()

    s4_ckpt_path = out_dir / "ckpt_post4_consolidated_final.pt"
    s4_ckpt_info = _save_mixed_bf16_checkpoint(
        model,
        s4_ckpt_path,
        step=4,
        stage="post4_consolidated_final_v3",
        parent_checkpoint=str(p1_ckpt_path),
        base_shared_engram=ckpt_stage2_base_sd,
        verify_reload_strict=True,
        extra={"train_metrics": {k: v for k, v in s3_opd.items() if k != "telemetry"}},
    )
    del ckpt_stage2_base_sd
    gc.collect()

    # =========================================================================
    # Stage 4: Consolidated Evals + T-Lens LOSO CV + Token-Free RPO + Live Gate + EngramEdit
    # =========================================================================
    s4_holdouts = _eval_holdouts_all_loops(
        model, holdout_ja_bin, val_bins, tok, args.device, ja_batches=ja_batches, val8k_batches=val8k_batches
    )
    holdout_table.append({"label": "Post-4 Consolidated Final", "holdouts": s4_holdouts})
    long_context_32k["Post-4 Consolidated Final"] = _eval_32k_long_context(
        model, val_bins["val_ja_8k"], tok, args.device, scaling_batches=lc_batches, needle_trials=needle_trials, measure_kv_32k=True
    )

    eval_engine = FastRolloutEngine(model, device=args.device, max_seq_len=1536)
    for r_l in (1, 2, 3):
        tr_4 = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        od_4 = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        mcp_progression.append({"label": f"Post-4 Consolidated (@ R={r_l})", "train_val_mcp": {k: v for k, v in tr_4.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_4.items() if k != "transcripts"}})
    for r_l in (2, 3):
        math_cot_comparison[f"Post-4 Consolidated (@ R={r_l})"] = evaluate_math_cot_suite(
            model, tok, eval_math_suite_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine
        )
        ev_cw_v3 = evaluate_mcp_suite(model, tok, eval_calc_wp_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        calc_word_prob_eval[f"V3 Post-4 (@ R={r_l})"] = {k: v for k, v in ev_cw_v3.items() if k != "transcripts"}

    print("[2B PostTrain V3] Stage 4c: T-Lens Probe + Leave-One-Server-Out Threshold Calibration...", flush=True)
    tl_res = fit_and_eval_t_lens(
        model, rl_mcp_tasks, ood_eval_tasks, tok, max_train_samples=(32 if args.smoke else 500), target_oos_recall=0.95, device=args.device
    )
    tl_summary = {k: v for k, v in tl_res.items() if k not in {"probe", "u_mean", "u_std"}}
    torch.save(
        {
            "format": "diffloop_t_lens_probe_v2",
            "hidden_dim": int(model.config.dim),
            "u_dim": 5,
            "u_keys": ("loop_kl_3_2", "entropy_r2", "entropy_r3", "top1_margin", "hidden_drift"),
            "calibrated_thresh": tl_res["calibrated_thresh"],
            "state_dict": tl_res["probe"].state_dict(),
            "u_mean": tl_res["u_mean"],
            "u_std": tl_res["u_std"],
            "metrics": tl_summary,
        },
        out_dir / "t_lens_probe.pt",
    )

    print(f"[2B PostTrain V3] Stage 5a: Token-Free RPO Gear Router ({rpo_steps} steps)...", flush=True)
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
            task_id=f"rpo_instant_v3_{i}", split="train", category="direct_qa", subkind="instant_no_tool_sys",
            lang="ja", domain_server="general_ja", triplet_group=f"rpo_inst_{i}", user_prompt=u_s, system_prompt="",
            schemas=[], initial_state={}, expected_calls=[], expected_answer_keywords=kws, missing_param_hints=[],
            difficulty_gear=1, oracle_turns=[],
        )
        for i, (u_s, kws) in enumerate(no_sys_easy_samples)
    ]
    rpo_train_pool = list(rl_mcp_tasks) + list(cf_calc_tasks) + rpo_instant_tasks * 10 + tech_train_tasks * 3

    s5a_rpo = run_rpo_gear_training(
        model,
        tok,
        rpo_train_pool,
        steps=rpo_steps,
        tasks_per_step=(4 if args.smoke else 8),
        cost_penalty=0.045,
        lr=2.0e-3,
        inner_steps=40,
        tau=0.08,
        math_tasks=rl_math_pool,
        math_fraction=0.25,
        use_gear_tokens=False,
        forbid_gear_tokens=True,
        progress_every=(1 if args.smoke else 18),
        rollout_engine=eval_engine,
        device=args.device,
        seed=20261351,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage5a_rpo_v3_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    rpo_router = s5a_rpo.get("router")
    ood_easy = [t for t in ood_eval_tasks if t.category == "direct_qa"]
    ood_hard = [t for t in ood_eval_tasks if t.category in {"executable_2turn", "underspecified"}] + list(eval_math_suite_tasks[:4])
    s5a_rpo["ood_gear_routing"] = evaluate_rpo_gear_routing(model, tok, ood_easy, ood_hard, rpo_router=rpo_router, device=args.device)
    tech_holdout_routing = evaluate_rpo_gear_routing(model, tok, tech_holdout_tasks[:16], ood_hard, rpo_router=rpo_router, device=args.device)
    torch.save(
        {
            "format": "diffloop_rpo_gear_router_probe_v3",
            "token_free": True,
            "hidden_dim": int(model.config.dim),
            "hidden_mid": 64,
            "state_dict": s5a_rpo["router_state_dict"],
            "cost_penalty": 0.045,
            "gear_routing_train": s5a_rpo["gear_routing"],
            "gear_routing_ood": s5a_rpo["ood_gear_routing"],
            "tech_explain_holdout_routing": tech_holdout_routing,
        },
        out_dir / "rpo_gear_policy.pt",
    )

    tr_5a_ung = evaluate_mcp_suite(model, tok, train_val_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
    od_5a_ung = evaluate_mcp_suite(model, tok, ood_eval_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
    mcp_progression.append({"label": "Post-5 RPO Dynamic Gear (Ungated)", "train_val_mcp": {k: v for k, v in tr_5a_ung.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_5a_ung.items() if k != "transcripts"}})

    tr_5a_gat = evaluate_mcp_suite(model, tok, train_val_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, t_lens_gate_bundle=tl_res, device=args.device, engine=eval_engine)
    od_5a_gat = evaluate_mcp_suite(model, tok, ood_eval_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, t_lens_gate_bundle=tl_res, device=args.device, engine=eval_engine)
    mcp_progression.append({"label": "Post-5 RPO + T-Lens Gated", "train_val_mcp": {k: v for k, v in tr_5a_gat.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_5a_gat.items() if k != "transcripts"}})

    hj_5a_r2 = evaluate_holdout_loss_and_bpb(model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629)
    s5a_rpo["rpo_bpb_drift_r2"] = round((hj_5a_r2["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)) - s4_holdouts["holdout_ja"]["r2"]["bpb_manifest_bpt"], 5)

    math_cot_comparison["Post-5 RPO Dynamic"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine
    )
    ev_cw_rpo = evaluate_mcp_suite(
        model, tok, eval_calc_wp_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine
    )
    calc_word_prob_eval["V3 Post-5 RPO Dynamic"] = {k: v for k, v in ev_cw_rpo.items() if k != "transcripts"}

    qual_transcripts = _run_qualitative_transcripts_v3(model, eval_engine, tok, ood_eval_tasks, rpo_router, args.device)

    # =========================================================================
    # Stage 5b: Rare-Entity-Anchored 2-Layer EngramEdit
    # =========================================================================
    print(f"[2B PostTrain V3] Stage 5b: Rare-Entity-Anchored 2-Layer EngramEdit ({ee_steps} steps)...", flush=True)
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
    pre_ee_ood = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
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
        bg_tokens=combined_bg,
        require_rare_content_token=True,
        rare_token_quantile=0.72,
    )
    ee_sidecar_path = out_dir / "engram_edit_overlay.pt"
    save_engram_edit_sidecar(model, ee_sidecar_path, metadata={"facts": len(facts_v2), "num_layers": len(engrams), "rare_tok_anchored": True})
    ee_eval = evaluate_engram_edit_recall(model, tok, facts_v2, active_loops=2, device=args.device, eval_engine=eval_engine)
    ee_bpb = evaluate_holdout_loss_and_bpb(model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629)
    ee_bpb_val = ee_bpb["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)
    ee_ood = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)

    for e in engrams:
        e.clear_overlay()
    rb_bpb = evaluate_holdout_loss_and_bpb(model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629)
    rb_bpb_val = rb_bpb["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)
    sc_reload_check = load_engram_edit_sidecar(model, ee_sidecar_path, pin_cpu=True)
    for e in engrams:
        e.clear_overlay()

    if args.device.startswith("cuda"):
        stage_peak_vram["stage5b_engram_edit_v3_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del eval_engine, model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print("[2B PostTrain V3] Stage 6: Inference Benchmark & H100 Immutability Audit...", flush=True)
    inf_bench = _benchmark_rtx4090_inference(
        s4_ckpt_path, tok, args.device, decode_steps=(16 if args.smoke else 64), warmup_steps=(4 if args.smoke else 8)
    )
    integrity_post = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))

    ee_fit_summary = {k: v for k, v in ee_fit.items() if k not in {"touched_ids_cpu", "delta_cpu", "per_layer"}}
    ee_fit_summary["per_layer_summary"] = [{k: v for k, v in lp.items() if k not in {"touched_ids_cpu", "delta_cpu"}} for lp in ee_fit.get("per_layer", [])]
    s5a_clean = {k: v for k, v in s5a_rpo.items() if k not in {"telemetry", "router", "router_state_dict"}}

    results: dict[str, Any] = {
        "run_name": out_dir.name,
        "device": args.device,
        "smoke": bool(args.smoke),
        "base_stage2_ckpt": str(stage2_ckpt),
        "tokenizer_parity": tok_parity,
        "dataset_summary": ds_summary,
        "h100_base_integrity_pre": integrity_pre,
        "h100_base_integrity_post": integrity_post,
        "total_wall_sec": round(time.time() - t_all, 2),
        "stage_peak_vram_gib": stage_peak_vram,
        "saved_checkpoints": {
            "ckpt_v3_sft": s1_ckpt_info,
            "ckpt_v3_spec_tool": s2a_ckpt_info,
            "ckpt_v3_spec_cot": s2b_ckpt_info,
            "ckpt_post4_consolidated_final": s4_ckpt_info,
        },
        "stage1_sft": {k: v for k, v in s1_res.items() if k != "telemetry"},
        "stage2a_spec_tool": {k: v for k, v in s2a_res.items() if k != "telemetry"},
        "stage2b_spec_cot": {k: v for k, v in s2b_res.items() if k != "telemetry"},
        "stage3_true_opd": {k: v for k, v in s3_opd.items() if k != "telemetry"},
        "holdout_table": holdout_table,
        "long_context_32k": long_context_32k,
        "mcp_progression": mcp_progression,
        "math_cot_comparison": math_cot_comparison,
        "calc_word_prob_16_eval": calc_word_prob_eval,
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
    _write_eval_report_md_v3(results, v1_results, v2_results, v21_results, out_md)
    _write_readme_md_v3(out_dir, results)
    print(f"[2B PostTrain V3] COMPLETE in {results['total_wall_sec']}s! Report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
