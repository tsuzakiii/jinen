from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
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
    MCPTask,
    PAD_ID,
    TOKEN_ID_TO_GEAR,
    build_counterfactual_calc_math_tasks,
    build_instant_tech_explain_tasks,
)
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    EncodedSFTEpisode,
    FastRolloutEngine,
    clone_state_dict_cpu,
    evaluate_math_cot_suite,
    evaluate_mcp_suite,
    evaluate_rpo_gear_routing,
    fit_and_eval_t_lens,
    load_state_dict_cpu,
    load_v2_math_tasks,
    load_v2_tokenized_episodes,
    run_rpo_gear_training,
    run_v31_ties_four_stream_mopd,
    ties_merge_state_dicts,
)
from run_2b_posttrain_v2_1 import _share_engram_ptrs_with_base  # noqa: E402
from run_2b_posttrain_v3 import (  # noqa: E402
    _load_calc_word_prob_eval_tasks,
    _run_qualitative_transcripts_v3,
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


def _sample_pretrain_1536_episodes(
    pretrain_bin: Path,
    *,
    num_episodes: int = 1200,
    context_length: int = 1536,
    seed: int = 20261409,
) -> list[EncodedSFTEpisode]:
    rng = random.Random(seed)
    mm = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")
    out: list[EncodedSFTEpisode] = []
    max_off = len(mm) - context_length - 2
    for idx in range(num_episodes * 2):
        if len(out) >= num_episodes:
            break
        off = rng.randrange(0, max_off)
        arr = [int(x) for x in mm[off : off + context_length].tolist()] + [EOS_TOKEN_ID]
        if any(tid in TOKEN_ID_TO_GEAR for tid in arr):
            continue
        msk = [tid not in (EOS_TOKEN_ID, PAD_ID) for tid in arr]
        if any(msk[1:]):
            out.append(
                EncodedSFTEpisode(
                    episode_id=f"pt_v31_{idx:05d}",
                    domain_kind="pretrain_ja_replay",
                    tokens=arr,
                    loss_mask=msk,
                    think_char_len=0,
                    num_turns=1,
                )
            )
    return out


def _write_readme_md_v31(out_dir: Path, results: dict[str, Any]) -> None:
    lines = [
        f"# DiffLoopLM v2-MoE (`1.970B`) — Post-Training V3.1 (`{out_dir.name}`)",
        "",
        "## V3.1 Consolidation & Gate Refinement",
        "- **`TIES` Task-Vector Init**: Merged `Stage-2 Base` + `[v3_sft, v3_spec_tool (25% OOD), v3_spec_cot]` at `weights=[0.14, 0.56, 0.30], density=0.65` before OPD.",
        "- **4-Stream `Open-MOPD` + `Stage-2 Base` Anchor**: Combines `Stage-2 Base @ R=2` (`pretrain_1b` + `8k` Passkey anchor), `v3_sft` concise JA prose (`R=2/3`), `Spec-A @ R=3` fresh rollouts + verified MCP/Calc episodes (`0.4*R2 + 0.6*R3`), and `Spec-B @ R=3` Math/CoT + Two-Level `D-LoopOPD (3->2->1)`.",
        "- **`R >= 2` Tool/`<think>` RPO Guard**: Restricts schemas & `<think>` queries strictly to `R in {2, 3}`, leaving tool-free Instant queries on `{1, 2, 3}` (preferring `R=2` for multi-sentence technical explanations).",
        "- **Actionable `T-Lens` Interception**: Lets Turn 1 run unconstrained and intercepts ONLY attempted `<tool_call>`s with low `T-Lens` applicability, triggering clarification/restraint regeneration without mutating direct prose.",
        "",
        "See [`final_2b_evaluation_report.md`](./final_2b_evaluation_report.md) "
        f"(total wall-clock: `{results.get('total_wall_sec', 0.0):.1f}s`).",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_eval_report_md_v31(
    results: dict[str, Any],
    v1_results: dict[str, Any] | None,
    v2_results: dict[str, Any] | None,
    v21_results: dict[str, Any] | None,
    v3_results: dict[str, Any] | None,
    out_md: Path,
) -> None:
    lines: list[str] = []
    lines.append(f"# DiffLoopLM v2-MoE (`1.970B`) — Post-Training V3.1 Evaluation Report (`{results['run_name']}`)")
    lines.append("")
    lines.append(f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/60.0:.1f} min)`")
    lines.append(f"- **Reused V3 Checkpoints**: `ckpt_v3_sft.pt`, `ckpt_v3_spec_tool.pt`, `ckpt_v3_spec_cot.pt` (Read-Only untouched)")
    lines.append(f"- **H100 Base Immutability (`IsReadOnly` & SHA256)**: `{all(v['is_readonly'] and v['verified'] for v in results['h100_base_integrity_post'].values())}`")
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

    lines.append("## 0. 6-Way Comparison: `Stage-2 Base` vs `V1` vs `V2` vs `V2.1` vs `V3` vs `V3.1`")
    lines.append("")
    lines.append("| Metric | `Stage-2 Base` | `V1` | `V2` | `V2.1` | `V3` | `V3.1 (TIES+4-Stream+Intercept)` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(f"| **`holdout_ja` BPB (`@ R=2`)** | {_fval(_hj(results, 'Stage-2'))} | {_fval(_hj(v1_results, 'Post-4'))} | {_fval(_hj(v2_results, 'Post-4'))} | {_fval(_hj(v21_results, 'Post-4'))} | {_fval(_hj(v3_results, 'Post-4'))} | **{_fval(_hj(results, 'Post-4'))}** |")
    lines.append(f"| **`val_ja_8k` Loss (`@ R=2`)** | {_fval(_v8(results, 'Stage-2', 'val_ja_8k'))} | {_fval(_v8(v1_results, 'Post-4', 'val_ja_8k'))} | {_fval(_v8(v2_results, 'Post-4', 'val_ja_8k'))} | {_fval(_v8(v21_results, 'Post-4', 'val_ja_8k'))} | {_fval(_v8(v3_results, 'Post-4', 'val_ja_8k'))} | **{_fval(_v8(results, 'Post-4', 'val_ja_8k'))}** |")
    lines.append(f"| **`val_code_tool_8k` Loss (`@ R=2`)** | {_fval(_v8(results, 'Stage-2', 'val_code_tool_8k'))} | {_fval(_v8(v1_results, 'Post-4', 'val_code_tool_8k'))} | {_fval(_v8(v2_results, 'Post-4', 'val_code_tool_8k'))} | {_fval(_v8(v21_results, 'Post-4', 'val_code_tool_8k'))} | {_fval(_v8(v3_results, 'Post-4', 'val_code_tool_8k'))} | **{_fval(_v8(results, 'Post-4', 'val_code_tool_8k'))}** |")
    lines.append(f"| **`32k` Passkey Top-1 (`@ R=2`)** | {_fval(_p32(results, 'Stage-2 (32k) Base'), '.1f', '%')} | {_fval(_p32(v1_results, 'Post-4 Consolidated Final'), '.1f', '%')} | {_fval(_p32(v2_results, 'Post-4 Consolidated Final'), '.1f', '%')} | {_fval(_p32(v21_results, 'Post-4 Consolidated Final'), '.1f', '%')} | {_fval(_p32(v3_results, 'Post-4 Consolidated Final'), '.1f', '%')} | **{_fval(_p32(results, 'Post-4 Consolidated Final'), '.1f', '%')}** |")
    lines.append(f"| **Consolidated MCP `@ R=2`** | {_mcp_s(results, 'Stage-2 (32k) Base (@ R=2)')} | {_mcp_s(v1_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(v2_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(v21_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(v3_results, 'Post-4 Consolidated (@ R=2)')} | {_mcp_s(results, 'Post-4 Consolidated (@ R=2)')} |")
    lines.append(f"| **Consolidated MCP `@ R=3`** | {_mcp_s(results, 'Stage-2 (32k) Base (@ R=3)')} | {_mcp_s(v1_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(v2_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(v21_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(v3_results, 'Post-4 Consolidated (@ R=3)')} | {_mcp_s(results, 'Post-4 Consolidated (@ R=3)')} |")
    lines.append(f"| **`RPO` Dynamic MCP (Ungated)** | N/A | {_mcp_s(v1_results, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(v2_results, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(v21_results, 'Post-5 RPO Dynamic Gear')} | {_mcp_s(v3_results, 'Post-5 RPO Dynamic Gear (Ungated)')} | {_mcp_s(results, 'Post-5 RPO Dynamic Gear (Ungated)')} |")
    lines.append(f"| **`RPO + T-Lens Gated` MCP** | N/A | N/A | N/A | N/A | {_mcp_s(v3_results, 'Post-5 RPO + T-Lens Gated')} | {_mcp_s(results, 'Post-5 RPO + T-Lens Gated')} |")

    m_comp = results.get("math_cot_comparison", {})
    v3_mc = v3_results.get("math_cot_comparison", {}) if v3_results else {}
    lines.append(
        f"| **Math CoT `64`-Prob (`@ R=2 / R=3`)** | {_fval(m_comp.get('Stage-2 (32k) Base (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} | "
        f"{_fval(m_comp.get('PostTrain v1 Post-4 (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} | "
        f"{_fval(v2_results.get('math_cot_comparison', {}).get('PostTrain v2 Post-4 (@ R=2)', {}).get('overall_acc_pct') if v2_results else None, '.1f', '%')} | "
        f"{_fval(v21_results.get('math_cot_comparison', {}).get('Post-4 Consolidated (@ R=2)', {}).get('overall_acc_pct') if v21_results else None, '.1f', '%')} | "
        f"{_fval(v3_mc.get('Post-4 Consolidated (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} / {_fval(v3_mc.get('Post-4 Consolidated (@ R=3)', {}).get('overall_acc_pct'), '.1f', '%')} | "
        f"**{_fval(m_comp.get('Post-4 Consolidated (@ R=2)', {}).get('overall_acc_pct'), '.1f', '%')} / {_fval(m_comp.get('Post-4 Consolidated (@ R=3)', {}).get('overall_acc_pct'), '.1f', '%')}** |"
    )

    cw = results.get("calc_word_prob_16_eval", {})
    v3_cw = v3_results.get("calc_word_prob_16_eval", {}) if v3_results else {}
    lines.append(
        f"| **Calc-Tool Word-Prob `16` (`@ R=2 / R=3`)** | {_fval(cw.get('Stage-2 Base (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} | N/A | N/A | "
        f"{_fval(cw.get('V2.1 Post-4 (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} | "
        f"{_fval(v3_cw.get('V3 Post-4 (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} / {_fval(v3_cw.get('V3 Post-4 (@ R=3)', {}).get('overall_pass_rate_pct'), '.1f', '%')} | "
        f"**{_fval(cw.get('V3.1 Post-4 (@ R=2)', {}).get('overall_pass_rate_pct'), '.1f', '%')} / {_fval(cw.get('V3.1 Post-4 (@ R=3)', {}).get('overall_pass_rate_pct'), '.1f', '%')}** |"
    )

    tl_r = results.get("stage4c_t_lens_ood", {})
    ee_r = results.get("stage5b_engram_edit", {})
    od_gr = results.get("stage5a_rpo", {}).get("ood_gear_routing", {})
    lines.append(
        f"| **`RPO` OOD Gear (`Easy vs Tech vs Hard`)** | N/A | N/A | N/A | N/A | "
        f"{v3_results.get('stage5a_rpo', {}).get('ood_gear_routing', {}).get('easy_direct', {}).get('mean_gear', 0) if v3_results else 0:.2f} vs "
        f"{v3_results.get('tech_explain_holdout_routing', {}).get('easy_direct', {}).get('mean_gear', 0) if v3_results else 0:.2f} vs "
        f"{v3_results.get('stage5a_rpo', {}).get('ood_gear_routing', {}).get('hard_multistep', {}).get('mean_gear', 0) if v3_results else 0:.2f} | "
        f"**{od_gr.get('easy_direct', {}).get('mean_gear', 0):.2f} vs {results.get('tech_explain_holdout_routing', {}).get('easy_direct', {}).get('mean_gear', 0):.2f} vs {od_gr.get('hard_multistep', {}).get('mean_gear', 0):.2f}** |"
    )
    lines.append(
        f"| **`T-Lens` (`A / U+A AUROC`, Block@Calib)** | N/A | N/A | N/A | N/A | "
        f"{v3_results.get('stage4c_t_lens_ood', {}).get('a_space_only_auroc', 0) if v3_results else 0:.4f} / {v3_results.get('stage4c_t_lens_ood', {}).get('u_plus_a_space_auroc', 0) if v3_results else 0:.4f} | "
        f"**{tl_r.get('a_space_only_auroc', 0):.4f} / {tl_r.get('u_plus_a_space_auroc', 0):.4f}** (`{tl_r.get('ood_false_call_block_at_calib_thresh_pct', 0):.1f}%` @ recall `{tl_r.get('ood_recall_at_calib_thresh_pct', 0):.1f}%`) |"
    )
    lines.append(
        f"| **`EngramEdit` (`40` Specs Recall / OOD)** | N/A | N/A | N/A | N/A | "
        f"{v3_results['stage5b_engram_edit']['eval']['heldout_gen_recall_pct'] if v3_results else 0:.1f}% | "
        f"**{ee_r['eval']['heldout_gen_recall_pct']:.1f}%** (`{ee_r['pre_edit_ood_mcp_pass_pct']:.1f}% -> {ee_r['active_ood_mcp_pass_pct']:.1f}%`) |"
    )
    lines.append("")

    lines.append("## 1. `TIES Pre-MOPD` vs `V3.1 Post-4 Consolidated` + 4-Stream Telemetry")
    lines.append("")
    for k, v in results.get("stage_peak_vram_gib", {}).items():
        lines.append(f"- `{k}`: **`{v:.3f} GiB`**")
    tp_j = results.get("ties_pre_mopd_holdout_ja_r2", {})
    lines.append(f"- `TIES Merge Weights`: `[0.14 sft, 0.56 spec_tool, 0.30 spec_cot]`, `density=0.65` | Pre-MOPD `holdout_ja R2 BPB` = `{tp_j.get('bpb_manifest_bpt', 0):.5f}`")
    lines.append(f"- `4-Stream Open-MOPD`: `{json.dumps({k: v for k, v in results['stage3_v31_mopd'].items() if k != 'telemetry'})}`")
    lines.append("")

    lines.append("## 2. Stage-by-Stage MCP Progression (`Train-Val` & `Unseen OOD`)")
    lines.append("")
    lines.append("| Stage / Loop | Train Pass (%) | Unseen OOD Pass (%) | OOD Exec Pass (%) | OOD Underspec Safe (%) | OOD Direct QA (%) | Mean Gear |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for st in results["mcp_progression"]:
        tr_m = st["train_val_mcp"]
        od_m = st["ood_eval_mcp"]
        extra_g = ""
        if "t_lens_gate" in od_m:
            g_i = od_m["t_lens_gate"]
            extra_g = f" (`blocked={g_i['total_blocked']}/{g_i['low_applicability_flagged']}`)"
        lines.append(
            f"| **{st['label']}** | {tr_m['overall_pass_rate_pct']:.1f}% | **{od_m['overall_pass_rate_pct']:.1f}%**{extra_g} | "
            f"{od_m['executable_pass_pct']:.1f}% | {od_m['underspec_safe_pct']:.1f}% | {od_m['direct_qa_pass_pct']:.1f}% | `{od_m['mean_gear_used']:.2f}` |"
        )
    lines.append("")

    lines.append("## 3. `64`-Problem Math CoT & `16`-Problem Calculator Word-Problem Comparison")
    lines.append("")
    for lbl, mr in m_comp.items():
        bs = mr.get("by_source", {})
        lines.append(
            f"- **{lbl}**: Overall = **`{mr['overall_acc_pct']:.1f}%`** "
            f"(`gsm8k_ja={bs.get('gsm8k_ja_test', {}).get('acc_pct', 0):.1f}%`, `gsm8k_en={bs.get('gsm8k_en_test', {}).get('acc_pct', 0):.1f}%`, "
            f"`prog_ja={bs.get('unseen_prog_ja', {}).get('acc_pct', 0):.1f}%`, Hygiene=`{mr['tag_hygiene_ok_pct']:.1f}%`, Gear=`{mr['mean_gear_used']:.2f}`)"
        )
    lines.append("")
    for lbl, cwr in cw.items():
        lines.append(f"- **Calc-16 {lbl}**: Pass = **`{cwr['overall_pass_rate_pct']:.1f}%`**, Tool Acc = `{cwr['tool_name_acc_pct']:.1f}%`, Arg Exact = `{cwr['arg_exact_acc_pct']:.1f}%`, Gear = `{cwr['mean_gear_used']:.2f}`")
    lines.append("")

    lines.append("## 4. Side-by-Side Qualitative Transcripts (`v3` vs `v3.1`)")
    lines.append("")
    v3_q = {t["kind"]: t for t in (v3_results.get("qualitative_transcripts", []) if v3_results else [])}
    for tr in results.get("qualitative_transcripts", []):
        lines.append(f"### `{tr['kind']}`")
        lines.append(f"- **User**: {tr['user_prompt']}")
        old_t = v3_q.get(tr["kind"])
        if old_t is not None:
            if "generated_text" in old_t:
                lines.append(f"- **`v3` Output (`{old_t.get('rpo_chosen_gear')}`)**: `{old_t['generated_text']}`")
            else:
                lines.append(f"- **`v3` Result (`{old_t.get('rpo_chosen_gear')}`, pass=`{old_t.get('is_pass')}`)**: `{json.dumps(old_t.get('turns', []), ensure_ascii=False)}`")
        lines.append(f"- **`v3.1` RPO Chosen Gear**: `{tr.get('rpo_chosen_gear', 'N/A')}`")
        if "generated_text" in tr:
            lines.append(f"- **`v3.1` Output**: `{tr['generated_text']}`")
            if "forced_r3_text" in tr:
                lines.append(f"- **`v3.1` Forced `@ R=3` Output**: `{tr['forced_r3_text']}`")
        else:
            lines.append(f"- **`v3.1` Task / Domain**: `{tr.get('task_id')}` (`{tr.get('domain_server')}`, pass=`{tr.get('is_pass')}`, reward=`{tr.get('reward')}`)")
            for idx_t, txt_t in enumerate(tr.get("turns", [])):
                lines.append(f"- **`v3.1` Turn {idx_t + 1} Assistant**: `{txt_t}`")
            lines.append(f"- **`v3.1` Executed MCP Calls**: `{json.dumps(tr.get('tool_calls', []), ensure_ascii=False)}`")
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="DiffLoopLM v2-MoE (1.970B) Fast V3.1 Consolidation (TIES + 4-Stream Open-MOPD + R>=2 Guard + T-Lens Intercept)")
    p.add_argument("--h100-dir", default=str(ROOT / "runs" / "diffloop_2b_h100"))
    p.add_argument("--ja-data-dir", default=str(ROOT / "data" / "ja_showcase_1b"))
    p.add_argument("--v3-data-dir", default=str(ROOT / "data" / "posttrain_v3"))
    p.add_argument("--v1-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v1"))
    p.add_argument("--v2-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2"))
    p.add_argument("--v21-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v2_1_rlmf"))
    p.add_argument("--v3-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v3"))
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v3_1_ties_mopd"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-hash-check", action="store_true")
    p.add_argument("--opd-steps", type=int, default=140)
    p.add_argument("--rpo-steps", type=int, default=44)
    p.add_argument("--ee-steps", type=int, default=100)
    args = p.parse_args()

    t_all = time.time()
    h100_dir = Path(args.h100_dir)
    ja_data_dir = Path(args.ja_data_dir)
    v3_data_dir = Path(args.v3_data_dir)
    v3_dir = Path(args.v3_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    print("[2B PostTrain V3.1] Verifying H100 base checkpoint immutability & tokenizer parity...", flush=True)
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=(not args.skip_hash_check))
    tok_parity = _verify_tokenizer_parity(h100_tok_path, colab_tok_path, h100_dir)
    tok = Tokenizer.from_file(str(h100_tok_path))

    def _load_opt_json(d: Path) -> dict[str, Any] | None:
        p_j = d / "final_2b_evaluation_results.json"
        return json.loads(p_j.read_text(encoding="utf-8")) if p_j.exists() else None

    v1_results = _load_opt_json(Path(args.v1_dir))
    v2_results = _load_opt_json(Path(args.v2_dir))
    v21_results = _load_opt_json(Path(args.v21_dir))
    v3_results = _load_opt_json(v3_dir)

    ja_batches = 4 if args.smoke else 32
    val8k_batches = 2 if args.smoke else 16
    lc_batches = 1 if args.smoke else 4
    needle_trials = 2 if args.smoke else 6
    opd_steps = 4 if args.smoke else int(args.opd_steps)
    rpo_steps = 2 if args.smoke else int(args.rpo_steps)
    ee_steps = 3 if args.smoke else int(args.ee_steps)
    ee_lr = 0.16 if args.smoke else 0.18

    print("[2B PostTrain V3.1] Loading V3 tokenized datasets & evaluation suites...", flush=True)
    episodes_all = load_v2_tokenized_episodes(v3_data_dir / "tokenized_sft_v3.pt")
    base_pt_eps = _sample_pretrain_1536_episodes(pretrain_bin, num_episodes=(16 if args.smoke else 1200), context_length=1536)
    ja_prose_eps = [e for e in episodes_all if e.domain_kind == "ja_chat_replay" and e.think_char_len == 0 and len(e.tokens) <= 450]
    tool_eps = [e for e in episodes_all if e.domain_kind in {"tool_exec", "tool_underspec", "tool_direct"}]
    cot_eps = [e for e in episodes_all if e.domain_kind == "cot_reasoning"]
    if args.smoke:
        ja_prose_eps = ja_prose_eps[:16]
        tool_eps = tool_eps[:16]
        cot_eps = cot_eps[:16]

    lc_npz = np.load(v3_data_dir / "long_ctx_8k_v3.npz")
    long_ctx_8k = (lc_npz["inps"], lc_npz["tgts"])
    rl_math_pool = load_v2_math_tasks(v3_data_dir / "rl_math_train_v3.jsonl")
    eval_math_64 = load_v2_math_tasks(v3_data_dir / "eval_math_cot_64.jsonl")
    eval_math_suite_tasks = eval_math_64[:6] if args.smoke else eval_math_64
    eval_calc_wp_16 = _load_calc_word_prob_eval_tasks(v3_data_dir / "eval_calc_word_prob_16.jsonl")
    eval_calc_wp_tasks = eval_calc_wp_16[:4] if args.smoke else eval_calc_wp_16

    rl_mcp_tasks = build_train_tasks(
        num_triplets=(16 if args.smoke else 650), seed=20261321, hammer_prob=0.50, include_oracle=False, diverse_v2=True, use_gear_tokens=False
    )
    cf_calc_tasks = build_counterfactual_calc_math_tasks(
        num_tasks=(8 if args.smoke else 160), seed=20261325, hammer_prob=0.45, use_gear_tokens=False
    )
    tech_all = build_instant_tech_explain_tasks(clean_ja_jsonl, max_tasks=(16 if args.smoke else 240), seed=20261326)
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

    if v3_results:
        for lbl in ("Stage-1 (4k) Base", "Stage-2 (32k) Base"):
            row = next((x for x in v3_results.get("holdout_table", []) if lbl in x.get("label", "")), None)
            if row:
                holdout_table.append(row)
            if lbl in v3_results.get("long_context_32k", {}):
                long_context_32k[lbl] = v3_results["long_context_32k"][lbl]
        for mp_lbl in ("Stage-2 (32k) Base (@ R=2)", "Stage-2 (32k) Base (@ R=3)"):
            r_m = next((x for x in v3_results.get("mcp_progression", []) if x.get("label") == mp_lbl), None)
            if r_m:
                mcp_progression.append(r_m)
        for mc_k in ("Stage-2 (32k) Base (@ R=2)", "PostTrain v1 Post-4 (@ R=2)"):
            if mc_k in v3_results.get("math_cot_comparison", {}):
                math_cot_comparison[mc_k] = v3_results["math_cot_comparison"][mc_k]
        for cw_k in ("V2.1 Post-4 (@ R=2)", "Stage-2 Base (@ R=2)"):
            if cw_k in v3_results.get("calc_word_prob_16_eval", {}):
                calc_word_prob_eval[cw_k] = v3_results["calc_word_prob_16_eval"][cw_k]

    # Load Read-Only Stage-2 Base + saved V3 Checkpoints cleanly (sharing frozen CPU Engram pointers!)
    print("[2B PostTrain V3.1] Loading Stage-2 Base & saved V3 checkpoints (sft, spec_tool, spec_cot)...", flush=True)
    model = _load_2b_checkpoint(stage2_ckpt, args.device, offload_engram=True, trainable=True, checkpoint_loops=True)
    ckpt_stage2_base_sd = clone_state_dict_cpu(model)

    def _load_v3_sd(ckpt_name: str) -> dict[str, torch.Tensor]:
        ck = torch.load(v3_dir / ckpt_name, map_location="cpu", weights_only=False)
        sd = _share_engram_ptrs_with_base(ck["model"], ckpt_stage2_base_sd)
        del ck
        return sd

    ckpt_v3_sft_sd = _load_v3_sd("ckpt_v3_sft.pt")
    ckpt_v3_spec_tool_sd = _load_v3_sd("ckpt_v3_spec_tool.pt")
    ckpt_v3_spec_cot_sd = _load_v3_sd("ckpt_v3_spec_cot.pt")
    gc.collect()

    # Step A: TIES Merge Initialization & Pre-MOPD Verification
    print("[2B PostTrain V3.1] Step A: TIES merge ([0.14 sft, 0.56 spec_tool, 0.30 spec_cot], density=0.65)...", flush=True)
    ties_sd = ties_merge_state_dicts(
        ckpt_stage2_base_sd,
        [ckpt_v3_sft_sd, ckpt_v3_spec_tool_sd, ckpt_v3_spec_cot_sd],
        weights=[0.14, 0.56, 0.30],
        density=0.65,
        scale=1.0,
    )
    load_state_dict_cpu(model, ties_sd, device=args.device)
    del ties_sd
    gc.collect()

    pre_hj = evaluate_holdout_loss_and_bpb(
        model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629
    )
    ties_pre_mopd_hj_r2 = {
        "nll": round(pre_hj["nll"], 5),
        "ppl": round(math.exp(pre_hj["nll"]), 2),
        "bpb_manifest_bpt": round(pre_hj["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT), 5),
    }
    eval_engine: FastRolloutEngine | None = FastRolloutEngine(model, device=args.device, max_seq_len=1536)
    for r_l in (2, 3):
        tr_t = evaluate_mcp_suite(model, tok, train_val_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        od_t = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        mcp_progression.append({"label": f"V3.1 TIES Pre-MOPD (@ R={r_l})", "train_val_mcp": {k: v for k, v in tr_t.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_t.items() if k != "transcripts"}})
    eval_engine.clear_sessions()
    del eval_engine
    eval_engine = None
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Step B: 4-Stream Teacher-Trajectory & Verified Top-64 Open-MOPD + Base Anchor
    print(f"[2B PostTrain V3.1] Step B: 4-Stream Top-64 Open-MOPD ({opd_steps} steps, batch=8)...", flush=True)
    s3_v31 = run_v31_ties_four_stream_mopd(
        model,
        tok,
        teacher_base_sd=ckpt_stage2_base_sd,
        teacher_sft_sd=ckpt_v3_sft_sd,
        teacher_tool_sd=ckpt_v3_spec_tool_sd,
        teacher_cot_sd=ckpt_v3_spec_cot_sd,
        base_episodes=base_pt_eps,
        ja_prose_episodes=ja_prose_eps,
        tool_episodes=tool_eps,
        cot_episodes=cot_eps,
        spec_tool_pool=spec_tool_pool,
        long_ctx_anchor=long_ctx_8k,
        steps=opd_steps,
        batch_size=(4 if args.smoke else 8),
        spec_a_rollouts_target=(8 if args.smoke else 160),
        context_length=(1024 if args.smoke else 1536),
        lr=1.8e-5,
        kl_weight=0.75,
        ce_weight=0.25,
        dloop_kl_weight=0.25,
        dloop_2_to_1_kl_weight=1.15,
        r1_easy_ce_weight=0.25,
        topk_distill=64,
        micro_batch_size=1,
        long_ctx_every=(2 if args.smoke else 10),
        long_ctx_weight=0.45,
        progress_every=(1 if args.smoke else 28),
        device=args.device,
        seed=20261401,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage3_v31_4stream_mopd_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del ckpt_v3_sft_sd, ckpt_v3_spec_tool_sd, ckpt_v3_spec_cot_sd
    gc.collect()

    s4_ckpt_path = out_dir / "ckpt_post4_consolidated_final.pt"
    s4_ckpt_info = _save_mixed_bf16_checkpoint(
        model,
        s4_ckpt_path,
        step=4,
        stage="post4_consolidated_final_v3_1",
        parent_checkpoint=str(v3_dir / "ckpt_v3_sft.pt"),
        base_shared_engram=ckpt_stage2_base_sd,
        verify_reload_strict=True,
        extra={"train_metrics": {k: v for k, v in s3_v31.items() if k != "telemetry"}},
    )
    del ckpt_stage2_base_sd
    gc.collect()

    # Consolidated Holdout, 32k Passkey, MCP, Math CoT, Calc-16 Evals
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
        ev_cw = evaluate_mcp_suite(model, tok, eval_calc_wp_tasks, active_loops=r_l, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
        calc_word_prob_eval[f"V3.1 Post-4 (@ R={r_l})"] = {k: v for k, v in ev_cw.items() if k != "transcripts"}

    # Stage 4c: T-Lens Probe + LOSO CV
    print("[2B PostTrain V3.1] Stage 4c: T-Lens Probe + Leave-One-Server-Out Threshold Calibration...", flush=True)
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

    # Fix 2: RPO Gear Router with R >= 2 Tool/<think> Guard
    print(f"[2B PostTrain V3.1] Stage 5a: Token-Free RPO Gear Router (R>=2 tool/think guard, {rpo_steps} steps)...", flush=True)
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
            task_id=f"rpo_instant_v31_{i}", split="train", category="direct_qa", subkind="instant_no_tool_sys",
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
        enforce_tool_think_r2_guard=True,
        prefer_r2_tech_explain=True,
        progress_every=(1 if args.smoke else 11),
        rollout_engine=eval_engine,
        device=args.device,
        seed=20261451,
    )
    if args.device.startswith("cuda"):
        stage_peak_vram["stage5a_rpo_v31_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    rpo_router = s5a_rpo.get("router")
    ood_easy = [t for t in ood_eval_tasks if t.category == "direct_qa"]
    ood_hard = [t for t in ood_eval_tasks if t.category in {"executable_2turn", "underspecified"}] + list(eval_math_suite_tasks[:4])
    s5a_rpo["ood_gear_routing"] = evaluate_rpo_gear_routing(
        model, tok, ood_easy, ood_hard, rpo_router=rpo_router, enforce_tool_think_r2_guard=True, device=args.device
    )
    tech_holdout_routing = evaluate_rpo_gear_routing(
        model, tok, tech_holdout_tasks[:16], ood_hard, rpo_router=rpo_router, enforce_tool_think_r2_guard=True, device=args.device
    )
    torch.save(
        {
            "format": "diffloop_rpo_gear_router_probe_v3_1",
            "token_free": True,
            "enforce_tool_think_r2_guard": True,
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

    # Fix 3: Report BOTH Ungated and Actionable T-Lens Intercept Gated MCP transparently
    tr_5a_ung = evaluate_mcp_suite(
        model, tok, train_val_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, enforce_tool_think_r2_guard=True, device=args.device, engine=eval_engine
    )
    od_5a_ung = evaluate_mcp_suite(
        model, tok, ood_eval_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, enforce_tool_think_r2_guard=True, device=args.device, engine=eval_engine
    )
    mcp_progression.append({"label": "Post-5 RPO Dynamic Gear (Ungated)", "train_val_mcp": {k: v for k, v in tr_5a_ung.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_5a_ung.items() if k != "transcripts"}})

    tr_5a_gat = evaluate_mcp_suite(
        model, tok, train_val_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, enforce_tool_think_r2_guard=True, t_lens_gate_bundle=tl_res, t_lens_gate_mode="intercept", device=args.device, engine=eval_engine
    )
    od_5a_gat = evaluate_mcp_suite(
        model, tok, ood_eval_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, enforce_tool_think_r2_guard=True, t_lens_gate_bundle=tl_res, t_lens_gate_mode="intercept", device=args.device, engine=eval_engine
    )
    mcp_progression.append({"label": "Post-5 RPO + T-Lens Gated", "train_val_mcp": {k: v for k, v in tr_5a_gat.items() if k != "transcripts"}, "ood_eval_mcp": {k: v for k, v in od_5a_gat.items() if k != "transcripts"}})

    hj_5a_r2 = evaluate_holdout_loss_and_bpb(model, holdout_ja_bin, tok, args.device, active_loops=2, context_length=1024, batch_size=4, num_batches=ja_batches, seed=20260629)
    s5a_rpo["rpo_bpb_drift_r2"] = round((hj_5a_r2["nll"] / (math.log(2.0) * JA_HOLDOUT_MANIFEST_BPT)) - s4_holdouts["holdout_ja"]["r2"]["bpb_manifest_bpt"], 5)

    math_cot_comparison["Post-5 RPO Dynamic"] = evaluate_math_cot_suite(
        model, tok, eval_math_suite_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, enforce_tool_think_r2_guard=True, device=args.device, engine=eval_engine
    )
    ev_cw_rpo = evaluate_mcp_suite(
        model, tok, eval_calc_wp_tasks, use_rpo_dynamic_gear=True, rpo_router=rpo_router, use_gear_tokens=False, forbid_gear_tokens=True, enforce_tool_think_r2_guard=True, device=args.device, engine=eval_engine
    )
    calc_word_prob_eval["V3.1 Post-5 RPO Dynamic"] = {k: v for k, v in ev_cw_rpo.items() if k != "transcripts"}

    qual_transcripts = _run_qualitative_transcripts_v3(
        model, eval_engine, tok, ood_eval_tasks, rpo_router, args.device, enforce_tool_think_r2_guard=True
    )

    # Stage 5b: Rare-Entity-Anchored 2-Layer EngramEdit
    print(f"[2B PostTrain V3.1] Stage 5b: Rare-Entity-Anchored 2-Layer EngramEdit ({ee_steps} steps)...", flush=True)
    eval_engine.clear_sessions()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    engrams = find_engram_modules(model)
    facts_v2 = build_synthetic_engram_edit_dataset_v2()
    bg_pretrain = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")[: (16_384 if args.smoke else 350_000)].astype(np.int64)
    ep_sample_toks = [tid for ep in episodes_all[: (64 if args.smoke else 3000)] for tid in ep.tokens]
    ep_flat = np.asarray(ep_sample_toks * (1 if args.smoke else 3), dtype=np.int64)
    combined_bg = np.concatenate([bg_pretrain, ep_flat])
    row_freqs_all = [estimate_ngram_row_frequencies(eng_m, combined_bg, max_tokens=len(combined_bg)) for eng_m in engrams]

    pre_ee_recall = evaluate_engram_edit_recall(model, tok, facts_v2, active_loops=2, device=args.device, eval_engine=eval_engine)
    pre_ee_ood = evaluate_mcp_suite(model, tok, ood_eval_tasks, active_loops=2, use_gear_tokens=False, forbid_gear_tokens=True, device=args.device, engine=eval_engine)
    pre_ee_bpb = float(s4_holdouts["holdout_ja"]["r2"]["bpb_manifest_bpt"]) + float(s5a_rpo["rpo_bpb_drift_r2"])

    ee_fit = fit_engram_edit_overlay(
        model, tok, facts_v2, row_freqs_all, lambda_0=6.0e-6, alpha=780.0, threshold_quantile=0.78, hot_power=2.0,
        steps=ee_steps, lr=ee_lr, prox_mult=0.015, max_row_norm=6.0, active_loops=2, device=args.device,
        pin_cpu=True, bg_tokens=combined_bg, require_rare_content_token=True, rare_token_quantile=0.72,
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
        stage_peak_vram["stage5b_engram_edit_v31_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    del eval_engine, model
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    print("[2B PostTrain V3.1] Stage 6: Inference Benchmark & H100 Immutability Audit...", flush=True)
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
        "reused_v3_dir": str(v3_dir),
        "tokenizer_parity": tok_parity,
        "h100_base_integrity_pre": integrity_pre,
        "h100_base_integrity_post": integrity_post,
        "total_wall_sec": round(time.time() - t_all, 2),
        "stage_peak_vram_gib": stage_peak_vram,
        "saved_checkpoints": {"ckpt_post4_consolidated_final": s4_ckpt_info},
        "ties_pre_mopd_holdout_ja_r2": ties_pre_mopd_hj_r2,
        "stage3_v31_mopd": {k: v for k, v in s3_v31.items() if k != "telemetry"},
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
    _write_eval_report_md_v31(results, v1_results, v2_results, v21_results, v3_results, out_md)
    _write_readme_md_v31(out_dir, results)
    print(f"[2B PostTrain V3.1] COMPLETE in {results['total_wall_sec']}s! Report: {out_md}", flush=True)


if __name__ == "__main__":
    main()
