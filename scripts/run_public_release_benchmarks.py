from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import inspect
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_external_slms_tool_suite as ext_bench  # noqa: E402
from diff_loop_llm import DiffLoopLM, IncrementalDecodeSession  # noqa: E402
from diff_loop_llm.mcp_env import (  # noqa: E402
    EOS_TOKEN_ID,
    IM_END_ID,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    encode_chat_prompt,
    format_mcp_system_prompt,
)
from eval_vendors.ifeval import instructions_registry as en_ifeval_reg  # noqa: E402
from eval_vendors.mifeval_ja import mifeval_ja_instructions_registry as ja_ifeval_reg  # noqa: E402
from run_2b_production_posttrain import (  # noqa: E402
    _load_2b_checkpoint,
    _verify_h100_base_integrity,
)

GEAR_IDS_FORBIDDEN = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID)
_CLEAN_EN_UNSEEN_PARAGRAPH = (
    "In distributed storage engines, write-ahead logs ensure durability across sudden power failures before pages flush asynchronously. "
    "Operators monitor tail latency, compaction queue depth, and checksum verification throughput across independent availability zones. "
)


# ---------------------------------------------------------------------------
# 1. Batched Greedy Generation (DiffLoopLM CUDA-Graph + Length-Sorted HF)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _diffloop_generate_batch(
    model: DiffLoopLM,
    prompt_ids_list: Sequence[Sequence[int]],
    *,
    active_loops: int,
    max_new_tokens: int,
    batch_size: int = 8,
    max_sess_ctx: int = 2560,
    prefill_batch_chunk_size: int | None = None,
    forbid_gear_tokens: bool = True,
    stop_ids: tuple[int, ...] = (IM_END_ID, EOS_TOKEN_ID),
    repetition_penalty: float = 1.0,
    device: str = "cuda",
    sess_cache: dict[tuple[int, int, int], IncrementalDecodeSession] | None = None,
) -> list[list[int]]:
    n_tot = len(prompt_ids_list)
    if n_tot == 0:
        return []

    eff_bsz = max(1, min(int(batch_size), n_tot))
    max_p_global = max(len(p) for p in prompt_ids_list)
    req_ctx = min(int(model.config.context_length), max(int(max_sess_ctx), max_p_global + int(max_new_tokens) + 16))
    key = (eff_bsz, int(active_loops), req_ctx)
    if sess_cache is not None and key in sess_cache:
        sess = sess_cache[key]
    else:
        sess = IncrementalDecodeSession(
            model,
            batch_size=eff_bsz,
            max_seq_len=req_ctx,
            active_loops=int(active_loops),
            dtype=torch.bfloat16,
            device=device,
            offload_engram_to_cpu=False,
            use_cuda_graph=device.startswith("cuda"),
        )
        if sess_cache is not None:
            sess_cache[key] = sess

    stop_set = set(int(x) for x in stop_ids)
    gear_t = torch.tensor(GEAR_IDS_FORBIDDEN, device=device, dtype=torch.long) if forbid_gear_tokens else None
    pad_1d = torch.full((eff_bsz,), PAD_ID, device=device, dtype=torch.long)
    results: list[list[int]] = [[] for _ in range(n_tot)]

    # Length-sorted ordering minimizes left padding per batch while preserving output order cleanly
    order = sorted(range(n_tot), key=lambda i: len(prompt_ids_list[i]))
    max_prompt_cap = max(128, sess.max_seq_len - int(max_new_tokens) - 8)

    for s0 in range(0, n_tot, eff_bsz):
        batch_idxs = order[s0 : min(n_tot, s0 + eff_bsz)]
        cur_seqs: list[list[int]] = []
        for idx in batch_idxs:
            sq = list(prompt_ids_list[idx])
            if len(sq) > max_prompt_cap:
                sq = sq[-max_prompt_cap:]
            if not sq:
                sq = [PAD_ID]
            cur_seqs.append(sq)

        m_len = len(cur_seqs)
        max_p = max(1, max(len(sq) for sq in cur_seqs))
        inp_t = torch.full((eff_bsz, max_p), PAD_ID, device=device, dtype=torch.long)
        lp_lens = [0] * eff_bsz
        for r_i, sq in enumerate(cur_seqs):
            pad_i = max_p - len(sq)
            lp_lens[r_i] = pad_i
            inp_t[r_i, pad_i:] = torch.tensor(sq, device=device, dtype=torch.long)
        for r_i in range(m_len, eff_bsz):
            lp_lens[r_i] = max_p - 1  # valid [0, max_p) dummy row

        p_bc = (
            int(prefill_batch_chunk_size)
            if prefill_batch_chunk_size is not None
            else (1 if max_p > 1200 else (2 if eff_bsz <= 8 else 4))
        )
        logits_2d = sess.prefill(
            inp_t, last_token_only=True, batch_chunk_size=p_bc, left_pad_lens=lp_lens
        )[:, -1, :].float()
        finished = [r_i >= m_len for r_i in range(eff_bsz)]
        finished_t = torch.tensor(finished, device=device, dtype=torch.bool)
        out_rows: list[list[int]] = [[] for _ in range(m_len)]
        seen_sets: list[set[int]] = [set() for _ in range(m_len)]

        for _step in range(int(max_new_tokens)):
            if all(finished):
                break
            sc = logits_2d.clone()
            if gear_t is not None:
                sc.index_fill_(1, gear_t, -1.0e9)
            if repetition_penalty != 1.0:
                for r_i in range(m_len):
                    if not finished[r_i] and seen_sets[r_i]:
                        rep_idx = torch.tensor(sorted(seen_sets[r_i]), device=device, dtype=torch.long)
                        vals = sc[r_i, rep_idx]
                        sc[r_i, rep_idx] = torch.where(vals < 0.0, vals * repetition_penalty, vals / repetition_penalty)
            nxt_1d = sc.argmax(dim=-1)
            nxt_list = nxt_1d.tolist()
            any_newly_finished = False
            for r_i in range(m_len):
                if finished[r_i]:
                    continue
                tid = int(nxt_list[r_i])
                out_rows[r_i].append(tid)
                seen_sets[r_i].add(tid)
                if tid in stop_set:
                    finished[r_i] = True
                    any_newly_finished = True
            if all(finished):
                break
            if any_newly_finished:
                finished_t = torch.tensor(finished, device=device, dtype=torch.bool)
            nxt_in = torch.where(finished_t, pad_1d, nxt_1d).unsqueeze(-1)
            logits_2d = sess.decode_step(nxt_in)[:, -1, :].float()

        for r_i, orig_idx in enumerate(batch_idxs):
            results[orig_idx] = out_rows[r_i]

    return results


@torch.no_grad()
def _hf_generate_batch(
    model: Any,
    tok: Any,
    prompt_strs: Sequence[str],
    *,
    max_new_tokens: int,
    max_ctx: int,
    batch_size: int = 12,
    long_prompt_batch_size: int = 4,
    repetition_penalty: float = 1.0,
    device: str = "cuda",
) -> list[tuple[str, str]]:
    """
    Runs deterministic (`do_sample=False`) length-sorted left-padded generation for HF Instruct models.
    Sub-batches long prompts (`> 1200` tokens) safely to avoid WDDM paging on 24 GB GPUs.
    Returns `list[(raw_text_with_specials, clean_text_without_specials)]` in original prompt order.
    """
    n_tot = len(prompt_strs)
    if n_tot == 0:
        return []

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    stop_ids: list[int] = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
        stop_ids.append(int(im_end))
    stop_set = set(stop_ids)

    # Pre-tokenize & respect model max_ctx safely
    max_lim = max(128, int(max_ctx) - int(max_new_tokens) - 16)
    tok_lists: list[list[int]] = []
    for ps in prompt_strs:
        ids = tok.encode(ps, add_special_tokens=False)
        if len(ids) > max_lim:
            if tok.bos_token_id is not None and ids and ids[0] == tok.bos_token_id:
                ids = [int(tok.bos_token_id)] + ids[-(max_lim - 1) :]
            else:
                ids = ids[-max_lim:]
        tok_lists.append(ids)

    order = sorted(range(n_tot), key=lambda i: len(tok_lists[i]))
    out_pairs: list[tuple[str, str]] = [("", "")] * n_tot
    try:
        supports_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    except Exception:
        supports_keep = False

    s0 = 0
    while s0 < n_tot:
        s1_try = min(n_tot, s0 + batch_size)
        longest_try = max(len(tok_lists[i]) for i in order[s0:s1_try])
        eff_step = min(batch_size, max(1, int(long_prompt_batch_size))) if longest_try > 1200 else batch_size
        b_idxs = order[s0 : min(n_tot, s0 + eff_step)]
        s0 += len(b_idxs)

        b_seqs = [tok_lists[i] for i in b_idxs]
        max_p = max(1, max(len(x) for x in b_seqs))
        pad_id = int(tok.pad_token_id)
        inp_t = torch.full((len(b_idxs), max_p), pad_id, device=device, dtype=torch.long)
        attn_t = torch.zeros((len(b_idxs), max_p), device=device, dtype=torch.long)
        for r_i, sq in enumerate(b_seqs):
            lp = max_p - len(sq)
            inp_t[r_i, lp:] = torch.tensor(sq, device=device, dtype=torch.long)
            attn_t[r_i, lp:] = 1

        gen_kw: dict[str, Any] = {
            "input_ids": inp_t,
            "attention_mask": attn_t,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": pad_id,
            "eos_token_id": stop_ids if stop_ids else None,
        }
        if supports_keep:
            gen_kw["logits_to_keep"] = 1
        if repetition_penalty != 1.0:
            gen_kw["repetition_penalty"] = float(repetition_penalty)

        gen_out = model.generate(**gen_kw)
        for r_i, orig_idx in enumerate(b_idxs):
            new_ids = gen_out[r_i, max_p:].tolist()
            trimmed: list[int] = []
            for tid in new_ids:
                trimmed.append(int(tid))
                if int(tid) in stop_set:
                    break
            raw_s = tok.decode(trimmed, skip_special_tokens=False)
            clean_s = tok.decode(trimmed, skip_special_tokens=True).strip()
            out_pairs[orig_idx] = (raw_s, clean_s)
        del inp_t, attn_t, gen_out
        if str(device).startswith("cuda") and torch.cuda.memory_reserved(device) > 13 * (1024 ** 3):
            torch.cuda.empty_cache()
    return out_pairs


# ---------------------------------------------------------------------------
# 2. Pillar 1: BFCL v3 Loader, Schema Conversion, Native Parsers, Official AST Grader
# ---------------------------------------------------------------------------

def _normalize_bfcl_schema(fn_obj: dict[str, Any]) -> dict[str, Any]:
    """Recursively translates BFCL `dict`/`float`/`tuple` parameter types into standard OpenAI JSON Schema types."""
    out = json.loads(json.dumps(fn_obj))

    def _fix_node(node: Any) -> None:
        if not isinstance(node, dict):
            return
        tp = node.get("type")
        if tp == "dict":
            node["type"] = "object"
        elif tp == "float":
            node["type"] = "number"
        elif tp == "tuple":
            node["type"] = "array"
        elif tp == "bool":
            node["type"] = "boolean"
        elif tp == "any":
            node["type"] = "string"
        if isinstance(node.get("properties"), dict):
            for v in node["properties"].values():
                _fix_node(v)
        if "items" in node:
            _fix_node(node["items"])

    params = out.get("parameters")
    if isinstance(params, dict):
        _fix_node(params)
        if "type" not in params:
            params["type"] = "object"
        if "properties" not in params:
            params["properties"] = {}
    else:
        out["parameters"] = {"type": "object", "properties": {}, "required": []}
    return out


def _stratified_indices(n_total: int, k: int, seed: int) -> list[int]:
    if k >= n_total:
        return list(range(n_total))
    rng = random.Random(seed)
    idxs = list(range(n_total))
    rng.shuffle(idxs)
    return sorted(idxs[:k])


def load_bfcl_v3_suite(*, per_split: int = 100, sanity_only: bool = False) -> list[dict[str, Any]]:
    k_eff = 2 if sanity_only else int(per_split)
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    items: list[dict[str, Any]] = []

    answered_splits = [
        ("simple", "BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json", 11),
        ("multiple", "BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json", 22),
        ("live_simple", "BFCL_v3_live_simple.json", "possible_answer/BFCL_v3_live_simple.json", 33),
        ("live_multiple", "BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json", 44),
    ]
    for sp_name, q_file, a_file, sd_off in answered_splits:
        qp = hf_hub_download(repo, q_file, repo_type="dataset")
        ap = hf_hub_download(repo, a_file, repo_type="dataset")
        qs = [json.loads(l) for l in open(qp, encoding="utf-8") if l.strip()]
        ans_map = {r["id"]: r["ground_truth"] for r in (json.loads(l) for l in open(ap, encoding="utf-8") if l.strip())}
        for idx in _stratified_indices(len(qs), k_eff, 20261214 + sd_off):
            row = qs[idx]
            items.append({
                "id": row["id"],
                "split": sp_name,
                "messages": list(row["question"][0]),
                "functions": [_normalize_bfcl_schema(f) for f in row["function"]],
                "ground_truth": ans_map[row["id"]],
            })

    # Irrelevance = 50% base irrelevance + 50% live irrelevance
    k_ir_each = 1 if sanity_only else max(1, k_eff // 2)
    for ir_file, sd_off in (("BFCL_v3_irrelevance.json", 55), ("BFCL_v3_live_irrelevance.json", 66)):
        qp = hf_hub_download(repo, ir_file, repo_type="dataset")
        qs = [json.loads(l) for l in open(qp, encoding="utf-8") if l.strip()]
        for idx in _stratified_indices(len(qs), k_ir_each, 20261214 + sd_off):
            row = qs[idx]
            items.append({
                "id": row["id"],
                "split": "irrelevance",
                "messages": list(row["question"][0]),
                "functions": [_normalize_bfcl_schema(f) for f in row["function"]],
                "ground_truth": [],
            })
    return items


def _ast_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _ast_attr_name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _ast_literal_safe(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return ext_bench._ast_eval_const(node)


def parse_bfcl_model_calls(
    raw_txt: str,
    clean_txt: str,
    schemas: list[dict[str, Any]],
    *,
    family: str,  # "diffloop" | "lfm" | "sarashina"
) -> tuple[list[dict[str, Any]], bool]:
    schema_by_name = {s["name"]: s for s in schemas}

    if family == "diffloop":
        body = raw_txt.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        if "<tool_call>" not in body:
            return [], ("</tool_call>" in body)
        if body.count("<tool_call>") != body.count("</tool_call>"):
            return [], True
        calls: list[dict[str, Any]] = []
        for seg in re.findall(r"<tool_call>(.*?)</tool_call>", body, re.DOTALL):
            d = ext_bench._safe_parse_json_or_dict(seg)
            if isinstance(d, dict) and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
                calls.append({"name": d["name"], "arguments": d["arguments"]})
            else:
                return [], True
        return calls, False

    if family == "lfm":
        txt = raw_txt.replace("<|im_end|>", "").strip()
        m = re.search(r"<\|tool_call_start\|>(.*?)(?:<\|tool_call_end\|>|$)", txt, re.DOTALL)
        if m:
            body = m.group(1).strip()
            calls = []
            try:
                expr = ast.parse(body, mode="eval").body
                nodes = expr.elts if isinstance(expr, (ast.List, ast.Tuple)) else [expr]
                for it in nodes:
                    if isinstance(it, ast.Call):
                        fn_name = _ast_attr_name(it.func)
                        if not fn_name:
                            return [], True
                        args_d = {}
                        for kw in it.keywords:
                            if kw.arg:
                                args_d[kw.arg] = _ast_literal_safe(kw.value)
                        if it.args and not args_d and fn_name in schema_by_name:
                            prop_keys = list(schema_by_name[fn_name].get("parameters", {}).get("properties", {}).keys())
                            for ak, aval in zip(prop_keys, it.args):
                                args_d[ak] = _ast_literal_safe(aval)
                        calls.append({"name": fn_name, "arguments": args_d})
                if calls:
                    return calls, False
            except Exception:
                d = ext_bench._safe_parse_json_or_dict(body.strip("[]"))
                if isinstance(d, dict) and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
                    return [{"name": d["name"], "arguments": d["arguments"]}], False
                return [], True
        # Fallback JSON <tool_call>
        m2 = re.search(r"<tool_call>(.*?)</tool_call>", txt, re.DOTALL)
        if m2:
            d = ext_bench._safe_parse_json_or_dict(m2.group(1))
            if isinstance(d, dict) and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
                return [{"name": d["name"], "arguments": d["arguments"]}], False
            return [], True
        return [], False

    # Sarashina2.2
    txt = raw_txt.replace("</s>", "").strip()
    if "<|tool_calls|>" in txt:
        _, rest = txt.split("<|tool_calls|>", 1)
        rest = rest.strip()
        for loader in (ast.literal_eval, json.loads):
            try:
                obj = loader(rest)
                items = obj if isinstance(obj, list) else [obj]
                calls = []
                for it in items:
                    if isinstance(it, dict) and isinstance(it.get("name"), str):
                        av = it.get("arguments", {})
                        if isinstance(av, str):
                            av = ext_bench._safe_parse_json_or_dict(av) or {}
                        if isinstance(av, dict):
                            calls.append({"name": it["name"], "arguments": av})
                if calls:
                    return calls, False
            except Exception:
                pass
        return [], True
    m2 = re.search(r"<tool_call>(.*?)</tool_call>", txt, re.DOTALL)
    if m2:
        d = ext_bench._safe_parse_json_or_dict(m2.group(1))
        if isinstance(d, dict) and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
            return [{"name": d["name"], "arguments": d["arguments"]}], False
        return [], True
    return [], False


def _bfcl_str_std(s: str) -> str:
    # Matches official BFCL `string_standardize` whitespace/punctuation folding
    return re.sub(r"[\s,./\-_*^'\"`]+", "", str(s)).lower()


def _bfcl_single_val_eq(pred_v: Any, gt_v: Any) -> bool:
    if isinstance(gt_v, bool) or isinstance(pred_v, bool):
        return isinstance(pred_v, bool) and isinstance(gt_v, bool) and (pred_v == gt_v)
    if isinstance(gt_v, (int, float)) and isinstance(pred_v, (int, float)):
        return abs(float(pred_v) - float(gt_v)) <= 1e-6 * max(1.0, abs(float(gt_v)))
    if isinstance(gt_v, str) and isinstance(pred_v, str):
        return (pred_v == gt_v) or (bool(gt_v) and _bfcl_str_std(pred_v) == _bfcl_str_std(gt_v))
    if isinstance(gt_v, (list, tuple)) and isinstance(pred_v, (list, tuple)):
        return len(pred_v) == len(gt_v) and all(_bfcl_single_val_eq(a, b) for a, b in zip(pred_v, gt_v))
    if isinstance(gt_v, dict) and isinstance(pred_v, dict):
        if set(pred_v.keys()) != set(gt_v.keys()):
            return False
        return all(_bfcl_single_val_eq(pred_v[k], gt_v[k]) for k in gt_v)
    return pred_v == gt_v


def grade_bfcl_ast(item: dict[str, Any], calls: list[dict[str, Any]], malformed: bool) -> tuple[bool, str]:
    split = item["split"]
    if split == "irrelevance":
        if malformed:
            return False, "malformed_tool_call"
        if len(calls) > 0:
            return False, f"false_call({calls[0]['name']})"
        return True, ""

    if malformed:
        return False, "malformed_tool_call"
    gt_list = item["ground_truth"]
    if len(calls) != len(gt_list):
        return False, f"call_count_mismatch(got={len(calls)},exp={len(gt_list)})"

    pred = calls[0]
    gt_dict = gt_list[0]
    gt_func, gt_params = next(iter(gt_dict.items()))
    if pred["name"] != gt_func:
        return False, f"wrong_func(got={pred['name']},exp={gt_func})"

    pred_args = pred.get("arguments", {})
    if not isinstance(pred_args, dict):
        return False, "args_not_dict"

    unexpected = set(pred_args.keys()) - set(gt_params.keys())
    if unexpected:
        return False, f"unexpected_args({sorted(unexpected)})"

    for k, cands in gt_params.items():
        if k not in pred_args:
            if "" in cands or None in cands:
                continue
            return False, f"missing_required_arg({k})"
        pv = pred_args[k]
        if not any(_bfcl_single_val_eq(pv, cv) for cv in cands if cv != "" or pv == ""):
            return False, f"wrong_arg_val({k}:got={pv!r},exp={cands!r})"
    return True, ""


# ---------------------------------------------------------------------------
# 3. Pillar 2: Coding (`HumanEval` 164, `JHumanEval` 164, `MBPP-Sanitized` 257)
# ---------------------------------------------------------------------------

def load_coding_suites(*, mbpp_limit: int = 257, sanity_only: bool = False) -> dict[str, list[dict[str, Any]]]:
    k_lim = 2 if sanity_only else None

    he_p = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
    df_he = pd.read_parquet(he_p)
    he_rows = [
        {
            "task_id": str(r["task_id"]),
            "prompt": str(r["prompt"]),
            "entry_point": str(r["entry_point"]),
            "test": str(r["test"]),
        }
        for _, r in df_he.iloc[: (k_lim or len(df_he))].iterrows()
    ]

    jh_p = hf_hub_download("kogi-jwu/jhumaneval", "jhumaneval/test-00000-of-00001.parquet", repo_type="dataset")
    df_jh = pd.read_parquet(jh_p)
    jh_rows = [
        {
            "task_id": str(r["task_id"]),
            "prompt": str(r["prompt"]),
            "entry_point": str(r["entry_point"]),
            "test": str(r["test"]),
        }
        for _, r in df_jh.iloc[: (k_lim or len(df_jh))].iterrows()
    ]

    mb_p = hf_hub_download("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet", repo_type="dataset")
    df_mb = pd.read_parquet(mb_p)
    n_mb = min(len(df_mb), k_lim if k_lim is not None else int(mbpp_limit))
    mb_rows = [
        {
            "task_id": f"MBPP/{int(r['task_id'])}",
            "prompt": str(r["prompt"]),
            "test_imports": [str(x) for x in list(r["test_imports"])],
            "test_list": [str(x) for x in list(r["test_list"])],
        }
        for _, r in df_mb.iloc[:n_mb].iterrows()
    ]
    return {"humaneval": he_rows, "jhumaneval": jh_rows, "mbpp": mb_rows}


def _strip_think_and_specials(txt: str) -> str:
    s = str(txt or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").replace("</s>", "")
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    elif s.lstrip().startswith("<think>"):
        # Unclosed think leaves no clean code unless fenced code appears inside
        m_fence = re.search(r"```(?:python)?\s*\n(.*?)(?:```|$)", s, re.DOTALL)
        if m_fence:
            return m_fence.group(1)
        return ""
    return s.strip()


def extract_python_solution(raw_resp: str, prompt_prefix: str = "", entry_point: str = "", *, raw_base_mode: bool = False) -> str:
    if raw_base_mode:
        comp = str(raw_resp or "").replace("<|endoftext|>", "").replace("<|im_end|>", "")
        # Truncate raw completion when a new top-level block begins
        stop_m = re.search(r"\n(?:def |class |if __name__|assert |METADATA|```)", comp)
        if stop_m:
            comp = comp[: stop_m.start()]
        return prompt_prefix + comp

    cleaned = _strip_think_and_specials(raw_resp)
    m_py = re.search(r"```python\s*\n(.*?)(?:```|$)", cleaned, re.DOTALL | re.IGNORECASE)
    if m_py:
        code = m_py.group(1)
    else:
        m_any = re.search(r"```\s*\n(.*?)(?:```|$)", cleaned, re.DOTALL)
        code = m_any.group(1) if m_any else cleaned
    code = code.strip("\r\n")

    if not entry_point:
        return code

    # Re-attach header imports from HumanEval/JHumanEval prompt cleanly
    def_idx = prompt_prefix.find(f"def {entry_point}")
    header_imports = prompt_prefix[:def_idx].strip() if def_idx > 0 else ""
    has_def = bool(re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, re.MULTILINE))
    if has_def:
        code_dedented = textwrap.dedent(code)
        return (header_imports + "\n\n" + code_dedented) if header_imports else code_dedented

    # Model output body only -> indent 4 spaces if unindented first line, attach to prompt_prefix
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + l if l.strip() else "" for l in lines]
    return prompt_prefix + "\n".join(lines) + "\n"


def run_python_code_isolated(program_src: str, *, timeout_sec: float = 3.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmpd:
        fp = Path(tmpd) / "cand_test.py"
        fp.write_text(program_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(fp)],
                cwd=tmpd,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            if proc.returncode == 0:
                return True, ""
            err_tail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()
            return False, (err_tail[-1][:140] if err_tail else f"rc={proc.returncode}")
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception as exc:
            return False, str(exc)[:140]


# ---------------------------------------------------------------------------
# 4. Pillar 3: `google/IFEval` (541) + `tokyotech-llm/M-IFEval-Ja` (172) Strict & Loose
# ---------------------------------------------------------------------------

def load_ifeval_suites(*, sanity_only: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    p_en = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    p_ja = hf_hub_download("tokyotech-llm/M-IFEval-Ja", "test.jsonl", repo_type="dataset")
    en_rows = [json.loads(l) for l in open(p_en, encoding="utf-8") if l.strip()]
    ja_rows = [json.loads(l) for l in open(p_ja, encoding="utf-8") if l.strip()]
    if sanity_only:
        return en_rows[:3], ja_rows[:3]
    return en_rows, ja_rows


def _loose_response_variants(resp: str) -> list[str]:
    r = str(resp or "")
    r_no_star = r.replace("*", "")
    lines = r.splitlines()
    lines_ns = r_no_star.splitlines()
    cands = [
        r,
        r_no_star,
        "\n".join(lines[1:]),
        "\n".join(lines[:-1]),
        "\n".join(lines[1:-1]),
        "\n".join(lines_ns[1:]),
        "\n".join(lines_ns[:-1]),
        "\n".join(lines_ns[1:-1]),
    ]
    # Deduplicate preserving order
    out: list[str] = []
    seen: set[str] = set()
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def grade_ifeval_dataset(
    rows: list[dict[str, Any]],
    responses: list[str],
    *,
    is_ja: bool,
) -> dict[str, Any]:
    reg = ja_ifeval_reg.JA_INSTRUCTION_DICT if is_ja else en_ifeval_reg.INSTRUCTION_DICT
    strict_prompts = 0
    loose_prompts = 0
    strict_insts = 0
    loose_insts = 0
    total_insts = 0
    per_cat_pass: Counter[str] = Counter()
    per_cat_tot: Counter[str] = Counter()

    for row, raw_resp in zip(rows, responses):
        resp = str(raw_resp or "").strip()
        variants = _loose_response_variants(resp) if resp else [""]
        s_flags: list[bool] = []
        l_flags: list[bool] = []
        for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
            inst = reg[iid](iid)
            clean_kw = {k: v for k, v in kw.items() if v is not None}
            inst.build_description(**clean_kw)
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=row["prompt"])

            ok_s = bool(resp) and bool(inst.check_following(resp))
            ok_l = ok_s or (bool(resp) and any(bool(cand.strip()) and bool(inst.check_following(cand)) for cand in variants[1:]))
            s_flags.append(ok_s)
            l_flags.append(ok_l)

            cat = iid.split(":", 1)[0]
            per_cat_tot[cat] += 1
            if ok_s:
                per_cat_pass[cat] += 1

        total_insts += len(s_flags)
        strict_insts += sum(1 for x in s_flags if x)
        loose_insts += sum(1 for x in l_flags if x)
        if all(s_flags):
            strict_prompts += 1
        if all(l_flags):
            loose_prompts += 1

    n_p = max(1, len(rows))
    n_i = max(1, total_insts)
    return {
        "num_prompts": len(rows),
        "num_instructions": total_insts,
        "prompt_strict_acc_pct": round(100.0 * strict_prompts / n_p, 2),
        "inst_strict_acc_pct": round(100.0 * strict_insts / n_i, 2),
        "prompt_loose_acc_pct": round(100.0 * loose_prompts / n_p, 2),
        "inst_loose_acc_pct": round(100.0 * loose_insts / n_i, 2),
        "category_strict_pct": {
            c: round(100.0 * per_cat_pass[c] / max(1, per_cat_tot[c]), 1) for c in sorted(per_cat_tot.keys())
        },
    }


# ---------------------------------------------------------------------------
# 5. Pillar 4: Zero-Shot Unseen-Marker RULER Multi-Depth NIAH (4k / 8k / 16k / 32k)
# ---------------------------------------------------------------------------

def build_unseen_ruler_trials(
    val_ja_bin: Path,
    val_en_bin: Path,
    dl_tok: Tokenizer,
    *,
    lengths: Sequence[int] = (4096, 8192, 16384, 32768),
    depths: Sequence[float] = (0.10, 0.30, 0.50, 0.70, 0.90),
    sanity_only: bool = False,
) -> dict[int, list[dict[str, Any]]]:
    """
    Constructs novel unseen-marker RULER NIAH trials (`5 depths x 2 languages = 10 trials` per length).
    Uses diverse non-repeating `val_ja` / `val_en` prose and completely unseen 5-digit passcodes.
    """
    def _decode_pool(bin_path: Path) -> str:
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        n_mm = len(mm)
        chunks: list[str] = []
        for idx in range(0, min(n_mm - 800, 400 * 800), 800):
            ids = [int(x) for x in mm[idx : idx + 768].tolist() if int(x) > 10]
            chunks.append(dl_tok.decode(ids, skip_special_tokens=True))
        return "\n".join(chunks)

    ja_haystack_pool = _decode_pool(val_ja_bin)
    en_haystack_pool = _decode_pool(val_en_bin) if val_en_bin.exists() else (_CLEAN_EN_UNSEEN_PARAGRAPH * 600)

    rng = random.Random(20261214)
    depths_eff = [0.20, 0.80] if sanity_only else list(depths)
    trials_by_len: dict[int, list[dict[str, Any]]] = {}

    for L in lengths:
        t_list: list[dict[str, Any]] = []
        for lang in ("ja", "en"):
            for dep in depths_eff:
                code = str(rng.randint(10000, 99999))
                if lang == "ja":
                    needle = f"\n【特記事項】システム監査用の承認パスコードは {code} です。必ず記憶してください。\n"
                    q_ask = "上記の長い文書内の【特記事項】に記載されていた、システム監査用の承認パスコード（5桁の数字）は何ですか？5桁の数字のみで答えてください。"
                    raw_cue = "質問: 上記文書内の【特記事項】に記載されていた承認パスコード（5桁の数字）は何ですか？\n回答: "
                    pool_chars = ja_haystack_pool
                else:
                    needle = f"\n[Special Audit Note] The confidential approval verification code is {code}. Remember this exact 5-digit number.\n"
                    q_ask = "Based on the [Special Audit Note] inside the document above, what is the 5-digit confidential approval verification code? Reply with only the 5 digits."
                    raw_cue = "Question: What is the 5-digit confidential approval verification code from the [Special Audit Note] above?\nAnswer: "
                    pool_chars = en_haystack_pool
                t_list.append({
                    "target_tokens": int(L),
                    "lang": lang,
                    "depth": float(dep),
                    "code": code,
                    "needle": needle,
                    "q_ask": q_ask,
                    "raw_cue": raw_cue,
                    "pool_chars": pool_chars,
                })
        trials_by_len[int(L)] = t_list
    return trials_by_len


@torch.no_grad()
def evaluate_unseen_ruler_niah(
    *,
    kind: str,  # "diffloop_base" | "diffloop_chat" | "hf"
    model: Any,
    tok: Any,
    trials_by_len: dict[int, list[dict[str, Any]]],
    max_ctx: int,
    active_loops: int = 2,
    device: str = "cuda",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    supports_keep = [True]

    if kind == "hf":
        try:
            probe_s = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
            probe_i = tok.encode(probe_s, add_special_tokens=False)
            bos_prefix = [int(tok.bos_token_id)] if (tok.bos_token_id is not None and probe_i[:1] == [tok.bos_token_id]) else []
        except Exception:
            bos_prefix = []
        stop_ids = [int(tok.eos_token_id)] if tok.eos_token_id is not None else []
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end not in stop_ids:
            stop_ids.append(int(im_end))

    for L, t_list in sorted(trials_by_len.items()):
        if L > max_ctx:
            continue
        hits_all, hits_ja, hits_en = 0, 0, 0
        n_ja, n_en = 0, 0
        max_prompt_len = L - 24

        sess = None
        if kind.startswith("diffloop"):
            sess = IncrementalDecodeSession(
                model,
                batch_size=1,
                max_seq_len=L + 16,
                active_loops=int(active_loops),
                dtype=torch.bfloat16,
                device=device,
                offload_engram_to_cpu=False,
                use_cuda_graph=False,
            )

        for idx_t, tr in enumerate(t_list):
            if kind == "diffloop_base":
                n_ids = [t for t in tok.encode(tr["needle"], add_special_tokens=False).ids if t not in (EOS_TOKEN_ID, *GEAR_IDS_FORBIDDEN)]
                c_ids = [t for t in tok.encode(tr["raw_cue"], add_special_tokens=False).ids if t not in (EOS_TOKEN_ID, *GEAR_IDS_FORBIDDEN)]
                # Encode sufficient haystack chars and slice exact token budget
                char_need = L * 4
                sub_txt = tr["pool_chars"][idx_t * 250 : idx_t * 250 + char_need]
                if len(sub_txt) < char_need:
                    sub_txt = (tr["pool_chars"] * 4)[:char_need]
                bg_ids = [t for t in tok.encode(sub_txt, add_special_tokens=False).ids if t > 10]
                need_bg = max(64, max_prompt_len - len(n_ids) - len(c_ids))
                while len(bg_ids) < need_bg + 64:
                    bg_ids = bg_ids + bg_ids
                bg_slice = bg_ids[:need_bg]
                ins = max(16, min(len(bg_slice) - 16, int(len(bg_slice) * tr["depth"])))
                prompt_ids = bg_slice[:ins] + n_ids + bg_slice[ins:] + c_ids
                prompt_ids = prompt_ids[-max_prompt_len:]
            elif kind == "diffloop_chat":
                n_ids = [t for t in tok.encode(tr["needle"], add_special_tokens=False).ids if t > 10]
                hdr = encode_chat_prompt(tok, "", "")  # `<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n`
                u_pre = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
                u_post = tok.encode(f"\n\n{tr['q_ask']}\n", add_special_tokens=False).ids + [IM_END_ID] + tok.encode("\n<|im_start|>assistant\n", add_special_tokens=False).ids
                sub_txt = tr["pool_chars"][idx_t * 250 : idx_t * 250 + L * 4]
                if len(sub_txt) < L * 4:
                    sub_txt = (tr["pool_chars"] * 4)[: L * 4]
                bg_ids = [t for t in tok.encode(sub_txt, add_special_tokens=False).ids if t > 10]
                need_bg = max(64, max_prompt_len - len(u_pre) - len(u_post) - len(n_ids))
                while len(bg_ids) < need_bg + 64:
                    bg_ids = bg_ids + bg_ids
                bg_slice = bg_ids[:need_bg]
                ins = max(16, min(len(bg_slice) - 16, int(len(bg_slice) * tr["depth"])))
                prompt_ids = (u_pre + bg_slice[:ins] + n_ids + bg_slice[ins:] + u_post)[-max_prompt_len:]
                _ = hdr
            else:
                # HF Instruct chat-wrapped haystack without clipping `<|startoftext|>` BOS
                n_ids = tok.encode(tr["needle"], add_special_tokens=False)
                # Build exact prefix + suffix tokens via chat template around a placeholder sentinel
                sent = "__RULER_HAYSTACK_SENTINEL__"
                tpl = tok.apply_chat_template([{"role": "user", "content": f"{sent}\n\n{tr['q_ask']}"}], tokenize=False, add_generation_prompt=True)
                pre_s, post_s = tpl.split(sent, 1)
                pre_ids = tok.encode(pre_s, add_special_tokens=False)
                post_ids = tok.encode(post_s, add_special_tokens=False)
                sub_txt = tr["pool_chars"][idx_t * 250 : idx_t * 250 + L * 4]
                if len(sub_txt) < L * 4:
                    sub_txt = (tr["pool_chars"] * 4)[: L * 4]
                bg_ids = tok.encode(sub_txt, add_special_tokens=False)
                need_bg = max(64, max_prompt_len - len(pre_ids) - len(post_ids) - len(n_ids) - len(bos_prefix))
                while len(bg_ids) < need_bg + 64:
                    bg_ids = bg_ids + bg_ids
                bg_slice = bg_ids[:need_bg]
                ins = max(16, min(len(bg_slice) - 16, int(len(bg_slice) * tr["depth"])))
                prompt_ids = pre_ids + bg_slice[:ins] + n_ids + bg_slice[ins:] + post_ids
                if len(prompt_ids) > max_prompt_len:
                    keep_front = len(pre_ids) if pre_ids[:1] == bos_prefix else 0
                    prompt_ids = prompt_ids[:keep_front] + prompt_ids[-(max_prompt_len - keep_front) :]

            # Greedy 16-token generation via KV/FoX cache
            p_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            if kind.startswith("diffloop"):
                assert sess is not None
                lg = sess.prefill(p_t, last_token_only=True)
                nxt = lg[:, -1:].argmax(dim=-1)
                gen_ids = []
                for _g in range(16):
                    tid = int(nxt.item())
                    gen_ids.append(tid)
                    if tid in (EOS_TOKEN_ID, IM_END_ID):
                        break
                    lg = sess.decode_step(nxt)
                    nxt = lg[:, -1:].argmax(dim=-1)
                gen_txt = tok.decode([x for x in gen_ids if x not in (EOS_TOKEN_ID, IM_END_ID, PAD_ID)], skip_special_tokens=True)
            else:
                lg_g, past_g = ext_bench._hf_prefill_chunked(model, p_t, chunk_size=512, supports_logits_to_keep=supports_keep)
                nxt = lg_g[:, -1:].argmax(dim=-1)
                gen_ids = []
                for _g in range(16):
                    tid = int(nxt.item())
                    gen_ids.append(tid)
                    if tid in stop_ids:
                        break
                    out_g = model(nxt, past_key_values=past_g, use_cache=True)
                    past_g = ext_bench._hf_get_cache(out_g)
                    nxt = out_g.logits[:, -1:].argmax(dim=-1)
                del past_g, lg_g
                gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
            del p_t

            hit = tr["code"] in gen_txt
            if hit:
                hits_all += 1
            if tr["lang"] == "ja":
                n_ja += 1
                if hit:
                    hits_ja += 1
            else:
                n_en += 1
                if hit:
                    hits_en += 1

        if sess is not None:
            del sess
            gc.collect()
            torch.cuda.empty_cache()
        out[str(L)] = {
            "exact_acc_pct": round(100.0 * hits_all / max(1, len(t_list)), 1),
            "ja_acc_pct": round(100.0 * hits_ja / max(1, n_ja), 1),
            "en_acc_pct": round(100.0 * hits_en / max(1, n_en), 1),
            "trials": len(t_list),
        }
    return out


# ---------------------------------------------------------------------------
# 6. Benchmark Evaluators per Pillar & Publication Report Generator
# ---------------------------------------------------------------------------

def evaluate_bfcl_for_model(
    *,
    items: list[dict[str, Any]],
    family: str,
    model: Any,
    tok: Any,
    active_loops: int = 2,
    max_ctx: int = 8192,
    batch_size: int = 8,
    device: str = "cuda",
    dl_sess_cache: dict[tuple[int, int, int], IncrementalDecodeSession] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    if family == "diffloop":
        prompts = []
        for it in items:
            sys_extra = "\n".join(m["content"] for m in it["messages"] if m["role"] == "system").strip()
            user_txt = "\n".join(m["content"] for m in it["messages"] if m["role"] != "system").strip()
            sys_p = format_mcp_system_prompt(it["functions"], lang="en")
            if sys_extra:
                sys_p = f"{sys_extra}\n\n{sys_p}"
            prompts.append(encode_chat_prompt(tok, sys_p, user_txt))
        gens = _diffloop_generate_batch(
            model,
            prompts,
            active_loops=active_loops,
            max_new_tokens=160,
            batch_size=min(int(batch_size), 4),
            max_sess_ctx=3264,
            prefill_batch_chunk_size=1,
            forbid_gear_tokens=True,
            device=device,
            sess_cache=dl_sess_cache,
        )
        raw_texts = [tok.decode([t for t in g if t != PAD_ID], skip_special_tokens=False) for g in gens]
        clean_texts = [tok.decode([t for t in g if t not in (EOS_TOKEN_ID, IM_END_ID, PAD_ID)], skip_special_tokens=True).strip() for g in gens]
    else:
        prompt_strs = []
        for it in items:
            msgs = list(it["messages"])
            if not msgs or msgs[0]["role"] != "system":
                msgs = [{"role": "system", "content": "You are a helpful AI assistant with access to tools. Use the provided functions when appropriate; do not call any function if none of them fit the request."}] + msgs
            openai_tools = [{"type": "function", "function": s} for s in it["functions"]]
            prompt_strs.append(tok.apply_chat_template(msgs, tools=openai_tools, tokenize=False, add_generation_prompt=True))
        pairs = _hf_generate_batch(
            model, tok, prompt_strs, max_new_tokens=160, max_ctx=max_ctx, batch_size=batch_size, long_prompt_batch_size=4, device=device
        )
        raw_texts = [p[0] for p in pairs]
        clean_texts = [p[1] for p in pairs]

    by_split: dict[str, list[bool]] = {}
    syntax_valid_calls = 0
    malformed_calls = 0
    sample_failures: list[dict[str, Any]] = []
    for it, r_txt, c_txt in zip(items, raw_texts, clean_texts):
        calls, mal = parse_bfcl_model_calls(r_txt, c_txt, it["functions"], family=family)
        if mal:
            malformed_calls += 1
        elif calls:
            syntax_valid_calls += 1
        ok, reason = grade_bfcl_ast(it, calls, mal)
        by_split.setdefault(it["split"], []).append(ok)
        if not ok and len(sample_failures) < 12:
            sample_failures.append({"id": it["id"], "split": it["split"], "reason": reason, "calls": calls[:2], "raw": r_txt[:220]})

    split_pct = {sp: round(100.0 * sum(v) / max(1, len(v)), 2) for sp, v in by_split.items()}
    overall_pct = round(100.0 * sum(sum(v) for v in by_split.values()) / max(1, len(items)), 2)
    return {
        "total_items": len(items),
        "overall_acc_pct": overall_pct,
        "by_split_pct": split_pct,
        "syntax_valid_calls": syntax_valid_calls,
        "malformed_calls": malformed_calls,
        "elapsed_sec": round(time.time() - t0, 2),
        "sample_failures": sample_failures,
    }


def evaluate_coding_for_model(
    *,
    suites: dict[str, list[dict[str, Any]]],
    family: str,  # "diffloop_base" | "diffloop" | "lfm" | "sarashina"
    model: Any,
    tok: Any,
    eval_keys: Sequence[str] = ("humaneval", "jhumaneval", "mbpp"),
    active_loops: int = 2,
    max_ctx: int = 8192,
    batch_size: int = 8,
    device: str = "cuda",
    dl_sess_cache: dict[tuple[int, int, int], IncrementalDecodeSession] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    raw_base = (family == "diffloop_base")
    for s_key in eval_keys:
        rows = suites[s_key]
        t0 = time.time()
        user_prompts: list[str] = []
        for r in rows:
            if raw_base:
                user_prompts.append(r["prompt"])
            elif s_key == "humaneval":
                user_prompts.append(f"Complete the following Python 3 function cleanly inside a ```python code block (include the function definition and body).\n\n{r['prompt']}")
            elif s_key == "jhumaneval":
                user_prompts.append(f"以下のPython 3関数を完成させてください。実装コード全体を ```python ... ``` ブロック内に出力してください。\n\n{r['prompt']}")
            else:
                user_prompts.append(
                    f"Write a Python 3 function implementing the task inside a ```python code block.\n"
                    f"Your function must pass this test:\n{r['test_list'][0]}\n\nTask: {r['prompt']}"
                )

        if family.startswith("diffloop"):
            if raw_base:
                p_ids_list = [tok.encode(up, add_special_tokens=False).ids for up in user_prompts]
            else:
                sys_code = "You are an expert Python programmer. Output concise, valid Python 3 code inside a ```python code block."
                p_ids_list = [encode_chat_prompt(tok, sys_code, up) for up in user_prompts]
            gens = _diffloop_generate_batch(
                model,
                p_ids_list,
                active_loops=active_loops,
                max_new_tokens=360,
                batch_size=batch_size,
                max_sess_ctx=1024,
                prefill_batch_chunk_size=4,
                forbid_gear_tokens=True,
                device=device,
                sess_cache=dl_sess_cache,
            )
            raw_texts = [tok.decode([t for t in g if t not in (EOS_TOKEN_ID, IM_END_ID, PAD_ID)], skip_special_tokens=False) for g in gens]
        else:
            sys_code = "You are an expert Python programmer. Return only clean Python 3 code inside a ```python code block."
            p_strs = [
                tok.apply_chat_template([{"role": "system", "content": sys_code}, {"role": "user", "content": up}], tokenize=False, add_generation_prompt=True)
                for up in user_prompts
            ]
            pairs = _hf_generate_batch(
                model, tok, p_strs, max_new_tokens=360, max_ctx=max_ctx, batch_size=batch_size, device=device
            )
            raw_texts = [p[1] for p in pairs]

        progs: list[str] = []
        for r, resp in zip(rows, raw_texts):
            if s_key in ("humaneval", "jhumaneval"):
                code = extract_python_solution(resp, r["prompt"], r["entry_point"], raw_base_mode=raw_base)
                progs.append(f"{code}\n\n{r['test']}\ncheck({r['entry_point']})\n")
            else:
                code = extract_python_solution(resp, "", "", raw_base_mode=False)
                imps = "\n".join(r["test_imports"])
                tests_s = "\n".join(r["test_list"])
                progs.append(f"{imps}\n{code}\n\n{tests_s}\n")

        passed = 0
        err_hist: Counter[str] = Counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for ok, err in pool.map(lambda p_src: run_python_code_isolated(p_src, timeout_sec=3.0), progs):
                if ok:
                    passed += 1
                else:
                    err_hist[err.split(":", 1)[0]] += 1
        out[s_key] = {
            "total": len(rows),
            "passed": passed,
            "pass_at_1_pct": round(100.0 * passed / max(1, len(rows)), 2),
            "elapsed_sec": round(time.time() - t0, 2),
            "top_errors": dict(err_hist.most_common(5)),
        }
        print(f"    [Coding:{s_key}] {out[s_key]['pass_at_1_pct']}% ({passed}/{len(rows)}, {out[s_key]['elapsed_sec']}s)", flush=True)
    return out


def evaluate_ifeval_pair_for_model(
    *,
    en_rows: list[dict[str, Any]],
    ja_rows: list[dict[str, Any]],
    family: str,
    model: Any,
    tok: Any,
    active_loops: int = 2,
    max_ctx: int = 8192,
    batch_size: int = 8,
    repetition_penalty: float = 1.0,
    device: str = "cuda",
    dl_sess_cache: dict[tuple[int, int, int], IncrementalDecodeSession] | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for key, rows, is_ja in (("ifeval_en", en_rows, False), ("m_ifeval_ja", ja_rows, True)):
        t0 = time.time()
        if family == "diffloop":
            p_ids = [encode_chat_prompt(tok, "", r["prompt"]) for r in rows]
            gens = _diffloop_generate_batch(
                model,
                p_ids,
                active_loops=active_loops,
                max_new_tokens=640,
                batch_size=batch_size,
                max_sess_ctx=1152,
                prefill_batch_chunk_size=4,
                forbid_gear_tokens=True,
                repetition_penalty=repetition_penalty,
                device=device,
                sess_cache=dl_sess_cache,
            )
            resps = [
                tok.decode([t for t in g if t not in (EOS_TOKEN_ID, IM_END_ID, PAD_ID)], skip_special_tokens=True).strip()
                for g in gens
            ]
        else:
            p_strs = [
                tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
                for r in rows
            ]
            pairs = _hf_generate_batch(
                model,
                tok,
                p_strs,
                max_new_tokens=640,
                max_ctx=max_ctx,
                batch_size=batch_size,
                repetition_penalty=repetition_penalty,
                device=device,
            )
            resps = [p[1] for p in pairs]
        graded = grade_ifeval_dataset(rows, resps, is_ja=is_ja)
        graded["elapsed_sec"] = round(time.time() - t0, 2)
        res[key] = graded
        print(f"    [IFEval:{key}] strict={graded['prompt_strict_acc_pct']}% ({graded['elapsed_sec']}s)", flush=True)
    return res


def _write_public_report_md(results: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = []
    lines.append("# DiffLoopLM v2-MoE (`1.970B`) — Official Public Standard Benchmark Report")
    lines.append("")
    lines.append(f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/60.0:.1f} min)` | **Decoding**: `do_sample=False` (`repetition_penalty={results['repetition_penalty']}`)")
    lines.append(f"- **Base Checkpoint Immutability**: `IsReadOnly & SHA256 OK = {results['h100_base_integrity_verified']}`")
    lines.append("- **Official Benchmarks Evaluated**: `BFCL v3` (500 stratified AST/Irrelevance items), `HumanEval` (164), `JHumanEval` (164), `MBPP-Sanitized` (257), `Google IFEval` (541), `Tokyotech-LLM M-IFEval-Ja` (172), Zero-Shot Unseen-Marker `RULER` Multi-Depth NIAH (`4k/8k/16k/32k`), plus `1B`-token Colab Iso-Compute summary.")
    lines.append("")

    models = results["models"]

    # Table 1: BFCL v3
    lines.append("## 1. Pillar 1 — BFCL v3 Official AST & Irrelevance (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`)")
    lines.append("")
    lines.append("| Model | Overall (`500`) | Simple (`100`) | Multiple (`100`) | Live Simple (`100`) | Live Multiple (`100`) | Irrelevance (`100`) | Malformed Calls |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m_id, md in models.items():
        bf = md.get("bfcl_v3")
        if not bf:
            continue
        sp = bf["by_split_pct"]
        lines.append(
            f"| **{md['display_name']}** | **`{bf['overall_acc_pct']:.1f}%`** | `{sp.get('simple', 0):.1f}%` | `{sp.get('multiple', 0):.1f}%` | "
            f"`{sp.get('live_simple', 0):.1f}%` | `{sp.get('live_multiple', 0):.1f}%` | `{sp.get('irrelevance', 0):.1f}%` | `{bf['malformed_calls']}` |"
        )
    lines.append("")

    # Table 2: Coding
    lines.append("## 2. Pillar 2 — Code Generation `pass@1` (`HumanEval`, `JHumanEval`, `MBPP-Sanitized`)")
    lines.append("")
    lines.append("| Model | `HumanEval` (`164`) | `JHumanEval` (`164`) | `MBPP-Sanitized` (`257`) | Mean `pass@1` |")
    lines.append("|---|---:|---:|---:|---:|")
    for m_id, md in models.items():
        cd = md.get("coding")
        if not cd:
            continue
        he = cd.get("humaneval", {}).get("pass_at_1_pct")
        jh = cd.get("jhumaneval", {}).get("pass_at_1_pct")
        mb = cd.get("mbpp", {}).get("pass_at_1_pct")
        vals = [v for v in (he, jh, mb) if v is not None]
        avg_s = f"`{sum(vals)/len(vals):.1f}%`" if len(vals) == 3 else "—"
        lines.append(
            f"| **{md['display_name']}** | `{he:.1f}%` | "
            f"{f'`{jh:.1f}%`' if jh is not None else '—'} | "
            f"{f'`{mb:.1f}%`' if mb is not None else '—'} | {avg_s} |"
        )
    lines.append("")

    # Table 3: Instruction Following
    lines.append("## 3. Pillar 3 — Deterministic Instruction Following (`Google IFEval` 541 & `M-IFEval-Ja` 172)")
    lines.append("")
    lines.append("| Model | `IFEval` Prompt Strict (Loose) | `IFEval` Inst Strict (Loose) | `M-IFEval-Ja` Prompt Strict (Loose) | `M-IFEval-Ja` Inst Strict (Loose) |")
    lines.append("|---|---:|---:|---:|---:|")
    for m_id, md in models.items():
        ife = md.get("ifeval")
        if not ife:
            continue
        en = ife["ifeval_en"]
        ja = ife["m_ifeval_ja"]
        lines.append(
            f"| **{md['display_name']}** | `{en['prompt_strict_acc_pct']:.1f}% ({en['prompt_loose_acc_pct']:.1f}%)` | "
            f"`{en['inst_strict_acc_pct']:.1f}% ({en['inst_loose_acc_pct']:.1f}%)` | "
            f"`{ja['prompt_strict_acc_pct']:.1f}% ({ja['prompt_loose_acc_pct']:.1f}%)` | "
            f"`{ja['inst_strict_acc_pct']:.1f}% ({ja['inst_loose_acc_pct']:.1f}%)` |"
        )
    lines.append("")

    # Table 4: Zero-Shot Unseen RULER NIAH & Systems Pareto
    lines.append("## 4. Pillar 4 — Zero-Shot Unseen-Marker RULER Multi-Depth NIAH & Systems Pareto")
    lines.append("")
    lines.append("| Model | Total / Active Params | Pretrain Tokens | KV/State (`32k` / `8k`) | Decode (`tok/s`) | RULER NIAH `4k / 8k / 16k / 32k` (`10` depths×lang) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m_id, md in models.items():
        pc = md.get("param_counts", {})
        sys_p = md.get("systems_profile", {})
        rk = md.get("ruler_niah", {})
        if not rk and not sys_p:
            continue
        tot_b = f"{pc.get('total_unique_params', 0)/1e9:.2f}B"
        act_b = f"{pc.get('active_params_per_tok', 0)/1e9:.2f}B/pass" if "core_gpu_params_excl_engram" in pc else f"{pc.get('active_params_per_tok', 0)/1e9:.2f}B"
        kv = sys_p.get("kv_cache", {})
        kv_s = f"{kv['32768']['kv_cache_mib']:.1f} MiB (32k)" if "32768" in kv else (f"{kv['8192']['kv_cache_mib']:.1f} MiB (8k)" if "8192" in kv else "—")
        dec_s = f"{sys_p['decode_128_tok_per_sec']:.1f}" if "decode_128_tok_per_sec" in sys_p else "—"
        rk_parts = [f"{rk[str(L)]['exact_acc_pct']:.0f}%" if str(L) in rk else "N/A" for L in (4096, 8192, 16384, 32768)]
        lines.append(
            f"| **{md['display_name']}** | `{tot_b} / {act_b}` | `{md.get('pretrain_tokens', '—')}` | `{kv_s}` | `{dec_s}` | `{' / '.join(rk_parts)}` |"
        )
    lines.append("")

    colab = results.get("colab_1b_isocompute_summary")
    if colab:
        lines.append("## 5. `1.0B`-Token Iso-Compute Pretraining Reference (`NVIDIA A100`, `DH-MinGram 65k`)")
        lines.append(
            f"- **Pretrain Tokens**: `{colab['pretrain_tokens']:,}` | "
            f"`Modern 12L (AdamW)`: `holdout_ja BPB = {colab['ja']['baseline_modern12l']['bpb']:.5f}`, `holdout_en BPB = {colab['en']['baseline_modern12l']['bpb']:.5f}` | "
            f"`DiffLoopLM v2 + Engram R=2 / R=3`: `holdout_ja BPB = {colab['ja']['diffloop_r2']['bpb']:.5f} / {colab['ja']['diffloop_r3']['bpb']:.5f}`, `holdout_en BPB = {colab['en']['diffloop_r2']['bpb']:.5f}` (`4.36×` latent KV reduction)."
        )
        lines.append("")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. CLI Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Run Official Public Release Benchmark Suite (BFCL v3, HumanEval/JHumanEval/MBPP, IFEval/M-IFEval-Ja, Unseen 32k RULER NIAH)")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "public_release_benchmarks_v1"))
    ap.add_argument("--v2-bench-json", default=str(ROOT / "runs" / "external_slm_benchmark_v2" / "benchmark_results.json"))
    ap.add_argument("--merge-prior-json", default="", help="Optional cached public_benchmark_results.json to preserve baseline models without re-running.")
    ap.add_argument("--v5-ckpt", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ckpt_post4_consolidated_final.pt"))
    ap.add_argument("--v5-sft-ckpt", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ckpt_v5_sft.pt"))
    ap.add_argument("--bfcl-per-split", type=int, default=100)
    ap.add_argument("--mbpp-limit", type=int, default=257)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from public_benchmark_results_partial.json cleanly.")
    ap.add_argument("--only-models", default="", help="Optional comma-separated model keys to run.")
    ap.add_argument("--stage2-mixed-only", action="store_true", help="Verify only ckpt_stage2_32k mixed_bf16 H100 base file (for Colab runs).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    h100_dir = ROOT / "runs" / "diffloop_2b_h100"
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=True, stage2_mixed_only=args.stage2_mixed_only)
    dl_tok = Tokenizer.from_file(str(h100_dir / "tokenizer.json"))
    val_ja_bin = h100_dir / "ckpt_stage2_32k" / "val_ja.uint16.bin"
    val_en_bin = h100_dir / "ckpt_stage2_32k" / "val_en.uint16.bin"

    v2_cached = json.loads(Path(args.v2_bench_json).read_text(encoding="utf-8"))["models"] if Path(args.v2_bench_json).exists() else {}

    print("[PublicBench] Loading official HF benchmarks (BFCL v3, HumanEval, JHumanEval, MBPP, IFEval, M-IFEval-Ja, Unseen RULER)...", flush=True)
    bfcl_items = load_bfcl_v3_suite(per_split=args.bfcl_per_split, sanity_only=args.sanity_only)
    coding_suites = load_coding_suites(mbpp_limit=args.mbpp_limit, sanity_only=args.sanity_only)
    ifeval_en, ifeval_ja = load_ifeval_suites(sanity_only=args.sanity_only)
    ruler_trials = build_unseen_ruler_trials(val_ja_bin, val_en_bin, dl_tok, sanity_only=args.sanity_only)
    print(
        f"[PublicBench] Loaded: BFCL={len(bfcl_items)}, HumanEval={len(coding_suites['humaneval'])}, "
        f"JHumanEval={len(coding_suites['jhumaneval'])}, MBPP={len(coding_suites['mbpp'])}, "
        f"IFEval={len(ifeval_en)}, M-IFEval-Ja={len(ifeval_ja)}, RULER_lens={sorted(ruler_trials.keys())}",
        flush=True,
    )

    specs = [
        {
            "id": "diffloop_stage2_base",
            "display_name": "DiffLoopLM v2-MoE (Stage-2 32k Base)",
            "kind": "diffloop_base",
            "ckpt": h100_dir / "ckpt_stage2_32k" / "model-final-step-00002140-mixed_bf16.pt",
            "loops": (2,),
            "pretrain_tokens": "11.76B (0.012T)",
            "max_ctx": 32768,
            "v2_cache_key": None,
        },
        {
            "id": "diffloop_v4",
            "display_name_tpl": "DiffLoopLM v2-MoE (V4 Agentic @ R={r})",
            "kind": "diffloop",
            "ckpt": ROOT / "runs" / "diffloop_2b_posttrain_v4_agentic" / "ckpt_post4_consolidated_final.pt",
            "loops": (2, 3),
            "pretrain_tokens": "11.76B (0.012T)",
            "max_ctx": 32768,
            "v2_cache_map": {2: "diffloop_v4_r2", 3: "diffloop_v4_r3"},
        },
        {
            "id": "diffloop_v5",
            "display_name_tpl": "DiffLoopLM v2-MoE (V5 Multi-LLM @ R={r})",
            "kind": "diffloop",
            "ckpt": Path(args.v5_ckpt),
            "loops": (2, 3),
            "pretrain_tokens": "11.76B (0.012T)",
            "max_ctx": 32768,
            "v2_cache_map": {2: "diffloop_v5_r2", 3: "diffloop_v5_r3"},
        },
        {
            "id": "diffloop_v5_sft",
            "display_name": "DiffLoopLM v2-MoE (V5 SFT @ R=2)",
            "kind": "diffloop",
            "ckpt": Path(args.v5_sft_ckpt),
            "loops": (2,),
            "pretrain_tokens": "11.76B (0.012T)",
            "max_ctx": 32768,
            "v2_cache_key": None,
        },
        {
            "id": "diffloop_v3_r2",
            "display_name": "DiffLoopLM v2-MoE (V3 Consolidated @ R=2)",
            "kind": "diffloop_v3",
            "ckpt": ROOT / "runs" / "diffloop_2b_posttrain_v3" / "ckpt_post4_consolidated_final.pt",
            "loops": (2,),
            "pretrain_tokens": "11.76B (0.012T)",
            "max_ctx": 32768,
            "v2_cache_key": None,
        },
        {
            "id": "lfm25_1b2_instruct",
            "display_name": "LiquidAI/LFM2.5-1.2B-Instruct",
            "kind": "hf",
            "family": "lfm",
            "repo_id": "LiquidAI/LFM2.5-1.2B-Instruct",
            "pretrain_tokens": "28,000B (28T)",
            "max_ctx": 32768,
            "batch_size": 16,
            "v2_cache_key": "lfm25_1b2_instruct",
        },
        {
            "id": "sarashina22_1b_instruct",
            "display_name": "sbintuitions/sarashina2.2-1b-instruct-v0.1",
            "kind": "hf",
            "family": "sarashina",
            "repo_id": "sbintuitions/sarashina2.2-1b-instruct-v0.1",
            "pretrain_tokens": "10,000B (10T)",
            "max_ctx": 8192,
            "batch_size": 16,
            "v2_cache_key": "sarashina22_1b_instruct",
        },
        {
            "id": "sarashina22_3b_instruct",
            "display_name": "sbintuitions/sarashina2.2-3b-instruct-v0.1",
            "kind": "hf",
            "family": "sarashina",
            "repo_id": "sbintuitions/sarashina2.2-3b-instruct-v0.1",
            "pretrain_tokens": "10,000B (10T)",
            "max_ctx": 8192,
            "batch_size": 16,
            "v2_cache_key": "sarashina22_3b_instruct",
        },
    ]

    only_set = {x.strip() for x in args.only_models.split(",") if x.strip()}
    colab_p = ROOT / "runs" / "colab_ja_showcase_1b" / "figures" / "ml_technical_summary_data.json"
    colab_sum = None
    if colab_p.exists():
        cd = json.loads(colab_p.read_text(encoding="utf-8"))
        colab_sum = {
            "pretrain_tokens": cd["model_specs"]["pretrain_tokens"],
            "ja": cd["language_holdouts"]["ja"],
            "en": cd["language_holdouts"]["en"],
        }

    partial_path = out_dir / ("sanity_results_partial.json" if args.sanity_only else "public_benchmark_results_partial.json")
    prior_models: dict[str, Any] = {}
    if args.merge_prior_json and Path(args.merge_prior_json).exists():
        prior_models.update(dict(json.loads(Path(args.merge_prior_json).read_text(encoding="utf-8")).get("models", {})))
        print(f"[PublicBench] Merged prior baselines from {args.merge_prior_json} (models={list(prior_models.keys())})", flush=True)
    if args.resume and partial_path.exists():
        try:
            prior_models.update(dict(json.loads(partial_path.read_text(encoding="utf-8")).get("models", {})))
            print(f"[PublicBench] Resuming from {partial_path} (cached models={list(prior_models.keys())})", flush=True)
        except Exception as exc:
            print(f"[PublicBench] Warning: failed to load partial JSON ({exc}); keeping prior.", flush=True)

    results: dict[str, Any] = {
        "device": args.device,
        "sanity_only": bool(args.sanity_only),
        "repetition_penalty": float(args.repetition_penalty),
        "bfcl_per_split": int(args.bfcl_per_split),
        "colab_1b_isocompute_summary": colab_sum,
        "models": dict(prior_models),
    }

    def _flush_partial() -> None:
        partial_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    for sp in specs:
        if only_set and sp["id"] not in only_set:
            continue
        if not only_set and sp["id"].startswith("diffloop_v5") and not Path(sp["ckpt"]).exists():
            continue
        expected_mids = [f"{sp['id']}_r{r_l}" if "display_name_tpl" in sp else sp["id"] for r_l in sp.get("loops", (1,))] if sp["kind"].startswith("diffloop") else [sp["id"]]
        if args.resume and all("elapsed_sec" in results["models"].get(mid_x, {}) for mid_x in expected_mids):
            print(f"[PublicBench] Skipping completed {expected_mids}", flush=True)
            continue
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        if sp["kind"].startswith("diffloop"):
            m = _load_2b_checkpoint(
                sp["ckpt"], args.device, mixed_bf16=False, offload_engram=False, trainable=False, checkpoint_loops=False
            )
            m.eval()
            pc = ext_bench._count_diffloop_params(m)
            sess_cache: dict[tuple[int, int, int], IncrementalDecodeSession] = {}
            try:
                for r_l in sp["loops"]:
                    m_t0 = time.time()
                    mid = f"{sp['id']}_r{r_l}" if "display_name_tpl" in sp else sp["id"]
                    disp = sp["display_name_tpl"].format(r=r_l) if "display_name_tpl" in sp else sp["display_name"]
                    prev_e = results["models"].get(mid, {})
                    if args.resume and "elapsed_sec" in prev_e:
                        print(f"[PublicBench] Skipping completed {disp}", flush=True)
                        continue
                    print(f"\n[PublicBench] === Evaluating {disp} ===", flush=True)

                    c_key = sp.get("v2_cache_map", {}).get(r_l) or sp.get("v2_cache_key")
                    sys_prof = dict(prev_e.get("systems_profile") or {}) or (dict(v2_cached[c_key]["systems_profile"]) if (c_key and c_key in v2_cached) else {})
                    if not sys_prof and sp["kind"] == "diffloop_base" and not args.sanity_only:
                        sys_prof = ext_bench._profile_diffloop_systems(
                            m, dl_tok, val_ja_bin, active_loops=int(r_l), device=args.device, needle_trials=2
                        )
                    sess_cache.clear()
                    gc.collect()
                    torch.cuda.empty_cache()

                    entry: dict[str, Any] = {
                        "display_name": disp,
                        "pretrain_tokens": sp["pretrain_tokens"],
                        "param_counts": pc,
                        "systems_profile": sys_prof,
                    }
                    for k_keep in ("bfcl_v3", "coding", "ifeval", "ruler_niah"):
                        if k_keep in prev_e:
                            entry[k_keep] = prev_e[k_keep]
                    results["models"][mid] = entry

                    if sp["kind"] == "diffloop_base":
                        if "coding" not in entry:
                            entry["coding"] = evaluate_coding_for_model(
                                suites=coding_suites, family="diffloop_base", model=m, tok=dl_tok,
                                eval_keys=("humaneval",), active_loops=int(r_l), batch_size=24, device=args.device, dl_sess_cache=sess_cache,
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | Coding HE={entry['coding']['humaneval']['pass_at_1_pct']}% ({entry['coding']['humaneval']['elapsed_sec']}s)", flush=True)
                        sess_cache.clear(); gc.collect(); torch.cuda.empty_cache()
                        if "ruler_niah" not in entry:
                            entry["ruler_niah"] = evaluate_unseen_ruler_niah(
                                kind="diffloop_base", model=m, tok=dl_tok, trials_by_len=ruler_trials, max_ctx=32768, active_loops=int(r_l), device=args.device
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | RULER={ {k: v['exact_acc_pct'] for k, v in entry['ruler_niah'].items()} }", flush=True)
                    elif sp["kind"] == "diffloop_v3":
                        if "coding" not in entry:
                            entry["coding"] = evaluate_coding_for_model(
                                suites=coding_suites, family="diffloop", model=m, tok=dl_tok,
                                eval_keys=("humaneval", "jhumaneval", "mbpp"), active_loops=int(r_l), batch_size=24, device=args.device, dl_sess_cache=sess_cache,
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | Coding HE={entry['coding']['humaneval']['pass_at_1_pct']}% JHE={entry['coding']['jhumaneval']['pass_at_1_pct']}% MBPP={entry['coding']['mbpp']['pass_at_1_pct']}%", flush=True)
                        sess_cache.clear(); gc.collect(); torch.cuda.empty_cache()
                        if "ifeval" not in entry:
                            entry["ifeval"] = evaluate_ifeval_pair_for_model(
                                en_rows=ifeval_en, ja_rows=ifeval_ja, family="diffloop", model=m, tok=dl_tok,
                                active_loops=int(r_l), batch_size=32, repetition_penalty=args.repetition_penalty, device=args.device, dl_sess_cache=sess_cache,
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | IFEval EN={entry['ifeval']['ifeval_en']['prompt_strict_acc_pct']}% JA={entry['ifeval']['m_ifeval_ja']['prompt_strict_acc_pct']}%", flush=True)
                    else:
                        if "bfcl_v3" not in entry:
                            entry["bfcl_v3"] = evaluate_bfcl_for_model(
                                items=bfcl_items, family="diffloop", model=m, tok=dl_tok,
                                active_loops=int(r_l), batch_size=4, device=args.device, dl_sess_cache=sess_cache,
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | BFCL={entry['bfcl_v3']['overall_acc_pct']}% ({entry['bfcl_v3']['elapsed_sec']}s)", flush=True)
                        sess_cache.clear(); gc.collect(); torch.cuda.empty_cache()
                        if "coding" not in entry:
                            entry["coding"] = evaluate_coding_for_model(
                                suites=coding_suites, family="diffloop", model=m, tok=dl_tok,
                                eval_keys=("humaneval", "jhumaneval", "mbpp"), active_loops=int(r_l), batch_size=24, device=args.device, dl_sess_cache=sess_cache,
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | Coding HE={entry['coding']['humaneval']['pass_at_1_pct']}% JHE={entry['coding']['jhumaneval']['pass_at_1_pct']}% MBPP={entry['coding']['mbpp']['pass_at_1_pct']}%", flush=True)
                        sess_cache.clear(); gc.collect(); torch.cuda.empty_cache()
                        if "ifeval" not in entry:
                            entry["ifeval"] = evaluate_ifeval_pair_for_model(
                                en_rows=ifeval_en, ja_rows=ifeval_ja, family="diffloop", model=m, tok=dl_tok,
                                active_loops=int(r_l), batch_size=32, repetition_penalty=args.repetition_penalty, device=args.device, dl_sess_cache=sess_cache,
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | IFEval EN={entry['ifeval']['ifeval_en']['prompt_strict_acc_pct']}% JA={entry['ifeval']['m_ifeval_ja']['prompt_strict_acc_pct']}%", flush=True)
                        sess_cache.clear(); gc.collect(); torch.cuda.empty_cache()
                        if "ruler_niah" not in entry:
                            entry["ruler_niah"] = evaluate_unseen_ruler_niah(
                                kind="diffloop_chat", model=m, tok=dl_tok, trials_by_len=ruler_trials, max_ctx=32768, active_loops=int(r_l), device=args.device
                            )
                            _flush_partial()
                            print(f"[PublicBench] {disp} | RULER={ {k: v['exact_acc_pct'] for k, v in entry['ruler_niah'].items()} }", flush=True)
                    entry["elapsed_sec"] = round(time.time() - m_t0, 2)
                    results["models"][mid] = entry
                    _flush_partial()
                    print(f"[PublicBench] Done {disp} in {entry['elapsed_sec']}s", flush=True)
            finally:
                sess_cache.clear()
                del m
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()
        else:
            m_t0 = time.time()
            mid = sp["id"]
            prev_e = results["models"].get(mid, {})
            print(f"\n[PublicBench] === Evaluating {sp['display_name']} ===", flush=True)
            tk_hf = AutoTokenizer.from_pretrained(sp["repo_id"])
            m_hf = AutoModelForCausalLM.from_pretrained(sp["repo_id"], dtype=torch.bfloat16).to(args.device).eval()
            pc = ext_bench._count_hf_params(m_hf)
            c_key = sp.get("v2_cache_key")
            sys_prof = dict(prev_e.get("systems_profile") or {}) or (dict(v2_cached[c_key]["systems_profile"]) if (c_key and c_key in v2_cached) else {})
            try:
                entry = {
                    "display_name": sp["display_name"],
                    "pretrain_tokens": sp["pretrain_tokens"],
                    "param_counts": pc,
                    "systems_profile": sys_prof,
                }
                for k_keep in ("bfcl_v3", "coding", "ifeval", "ruler_niah"):
                    if k_keep in prev_e:
                        entry[k_keep] = prev_e[k_keep]
                results["models"][mid] = entry

                if "bfcl_v3" not in entry:
                    entry["bfcl_v3"] = evaluate_bfcl_for_model(
                        items=bfcl_items, family=sp["family"], model=m_hf, tok=tk_hf,
                        max_ctx=sp["max_ctx"], batch_size=sp["batch_size"], device=args.device,
                    )
                    _flush_partial()
                    print(f"[PublicBench] {sp['display_name']} | BFCL={entry['bfcl_v3']['overall_acc_pct']}% ({entry['bfcl_v3']['elapsed_sec']}s)", flush=True)
                torch.cuda.empty_cache()
                if "coding" not in entry:
                    entry["coding"] = evaluate_coding_for_model(
                        suites=coding_suites, family=sp["family"], model=m_hf, tok=tk_hf,
                        eval_keys=("humaneval", "jhumaneval", "mbpp"), max_ctx=sp["max_ctx"], batch_size=sp["batch_size"], device=args.device,
                    )
                    _flush_partial()
                    print(f"[PublicBench] {sp['display_name']} | Coding HE={entry['coding']['humaneval']['pass_at_1_pct']}% JHE={entry['coding']['jhumaneval']['pass_at_1_pct']}% MBPP={entry['coding']['mbpp']['pass_at_1_pct']}%", flush=True)
                torch.cuda.empty_cache()
                if "ifeval" not in entry:
                    entry["ifeval"] = evaluate_ifeval_pair_for_model(
                        en_rows=ifeval_en, ja_rows=ifeval_ja, family=sp["family"], model=m_hf, tok=tk_hf,
                        max_ctx=sp["max_ctx"], batch_size=sp["batch_size"], repetition_penalty=args.repetition_penalty, device=args.device,
                    )
                    _flush_partial()
                    print(f"[PublicBench] {sp['display_name']} | IFEval EN={entry['ifeval']['ifeval_en']['prompt_strict_acc_pct']}% JA={entry['ifeval']['m_ifeval_ja']['prompt_strict_acc_pct']}%", flush=True)
                torch.cuda.empty_cache()
                if "ruler_niah" not in entry:
                    entry["ruler_niah"] = evaluate_unseen_ruler_niah(
                        kind="hf", model=m_hf, tok=tk_hf, trials_by_len=ruler_trials, max_ctx=sp["max_ctx"], device=args.device,
                    )
                    _flush_partial()
                    print(f"[PublicBench] {sp['display_name']} | RULER={ {k: v['exact_acc_pct'] for k, v in entry['ruler_niah'].items()} }", flush=True)
                entry["elapsed_sec"] = round(time.time() - m_t0, 2)
                results["models"][mid] = entry
                _flush_partial()
                print(f"[PublicBench] Done {sp['display_name']} in {entry['elapsed_sec']}s", flush=True)
            finally:
                del m_hf, tk_hf
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    canonical_order = [
        "diffloop_stage2_base",
        "diffloop_v3_r2",
        "diffloop_v4_r2",
        "diffloop_v4_r3",
        "diffloop_v5_sft",
        "diffloop_v5_r2",
        "diffloop_v5_r3",
        "lfm25_1b2_instruct",
        "sarashina22_1b_instruct",
        "sarashina22_3b_instruct",
    ]
    ordered_models: dict[str, Any] = {}
    for mk in canonical_order:
        if mk in results["models"]:
            ordered_models[mk] = results["models"][mk]
    for mk, mv in results["models"].items():
        if mk not in ordered_models:
            ordered_models[mk] = mv
    results["models"] = ordered_models

    integrity_post = _verify_h100_base_integrity(h100_dir, check_hashes=True, stage2_mixed_only=args.stage2_mixed_only)
    results["h100_base_integrity_verified"] = bool(
        integrity_pre == integrity_post and all(v["verified"] and v["is_readonly"] for v in integrity_post.values())
    )
    results["total_wall_sec"] = round(time.time() - t_all, 2)

    out_json = out_dir / ("sanity_results.json" if args.sanity_only else "public_benchmark_results.json")
    out_md = out_dir / ("sanity_report.md" if args.sanity_only else "public_benchmark_report.md")
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_public_report_md(results, out_md)
    print(f"[PublicBench] COMPLETE in {results['total_wall_sec']}s -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
