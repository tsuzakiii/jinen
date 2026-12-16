from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_posttrain_v2_data as v2  # noqa: E402
from diff_loop_llm.agentic_v4_env import (  # noqa: E402
    audit_texts_zero_leak,
    build_calc_v4_task,
    build_composite_bash_calc_v4_task,
    build_composite_search_calc_v4_task,
    build_posix_cli_v4_task,
    build_search_open_v4_task,
    build_v4_tool_bundle,
    exec_readonly_posix,
    exec_v4_web_open,
    exec_v4_web_search,
    is_contaminated_text,
)
from diff_loop_llm.mcp_env import (  # noqa: E402
    EOS_TOKEN_ID,
    GEAR_STRINGS,
    IM_END_ID,
    OOD_EVAL_TOOL_NAMES,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    TRAIN_TOOL_SPECS,
    build_train_tasks,
    encode_chat_prompt,
    format_mcp_system_prompt,
    is_prompt_echo_answer,
)


_FORBIDDEN_GEAR_SET = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID)

_BAD_JA_CHAT_PATTERNS = (
    "申し訳ありませんが、具体的な",
    "申し訳ありませんが、文",
    "申し訳ありませんが、テキスト",
    "テキストが提供されていません",
    "文が提示されていない",
    "文章が記載されていません",
    "コンテキストが提供されて",
    "以下をご提示ください",
    "情報が不足しているため回答できません",
    "対象となる文章",
    "（）",
    "三百斛",
    "<a href",
    "http://schemas",
)

_BAD_EN_CHAT_PATTERNS = (
    "please provide the",
    "as an ai",
    "i don't have access",
    "cannot assist with that",
    "i'm sorry, i cannot",
    "without more context",
)


def _strip_gear_tags(txt: str) -> str:
    s = str(txt)
    for gs in GEAR_STRINGS.values():
        s = s.replace(gs, "")
    return s.strip()


def _has_duplicate_sentence(text: str) -> bool:
    sents = [re.sub(r"\s+", "", s).lower() for s in re.split(r"[。\n.!?]+", str(text or ""))]
    sents = [s for s in sents if len(s) >= 12]
    if len(sents) != len(set(sents)):
        return True
    if re.search(r"(.{10,60}?)\1{2,}", str(text or "")):
        return True
    return False


def _is_bad_chat_sample(u_txt: str, a_txt: str, *, lang: str = "ja") -> bool:
    if is_contaminated_text(u_txt) is not None or is_contaminated_text(a_txt) is not None:
        return True
    u_low = u_txt.lower()
    a_low = a_txt.lower()
    if "<think>" in u_low or "<think>" in a_low or "</think>" in a_low or "途中計算" in u_txt:
        return True
    if any(pat in a_txt for pat in _BAD_JA_CHAT_PATTERNS):
        return True
    if any(pat in a_low for pat in _BAD_EN_CHAT_PATTERNS):
        return True
    if len(a_txt.strip()) < 24 or is_prompt_echo_answer(u_txt, a_txt) or _has_duplicate_sentence(a_txt):
        return True
    return False


def _encode_v4(
    tok: Tokenizer,
    messages: list[tuple[str, str, bool]],
    *,
    episode_id: str,
    domain_kind: str,
    think_char_len: int = 0,
    num_turns: int = 1,
    max_seq_len: int = 1536,
) -> dict[str, Any] | None:
    cleaned_msgs: list[tuple[str, str, bool]] = []
    for role, txt, tr in messages:
        s = _strip_gear_tags(txt)
        if not s:
            continue
        if is_contaminated_text(s) is not None:
            return None
        cleaned_msgs.append((role, s, tr))
    ep = v2._encode_episode_messages(
        tok,
        cleaned_msgs,
        episode_id=episode_id,
        domain_kind=domain_kind,
        think_char_len=think_char_len,
        num_turns=num_turns,
        max_seq_len=max_seq_len,
    )
    if ep is None:
        return None
    if any(tid in _FORBIDDEN_GEAR_SET for tid in ep["tokens"]):
        return None
    return ep


def _task_to_sft_episode(tok: Tokenizer, task: Any, *, domain_kind: str, max_seq_len: int = 1536) -> dict[str, Any] | None:
    msgs: list[tuple[str, str, bool]] = [("system", task.system_prompt, False), ("user", task.user_prompt, False)]
    think_chars = 0
    for turn in task.oracle_turns:
        asst_s = _strip_gear_tags(str(turn["assistant"]))
        if "<think>" in asst_s and "</think>" in asst_s:
            think_chars += len(asst_s.split("<think>", 1)[1].split("</think>", 1)[0])
        msgs.append(("assistant", asst_s, True))
        if turn.get("tool_obs") is not None:
            msgs.append(("tool", str(turn["tool_obs"]), False))
    return _encode_v4(
        tok,
        msgs,
        episode_id=task.task_id,
        domain_kind=domain_kind,
        think_char_len=think_chars,
        num_turns=max(1, len(task.oracle_turns)),
        max_seq_len=max_seq_len,
    )


def _natural_schema_think(
    tool_name: str,
    args: dict[str, Any],
    schema_map: dict[str, dict[str, Any]],
    rng: random.Random,
    *,
    is_followup: bool = False,
) -> str:
    sch = schema_map.get(tool_name, {})
    desc = str(sch.get("description", "")).strip()[:100]
    keys_str = ", ".join(sorted(args.keys())) if args else "none"
    if is_followup:
        return f"Now inspect the previous result and invoke '{tool_name}' ({desc}) with parameters [{keys_str}] for the next step."
    return rng.choice(
        [
            f"Looking at the available tool descriptions, '{tool_name}' ({desc}) handles this sub-goal using [{keys_str}].",
            f"The user's request maps to '{tool_name}' among the provided schemas; pass [{keys_str}] accordingly.",
            f"Choose '{tool_name}' based on its schema purpose ({desc}) and supply required parameters [{keys_str}].",
        ]
    )


# ---------------------------------------------------------------------------
# 1. V4 5-Archetype Agentic SFT Builders (0 Gear Tokens, 4-6 Shuffled Tools!)
# ---------------------------------------------------------------------------

def _build_v4_posix_sft(tok: Tokenizer, *, num_clean: int = 5500, num_recovery: int = 1500, max_seq_len: int = 1536, seed: int = 20261401) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(num_clean):
        lang = "en" if (i % 7 == 0) else "ja"
        canon = (i % 2 == 0)
        tk = build_posix_cli_v4_task(rng, f"v4_posix_{i:05d}", lang=lang, use_canonical_names=canon)
        ep = _task_to_sft_episode(tok, tk, domain_kind="tool_exec", max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)

    # Error-recovery CLI episodes (bare path mistake -> ls/cat recovery, missing path -> ls recovery)
    for r_i in range(num_recovery):
        lang = "en" if (r_i % 6 == 0) else "ja"
        tk = build_posix_cli_v4_task(rng, f"v4_posix_rec_{r_i:05d}", lang=lang, use_canonical_names=(r_i % 2 == 0))
        b_call = tk.expected_calls[-1]
        b_name = b_call["name"]
        b_arg = next(iter(b_call["arguments"].keys()))
        real_cmd = b_call["arguments"][b_arg]
        # Extract target file path cleanly
        m_path = re.search(r"(/[\w./\-]+)", real_cmd)
        fpath = m_path.group(1) if m_path else "/srv/ops/data.txt"
        parent_d = fpath.rsplit("/", 1)[0] or "/srv"

        if r_i % 2 == 0:
            bad_cmd = fpath  # bare file path mistake!
            bad_obs = exec_readonly_posix(bad_cmd, tk.vfs, default_root=tk.default_root)
            th1 = "Inspect target file using shell tool." if lang == "en" else f"シェルツール '{b_name}' で対象ファイルを確認します。"
            th2 = (
                f"Got bare-path error from '{b_name}'; pass a valid POSIX command like `{real_cmd}` instead of a raw filepath."
                if lang == "en"
                else f"パス単体では実行エラーになったため、`cat` や `grep` など正しいPOSIXコマンド `{real_cmd}` を渡して再実行します。"
            )
        else:
            bad_cmd = f"cat {parent_d}/wrong_file.txt"
            bad_obs = exec_readonly_posix(bad_cmd, tk.vfs, default_root=tk.default_root)
            th1 = f"Read file under {parent_d}." if lang == "en" else f"{parent_d} 配下のファイルを確認します。"
            th2 = (
                f"The path failed (`No such file`). First verify filenames or inspect `{real_cmd}`."
                if lang == "en"
                else f"指定パスが見つからなかったため、まず `{f'ls {parent_d}'}` で実ファイル名を確認するか正しいパスを読みます。"
            )
            ls_obs = exec_readonly_posix(f"ls {parent_d}", tk.vfs, default_root=tk.default_root)
            ls_call = {"name": b_name, "arguments": {b_arg: f"ls {parent_d}"}}
            bad_call = {"name": b_name, "arguments": {b_arg: bad_cmd}}
            good_obs = tk.oracle_turns[-2]["tool_obs"]
            fin_a = str(tk.oracle_turns[-1]["assistant"])
            msgs = [
                ("system", tk.system_prompt, False),
                ("user", tk.user_prompt, False),
                ("assistant", f"<think>{th1}</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
                ("tool", json.dumps(bad_obs, ensure_ascii=False, separators=(",", ":")), False),
                ("assistant", f"<think>{th2}</think>\n<tool_call>{json.dumps(ls_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
                ("tool", json.dumps(ls_obs, ensure_ascii=False, separators=(",", ":")), False),
                ("assistant", f"<think>{'Read exact matched file now.' if lang == 'en' else '確認した実ファイルを実行して回答を得ます。'}</think>\n<tool_call>{json.dumps(b_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
                ("tool", str(good_obs), False),
                ("assistant", fin_a, True),
            ]
            ep = _encode_v4(tok, msgs, episode_id=f"v4_posix_rec_{r_i:05d}", domain_kind="tool_exec", think_char_len=90, num_turns=4, max_seq_len=max_seq_len)
            if ep is not None:
                out.append(ep)
            continue

        bad_call = {"name": b_name, "arguments": {b_arg: bad_cmd}}
        good_obs = tk.oracle_turns[-2]["tool_obs"]
        fin_a = str(tk.oracle_turns[-1]["assistant"])
        msgs = [
            ("system", tk.system_prompt, False),
            ("user", tk.user_prompt, False),
            ("assistant", f"<think>{th1}</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
            ("tool", json.dumps(bad_obs, ensure_ascii=False, separators=(",", ":")), False),
            ("assistant", f"<think>{th2}</think>\n<tool_call>{json.dumps(b_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
            ("tool", str(good_obs), False),
            ("assistant", fin_a, True),
        ]
        ep = _encode_v4(tok, msgs, episode_id=f"v4_posix_rec_{r_i:05d}", domain_kind="tool_exec", think_char_len=90, num_turns=3, max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    return out


def _build_v4_search_open_sft(tok: Tokenizer, *, num_2hop: int = 5400, num_recovery: int = 1100, max_seq_len: int = 1536, seed: int = 20261402) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(num_2hop):
        lang = "en" if (i % 7 == 0) else "ja"
        tk = build_search_open_v4_task(rng, f"v4_srch_{i:05d}", lang=lang, use_canonical_names=(i % 2 == 0))
        ep = _task_to_sft_episode(tok, tk, domain_kind="tool_exec", max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)

    # Search recovery: open wrong/missing doc_id OR empty query -> recover with actual doc_id from search
    for r_i in range(num_recovery):
        lang = "en" if (r_i % 6 == 0) else "ja"
        tk = build_search_open_v4_task(rng, f"v4_srch_rec_{r_i:05d}", lang=lang, use_canonical_names=(r_i % 2 == 0))
        s_call, o_call = tk.expected_calls[0], tk.expected_calls[1]
        s_name = s_call["name"]
        o_name = o_call["name"]
        o_arg = next(iter(o_call["arguments"].keys()))
        obs1 = json.loads(str(tk.oracle_turns[0]["tool_obs"]))
        obs2 = json.loads(str(tk.oracle_turns[1]["tool_obs"]))
        wrong_o = {"name": o_name, "arguments": {o_arg: "doc_nonexistent_000"}}
        wrong_obs = exec_v4_web_open("doc_nonexistent_000", tk.corpus)
        msgs = [
            ("system", tk.system_prompt, False),
            ("user", tk.user_prompt, False),
            ("assistant", str(tk.oracle_turns[0]["assistant"]), True),
            ("tool", json.dumps(obs1, ensure_ascii=False, separators=(",", ":")), False),
            ("assistant", f"<think>{'Check article via open tool.' if lang == 'en' else f'閲覧ツール {o_name} で候補記事を開きます。'}</think>\n<tool_call>{json.dumps(wrong_o, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
            ("tool", json.dumps(wrong_obs, ensure_ascii=False, separators=(",", ":")), False),
            ("assistant", f"<think>{'Invalid doc_id; use exact doc_id from search results.' if lang == 'en' else f'doc_id が誤っていたため、先ほどの {s_name} 結果にある正確な doc_id を指定して再取得します。'}</think>\n<tool_call>{json.dumps(o_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True),
            ("tool", json.dumps(obs2, ensure_ascii=False, separators=(",", ":")), False),
            ("assistant", str(tk.oracle_turns[-1]["assistant"]), True),
        ]
        ep = _encode_v4(tok, msgs, episode_id=f"v4_srch_rec_{r_i:05d}", domain_kind="tool_exec", think_char_len=90, num_turns=4, max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    return out


def _build_v4_calc_sft(tok: Tokenizer, *, num_episodes: int = 5200, max_seq_len: int = 1536, seed: int = 20261403) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(num_episodes):
        lang = "en" if (i % 7 == 0) else "ja"
        tk = build_calc_v4_task(rng, f"v4_calc_{i:05d}", lang=lang, use_canonical_names=(i % 2 == 0))
        ep = _task_to_sft_episode(tok, tk, domain_kind="tool_exec", max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    return out


def _build_v4_composite_sft(tok: Tokenizer, *, num_search_calc: int = 2600, num_bash_calc: int = 2600, max_seq_len: int = 1536, seed: int = 20261404) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(num_search_calc):
        lang = "en" if (i % 7 == 0) else "ja"
        tk = build_composite_search_calc_v4_task(rng, f"v4_csc_{i:05d}", lang=lang, use_canonical_names=(i % 2 == 0))
        ep = _task_to_sft_episode(tok, tk, domain_kind="tool_exec", max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    for j in range(num_bash_calc):
        lang = "en" if (j % 7 == 0) else "ja"
        tk = build_composite_bash_calc_v4_task(rng, f"v4_cbc_{j:05d}", lang=lang, use_canonical_names=(j % 2 == 0))
        ep = _task_to_sft_episode(tok, tk, domain_kind="tool_exec", max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    return out


def _build_v4_restraint_sft(
    tok: Tokenizer,
    *,
    clean_jsonl: Path,
    qa_jsonl: Path,
    glaive_path: Path,
    num_ja: int = 3000,
    num_en: int = 1500,
    max_seq_len: int = 1536,
    seed: int = 20261405,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, list[str]]]]:
    """
    Teaches Multi-Tool Restraint (`4-5` shuffled tools present in `<system>` -> `0` tool calls, `0` `<think>`,
    concise substantive multi-sentence answer without repeating sentences!).
    Returns `(sft_episodes, rlvr_restraint_prompt_kw_tuples)`.
    """
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    rl_rest: list[tuple[str, str, list[str]]] = []
    seen_q: set[str] = set()

    # 1. Japanese Tool-Present Restraint (`sft_ja_concise_clean.jsonl` + `sft_ja_qa.jsonl`)
    ja_rows: list[tuple[str, str]] = []
    for p_j in (clean_jsonl, qa_jsonl):
        if not p_j.exists():
            continue
        for ln in p_j.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            msgs = rec.get("messages", [])
            if len(msgs) != 2:
                continue
            u_t = v2._clean_tags_from_general_text(msgs[0].get("content", ""))
            a_t = v2._clean_tags_from_general_text(msgs[1].get("content", ""))
            if not u_t or not a_t or len(u_t) > 220 or len(a_t) > 650:
                continue
            if _is_bad_chat_sample(u_t, a_t, lang="ja"):
                continue
            if any(k in u_t for k in ("計算", "ツール", "スケジュール", "在庫", "発注", "メモ", "API", "bash", "ファイル", "ログ")):
                continue
            k0 = u_t[:80]
            if k0 in seen_q:
                continue
            seen_q.add(k0)
            ja_rows.append((u_t, a_t))

    rng.shuffle(ja_rows)
    for i, (u_t, a_t) in enumerate(ja_rows[: num_ja + 140]):
        if i < num_ja:
            bundle = build_v4_tool_bundle(rng, lang="ja", use_canonical_names=(i % 2 == 0), n_extra_distractors=rng.choice([0, 1]))
            sys_p = format_mcp_system_prompt(bundle["schemas"], lang="ja")
            ep = _encode_v4(tok, [("system", sys_p, False), ("user", u_t, False), ("assistant", a_t, True)], episode_id=f"v4_rest_ja_{i:05d}", domain_kind="tool_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                out.append(ep)
        else:
            # Disjoint JA restraint pool for live RLVR
            kws = [w for w in re.findall(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,5}", a_t) if len(w) >= 2 and w not in u_t][:4]
            if kws:
                rl_rest.append(("ja", u_t, kws))

    # 2. English Tool-Present Restraint (`glaive_v2` conceptual direct turns, NO `<functioncall>`)
    glv_raw = json.loads(glaive_path.read_text(encoding="utf-8"))
    rng.shuffle(glv_raw)
    role_pat = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")
    en_rows: list[tuple[str, str]] = []
    for rec in glv_raw:
        if len(en_rows) >= num_en + 80:
            break
        chat = str(rec.get("chat", ""))
        if "<functioncall>" in chat or "FUNCTION RESPONSE:" in chat:
            continue
        parts = role_pat.split(chat.replace("<|endoftext|>", "").strip())
        if len(parts) < 5 or parts[1].strip() != "USER:" or parts[3].strip() != "ASSISTANT:":
            continue
        u_e = v2._clean_tags_from_general_text(parts[2])
        a_e = v2._clean_tags_from_general_text(parts[4])
        if not u_e or not a_e or len(u_e) > 220 or len(a_e) < 40 or len(a_e) > 650:
            continue
        if not any(qcue in u_e.lower() for qcue in ("explain", "what is", "what are", "why ", "how ", "difference", "describe", "write ", "summarize", "compare", "define")):
            continue
        if _is_bad_chat_sample(u_e, a_e, lang="en"):
            continue
        if any(bad_c in a_e.lower() for bad_c in ("tool", "function", "parameter", "argument", "sorry", "unable")):
            continue
        k0 = u_e[:80].lower()
        if k0 in seen_q:
            continue
        seen_q.add(k0)
        en_rows.append((u_e, a_e))

    for j, (u_e, a_e) in enumerate(en_rows):
        if j < num_en:
            bundle = build_v4_tool_bundle(rng, lang="en", use_canonical_names=(j % 2 == 0), n_extra_distractors=rng.choice([0, 1]))
            sys_p = format_mcp_system_prompt(bundle["schemas"], lang="en")
            ep = _encode_v4(tok, [("system", sys_p, False), ("user", u_e, False), ("assistant", a_e, True)], episode_id=f"v4_rest_en_{j:05d}", domain_kind="tool_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                out.append(ep)
        else:
            kws = [w for w in re.findall(r"[A-Za-z]{4,}", a_e) if w.lower() not in u_e.lower()][:4]
            if kws:
                rl_rest.append(("en", u_e, kws))

    return out, rl_rest


# ---------------------------------------------------------------------------
# 2. V4 Glaive & Hermes Converters (Padded to 4-6 Shuffled Schemas!)
# ---------------------------------------------------------------------------

def _pad_and_shuffle_schemas(cur_schemas: list[dict[str, Any]], distractor_bank: list[dict[str, Any]], rng: random.Random, *, min_tools: int = 4, max_tools: int = 6) -> list[dict[str, Any]]:
    target_k = rng.randint(min_tools, max_tools)
    out_s = list(cur_schemas)
    used_names = {s["name"] for s in out_s}
    tries = 0
    while len(out_s) < target_k and distractor_bank and tries < 30:
        tries += 1
        cand = rng.choice(distractor_bank)
        if cand["name"] not in used_names:
            out_s.append(cand)
            used_names.add(cand["name"])
    rng.shuffle(out_s)
    return out_s


def _build_v4_distractor_bank(glaive_path: Path, *, max_bank: int = 450, seed: int = 20261411) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    raw = json.loads(glaive_path.read_text(encoding="utf-8"))
    rng.shuffle(raw)
    bank: list[dict[str, Any]] = [s.to_schema_dict(lang="en") for s in TRAIN_TOOL_SPECS[:8]]
    seen = {s["name"] for s in bank}
    for r in raw[:4000]:
        for s in v2._parse_json_objects_stream(str(r.get("system", ""))):
            ns = v2._normalize_schema(s)
            if ns is not None and ns["parameters"]["properties"] and ns["name"] not in seen and is_contaminated_text(ns["name"]) is None:
                bank.append(ns)
                seen.add(ns["name"])
        if len(bank) >= max_bank:
            break
    return bank


def _convert_glaive_v4(
    glaive_path: Path,
    tok: Tokenizer,
    distractor_bank: list[dict[str, Any]],
    *,
    max_total: int = 4500,
    hammer_prob: float = 0.40,
    max_seq_len: int = 1536,
    seed: int = 20261406,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    raw_list = json.loads(glaive_path.read_text(encoding="utf-8"))
    rng.shuffle(raw_list)
    role_pat = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")
    out: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    for idx, rec in enumerate(raw_list):
        if len(out) >= max_total:
            break
        raw_schemas = v2._parse_json_objects_stream(str(rec.get("system", "")))
        schemas = [ns for s in raw_schemas if (ns := v2._normalize_schema(s)) is not None]
        if not schemas:
            continue
        schema_names = {s["name"] for s in schemas}
        parts = role_pat.split(str(rec.get("chat", "")).replace("<|endoftext|>", "").strip())
        parsed_turns: list[tuple[str, Any]] = []
        ok_p, has_call = True, False
        pos = 1
        while pos + 1 < len(parts):
            tag, body = parts[pos].strip(), parts[pos + 1].strip()
            pos += 2
            if tag == "USER:":
                us = v2._clean_tags_from_general_text(body)
                if not us:
                    ok_p = False
                    break
                parsed_turns.append(("user", us))
            elif tag == "FUNCTION RESPONSE:":
                ts = v2._sanitize_text(body)
                if not ts:
                    ok_p = False
                    break
                parsed_turns.append(("tool", ts))
            elif tag == "ASSISTANT:":
                if body.count("<functioncall>") > 1:
                    ok_p = False
                    break
                fc_i = body.find("<functioncall>")
                if fc_i >= 0:
                    fc = v2._parse_glaive_functioncall(body, fc_i)
                    if fc is None or fc[0] not in schema_names or not isinstance(fc[1], dict):
                        ok_p = False
                        break
                    has_call = True
                    parsed_turns.append(("call", {"name": fc[0], "arguments": fc[1]}))
                else:
                    at = v2._clean_tags_from_general_text(body)
                    if not at:
                        ok_p = False
                        break
                    parsed_turns.append(("text", at))
        if not ok_p or not parsed_turns or parsed_turns[0][0] != "user" or not has_call:
            continue
        qk = str(parsed_turns[0][1])[:100]
        if qk in seen_q:
            continue
        seen_q.add(qk)

        cur_schemas = _pad_and_shuffle_schemas(schemas, distractor_bank, rng, min_tools=4, max_tools=6)
        if rng.random() < hammer_prob:
            cur_schemas, parsed_turns = v2._apply_hammer_to_conversation(cur_schemas, parsed_turns, rng)
        rng.shuffle(cur_schemas)
        schema_map = {s["name"]: s for s in cur_schemas}

        msgs: list[tuple[str, str, bool]] = [("system", format_mcp_system_prompt(cur_schemas, lang="en"), False)]
        think_chars, calls_seen, asst_turns = 0, 0, 0
        for rt, pay in parsed_turns:
            if rt == "user":
                msgs.append(("user", str(pay), False))
            elif rt == "tool":
                msgs.append(("tool", str(pay), False))
            elif rt == "call":
                asst_turns += 1
                calls_seen += 1
                th = _natural_schema_think(pay["name"], pay["arguments"], schema_map, rng, is_followup=(calls_seen > 1))
                think_chars += len(th)
                msgs.append(("assistant", f"<think>{th}</think>\n<tool_call>{json.dumps(pay, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            else:
                asst_turns += 1
                th = "Review the returned tool JSON observation and provide the grounded response."
                think_chars += len(th)
                msgs.append(("assistant", f"<think>{th}</think>\n{str(pay)}", True))

        # Check zero leak before encoding
        if any(is_contaminated_text(m[1]) is not None for m in msgs):
            continue
        ep = _encode_v4(tok, msgs, episode_id=f"glaive_v4_{idx:06d}", domain_kind="tool_exec", think_char_len=think_chars, num_turns=max(1, asst_turns), max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    return out


def _convert_hermes_v4(
    hermes_paths: list[Path],
    tok: Tokenizer,
    distractor_bank: list[dict[str, Any]],
    *,
    max_total: int = 2400,
    hammer_prob: float = 0.40,
    max_seq_len: int = 1536,
    seed: int = 20261407,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    recs: list[dict[str, Any]] = []
    for hp in hermes_paths:
        if hp.exists():
            recs.extend(json.loads(hp.read_text(encoding="utf-8")))
    rng.shuffle(recs)

    tools_pat = re.compile(r"<tools>(.*?)</tools>", re.DOTALL)
    tc_pat = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
    tr_pat = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
    out: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    for idx, rec in enumerate(recs):
        if len(out) >= max_total:
            break
        convs = rec.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        raw_tools: list[dict[str, Any]] = []
        tv = rec.get("tools")
        if isinstance(tv, str) and tv.strip():
            try:
                tv = json.loads(tv)
            except Exception:
                tv = None
        if isinstance(tv, list):
            raw_tools = [x for x in tv if isinstance(x, dict)]
        sys_val = str(convs[0].get("value", "")) if convs[0].get("from") == "system" else ""
        if not raw_tools:
            mt = tools_pat.search(sys_val)
            if mt:
                raw_tools = v2._parse_json_objects_stream(mt.group(1))
        schemas = [ns for s in raw_tools if (ns := v2._normalize_schema(s)) is not None]
        if not schemas:
            continue
        s_names = {s["name"] for s in schemas}

        parsed_turns: list[tuple[str, Any]] = []
        ok_p, has_call = True, False
        for c in convs:
            fr, val = str(c.get("from", "")).lower(), str(c.get("value", ""))
            if fr == "system":
                continue
            elif fr in ("human", "user"):
                us = v2._clean_tags_from_general_text(val)
                if not us:
                    ok_p = False
                    break
                parsed_turns.append(("user", us))
            elif fr == "tool":
                for mr in tr_pat.findall(val) or [val]:
                    ts = v2._sanitize_text(mr)
                    if ts:
                        parsed_turns.append(("tool", ts))
            elif fr in ("gpt", "assistant"):
                if val.count("<tool_call>") > 1:
                    ok_p = False
                    break
                mtc = tc_pat.search(val)
                if mtc is not None:
                    try:
                        tc_obj = json.loads(mtc.group(1).strip())
                        tn = str(tc_obj.get("name", "")).strip()
                        ta = tc_obj.get("arguments", {})
                        if isinstance(ta, str):
                            ta = json.loads(ta)
                        if tn not in s_names or not isinstance(ta, dict):
                            raise ValueError("bad tool")
                    except Exception:
                        ok_p = False
                        break
                    has_call = True
                    parsed_turns.append(("call", {"name": tn, "arguments": ta}))
                else:
                    at = v2._clean_tags_from_general_text(val)
                    if not at:
                        ok_p = False
                        break
                    parsed_turns.append(("text", at))

        if not ok_p or not parsed_turns or parsed_turns[0][0] != "user" or not has_call:
            continue
        qk = str(parsed_turns[0][1])[:100]
        if qk in seen_q:
            continue
        seen_q.add(qk)

        cur_schemas = _pad_and_shuffle_schemas(schemas, distractor_bank, rng, min_tools=4, max_tools=6)
        if rng.random() < hammer_prob:
            cur_schemas, parsed_turns = v2._apply_hammer_to_conversation(cur_schemas, parsed_turns, rng)
        rng.shuffle(cur_schemas)
        schema_map = {s["name"]: s for s in cur_schemas}

        msgs: list[tuple[str, str, bool]] = [("system", format_mcp_system_prompt(cur_schemas, lang="en"), False)]
        think_chars, calls_seen, asst_turns = 0, 0, 0
        for rt, pay in parsed_turns:
            if rt == "user":
                msgs.append(("user", str(pay), False))
            elif rt == "tool":
                msgs.append(("tool", str(pay), False))
            elif rt == "call":
                asst_turns += 1
                calls_seen += 1
                th = _natural_schema_think(pay["name"], pay["arguments"], schema_map, rng, is_followup=(calls_seen > 1))
                think_chars += len(th)
                msgs.append(("assistant", f"<think>{th}</think>\n<tool_call>{json.dumps(pay, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            else:
                asst_turns += 1
                th = "Inspect the returned tool observation and synthesize the final response."
                think_chars += len(th)
                msgs.append(("assistant", f"<think>{th}</think>\n{str(pay)}", True))

        if any(is_contaminated_text(m[1]) is not None for m in msgs):
            continue
        ep = _encode_v4(tok, msgs, episode_id=f"hermes_v4_{idx:06d}", domain_kind="tool_exec", think_char_len=think_chars, num_turns=max(1, asst_turns), max_seq_len=max_seq_len)
        if ep is not None:
            out.append(ep)
    return out


def _build_prove_mcp_v4(tok: Tokenizer, *, num_triplets: int = 1600, max_seq_len: int = 1536, seed: int = 20261408) -> list[dict[str, Any]]:
    tasks = build_train_tasks(num_triplets=num_triplets, seed=seed, hammer_prob=0.45, include_oracle=True, diverse_v2=True, use_gear_tokens=False)
    out: list[dict[str, Any]] = []
    for t in tasks:
        if t.category == "direct_qa":
            raw_a = str(t.oracle_turns[-1]["assistant"]) if t.oracle_turns else ""
            ans_t = raw_a.split("</think>", 1)[1].strip() if "</think>" in raw_a else _strip_gear_tags(raw_a)
            if is_contaminated_text(t.user_prompt) is not None or is_contaminated_text(ans_t) is not None:
                continue
            ep = _encode_v4(tok, [("system", t.system_prompt, False), ("user", t.user_prompt, False), ("assistant", ans_t, True)], episode_id=t.task_id, domain_kind="tool_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                out.append(ep)
        else:
            dom = "tool_exec" if t.category.startswith("executable") else "tool_underspec"
            if any(is_contaminated_text(str(turn.get("assistant", ""))) is not None for turn in t.oracle_turns) or is_contaminated_text(t.user_prompt) is not None:
                continue
            ep = _task_to_sft_episode(tok, t, domain_kind=dom, max_seq_len=max_seq_len)
            if ep is not None:
                out.append(ep)
    return out


# ---------------------------------------------------------------------------
# 3. Clean Pure CoT & Instant JA/EN Prose (`0` Duplicate Sentences, `0` Leaks!)
# ---------------------------------------------------------------------------

def _convert_cot_and_instant_v4(
    tok: Tokenizer,
    *,
    gsm8k_ja_train_pq: Path,
    gsm8k_en_train_pq: Path,
    bespoke_parquet: Path,
    amenokaku_json: Path,
    clean_jsonl: Path,
    qa_jsonl: Path,
    magpie_jsonl: Path,
    max_seq_len: int = 1536,
    seed: int = 20261409,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    rng = random.Random(seed)
    cot_eps: list[dict[str, Any]] = []
    inst_eps: list[dict[str, Any]] = []
    opd_prompts: list[dict[str, str]] = []

    # 1. Verified GSM8K-JA (`3,200`) + GSM8K-EN (`2,200`) + Prog-JA (`1,500`) + Bespoke (`800`) + Amenokaku (`800`)
    df_ja = pd.read_parquet(gsm8k_ja_train_pq)
    df_en = pd.read_parquet(gsm8k_en_train_pq)
    calc_pat = re.compile(r"<<([^<>]+)=([^<>]+)>>")
    ja_idxs = list(range(min(len(df_ja), len(df_en))))
    rng.shuffle(ja_idxs)
    kept_gj = 0
    for idx in ja_idxs:
        if kept_gj >= 3200:
            break
        q_ja = v2._clean_tags_from_general_text(df_ja.iloc[idx]["question"])
        raw_ja_a = str(df_ja.iloc[idx]["answer"]).replace(",", "").strip()
        raw_en_a = str(df_en.iloc[idx]["answer"]).strip()
        if not q_ja or "####" not in raw_en_a or is_contaminated_text(q_ja) is not None:
            continue
        fin_en_s = raw_en_a.rsplit("####", 1)[1].replace(",", "").strip()
        try:
            g_ja, g_en = float(raw_ja_a), float(fin_en_s)
        except Exception:
            continue
        if abs(g_ja - g_en) > 1e-4 or not v2.math_finite(g_ja):
            continue
        steps = calc_pat.findall(raw_en_a)
        if not steps:
            continue
        step_lines = [f"{s_i + 1}) {ex.strip()} = {vl.strip()}" for s_i, (ex, vl) in enumerate(steps)]
        gold_str = str(int(round(g_ja))) if abs(g_ja - round(g_ja)) < 1e-6 else str(g_ja)
        th_ja = "問題の条件から数値を整理し、順番に計算します。\n" + "\n".join(step_lines)
        u_ja = f"{q_ja}\n<think>で途中計算を整理したうえで、最終回答の数値を答えてください。"
        ep = _encode_v4(tok, [("user", u_ja, False), ("assistant", f"<think>{th_ja}</think>\n最終回答: {gold_str}", True)], episode_id=f"gsm8k_ja_v4_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(th_ja), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_gj += 1

    strip_calc = re.compile(r"<<[^>]*>>")
    en_idxs = list(range(len(df_en)))
    rng.shuffle(en_idxs)
    kept_ge = 0
    for idx in en_idxs:
        if kept_ge >= 2200:
            break
        q = v2._sanitize_text(df_en.iloc[idx]["question"])
        raw_a = v2._sanitize_text(df_en.iloc[idx]["answer"])
        if "####" not in raw_a or is_contaminated_text(q) is not None:
            continue
        rationale, fin = raw_a.rsplit("####", 1)
        rationale, fin = strip_calc.sub("", rationale).strip(), fin.strip()
        if not rationale or not fin:
            continue
        ep = _encode_v4(tok, [("user", q, False), ("assistant", f"<think>{rationale}</think>\nFinal answer: {fin}", True)], episode_id=f"gsm8k_en_v4_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(rationale), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_ge += 1

    for j_i in range(1500):
        q, th, ans, _ = v2._generate_verified_ja_math_cot_pair(rng, j_i)
        if is_contaminated_text(q) is not None:
            continue
        ep = _encode_v4(tok, [("user", q, False), ("assistant", f"<think>{th}</think>\n{ans}", True)], episode_id=f"prog_ja_v4_{j_i:05d}", domain_kind="cot_reasoning", think_char_len=len(th), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)

    df_b = pd.read_parquet(bespoke_parquet)
    besp_idxs = list(range(len(df_b)))
    rng.shuffle(besp_idxs)
    kept_b = 0
    for idx in besp_idxs:
        if kept_b >= 800:
            break
        convs = df_b.iloc[idx]["conversations"]
        if len(convs) != 2:
            continue
        u_r = v2._clean_tags_from_general_text(convs[0]["value"])
        a_r = str(convs[1]["value"])
        if "<|begin_of_thought|>" not in a_r or "<|end_of_thought|>" not in a_r or is_contaminated_text(u_r) is not None:
            continue
        th_c = v2._clean_tags_from_general_text(a_r.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0])
        sol_c = v2._clean_tags_from_general_text(a_r.split("<|end_of_thought|>", 1)[1])
        if not u_r or not th_c or not sol_c or len(th_c) + len(sol_c) > 4000 or is_contaminated_text(sol_c) is not None:
            continue
        ep = _encode_v4(tok, [("user", u_r, False), ("assistant", f"<think>{th_c}</think>\n{sol_c}", True)], episode_id=f"bespoke_v4_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(th_c), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_b += 1

    aka = json.loads(amenokaku_json.read_text(encoding="utf-8"))
    rng.shuffle(aka)
    kept_aka = 0
    for idx, rec in enumerate(aka):
        if kept_aka >= 1400:
            break
        inst = v2._clean_tags_from_general_text(rec.get("instruction", ""))
        inp_s = v2._clean_tags_from_general_text(rec.get("input", ""))
        out_s = v2._clean_tags_from_general_text(rec.get("output", ""))
        if not inst or not out_s or len(out_s) > 2000 or _is_bad_chat_sample(inst, out_s):
            continue
        ut = f"{inst}\n{inp_s}".strip() if inp_s else inst
        if "\n" in out_s or len(out_s) > 120:
            th_c = f"要件を整理します: {inst[:80]}。"
            ep = _encode_v4(tok, [("user", ut, False), ("assistant", f"<think>{th_c}</think>\n{out_s}", True)], episode_id=f"aka_cot_v4_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(th_c), num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                cot_eps.append(ep)
                kept_aka += 1
        else:
            ep = _encode_v4(tok, [("user", ut, False), ("assistant", out_s, True)], episode_id=f"aka_inst_v4_{idx:05d}", domain_kind="ja_chat_replay", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                inst_eps.append(ep)
                kept_aka += 1

    # 2. Clean Instant JA Chat & Technical Prose (`0` `<think>`, `0` duplicate sentences)
    seen_u: set[str] = set()

    def _collect_inst(path: Path, prefix: str, limit: int, max_chars: int, is_magpie: bool = False) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        rng.shuffle(lines)
        kept = 0
        for i, ln in enumerate(lines):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            msgs_raw = rec.get("conversations", rec.get("messages", [])) if is_magpie else rec.get("messages", [])
            if not isinstance(msgs_raw, list) or len(msgs_raw) < 2:
                continue
            msgs_clean: list[tuple[str, str, bool]] = []
            first_u, last_u, asst_turns = "", "", 0
            ok_conv = True
            for m in msgs_raw:
                role = str(m.get("role", m.get("from", ""))).strip().lower()
                role = "user" if role in ("human", "user") else ("assistant" if role in ("gpt", "assistant") else role)
                if role not in ("system", "user", "assistant"):
                    continue
                txt = v2._clean_tags_from_general_text(m.get("content", m.get("value", "")))
                if not txt or is_contaminated_text(txt) is not None:
                    ok_conv = False
                    break
                if role == "user":
                    if not first_u:
                        first_u = txt[:100]
                    last_u = txt
                    msgs_clean.append(("user", txt, False))
                elif role == "assistant":
                    if len(txt) > max_chars or _is_bad_chat_sample(last_u, txt):
                        ok_conv = False
                        break
                    asst_turns += 1
                    msgs_clean.append(("assistant", txt, True))
                else:
                    msgs_clean.append(("system", txt, False))
            if not ok_conv or not first_u or first_u in seen_u or asst_turns == 0:
                continue
            seen_u.add(first_u)
            if kept < limit:
                ep = _encode_v4(tok, msgs_clean, episode_id=f"{prefix}_{i:05d}", domain_kind="ja_chat_replay", think_char_len=0, num_turns=asst_turns, max_seq_len=max_seq_len)
                if ep is not None:
                    inst_eps.append(ep)
                    kept += 1
            elif len(opd_prompts) < 1600 and len(first_u) <= 220 and len(msgs_clean) >= 2:
                opd_prompts.append({"system_prompt": "", "user_prompt": msgs_clean[0][1] if msgs_clean[0][0] == "user" else last_u})

    _collect_inst(clean_jsonl, "ja_clean_v4", 3600, 850, is_magpie=False)
    _collect_inst(qa_jsonl, "ja_qa_v4", 2800, 700, is_magpie=False)
    _collect_inst(magpie_jsonl, "magpie_v4", 2600, 750, is_magpie=True)
    return cot_eps, inst_eps, opd_prompts


# ---------------------------------------------------------------------------
# 4. V4 Surgical FTPO Contrastive Pairs (Tool-Selection & Valid-POSIX vs Shortcuts)
# ---------------------------------------------------------------------------

def _build_v4_surgical_ftpo_pairs(tok: Tokenizer, *, max_len: int = 1152, seed: int = 20261420) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []

    # Pair Type A (48 pairs): Shuffled multi-tool math -> chosen calls calculator at arbitrary slot, rejected calls tools[0] (`web_search`)
    for i in range(48):
        tk = build_calc_v4_task(rng, f"ftpo_calc_{i:03d}", lang=("en" if i % 6 == 0 else "ja"), use_canonical_names=(i % 2 == 0))
        # Pick wrong tool (prefer search tool or index-0 tool != calc)
        good_call = tk.expected_calls[0]
        wrong_tools = [s for s in tk.schemas if s["name"] != good_call["name"]]
        if not wrong_tools:
            continue
        wt = wrong_tools[0]
        w_arg = next(iter(wt["parameters"]["properties"].keys()), "query")
        wrong_call = {"name": wt["name"], "arguments": {w_arg: tk.user_prompt[:60]}}
        p_ids = encode_chat_prompt(tok, tk.system_prompt, tk.user_prompt)
        chosen_s = str(tk.oracle_turns[0]["assistant"]).strip()
        rej_th = (
            f"Pass the query text to tool '{wt['name']}' argument '{w_arg}'."
            if tk.lang == "en"
            else f"ツール '{wt['name']}' の引数 '{w_arg}' に渡して処理します。"
        )
        rej_s = f"<think>{rej_th}</think>\n<tool_call>{json.dumps(wrong_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
        c_ids = tok.encode(f"{chosen_s}\n", add_special_tokens=False).ids + [IM_END_ID]
        r_ids = tok.encode(f"{rej_s}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(c_ids), len(r_ids)) <= max_len:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": c_ids, "rejected_ids": r_ids})

    # Pair Type B (48 pairs): Shuffled multi-tool bash -> chosen calls valid POSIX verb (`cat`/`grep`), rejected sends bare path or calls search
    for j in range(48):
        tk = build_posix_cli_v4_task(rng, f"ftpo_bash_{j:03d}", lang=("en" if j % 6 == 0 else "ja"), use_canonical_names=(j % 2 == 0))
        b_call = tk.expected_calls[-1]
        b_name = b_call["name"]
        b_arg = next(iter(b_call["arguments"].keys()))
        m_path = re.search(r"(/[\w./\-]+)", b_call["arguments"][b_arg])
        bare_path = m_path.group(1) if m_path else "/srv/ops/app.log"
        p_ids = encode_chat_prompt(tok, tk.system_prompt, tk.user_prompt)
        chosen_s = str(tk.oracle_turns[0]["assistant"]).strip()
        if j % 2 == 0:
            wrong_call = {"name": b_name, "arguments": {b_arg: bare_path}}
            rej_th_b = (
                f"Pass bare path {bare_path} directly."
                if tk.lang == "en"
                else f"{bare_path} を指定して実行します。"
            )
            rej_s = f"<think>{rej_th_b}</think>\n<tool_call>{json.dumps(wrong_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
        else:
            s_cand = next((s for s in tk.schemas if s["name"] != b_name), None)
            if s_cand is None:
                continue
            sa = next(iter(s_cand["parameters"]["properties"].keys()), "query")
            wrong_call = {"name": s_cand["name"], "arguments": {sa: bare_path}}
            rej_th_c = (
                f"Use '{s_cand['name']}' to inspect the file."
                if tk.lang == "en"
                else f"'{s_cand['name']}' でファイルを確認します。"
            )
            rej_s = f"<think>{rej_th_c}</think>\n<tool_call>{json.dumps(wrong_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
        c_ids = tok.encode(f"{chosen_s}\n", add_special_tokens=False).ids + [IM_END_ID]
        r_ids = tok.encode(f"{rej_s}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(c_ids), len(r_ids)) <= max_len:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": c_ids, "rejected_ids": r_ids})

    # Pair Type C (32 pairs): Restraint with 4-5 shuffled tools -> chosen clean explanation vs rejected false `<tool_call>` or sentence repeat
    rest_samples = [
        ("ja", "分散システムにおける整合性と可用性のトレードオフについて2文で説明してください。", "分散システムではネットワーク分断が発生した際、すべてのノードで最新データの強整合性を保証するか、応答を継続する可用性を優先するかの選択が必要になります。そのため実運用では要件に応じて結果整合性やクォーラム制御を使い分けます。", "分散システムは分散システムで最新データを使います。分散システムは分散システムで最新データを使います。分散システムは分散システムで最新データを使います。"),
        ("en", "Explain in 2 sentences how an inverted index speeds up full-text document search.", "An inverted index maps every distinct term directly to the sorted list of document IDs and positions where it appears. This lets a search engine intersect posting lists in sub-linear time instead of scanning every document sequentially.", "<think>Select tool 'bash' to run inverted index.</think>\n<tool_call>{\"name\":\"bash\",\"arguments\":{\"command\":\"inverted_index\"}}</tool_call>"),
    ]
    for k in range(32):
        lang, u_p, good_a, bad_a = rest_samples[k % len(rest_samples)]
        bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=True, n_extra_distractors=1)
        p_ids = encode_chat_prompt(tok, format_mcp_system_prompt(bundle["schemas"], lang=lang), u_p)
        c_ids = tok.encode(f"{good_a}\n", add_special_tokens=False).ids + [IM_END_ID]
        r_ids = tok.encode(f"{bad_a}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(c_ids), len(r_ids)) <= max_len:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": c_ids, "rejected_ids": r_ids})

    return [
        fp for fp in pairs
        if is_contaminated_text(tok.decode(fp["prompt_ids"] + fp["chosen_ids"] + fp["rejected_ids"], skip_special_tokens=False)) is None
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Post-Training V4 corpus (shuffled 4-6 multi-tool, 5 agentic archetypes, 0 gear tokens, 0 benchmark leaks) into data/posttrain_v4/")
    ap.add_argument("--tok-path", default=str(ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "posttrain_v2" / "_raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "posttrain_v4"))
    ap.add_argument("--max-seq-len", type=int, default=1792)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tok_path)

    print("[V4 Data] 1/6 Building POSIX Read-Only CLI episodes (7,000, shuffled 4-6 tools + CLI recovery)...", flush=True)
    posix_eps = _build_v4_posix_sft(tok, num_clean=5500, num_recovery=1500, max_seq_len=args.max_seq_len)

    print("[V4 Data] 2/6 Building 2-Hop Search->Open episodes (6,500) + Shuffled Calculator (5,200)...", flush=True)
    srch_eps = _build_v4_search_open_sft(tok, num_2hop=5400, num_recovery=1100, max_seq_len=args.max_seq_len)
    calc_eps = _build_v4_calc_sft(tok, num_episodes=5200, max_seq_len=args.max_seq_len)

    print("[V4 Data] 3/6 Building Composite Chains (`Search->Open->Calc` + `Bash->Calc`, 5,200)...", flush=True)
    comp_eps = _build_v4_composite_sft(tok, num_search_calc=2600, num_bash_calc=2600, max_seq_len=args.max_seq_len)

    print("[V4 Data] 4/6 Building JA/EN Tool-Present Restraint (4,500) + Padded Glaive/Hermes/PROVE...", flush=True)
    clean_ja = ROOT / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl"
    qa_ja = ROOT / "data" / "ja_showcase_1b" / "sft_ja_qa.jsonl"
    glaive_json = raw_dir / "glaive_v2" / "glaive-function-calling-v2.json"

    rest_eps, rl_rest_prompts = _build_v4_restraint_sft(
        tok, clean_jsonl=clean_ja, qa_jsonl=qa_ja, glaive_path=glaive_json, num_ja=3000, num_en=1500, max_seq_len=args.max_seq_len
    )
    dist_bank = _build_v4_distractor_bank(glaive_json)
    glv_eps = _convert_glaive_v4(glaive_json, tok, dist_bank, max_total=4500, max_seq_len=args.max_seq_len)
    her_eps = _convert_hermes_v4(
        [
            raw_dir / "hermes" / "func-calling.json",
            raw_dir / "hermes" / "glaive-function-calling-5k.json",
            raw_dir / "hermes" / "func-calling-singleturn.json",
        ],
        tok,
        dist_bank,
        max_total=2200,
        max_seq_len=args.max_seq_len,
    )
    prove_eps = _build_prove_mcp_v4(tok, num_triplets=1400, max_seq_len=args.max_seq_len)

    print("[V4 Data] 5/6 Building CoT Math/Code (~8,500) + Anti-Echo Instant Prose (~9,000)...", flush=True)
    cot_eps, inst_eps, opd_ja_prompts = _convert_cot_and_instant_v4(
        tok,
        gsm8k_ja_train_pq=raw_dir / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet",
        gsm8k_en_train_pq=raw_dir / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        bespoke_parquet=raw_dir / "bespoke" / "data" / "train-00000-of-00001.parquet",
        amenokaku_json=raw_dir / "amenokaku" / "amenokaku_code_instruct.json",
        clean_jsonl=clean_ja,
        qa_jsonl=qa_ja,
        magpie_jsonl=raw_dir / "magpie_20k.jsonl",
        max_seq_len=args.max_seq_len,
    )

    print("[V4 Data] 6/6 Building RL Math + 8k Passkey Anchor + 1536 Pretrain + Surgical FTPO + 0-Leak Audit...", flush=True)
    rl_math, eval_math_64 = v2._build_rl_and_eval_math_pools(
        tok,
        gsm8k_ja_train_pq=raw_dir / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet",
        gsm8k_en_train_pq=raw_dir / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        gsm8k_ja_test_pq=raw_dir / "gsm8k_ja" / "data" / "test-00000-of-00001.parquet",
        gsm8k_en_test_pq=raw_dir / "gsm8k" / "main" / "test-00000-of-00001.parquet",
    )
    rl_math = [r for r in rl_math if is_contaminated_text(r["user_prompt"]) is None]

    lc_inps, lc_tgts = v2._build_long_ctx_8k_replay_and_passkey(
        tok, ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", num_pretrain_8k=80, num_passkey_8k=80, ctx_len=8192
    )

    rng_pt = random.Random(20261499)
    mm_pt = np.memmap(ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", dtype=np.uint16, mode="r")
    pt_eps: list[dict[str, Any]] = []
    for p_i in range(400):
        off = rng_pt.randrange(0, len(mm_pt) - args.max_seq_len - 2)
        t_arr = [int(x) for x in mm_pt[off : off + args.max_seq_len].tolist()] + [EOS_TOKEN_ID]
        m_arr = [(tid not in (EOS_TOKEN_ID, PAD_ID)) and (tid not in _FORBIDDEN_GEAR_SET) for tid in t_arr]
        if any(m_arr[1:]) and not any(tid in _FORBIDDEN_GEAR_SET for tid in t_arr):
            pt_eps.append({"episode_id": f"pretrain_v4_{p_i:04d}", "domain_kind": "pretrain_ja_replay", "tokens": t_arr, "loss_mask": m_arr, "think_char_len": 0, "num_turns": 1})

    all_sft = posix_eps + srch_eps + calc_eps + comp_eps + rest_eps + glv_eps + her_eps + prove_eps + cot_eps + inst_eps + pt_eps
    random.Random(20261498).shuffle(all_sft)

    # Strict invariants + FULL automated zero-leak audit across every SFT episode & FTPO pair!
    gear_token_count = sum(1 for e in all_sft for tid in e["tokens"] if tid in _FORBIDDEN_GEAR_SET)
    fox_violations = 0
    ood_tool_leaks = 0
    audit_inputs: list[tuple[str, str]] = []
    for e in all_sft:
        toks_e = e["tokens"]
        if e["domain_kind"] != "pretrain_ja_replay":
            if EOS_TOKEN_ID in toks_e[:-1] or toks_e[-1] != EOS_TOKEN_ID:
                fox_violations += 1
            txt = tok.decode(toks_e, skip_special_tokens=False)
            audit_inputs.append((e["episode_id"], txt))
            if any(oname in txt for oname in OOD_EVAL_TOOL_NAMES):
                ood_tool_leaks += 1
        elif toks_e[-1] != EOS_TOKEN_ID:
            fox_violations += 1

    ftpo_pairs = _build_v4_surgical_ftpo_pairs(tok)
    for idx_f, fp in enumerate(ftpo_pairs):
        audit_inputs.append((f"ftpo_{idx_f}", tok.decode(fp["prompt_ids"] + fp["chosen_ids"], skip_special_tokens=False)))

    leak_report = audit_texts_zero_leak(audit_inputs)
    leak_report["ood_eval_tool_name_leaks"] = ood_tool_leaks
    leak_report["gear_token_count"] = gear_token_count
    leak_report["fox_violations"] = fox_violations

    assert gear_token_count == 0, f"Found {gear_token_count} forbidden gear tokens in V4!"
    assert fox_violations == 0, f"Found {fox_violations} FoX EOS violations!"
    assert ood_tool_leaks == 0, f"Found {ood_tool_leaks} OOD_EVAL tool leaks!"
    assert leak_report["leak_count"] == 0, f"Found benchmark contamination leaks: {leak_report['sample_leaks']}!"

    torch.save(all_sft, out_dir / "tokenized_sft_v4.pt")
    torch.save(ftpo_pairs, out_dir / "ftpo_surgical_pairs_v4.pt")
    np.savez(out_dir / "long_ctx_8k_v4.npz", inps=lc_inps, tgts=lc_tgts)

    with (out_dir / "restraint_rl_prompts_v4.jsonl").open("w", encoding="utf-8") as fh:
        for lg, up, kws in rl_rest_prompts:
            fh.write(json.dumps({"lang": lg, "user_prompt": up, "keywords": kws}, ensure_ascii=False) + "\n")
    with (out_dir / "rl_math_train_v4.jsonl").open("w", encoding="utf-8") as fh:
        for r in rl_math:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "eval_math_cot_64.jsonl").open("w", encoding="utf-8") as fh:
        for r in eval_math_64:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "ja_chat_prompts_opd_v4.jsonl").open("w", encoding="utf-8") as fh:
        for r in opd_ja_prompts:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dom_counts = Counter(e["domain_kind"] for e in all_sft)
    dom_sup = Counter()
    for e in all_sft:
        dom_sup[e["domain_kind"]] += sum(1 for mk in e["loss_mask"][1:] if mk)

    summary = {
        "total_sft_episodes": len(all_sft),
        "sources": {
            "v4_posix_cli": len(posix_eps),
            "v4_search_open": len(srch_eps),
            "v4_calc_deleg": len(calc_eps),
            "v4_composite_chains": len(comp_eps),
            "v4_restraint_ja_en": len(rest_eps),
            "glaive_v4_padded_shuffled": len(glv_eps),
            "hermes_v4_padded_shuffled": len(her_eps),
            "prove_mcp_v4": len(prove_eps),
            "cot_reasoning": len(cot_eps),
            "instant_prose_replay": len(inst_eps),
            "pretrain_1536_replay": len(pt_eps),
        },
        "domain_counts": dict(dom_counts),
        "domain_supervised_tokens": dict(dom_sup),
        "total_supervised_tokens": int(sum(dom_sup.values())),
        "surgical_ftpo_pairs": len(ftpo_pairs),
        "restraint_rl_prompts": len(rl_rest_prompts),
        "rl_math_train_count": len(rl_math),
        "eval_math_cot_64_count": len(eval_math_64),
        "opd_ja_prompts_count": len(opd_ja_prompts),
        "long_ctx_8k_count": int(len(lc_inps)),
        **{k: leak_report[k] for k in ("audited_items", "leak_count", "ood_eval_tool_name_leaks", "gear_token_count", "fox_violations")},
    }
    (out_dir / "dataset_summary_v4.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "leak_audit_v4.json").write_text(json.dumps(leak_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V4 Data] DONE -> {out_dir}\n{json.dumps(summary, indent=2, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
