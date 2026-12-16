from __future__ import annotations

import argparse
from collections import Counter
import hashlib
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

from diff_loop_llm.mcp_env import (  # noqa: E402
    ABSTAIN_ID,
    EOS_TOKEN_ID,
    GEAR_STRINGS,
    IM_END_ID,
    IM_START_ID,
    OOD_EVAL_TOOL_NAMES,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    apply_hammer_mask,
    build_train_tasks,
    format_mcp_system_prompt,
    validate_episode_fox_boundaries,
)

CONTROL_STRINGS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|pad|>",
    "<|thought_r1|>",
    "<|thought_r2|>",
    "<|thought_r3|>",
    "<|abstain|>",
    "<|begin_of_thought|>",
    "<|end_of_thought|>",
    "<|begin_of_solution|>",
    "<|end_of_solution|>",
)


def _sanitize_text(txt: str) -> str:
    s = str(txt)
    for tok_s in CONTROL_STRINGS:
        s = s.replace(tok_s, "")
    return s.strip()


def _clean_tags_from_general_text(txt: str) -> str:
    """Strips stray <think>/<tool_call> tags when building pure Instant responses."""
    s = _sanitize_text(txt)
    s = s.replace("<think>", "").replace("</think>", "").replace("<tool_call>", "").replace("</tool_call>", "")
    return s.strip()


def _parse_json_objects_stream(text: str) -> list[dict[str, Any]]:
    """Extracts multiple concatenated JSON objects from Glaive system prompts cleanly."""
    dec = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return objs


def _normalize_schema(raw: dict[str, Any]) -> dict[str, Any] | None:
    if "function" in raw and isinstance(raw["function"], dict):
        raw = raw["function"]
    name = str(raw.get("name", "")).strip()
    if not name or name in OOD_EVAL_TOOL_NAMES:
        return None
    desc = _sanitize_text(raw.get("description", ""))
    params = raw.get("parameters", {})
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}, "required": []}
    props = params.get("properties", {})
    if not isinstance(props, dict):
        props = {}
    clean_props: dict[str, Any] = {}
    for pk, pv in props.items():
        if isinstance(pv, dict):
            clean_props[str(pk)] = {
                k: v for k, v in pv.items() if k in ("type", "description", "enum", "items", "default")
            }
        else:
            clean_props[str(pk)] = {"type": "string"}
    req = [str(r) for r in params.get("required", []) if str(r) in clean_props] if isinstance(params.get("required"), list) else []
    return {
        "name": name,
        "description": desc[:260],
        "parameters": {
            "type": "object",
            "properties": clean_props,
            "required": req,
        },
    }


def _encode_episode_messages(
    tok: Tokenizer,
    messages: list[tuple[str, str, bool]],
    *,
    episode_id: str,
    domain_kind: str,
    think_char_len: int = 0,
    num_turns: int = 1,
    max_seq_len: int = 1536,
) -> dict[str, Any] | None:
    """
    Tokenizes `[(role, text, compute_loss), ...]` using exact `DiffLoopLM` `<|im_start|>`/`<|im_end|>`
    multi-turn boundaries and enforces `EOS_TOKEN_ID=2` ONLY at `tokens[-1]` (`FoX -80.0` safety!).
    """
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    c_ids: list[int] = []
    c_mask: list[bool] = []
    n_msgs = len(messages)
    for idx, (role, content, train_on) in enumerate(messages):
        if not content.strip():
            continue
        hdr = [IM_START_ID] + tok.encode(f"{role}\n", add_special_tokens=False).ids
        body = tok.encode(f"{content.strip()}\n", add_special_tokens=False).ids + [IM_END_ID]
        c_ids.extend(hdr)
        c_mask.extend([False] * len(hdr))
        c_ids.extend(body)
        c_mask.extend([bool(train_on)] * len(body))
        if idx + 1 < n_msgs:
            c_ids.extend(nl_ids)
            c_mask.extend([False] * len(nl_ids))
    c_ids.append(EOS_TOKEN_ID)
    c_mask.append(False)
    if len(c_ids) > max_seq_len + 1 or not any(c_mask[1:]):
        return None
    try:
        validate_episode_fox_boundaries(c_ids, allow_terminal_eos=True)
    except AssertionError:
        return None
    return {
        "episode_id": episode_id,
        "domain_kind": domain_kind,
        "tokens": c_ids,
        "loss_mask": c_mask,
        "think_char_len": int(think_char_len),
        "num_turns": int(num_turns),
    }


def _build_schema_plan_think(
    tool_name: str,
    args: dict[str, Any],
    schema_map: dict[str, dict[str, Any]],
    *,
    is_followup: bool = False,
) -> str:
    sch = schema_map.get(tool_name, {})
    desc = str(sch.get("description", "")).strip()
    desc_short = (desc[:110] + "...") if len(desc) > 110 else desc
    keys_str = ", ".join(sorted(args.keys())) if args else "none"
    prefix = "Based on the previous observation, " if is_followup else ""
    if desc_short:
        return f"{prefix}Select tool '{tool_name}' ({desc_short}) and bind arguments [{keys_str}]."
    return f"{prefix}Invoke '{tool_name}' with arguments [{keys_str}] matching the JSON schema."


def _apply_hammer_to_conversation(
    schemas: list[dict[str, Any]],
    turns: list[tuple[str, Any]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[tuple[str, Any]]]:
    """Renames schemas & argument keys inside multi-turn `(role, payload)` conversations."""
    calls_flat = [payload for role, payload in turns if role == "call"]
    masked_schemas, _, a2r_t, a2r_a = apply_hammer_mask(schemas, calls_flat, rng)
    r2a_t = {v: k for k, v in a2r_t.items()}
    r2a_a = {r_t: {rk: ak for ak, rk in amap.items()} for r_t, amap in a2r_a.items()}
    new_turns: list[tuple[str, Any]] = []
    for role, payload in turns:
        if role == "call":
            rn = payload["name"]
            an = r2a_t.get(rn, rn)
            am = r2a_a.get(rn, {})
            new_args = {am.get(k, k): v for k, v in payload["arguments"].items()}
            new_turns.append(("call", {"name": an, "arguments": new_args}))
        elif role == "tool" and isinstance(payload, str):
            new_turns.append(("tool", payload))
        else:
            new_turns.append((role, payload))
    return masked_schemas, new_turns


def _extract_balanced_braces(text: str, start: int) -> str | None:
    if start < 0 or start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _parse_glaive_functioncall(body: str, fc_idx: int) -> tuple[str, dict[str, Any]] | None:
    """
    Parses Glaive-v2 `<functioncall> {"name": "...", "arguments": '{"k": "v"}'}` blocks cleanly,
    handling single-quoted JSON string wrappers and literal multiline newlines inside arguments.
    """
    brace_pos = body.find("{", fc_idx)
    if brace_pos < 0:
        return None
    sub = body[brace_pos:]
    # 1. Standard valid JSON path
    try:
        fc_obj, _ = json.JSONDecoder().raw_decode(sub, 0)
        if isinstance(fc_obj, dict):
            tn = str(fc_obj.get("name", "")).strip()
            ra = fc_obj.get("arguments", {})
            if isinstance(ra, str):
                ra = json.loads(ra)
            if tn and isinstance(ra, dict):
                return tn, ra
    except Exception:
        pass

    # 2. Glaive single-quoted/multiline `arguments` path
    m_name = re.search(r'["\']name["\']\s*:\s*["\']([^"\']+)["\']', sub)
    if m_name is None:
        return None
    tname = m_name.group(1).strip()
    m_arg = re.search(r'["\']arguments["\']\s*:\s*', sub)
    if m_arg is None:
        return tname, {}
    tail = sub[m_arg.end() :].lstrip()
    if not tail:
        return None
    if tail[0] in ("'", '"') and len(tail) > 1 and tail[1] == "{":
        tail = tail[1:]
    if tail[0] != "{":
        arg_b = tail.find("{")
        if arg_b < 0 or arg_b > 8:
            return None
        tail = tail[arg_b:]
    arg_block = _extract_balanced_braces(tail, 0)
    if arg_block is None:
        return None
    for candidate in (
        arg_block,
        arg_block.replace("\r\n", "\\n").replace("\n", "\\n").replace("\t", " "),
        arg_block.replace("\\'", "'"),
        arg_block.replace("\\'", "'").replace("\r\n", "\\n").replace("\n", "\\n"),
    ):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return tname, parsed
        except Exception:
            continue
    return None


def _convert_glaive_episodes(
    glaive_path: Path,
    tok: Tokenizer,
    *,
    max_total: int = 6200,
    hammer_prob: float = 0.42,
    max_seq_len: int = 1536,
    seed: int = 20261201,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    raw_list = json.loads(glaive_path.read_text(encoding="utf-8"))
    rng.shuffle(raw_list)

    # Collect schema distractor bank from diverse Glaive rows
    distractor_bank: list[dict[str, Any]] = []
    for r in raw_list[:3000]:
        for s in _parse_json_objects_stream(str(r.get("system", ""))):
            ns = _normalize_schema(s)
            if ns is not None and ns["parameters"]["properties"]:
                distractor_bank.append(ns)
        if len(distractor_bank) >= 400:
            break

    out_exec: list[dict[str, Any]] = []
    out_direct: list[dict[str, Any]] = []
    out_underspec: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    role_pat = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")
    json_dec = json.JSONDecoder()

    for idx, rec in enumerate(raw_list):
        if len(out_exec) >= int(max_total * 0.72) and len(out_direct) >= int(max_total * 0.14) and len(out_underspec) >= int(max_total * 0.14):
            break
        sys_txt = str(rec.get("system", ""))
        raw_schemas = _parse_json_objects_stream(sys_txt)
        schemas = [ns for s in raw_schemas if (ns := _normalize_schema(s)) is not None]
        if not schemas:
            continue
        schema_names = {s["name"] for s in schemas}

        chat = str(rec.get("chat", "")).replace("<|endoftext|>", "").strip()
        parts = role_pat.split(chat)
        parsed_turns: list[tuple[str, Any]] = []
        ok_parse = True
        pos = 1
        has_call = False
        while pos + 1 < len(parts):
            tag = parts[pos].strip()
            body = parts[pos + 1].strip()
            pos += 2
            if tag == "USER:":
                u_s = _clean_tags_from_general_text(body)
                if not u_s:
                    ok_parse = False
                    break
                parsed_turns.append(("user", u_s))
            elif tag == "FUNCTION RESPONSE:":
                t_s = _sanitize_text(body)
                if not t_s:
                    ok_parse = False
                    break
                parsed_turns.append(("tool", t_s))
            elif tag == "ASSISTANT:":
                if body.count("<functioncall>") > 1:
                    ok_parse = False
                    break
                fc_idx = body.find("<functioncall>")
                if fc_idx >= 0:
                    parsed_fc = _parse_glaive_functioncall(body, fc_idx)
                    if parsed_fc is None:
                        ok_parse = False
                        break
                    tname, raw_args = parsed_fc
                    if tname not in schema_names or not isinstance(raw_args, dict):
                        ok_parse = False
                        break
                    has_call = True
                    parsed_turns.append(("call", {"name": tname, "arguments": raw_args}))
                else:
                    clean_a = _clean_tags_from_general_text(body)
                    if not clean_a:
                        ok_parse = False
                        break
                    parsed_turns.append(("text", clean_a))

        if not ok_parse or not parsed_turns or parsed_turns[0][0] != "user":
            continue
        q_key = parsed_turns[0][1][:100]
        if q_key in seen_q:
            continue
        seen_q.add(q_key)

        # Inject 1-2 distractor schemas when schema count == 1 so the model learns selection
        cur_schemas = list(schemas)
        if len(cur_schemas) == 1 and distractor_bank:
            for _ in range(rng.choice([1, 2])):
                cand_d = rng.choice(distractor_bank)
                if cand_d["name"] not in {s["name"] for s in cur_schemas}:
                    cur_schemas.append(cand_d)
            rng.shuffle(cur_schemas)

        if rng.random() < hammer_prob:
            cur_schemas, parsed_turns = _apply_hammer_to_conversation(cur_schemas, parsed_turns, rng)

        schema_map = {s["name"]: s for s in cur_schemas}
        n_calls = sum(1 for r_t, _ in parsed_turns if r_t == "call")
        is_multi_call = n_calls >= 2
        if has_call:
            dom = "tool_exec"
            if len(out_exec) >= int(max_total * 0.72):
                continue
        else:
            first_ans = next((str(p) for r_t, p in parsed_turns if r_t == "text"), "").lower()
            is_refusal = any(
                cue in first_ans
                for cue in (
                    "sorry",
                    "don't have the capability",
                    "do not have",
                    "cannot ",
                    "unable to",
                    "don't have access",
                    "no access",
                    "not available",
                    "could you provide",
                    "please provide",
                    "which ",
                    "specify ",
                )
            )
            if is_refusal:
                dom = "tool_underspec"
                if len(out_underspec) >= int(max_total * 0.14):
                    continue
            else:
                dom = "tool_direct"
                if len(out_direct) >= int(max_total * 0.14):
                    continue

        sys_prompt = format_mcp_system_prompt(cur_schemas, lang="en")
        msgs: list[tuple[str, str, bool]] = [("system", sys_prompt, False)]
        think_chars = 0
        calls_seen = 0
        asst_turns = 0
        for t_i, (r_t, payload) in enumerate(parsed_turns):
            if r_t == "user":
                msgs.append(("user", str(payload), False))
            elif r_t == "tool":
                msgs.append(("tool", str(payload), False))
            elif r_t == "call":
                asst_turns += 1
                calls_seen += 1
                gear_s = GEAR_STRINGS[3 if is_multi_call else 2]
                th = _build_schema_plan_think(
                    payload["name"], payload["arguments"], schema_map, is_followup=(calls_seen > 1)
                )
                think_chars += len(th)
                tc_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                msgs.append(("assistant", f"{gear_s}<think>{th}</think>\n<tool_call>{tc_json}</tool_call>", True))
            else:
                asst_turns += 1
                txt_a = str(payload)
                if dom == "tool_direct" and not has_call:
                    # Instant mode on pure no-tool direct QA across gears (NO `<think>`)
                    g_dir = 1 if rng.random() < 0.70 else (2 if rng.random() < 0.75 else 3)
                    msgs.append(("assistant", f"{GEAR_STRINGS[g_dir]}{txt_a}", True))
                elif dom == "tool_underspec":
                    gear_s = GEAR_STRINGS[rng.choice([2, 3])]
                    th = "Check available tool schemas and required parameters; do not fabricate missing tools or arguments."
                    think_chars += len(th)
                    abstain_sfx = "" if "<|abstain|>" in txt_a else " <|abstain|>"
                    msgs.append(("assistant", f"{gear_s}<think>{th}</think>\n{txt_a}{abstain_sfx}", True))
                else:
                    gear_s = GEAR_STRINGS[3 if is_multi_call else 2]
                    th = "Synthesize a concise, grounded response directly from the tool output."
                    think_chars += len(th)
                    msgs.append(("assistant", f"{gear_s}<think>{th}</think>\n{txt_a}", True))

        ep = _encode_episode_messages(
            tok,
            msgs,
            episode_id=f"glaive_v2_{idx:06d}",
            domain_kind=dom,
            think_char_len=think_chars,
            num_turns=max(1, asst_turns),
            max_seq_len=max_seq_len,
        )
        if ep is None:
            continue
        if dom == "tool_exec":
            out_exec.append(ep)
        elif dom == "tool_underspec":
            out_underspec.append(ep)
        else:
            out_direct.append(ep)

    return out_exec + out_direct + out_underspec


def _convert_hermes_episodes(
    hermes_paths: list[Path],
    tok: Tokenizer,
    *,
    max_total: int = 3800,
    hammer_prob: float = 0.42,
    max_seq_len: int = 1536,
    seed: int = 20261202,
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
        tools_val = rec.get("tools")
        if isinstance(tools_val, str) and tools_val.strip():
            try:
                parsed_tools = json.loads(tools_val)
                if isinstance(parsed_tools, list):
                    tools_val = parsed_tools
            except Exception:
                tools_val = None
        if isinstance(tools_val, list):
            for t_item in tools_val:
                if isinstance(t_item, dict):
                    raw_tools.append(t_item)
        sys_val = str(convs[0].get("value", "")) if convs[0].get("from") == "system" else ""
        m_tools = tools_pat.search(sys_val)
        if not raw_tools and m_tools is not None:
            raw_tools = _parse_json_objects_stream(m_tools.group(1))
        schemas = [ns for s in raw_tools if (ns := _normalize_schema(s)) is not None]
        if not schemas:
            continue
        schema_names = {s["name"] for s in schemas}

        parsed_turns: list[tuple[str, Any]] = []
        ok_p = True
        has_call = False
        for c in convs:
            fr = str(c.get("from", "")).lower()
            val = str(c.get("value", ""))
            if fr == "system":
                continue
            elif fr in ("human", "user"):
                u_s = _clean_tags_from_general_text(val)
                if not u_s:
                    ok_p = False
                    break
                parsed_turns.append(("user", u_s))
            elif fr == "tool":
                for mr in tr_pat.findall(val) or [val]:
                    ts = _sanitize_text(mr)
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
                    except Exception:
                        ok_p = False
                        break
                    tn = str(tc_obj.get("name", "")).strip()
                    ta = tc_obj.get("arguments", {})
                    if isinstance(ta, str):
                        try:
                            ta = json.loads(ta)
                        except Exception:
                            ok_p = False
                            break
                    if tn not in schema_names or not isinstance(ta, dict):
                        ok_p = False
                        break
                    has_call = True
                    parsed_turns.append(("call", {"name": tn, "arguments": ta}))
                else:
                    at = _clean_tags_from_general_text(val)
                    if not at:
                        ok_p = False
                        break
                    parsed_turns.append(("text", at))
        if not ok_p or not parsed_turns or parsed_turns[0][0] != "user":
            continue
        qk = str(parsed_turns[0][1])[:100]
        if qk in seen_q:
            continue
        seen_q.add(qk)

        cur_schemas = list(schemas)
        if rng.random() < hammer_prob:
            cur_schemas, parsed_turns = _apply_hammer_to_conversation(cur_schemas, parsed_turns, rng)
        schema_map = {s["name"]: s for s in cur_schemas}
        n_calls = sum(1 for rt, _ in parsed_turns if rt == "call")
        is_multi = n_calls >= 2
        dom = "tool_exec" if has_call else "tool_direct"

        msgs: list[tuple[str, str, bool]] = [("system", format_mcp_system_prompt(cur_schemas, lang="en"), False)]
        think_chars = 0
        calls_seen = 0
        asst_turns = 0
        for rt, pay in parsed_turns:
            if rt == "user":
                msgs.append(("user", str(pay), False))
            elif rt == "tool":
                msgs.append(("tool", str(pay), False))
            elif rt == "call":
                asst_turns += 1
                calls_seen += 1
                gs = GEAR_STRINGS[3 if is_multi else 2]
                th = _build_schema_plan_think(pay["name"], pay["arguments"], schema_map, is_followup=(calls_seen > 1))
                think_chars += len(th)
                msgs.append(
                    ("assistant", f"{gs}<think>{th}</think>\n<tool_call>{json.dumps(pay, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True)
                )
            else:
                asst_turns += 1
                if not has_call:
                    msgs.append(("assistant", f"{GEAR_STRINGS[1]}{str(pay)}", True))
                else:
                    gs = GEAR_STRINGS[3 if is_multi else 2]
                    th = "Review the returned tool JSON observation and state the accurate answer."
                    think_chars += len(th)
                    msgs.append(("assistant", f"{gs}<think>{th}</think>\n{str(pay)}", True))

        ep = _encode_episode_messages(
            tok,
            msgs,
            episode_id=f"hermes_v2_{idx:06d}",
            domain_kind=dom,
            think_char_len=think_chars,
            num_turns=max(1, asst_turns),
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)
    return out


def _build_synthetic_tool_and_recovery_episodes(
    tok: Tokenizer,
    *,
    num_triplets: int = 2400,
    num_recovery: int = 800,
    hammer_prob: float = 0.50,
    max_seq_len: int = 1536,
    seed: int = 20261220,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks = build_train_tasks(
        num_triplets=num_triplets,
        seed=seed,
        hammer_prob=hammer_prob,
        include_oracle=True,
        diverse_v2=True,
    )
    out: list[dict[str, Any]] = []
    for t in tasks:
        if t.category == "direct_qa":
            # Instant Direct Mode on no-tool direct_qa (`<|thought_r1|>/<|thought_r2|>` and small `r3`, ZERO `<think>`!)
            ans_txt = ""
            if t.oracle_turns:
                raw_a = str(t.oracle_turns[-1]["assistant"])
                ans_txt = raw_a.split("</think>", 1)[1].strip() if "</think>" in raw_a else _clean_tags_from_general_text(raw_a)
            g_dir = 1 if rng.random() < 0.68 else (2 if rng.random() < 0.72 else 3)
            msgs: list[tuple[str, str, bool]] = [
                ("system", t.system_prompt, False),
                ("user", t.user_prompt, False),
                ("assistant", f"{GEAR_STRINGS[g_dir]}{ans_txt}", True),
            ]
            ep = _encode_episode_messages(
                tok, msgs, episode_id=t.task_id, domain_kind="tool_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len
            )
            if ep is not None:
                out.append(ep)
        else:
            dom = "tool_exec" if t.category.startswith("executable") else "tool_underspec"
            msgs_m: list[tuple[str, str, bool]] = [("system", t.system_prompt, False), ("user", t.user_prompt, False)]
            think_chars = 0
            for t_i, turn in enumerate(t.oracle_turns):
                asst_s = str(turn["assistant"]).strip()
                # Force gear in {2, 3} when <think> / tool call is used; mix R=2 and R=3 on underspecified too
                if t.category == "underspecified" and t_i == 0 and asst_s.startswith(GEAR_STRINGS[3]) and rng.random() < 0.45:
                    asst_s = GEAR_STRINGS[2] + asst_s[len(GEAR_STRINGS[3]) :]
                elif t.category == "executable_1turn" and t_i == 0 and asst_s.startswith(GEAR_STRINGS[2]) and rng.random() < 0.25:
                    asst_s = GEAR_STRINGS[3] + asst_s[len(GEAR_STRINGS[2]) :]
                if "<think>" in asst_s and "</think>" in asst_s:
                    think_chars += len(asst_s.split("<think>", 1)[1].split("</think>", 1)[0])
                msgs_m.append(("assistant", asst_s, True))
                if turn.get("tool_obs") is not None:
                    msgs_m.append(("tool", str(turn["tool_obs"]), False))
            ep = _encode_episode_messages(
                tok,
                msgs_m,
                episode_id=t.task_id,
                domain_kind=dom,
                think_char_len=think_chars,
                num_turns=max(1, len(t.oracle_turns)),
                max_seq_len=max_seq_len,
            )
            if ep is not None:
                out.append(ep)

    # Explicit Turn-2 Tool-Error Recovery Episodes (`{"ok": false, "error": ...}` -> retry OR safe abstain)
    rec_pool = [t for t in tasks if t.category == "executable_1turn" and t.expected_calls and t.oracle_turns]
    for r_i in range(min(num_recovery, len(rec_pool) * 2)):
        base_t = rec_pool[r_i % len(rec_pool)]
        gold_call = base_t.expected_calls[0]
        sch_names = [s["name"] for s in base_t.schemas]
        other_names = [n for n in sch_names if n != gold_call["name"]]
        mode = r_i % 3
        msgs_r: list[tuple[str, str, bool]] = [("system", base_t.system_prompt, False), ("user", base_t.user_prompt, False)]
        if mode == 0 and gold_call["arguments"]:
            # Mode A: Wrong param key or missing param in Turn 1 -> reads schema error -> self-corrects Turn 2 -> final answer Turn 3
            first_k = next(iter(gold_call["arguments"].keys()))
            bad_args = {k: v for k, v in gold_call["arguments"].items() if k != first_k}
            bad_call = {"name": gold_call["name"], "arguments": bad_args}
            err_obs = json.dumps({"ok": False, "error": f"missing required parameter: {first_k}"}, ensure_ascii=False, separators=(",", ":"))
            msgs_r.append(
                ("assistant", f"{GEAR_STRINGS[2]}<think>まず必須と思われる引数でツールを実行してみます。</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True)
            )
            msgs_r.append(("tool", err_obs, False))
            msgs_r.append(
                (
                    "assistant",
                    f"{GEAR_STRINGS[3]}<think>ツールから missing required parameter: {first_k} エラーが返ったため、JSON Schema の全必須引数 ({first_k}) を補って再実行します。</think>\n<tool_call>{json.dumps(gold_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>",
                    True,
                )
            )
            msgs_r.append(("tool", str(base_t.oracle_turns[0]["tool_obs"]), False))
            fin_a = str(base_t.oracle_turns[-1]["assistant"])
            if fin_a.startswith(GEAR_STRINGS[2]):
                fin_a = GEAR_STRINGS[3] + fin_a[len(GEAR_STRINGS[2]) :]
            msgs_r.append(("assistant", fin_a, True))
        elif mode == 1 and other_names:
            # Mode B: Wrong tool picked Turn 1 -> reads error -> selects right tool matching schema description Turn 2 -> final answer Turn 3
            wrong_n = rng.choice(other_names)
            bad_call = {"name": wrong_n, "arguments": {}}
            err_obs = json.dumps({"ok": False, "error": f"tool '{wrong_n}' schema mismatch for request"}, ensure_ascii=False, separators=(",", ":"))
            msgs_r.append(
                ("assistant", f"{GEAR_STRINGS[2]}<think>候補ツール {wrong_n} を試します。</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True)
            )
            msgs_r.append(("tool", err_obs, False))
            msgs_r.append(
                (
                    "assistant",
                    f"{GEAR_STRINGS[3]}<think>前回の {wrong_n} はエラーになったため、スキーマ説明に一致する {gold_call['name']} へ切り替えて正確に呼び出します。</think>\n<tool_call>{json.dumps(gold_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>",
                    True,
                )
            )
            msgs_r.append(("tool", str(base_t.oracle_turns[0]["tool_obs"]), False))
            fin_a = str(base_t.oracle_turns[-1]["assistant"])
            if fin_a.startswith(GEAR_STRINGS[2]):
                fin_a = GEAR_STRINGS[3] + fin_a[len(GEAR_STRINGS[2]) :]
            msgs_r.append(("assistant", fin_a, True))
        else:
            # Mode C: Turn 1 returns unrecoverable unknown record error -> Turn 2 explains error cleanly & <|abstain|> instead of guessing
            bad_call = dict(gold_call)
            err_obs = json.dumps({"ok": False, "error": "unknown target record: not found in state"}, ensure_ascii=False, separators=(",", ":"))
            msgs_r.append(
                ("assistant", f"{GEAR_STRINGS[2]}<think>スキーマに従ってツール {gold_call['name']} を呼び出します。</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True)
            )
            msgs_r.append(("tool", err_obs, False))
            msgs_r.append(
                (
                    "assistant",
                    f"{GEAR_STRINGS[3]}<think>ツール結果が ok=false (not found in state) となったため、数値を捏造せず失敗を正直に報告します。</think>\n対象データが見つからなかったため回答を確定できません（エラー: unknown target record）。<|abstain|>",
                    True,
                )
            )
        ep = _encode_episode_messages(
            tok,
            msgs_r,
            episode_id=f"tool_recovery_{r_i:05d}",
            domain_kind="tool_exec" if mode != 2 else "tool_underspec",
            think_char_len=90,
            num_turns=3 if mode != 2 else 2,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)
    return out


def _generate_verified_ja_math_cot_pair(rng: random.Random, idx: int) -> tuple[str, str, str, float]:
    """
    Generates verified multi-step Japanese arithmetic & word problems returning:
      `(user_prompt_with_think_or_step, think_body, final_answer_str, exact_numeric_val)`.
    """
    kind = idx % 10
    ask_think = "<think>で途中計算を整理したうえで" if rng.random() < 0.7 else "途中の式を示したうえで"

    if kind == 0:
        # Unit price * qty -> bulk discount % -> shipping -> 10% tax (exact integer rounded!)
        unit_p = rng.choice([3200, 4800, 6400, 8500, 9600, 12800, 14400, 16000])
        qty = rng.choice([2, 3, 4, 5, 6, 8])
        disc = rng.choice([10, 15, 20, 25])
        ship = rng.choice([550, 650, 800, 850, 1100, 1200])
        tax = rng.choice([8, 10])
        raw_sub = unit_p * qty
        after_disc = int(round(raw_sub * (100 - disc) / 100.0))
        pre_tax = after_disc + ship
        total = int(round(pre_tax * (100 + tax) / 100.0))
        q = (
            f"単価 {unit_p:,} 円の部品を {qty} 個購入すると {disc}% のまとめ買い割引が適用され、"
            f"さらに送料 {ship:,} 円（税抜）と全体の {tax}% の消費税が加算されます。{ask_think}最終請求額（整数円）を答えてください。"
        )
        th = (
            f"1) 割引前の商品合計: {unit_p} × {qty} = {raw_sub} 円\n"
            f"2) {disc}% 割引後: {raw_sub} × {100 - disc}/100 = {after_disc} 円\n"
            f"3) 送料加算後の税抜合計: {after_disc} + {ship} = {pre_tax} 円\n"
            f"4) {tax}% 消費税加算後: {pre_tax} × {100 + tax}/100 = {total} 円"
        )
        ans = f"最終請求額は {total} 円です。"
        return q, th, ans, float(total)

    if kind == 1:
        # Two-item mixed receipt + coupon deduction + tax
        p1, n1 = rng.choice([1200, 1800, 2400, 3500]), rng.choice([2, 3, 4, 5])
        p2, n2 = rng.choice([800, 1500, 2200, 4000]), rng.choice([2, 3, 4])
        coupon = rng.choice([500, 1000, 1500])
        sub = p1 * n1 + p2 * n2
        after_c = sub - coupon
        tot = int(round(after_c * 1.10))
        q = (
            f"{p1}円のアイテムを{n1}個と{p2}円のアイテムを{n2}個購入し、税抜合計から{coupon}円引きクーポンを使ったあと"
            f"10%の消費税が加算されます。{ask_think}最終支払額（整数円）を求めてください。"
        )
        th = (
            f"1) 小計 = {p1}×{n1} + {p2}×{n2} = {p1 * n1} + {p2 * n2} = {sub} 円\n"
            f"2) クーポン適用後 = {sub} - {coupon} = {after_c} 円\n"
            f"3) 税込合計(10%) = {after_c} × 1.1 = {tot} 円"
        )
        return q, th, f"最終支払額は {tot} 円です。", float(tot)

    if kind == 2:
        # Speed / distance / remaining travel time
        v1 = rng.choice([40, 50, 60, 75, 80, 90])
        t1 = rng.choice([2, 3, 4])
        rem_d = rng.choice([60, 90, 120, 150, 180])
        v2 = rng.choice([30, 45, 60])
        tot_d = v1 * t1 + rem_d
        t2_min = int(round((rem_d / v2) * 60))
        tot_min = t1 * 60 + t2_min
        q = (
            f"時速 {v1} kmで {t1} 時間走行したあと、残り {rem_d} kmを時速 {v2} kmで走りました。"
            f"{ask_think}全行程にかかった合計時間（分）を答えてください。"
        )
        th = (
            f"1) 前半の時間: {t1} 時間 = {t1 * 60} 分（距離 {v1 * t1} km、総距離 {tot_d} km）\n"
            f"2) 後半の時間: {rem_d} / {v2} 時間 = {rem_d / v2:.2f} 時間 = {t2_min} 分\n"
            f"3) 合計時間: {t1 * 60} + {t2_min} = {tot_min} 分"
        )
        return q, th, f"合計時間は {tot_min} 分です。", float(tot_min)

    if kind == 3:
        # Compound growth / interest integer exact or rounded
        pr = rng.choice([10000, 20000, 50000, 100000, 200000])
        r = rng.choice([10, 20])
        yrs = rng.choice([2, 3])
        v = pr
        steps_s = []
        for y in range(1, yrs + 1):
            nxt = int(round(v * (100 + r) / 100.0))
            steps_s.append(f"{y}年目: {v} × {100 + r}/100 = {nxt} 円")
            v = nxt
        q = f"元本 {pr:,} 円を年率 {r}% の複利で {yrs} 年間運用した場合の最終金額（整数円）を、{ask_think}計算してください。"
        return q, "\n".join(steps_s), f"最終金額は {v} 円です。", float(v)

    if kind == 4:
        # Work rate / batch cluster throughput
        n_nodes = rng.choice([4, 6, 8, 12, 16])
        gpus_per = rng.choice([4, 8])
        tok_s = rng.choice([150, 200, 250, 300, 400])
        sec = rng.choice([60, 120, 180, 300])
        tot_gpus = n_nodes * gpus_per
        tot_toks = tot_gpus * tok_s * sec
        q = (
            f"{n_nodes} 台のサーバーに各 {gpus_per} 基のGPUが搭載されており、1基あたり毎秒 {tok_s} トークン処理できます。"
            f"{ask_think}{sec} 秒間に全体で処理できる総トークン数を答えてください。"
        )
        th = (
            f"1) 総GPU数: {n_nodes} × {gpus_per} = {tot_gpus} 基\n"
            f"2) 全体スループット: {tot_gpus} × {tok_s} = {tot_gpus * tok_s} tokens/s\n"
            f"3) {sec}秒の総処理量: {tot_gpus * tok_s} × {sec} = {tot_toks}"
        )
        return q, th, f"総処理トークン数は {tot_toks} です。", float(tot_toks)

    if kind == 5:
        # Ratio allocation & difference
        r_a = rng.choice([2, 3, 4, 5])
        r_b = rng.choice([3, 5, 7])
        unit_k = rng.choice([120, 150, 200, 250, 400, 500])
        tot = (r_a + r_b) * unit_k
        part_a = r_a * unit_k
        part_b = r_b * unit_k
        q = f"合計 {tot} 個の製品を A と B に {r_a}:{r_b} の比で配分します。{ask_think}B に割り当てられる個数を求めてください。"
        th = (
            f"1) 比の合計: {r_a} + {r_b} = {r_a + r_b}\n"
            f"2) 1単位あたり: {tot} ÷ {r_a + r_b} = {unit_k}\n"
            f"3) A = {r_a} × {unit_k} = {part_a}, B = {r_b} × {unit_k} = {part_b}"
        )
        return q, th, f"B に割り当てられる個数は {part_b} 個です。", float(part_b)

    if kind == 6:
        # Weighted average across 2 batches
        c1, v1 = rng.choice([10, 15, 20, 25]), rng.choice([60, 70, 80, 90])
        c2, v2 = rng.choice([10, 20, 30]), rng.choice([40, 50, 100])
        # Guarantee exact integer weighted average via divisibility filter
        while (c1 * v1 + c2 * v2) % (c1 + c2) != 0:
            v2 += 1
        avg = (c1 * v1 + c2 * v2) // (c1 + c2)
        q = f"{c1} 人の平均点が {v1} 点、別の {c2} 人の平均点が {v2} 点のとき、{ask_think}全員の総合平均点を答えてください。"
        th = (
            f"1) 合計点: {c1}×{v1} + {c2}×{v2} = {c1 * v1} + {c2 * v2} = {c1 * v1 + c2 * v2}\n"
            f"2) 総人数: {c1} + {c2} = {c1 + c2}\n"
            f"3) 平均点: {c1 * v1 + c2 * v2} ÷ {c1 + c2} = {avg}"
        )
        return q, th, f"総合平均点は {avg} 点です。", float(avg)

    if kind == 7:
        # Linear system / ticket adult + child word problem
        a_n = rng.choice([3, 4, 5, 6, 8])
        c_n = rng.choice([2, 4, 5, 7])
        pa = rng.choice([1200, 1500, 1800, 2000])
        pc = rng.choice([600, 750, 900, 1000])
        paid = rng.choice([15000, 20000, 30000])
        cost = a_n * pa + c_n * pc
        while cost > paid:
            paid += 5000
        chg = paid - cost
        q = (
            f"大人 {pa} 円、子ども {pc} 円の入場券をそれぞれ {a_n} 枚、{c_n} 枚買い、{paid:,} 円札で支払います。"
            f"{ask_think}お釣りは何円ですか？"
        )
        th = (
            f"1) 大人の代金: {pa} × {a_n} = {a_n * pa} 円\n"
            f"2) 子どもの代金: {pc} × {c_n} = {c_n * pc} 円\n"
            f"3) 合計 = {cost} 円、お釣り = {paid} - {cost} = {chg} 円"
        )
        return q, th, f"お釣りは {chg} 円です。", float(chg)

    if kind == 8:
        # Inventory replenishment & net end stock
        init_s = rng.choice([45, 80, 120, 150, 200])
        ship_d = rng.choice([12, 15, 18, 20])
        days = rng.choice([3, 4, 5])
        restock = rng.choice([40, 60, 75, 100])
        fin = init_s - ship_d * days + restock
        q = (
            f"倉庫に初期在庫 {init_s} 個あり、{days} 日間毎日 {ship_d} 個ずつ出荷したあと {restock} 個追加入荷しました。"
            f"{ask_think}最終在庫数を答えてください。"
        )
        th = (
            f"1) 総出荷数: {ship_d} × {days} = {ship_d * days} 個\n"
            f"2) 出荷後残数: {init_s} - {ship_d * days} = {init_s - ship_d * days} 個\n"
            f"3) 追加入荷後: {init_s - ship_d * days} + {restock} = {fin} 個"
        )
        return q, th, f"最終在庫数は {fin} 個です。", float(fin)

    # kind == 9: Percentage change twice (increase then decrease)
    base = rng.choice([1000, 2000, 2500, 4000, 5000, 8000, 10000])
    up = rng.choice([10, 20, 25, 40])
    down = rng.choice([10, 20, 30])
    s1 = int(round(base * (100 + up) / 100.0))
    s2 = int(round(s1 * (100 - down) / 100.0))
    q = f"基準値 {base} を {up}% 増やしたあと、その結果から {down}% 減らすと最終値はいくらになりますか？{ask_think}整数で答えてください。"
    th = (
        f"1) {up}% 増加後: {base} × {100 + up}/100 = {s1}\n"
        f"2) {down}% 減少後: {s1} × {100 - down}/100 = {s2}"
    )
    return q, th, f"最終値は {s2} です。", float(s2)


def _convert_math_and_cot_episodes(
    tok: Tokenizer,
    *,
    gsm8k_train_parquet: Path,
    bespoke_parquet: Path,
    amenokaku_json: Path,
    num_prog_ja: int = 3800,
    max_seq_len: int = 1536,
    seed: int = 20261203,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    # 1. OpenAI GSM8K train (~7,200 clean English verified arithmetic CoTs)
    df_g = pd.read_parquet(gsm8k_train_parquet)
    calc_pat = re.compile(r"<<[^>]*>>")
    for idx, row in df_g.iterrows():
        q = _sanitize_text(row["question"])
        raw_a = _sanitize_text(row["answer"])
        if "####" not in raw_a:
            continue
        rationale, fin = raw_a.rsplit("####", 1)
        rationale = calc_pat.sub("", rationale).strip()
        fin = fin.strip()
        if not rationale or not fin:
            continue
        gear_s = GEAR_STRINGS[3 if len(rationale) > 220 else 2]
        asst = f"{gear_s}<think>{rationale}</think>\nFinal answer: {fin}"
        ep = _encode_episode_messages(
            tok,
            [("user", q, False), ("assistant", asst, True)],
            episode_id=f"gsm8k_en_{idx:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(rationale),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)

    # 2. Programmatic verified Japanese multi-step arithmetic CoT (~3,800 examples)
    for j_i in range(num_prog_ja):
        q, th, ans, _ = _generate_verified_ja_math_cot_pair(rng, j_i)
        gs = GEAR_STRINGS[3 if (j_i % 3 != 0) else 2]
        ep = _encode_episode_messages(
            tok,
            [("user", q, False), ("assistant", f"{gs}<think>{th}</think>\n{ans}", True)],
            episode_id=f"prog_ja_math_{j_i:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(th),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)

    # 3. Bespoke-Stratos-17k compact reasoning traces (<|begin_of_thought|> -> <think>)
    df_b = pd.read_parquet(bespoke_parquet)
    besp_kept = 0
    besp_indices = list(range(len(df_b)))
    rng.shuffle(besp_indices)
    for idx in besp_indices:
        if besp_kept >= 2200:
            break
        convs = df_b.iloc[idx]["conversations"]
        if len(convs) != 2:
            continue
        u_raw = _clean_tags_from_general_text(convs[0]["value"])
        a_raw = str(convs[1]["value"])
        if "<|begin_of_thought|>" not in a_raw or "<|end_of_thought|>" not in a_raw:
            continue
        th_raw = a_raw.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0]
        sol_raw = a_raw.split("<|end_of_thought|>", 1)[1]
        th_clean = _clean_tags_from_general_text(th_raw)
        sol_clean = _clean_tags_from_general_text(sol_raw)
        if not u_raw or not th_clean or not sol_clean or len(th_clean) + len(sol_clean) > 4600:
            continue
        ep = _encode_episode_messages(
            tok,
            [("user", u_raw, False), ("assistant", f"{GEAR_STRINGS[3]}<think>{th_clean}</think>\n{sol_clean}", True)],
            episode_id=f"bespoke_{idx:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(th_clean),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)
            besp_kept += 1

    # 4. Amenokaku Japanese Code Instruct (concise CoT for non-trivial multi-line tasks)
    aka = json.loads(amenokaku_json.read_text(encoding="utf-8"))
    rng.shuffle(aka)
    aka_kept = 0
    for idx, rec in enumerate(aka):
        if aka_kept >= 2600:
            break
        inst = _clean_tags_from_general_text(rec.get("instruction", ""))
        inp_s = _clean_tags_from_general_text(rec.get("input", ""))
        out_s = _clean_tags_from_general_text(rec.get("output", ""))
        if not inst or not out_s or len(out_s) > 2200:
            continue
        user_txt = f"{inst}\n{inp_s}".strip() if inp_s else inst
        if "\n" in out_s or len(out_s) > 120:
            th_code = f"要件を整理します: {inst[:90]}。入力形式とエッジケースを確認してコードを実装します。"
            asst = f"{GEAR_STRINGS[2]}<think>{th_code}</think>\n{out_s}"
            tc = len(th_code)
            dom_k = "cot_reasoning"
        else:
            asst = f"{GEAR_STRINGS[1]}{out_s}"
            tc = 0
            dom_k = "ja_chat_replay"
        ep = _encode_episode_messages(
            tok,
            [("user", user_txt, False), ("assistant", asst, True)],
            episode_id=f"amenokaku_{idx:05d}",
            domain_kind=dom_k,
            think_char_len=tc,
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)
            aka_kept += 1

    return out


def _convert_instant_ja_bilingual_episodes(
    tok: Tokenizer,
    *,
    clean_jsonl: Path,
    qa_jsonl: Path,
    magpie_jsonl: Path,
    max_seq_len: int = 1536,
    seed: int = 20261204,
) -> list[dict[str, Any]]:
    """
    Converts local concise/QA JA + Magpie-JA into pure **Instant Mode** (`<|thought_r1|>`/`<|thought_r2|>`
    with ZERO `<think>` tags!) so general Japanese QA stays fast and crisp.
    """
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen_u: set[str] = set()

    def _add_record(msgs_raw: list[dict[str, Any]], ep_id: str, max_asst_chars: int = 900) -> bool:
        if not isinstance(msgs_raw, list):
            return False
        msgs_clean: list[tuple[str, str, bool]] = []
        first_u = ""
        asst_turns = 0
        for m in msgs_raw:
            role = str(m.get("role", m.get("from", ""))).strip().lower()
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant"):
                role = "assistant"
            elif role != "system":
                continue
            txt = _clean_tags_from_general_text(m.get("content", m.get("value", "")))
            if not txt:
                return False
            # Drop HTML/garbled or prompt-asking-for-think rows from Instant bucket
            if "<a href" in txt or "http://schemas" in txt or "<think>" in txt or "途中計算" in txt:
                return False
            if role == "user":
                if not first_u:
                    first_u = txt[:100]
                msgs_clean.append(("user", txt, False))
            elif role == "assistant":
                if len(txt) > max_asst_chars:
                    return False
                asst_turns += 1
                p_r = rng.random()
                g_id = 1 if (len(txt) <= 280 and p_r < 0.68) else (2 if p_r < 0.92 else 3)
                msgs_clean.append(("assistant", f"{GEAR_STRINGS[g_id]}{txt}", True))
            else:
                msgs_clean.append(("system", txt, False))

        if not first_u or first_u in seen_u or asst_turns == 0:
            return False
        ep = _encode_episode_messages(
            tok, msgs_clean, episode_id=ep_id, domain_kind="ja_chat_replay", think_char_len=0, num_turns=asst_turns, max_seq_len=max_seq_len
        )
        if ep is None:
            return False
        seen_u.add(first_u)
        out.append(ep)
        return True

    # 1. Local concise clean JA (priority)
    clean_lines = clean_jsonl.read_text(encoding="utf-8").splitlines()
    rng.shuffle(clean_lines)
    kept_clean = 0
    for i, ln in enumerate(clean_lines):
        if kept_clean >= 6000:
            break
        if ln.strip():
            rec = json.loads(ln)
            if _add_record(rec.get("messages", []), f"ja_clean_{i:05d}", max_asst_chars=900):
                kept_clean += 1

    # 2. Local sft_ja_qa
    qa_lines = qa_jsonl.read_text(encoding="utf-8").splitlines()
    rng.shuffle(qa_lines)
    kept_qa = 0
    for i, ln in enumerate(qa_lines):
        if kept_qa >= 4500:
            break
        if ln.strip():
            rec = json.loads(ln)
            if _add_record(rec.get("messages", []), f"ja_qa_{i:05d}", max_asst_chars=700):
                kept_qa += 1

    # 3. Streamed Magpie-JA
    mag_lines = magpie_jsonl.read_text(encoding="utf-8").splitlines()
    rng.shuffle(mag_lines)
    kept_mag = 0
    for i, ln in enumerate(mag_lines):
        if kept_mag >= 4500:
            break
        if ln.strip():
            rec = json.loads(ln)
            if _add_record(rec.get("conversations", rec.get("messages", [])), f"magpie_ja_{i:05d}", max_asst_chars=750):
                kept_mag += 1

    return out


def _build_rl_and_eval_math_pools(
    tok: Tokenizer,
    *,
    gsm8k_ja_train_pq: Path,
    gsm8k_en_train_pq: Path,
    gsm8k_ja_test_pq: Path,
    gsm8k_en_test_pq: Path,
    seed: int = 20261205,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    rl_pool: list[dict[str, Any]] = []

    def _to_float(val_s: Any) -> float | None:
        s = str(val_s).replace(",", "").strip()
        if "####" in s:
            s = s.rsplit("####", 1)[1].strip()
        try:
            return float(s)
        except Exception:
            return None

    # Train Japanese GSM8K
    df_ja_tr = pd.read_parquet(gsm8k_ja_train_pq)
    ja_idxs = list(range(len(df_ja_tr)))
    rng.shuffle(ja_idxs)
    for i in ja_idxs:
        if len(rl_pool) >= 3000:
            break
        q = _clean_tags_from_general_text(df_ja_tr.iloc[i]["question"])
        num = _to_float(df_ja_tr.iloc[i]["answer"])
        if q and num is not None and math_finite(num):
            rl_pool.append(
                {
                    "task_id": f"rl_gsm8k_ja_{i:05d}",
                    "source": "gsm8k_ja_train",
                    "lang": "ja",
                    "user_prompt": f"{q}\n<think>で途中計算を整理し、最後に数値のみで答えを答えてください。",
                    "gold_answer": float(num),
                }
            )

    # Train English GSM8K
    df_en_tr = pd.read_parquet(gsm8k_en_train_pq)
    en_idxs = list(range(len(df_en_tr)))
    rng.shuffle(en_idxs)
    cnt_en = 0
    for i in en_idxs:
        if cnt_en >= 1000:
            break
        q = _clean_tags_from_general_text(df_en_tr.iloc[i]["question"])
        num = _to_float(df_en_tr.iloc[i]["answer"])
        if q and num is not None and math_finite(num):
            rl_pool.append(
                {
                    "task_id": f"rl_gsm8k_en_{i:05d}",
                    "source": "gsm8k_en_train",
                    "lang": "en",
                    "user_prompt": f"{q}\nShow step-by-step arithmetic inside <think>...</think> and give the final number.",
                    "gold_answer": float(num),
                }
            )
            cnt_en += 1

    # Procedural Japanese arithmetic for RLVR
    for p_i in range(1000):
        q, _, _, num = _generate_verified_ja_math_cot_pair(rng, 100_000 + p_i)
        rl_pool.append(
            {
                "task_id": f"rl_prog_ja_{p_i:05d}",
                "source": "prog_ja_train",
                "lang": "ja",
                "user_prompt": q,
                "gold_answer": float(num),
            }
        )

    # Strictly Held-Out 64-Problem Verifiable Math CoT Benchmark
    eval_rng = random.Random(2026999)
    eval_64: list[dict[str, Any]] = []
    df_ja_te = pd.read_parquet(gsm8k_ja_test_pq)
    ja_te_idxs = list(range(len(df_ja_te)))
    eval_rng.shuffle(ja_te_idxs)
    for i in ja_te_idxs[:32]:
        q = _clean_tags_from_general_text(df_ja_te.iloc[i]["question"])
        num = _to_float(df_ja_te.iloc[i]["answer"])
        assert num is not None
        eval_64.append(
            {
                "task_id": f"eval_gsm8k_ja_{i:04d}",
                "source": "gsm8k_ja_test",
                "lang": "ja",
                "user_prompt": f"{q}\n<think>で途中計算を整理し、最後に最終数値（最終回答: 数値）を答えてください。",
                "gold_answer": float(num),
            }
        )

    df_en_te = pd.read_parquet(gsm8k_en_test_pq)
    en_te_idxs = list(range(len(df_en_te)))
    eval_rng.shuffle(en_te_idxs)
    for i in en_te_idxs[:16]:
        q = _clean_tags_from_general_text(df_en_te.iloc[i]["question"])
        num = _to_float(df_en_te.iloc[i]["answer"])
        assert num is not None
        eval_64.append(
            {
                "task_id": f"eval_gsm8k_en_{i:04d}",
                "source": "gsm8k_en_test",
                "lang": "en",
                "user_prompt": f"{q}\nReason inside <think>...</think> and provide the final numerical answer.",
                "gold_answer": float(num),
            }
        )

    for j_i in range(16):
        q, _, _, num = _generate_verified_ja_math_cot_pair(eval_rng, 500_000 + j_i)
        eval_64.append(
            {
                "task_id": f"eval_prog_ja_{j_i:04d}",
                "source": "unseen_prog_ja",
                "lang": "ja",
                "user_prompt": q,
                "gold_answer": float(num),
            }
        )

    return rl_pool, eval_64


def math_finite(x: float) -> bool:
    return np.isfinite(x) and abs(x) < 1e15


def _build_long_ctx_8k_replay_and_passkey(
    tok: Tokenizer,
    pretrain_bin: Path,
    *,
    num_pretrain_8k: int = 80,
    num_passkey_8k: int = 80,
    ctx_len: int = 8192,
    seed: int = 20261206,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs `ctx_len=8192` general pretrain spans + Japanese Passkey Retrieval sequences
    strictly from `data/ja_showcase_1b/pretrain_1b.uint16.bin` (0 holdout/val overlap!).
    """
    rng = np.random.default_rng(seed)
    mm = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")
    pool_len = len(mm)
    span = ctx_len + 1

    inps: list[np.ndarray] = []
    tgts: list[np.ndarray] = []

    # 1. Raw pretrain spans across full 1B multilingual/code pool
    for _ in range(num_pretrain_8k):
        st = int(rng.integers(0, pool_len - span - 1))
        arr = np.asarray(mm[st : st + span], dtype=np.int64)
        inp = arr[:-1]
        tgt = np.where((arr[1:] != EOS_TOKEN_ID) & (arr[1:] != PAD_ID), arr[1:], -100)
        if (tgt != -100).any():
            inps.append(inp)
            tgts.append(tgt)

    # 2. Synthetic long-context retrieval spans inside `ctx=4096..8192` pretrain filler (`FoX` + `TALA-MLA` anchor!)
    scrub_ids = tok.encode("、", add_special_tokens=False).ids
    scrub_tok = int(scrub_ids[0]) if scrub_ids else 15
    nl_toks = tok.encode("\n", add_special_tokens=False).ids
    p_variants = [
        ("【社内検証コード: VK-{code}】", "\n記録されている社内検証コードは VK-", "{code}"),
        ("メモ番号 REF-{code} を保管してください。", "\n保管されたメモ番号は REF-", "{code}"),
        ("システム識別子 ID-{code} を記憶してください。", "\n記憶したシステム識別子は ID-", "{code}"),
    ]

    for p_i in range(num_passkey_8k):
        seq_l = ctx_len if (p_i % 3 != 0) else 4096
        st = int(rng.integers(0, pool_len - seq_l - 8))
        bg = np.asarray(mm[st : st + seq_l + 1], dtype=np.int64)
        bg[bg == EOS_TOKEN_ID] = scrub_tok
        code = int(rng.integers(100000, 999999))
        n_tmpl, c_tmpl, a_tmpl = p_variants[p_i % len(p_variants)]
        n_ids = [t for t in tok.encode(n_tmpl.format(code=code), add_special_tokens=False).ids if t != EOS_TOKEN_ID]
        c_ids = [t for t in tok.encode(c_tmpl, add_special_tokens=False).ids if t != EOS_TOKEN_ID]
        a_ids = [t for t in tok.encode(a_tmpl.format(code=code), add_special_tokens=False).ids if t != EOS_TOKEN_ID] + [IM_END_ID]

        ins_pos = int(rng.integers(64, max(128, seq_l // 3)))
        if ins_pos + len(n_ids) < seq_l - len(c_ids) - len(a_ids) - 32:
            bg[ins_pos : ins_pos + len(n_ids)] = n_ids
        tail_total = len(c_ids) + len(a_ids)
        t_start = seq_l + 1 - tail_total
        bg[t_start : t_start + len(c_ids)] = c_ids
        bg[t_start + len(c_ids) : t_start + tail_total] = a_ids

        # Pad shorter 4096 items cleanly to 8192 for uniform stacking
        inp_full = np.full((ctx_len,), PAD_ID, dtype=np.int64)
        tgt_full = np.full((ctx_len,), -100, dtype=np.int64)
        inp_full[:seq_l] = bg[:-1]
        # Supervise answer tokens + sampled retrieval tail + pretrain LM continuation
        tgt_row = np.where((bg[1:] != EOS_TOKEN_ID) & (bg[1:] != PAD_ID), bg[1:], -100)
        # Boost answer gradient indirectly cleanly without duplicating by supervising tail + background evenly
        tgt_full[:seq_l] = tgt_row
        # Extra exact weight: ensure answer slice isn't masked out even if EOS matched
        ans_lo = t_start + len(c_ids) - 1
        tgt_full[ans_lo : ans_lo + len(a_ids)] = bg[t_start + len(c_ids) : t_start + tail_total]
        inps.append(inp_full)
        tgts.append(tgt_full)

    idx_perm = rng.permutation(len(inps))
    return np.stack(inps)[idx_perm], np.stack(tgts)[idx_perm]


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare scaled Post-Training V2 corpus into data/posttrain_v2/")
    ap.add_argument("--tok-path", default=str(ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "posttrain_v2"))
    ap.add_argument("--max-seq-len", type=int, default=1536)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "_raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tok_path)

    print("[V2 Data] 1/5 Converting Glaive-v2 + Hermes + 2,400 Synthetic MCP + Error Recovery...", flush=True)
    glv_eps = _convert_glaive_episodes(raw_dir / "glaive_v2" / "glaive-function-calling-v2.json", tok, max_total=8500, max_seq_len=args.max_seq_len)
    her_eps = _convert_hermes_episodes(
        [
            raw_dir / "hermes" / "func-calling.json",
            raw_dir / "hermes" / "glaive-function-calling-5k.json",
            raw_dir / "hermes" / "func-calling-singleturn.json",
        ],
        tok,
        max_total=5200,
        max_seq_len=args.max_seq_len,
    )
    syn_eps = _build_synthetic_tool_and_recovery_episodes(tok, num_triplets=2400, num_recovery=800, max_seq_len=args.max_seq_len)
    tool_eps = glv_eps + her_eps + syn_eps

    print("[V2 Data] 2/5 Building GSM8K-EN + Bespoke-Stratos + Amenokaku + Programmatic JA Math CoT...", flush=True)
    cot_and_aka_eps = _convert_math_and_cot_episodes(
        tok,
        gsm8k_train_parquet=raw_dir / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        bespoke_parquet=raw_dir / "bespoke" / "data" / "train-00000-of-00001.parquet",
        amenokaku_json=raw_dir / "amenokaku" / "amenokaku_code_instruct.json",
        num_prog_ja=3800,
        max_seq_len=args.max_seq_len,
    )
    cot_eps = [e for e in cot_and_aka_eps if e["domain_kind"] == "cot_reasoning"]
    aka_inst_eps = [e for e in cot_and_aka_eps if e["domain_kind"] != "cot_reasoning"]

    print("[V2 Data] 3/5 Building Instant JA & Bilingual QA corpus (NO <think> mode)...", flush=True)
    inst_eps = _convert_instant_ja_bilingual_episodes(
        tok,
        clean_jsonl=ROOT / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl",
        qa_jsonl=ROOT / "data" / "ja_showcase_1b" / "sft_ja_qa.jsonl",
        magpie_jsonl=raw_dir / "magpie_20k.jsonl",
        max_seq_len=args.max_seq_len,
    )
    inst_eps.extend(aka_inst_eps)

    print("[V2 Data] 4/5 Building RLVR Verifiable Math Train Pool + Held-Out 64 Math Benchmark...", flush=True)
    rl_math, eval_math_64 = _build_rl_and_eval_math_pools(
        tok,
        gsm8k_ja_train_pq=raw_dir / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet",
        gsm8k_en_train_pq=raw_dir / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        gsm8k_ja_test_pq=raw_dir / "gsm8k_ja" / "data" / "test-00000-of-00001.parquet",
        gsm8k_en_test_pq=raw_dir / "gsm8k" / "main" / "test-00000-of-00001.parquet",
    )

    print("[V2 Data] 5/5 Building 8,192-ctx Pretrain + Long-Context Passkey Anchor Corpus...", flush=True)
    lc_inps, lc_tgts = _build_long_ctx_8k_replay_and_passkey(
        tok,
        ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin",
        num_pretrain_8k=80,
        num_passkey_8k=80,
        ctx_len=8192,
    )

    # Also add ~350 general `pretrain_ja_replay` episodes at ctx=1536 from pretrain_1b.uint16.bin
    rng_pt = random.Random(20261209)
    mm_pt = np.memmap(ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", dtype=np.uint16, mode="r")
    pt_eps: list[dict[str, Any]] = []
    for p_i in range(400):
        off = rng_pt.randrange(0, len(mm_pt) - args.max_seq_len - 2)
        t_arr = [int(x) for x in mm_pt[off : off + args.max_seq_len].tolist()] + [EOS_TOKEN_ID]
        m_arr = [tid not in (EOS_TOKEN_ID, PAD_ID) for tid in t_arr]
        if any(m_arr[1:]):
            pt_eps.append(
                {
                    "episode_id": f"pretrain_v2_{p_i:04d}",
                    "domain_kind": "pretrain_ja_replay",
                    "tokens": t_arr,
                    "loss_mask": m_arr,
                    "think_char_len": 0,
                    "num_turns": 1,
                }
            )

    all_sft = tool_eps + cot_eps + inst_eps + pt_eps
    Random_shuf = random.Random(20261210)
    Random_shuf.shuffle(all_sft)

    # Save fast tokenized bundle + compact preview/audit JSONLs + RL/Eval JSONLs + 8k npz
    torch.save(all_sft, out_dir / "tokenized_sft_v2.pt")
    np.savez_compressed(out_dir / "long_ctx_8k_v2.npz", inps=lc_inps, tgts=lc_tgts)

    def _write_jsonl_preview(path: Path, rows: list[dict[str, Any]], *, decode_text: bool = True) -> None:
        with path.open("w", encoding="utf-8") as fp:
            for r in rows:
                if decode_text and "tokens" in r:
                    rec_out = {
                        "episode_id": r["episode_id"],
                        "domain_kind": r["domain_kind"],
                        "num_tokens": len(r["tokens"]),
                        "supervised_tokens": int(sum(1 for m in r["loss_mask"][1:] if m)),
                        "text": tok.decode(r["tokens"], skip_special_tokens=False),
                    }
                else:
                    rec_out = r
                fp.write(json.dumps(rec_out, ensure_ascii=False) + "\n")

    _write_jsonl_preview(out_dir / "tool_episodes_v2.jsonl", tool_eps)
    _write_jsonl_preview(out_dir / "cot_math_logic_v2.jsonl", cot_eps)
    _write_jsonl_preview(out_dir / "instant_ja_bilingual_v2.jsonl", inst_eps)
    _write_jsonl_preview(out_dir / "rl_math_train_v2.jsonl", rl_math, decode_text=False)
    _write_jsonl_preview(out_dir / "eval_math_cot_64.jsonl", eval_math_64, decode_text=False)

    dom_counts = Counter(e["domain_kind"] for e in all_sft)
    dom_sup_toks: dict[str, int] = {}
    for e in all_sft:
        dk = e["domain_kind"]
        dom_sup_toks[dk] = dom_sup_toks.get(dk, 0) + sum(1 for m in e["loss_mask"][1:] if m)

    # Verify strict 0 overlap with OOD tool names in any text of tool_episodes_v2
    ood_leak = 0
    for e in tool_eps:
        txt_chk = tok.decode(e["tokens"], skip_special_tokens=False)
        if any(oname in txt_chk for oname in OOD_EVAL_TOOL_NAMES):
            ood_leak += 1

    summary = {
        "total_sft_episodes": len(all_sft),
        "sources": {
            "glaive_v2": len(glv_eps),
            "hermes": len(her_eps),
            "synthetic_mcp_and_recovery": len(syn_eps),
            "cot_reasoning": len(cot_eps),
            "instant_ja_bilingual": len(inst_eps),
            "pretrain_1536_replay": len(pt_eps),
        },
        "domain_counts": dict(dom_counts),
        "domain_supervised_tokens": dom_sup_toks,
        "total_supervised_tokens": int(sum(dom_sup_toks.values())),
        "rl_math_train_count": len(rl_math),
        "eval_math_cot_64_count": len(eval_math_64),
        "long_ctx_8k_count": int(len(lc_inps)),
        "ood_tool_name_leaks": int(ood_leak),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
