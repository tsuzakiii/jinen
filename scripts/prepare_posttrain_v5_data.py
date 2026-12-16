from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import uuid
from typing import Any

import numpy as np
import pandas as pd
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_posttrain_v2_data as v2  # noqa: E402
import prepare_posttrain_v4_data as v4  # noqa: E402
from diff_loop_llm.agentic_v4_env import (  # noqa: E402
    build_v4_tool_bundle,
)
from diff_loop_llm.mcp_env import (  # noqa: E402
    EOS_TOKEN_ID,
    GEAR_STRINGS,
    IM_END_ID,
    IM_START_ID,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    encode_chat_prompt,
    format_mcp_system_prompt,
    is_prompt_echo_answer,
)
from diff_loop_llm.v5_leak_guard import V5BenchmarkLeakGuard  # noqa: E402

_FORBIDDEN_GEAR_SET = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID)

_BAD_JA_PROSE_PATTERNS = (
    "得意ではありません",
    "書くことは難しい",
    "書くのは難しい",
    "書くことができません",
    "お答えすることはできません",
    "回答することはできません",
    "お手伝いすることはできません",
    "提供することはできません",
    "提供することができません",
    "aiとして",
    "言語モデル",
    "テキストが提供されて",
    "コンテキストが不足",
    "コンテキストが提供されて",
    "文が提示されていない",
    "文章が記載されていません",
    "対象となる文章",
    "以下をご提示ください",
    "情報が不足しているため回答できません",
    "申し訳ありませんが、私",
    "申し訳ありませんが、具体",
    "申し訳ありませんが、文",
    "申し訳ありませんが、テキスト",
    "申し訳ありませんが、情報",
    "申し訳ありませんが、その",
    "申し訳ございませんが、私",
    "申し訳ございませんが、お答え",
    "（）",
    "三百斛",
    "<a href",
    "http://schemas",
)

_BAD_EN_PROSE_PATTERNS = (
    "as an ai",
    "as a language model",
    "i don't have access",
    "i do not have access",
    "cannot assist with that",
    "i'm sorry, i cannot",
    "i cannot fulfill",
    "i cannot assist",
    "i am unable to",
    "i'm unable to",
    "please provide the",
    "without more context",
)

_SIMPLIFIED_ZH_ONLY_RE = re.compile(r"[这们为说时进还样对发现产经实应开关请谢吗呢哪咱谁么问题书车门电话语习读听见让给]")
_MIXED_EN_VERB_JA_RE = re.compile(r"[a-z]{4,}\s*し(?:て|た|ます|ない)")
_LIST_LINE_RE = re.compile(r"(?m)^\s*(?:\d+[.)．]|[-*•・])\s+")
_ASK_LIST_RE = re.compile(r"(?:箇条書き|リスト|項目|つ挙げ|つ教え|選んで|ステップ|手順|\d+つ|\d+点|\d+個|bullet|list)")
_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _strip_gear_tags(txt: str) -> str:
    s = str(txt)
    for gs in GEAR_STRINGS.values():
        s = s.replace(gs, "")
    return s.strip()


def _has_list_formatting(txt: str) -> bool:
    return bool(_LIST_LINE_RE.search(str(txt or "")))


def _has_repetitive_list_collapse(txt: str) -> bool:
    lines = [ln.strip() for ln in str(txt or "").splitlines() if _LIST_LINE_RE.match(ln.strip())]
    if len(lines) < 4:
        return False
    bodies = [re.sub(r"^\s*(?:\d+[.)．]|[-*•・])\s*", "", ln).strip() for ln in lines]
    prefixes = [b[:12] for b in bodies if len(b) >= 6]
    if prefixes and len(set(prefixes)) <= max(1, len(prefixes) // 3):
        return True
    if len(set(bodies)) <= max(1, len(bodies) // 2):
        return True
    if sum(1 for b in bodies if re.match(r"^(?:19|20)\d{2}年", b)) >= 3:
        return True
    if sum(1 for b in bodies if len(b) <= 14 and "の" in b and b.endswith(("。", "."))) >= 3:
        return True
    stems = [b[:5] for b in bodies if len(b) >= 4]
    if len(stems) >= 4 and len(set(stems)) <= len(stems) // 2 and sum(1 for b in bodies if len(b) <= 16) >= len(bodies) - 1:
        return True
    return False


def _is_bad_prose_v5(u_txt: str, a_txt: str, guard: V5BenchmarkLeakGuard, *, lang: str = "ja", min_len: int = 24) -> bool:
    if not u_txt.strip() or not a_txt.strip():
        return True
    if guard.check_text(u_txt) is not None or guard.check_text(a_txt) is not None:
        return True
    u_low = u_txt.lower()
    a_low = a_txt.lower()
    if "<think>" in u_low or "<think>" in a_low or "</think>" in a_low or "<tool_call>" in a_low or "</tool_call>" in a_low or "途中計算" in u_txt:
        return True
    if any(pat in a_low for pat in _BAD_JA_PROSE_PATTERNS):
        return True
    if any(pat in a_low for pat in _BAD_EN_PROSE_PATTERNS):
        return True
    if a_txt.count("```") % 2 != 0:
        return True
    if len(a_txt.strip()) < min_len or is_prompt_echo_answer(u_txt, a_txt) or v4._has_duplicate_sentence(a_txt) or _has_repetitive_list_collapse(a_txt):
        return True
    if lang == "ja":
        if not _JP_CHAR_RE.search(a_txt):
            return True
        if _SIMPLIFIED_ZH_ONLY_RE.search(a_txt) or _MIXED_EN_VERB_JA_RE.search(a_txt):
            return True
    return False


def _encode_v5(
    tok: Tokenizer,
    messages: list[tuple[str, str, bool]],
    guard: V5BenchmarkLeakGuard,
    *,
    episode_id: str,
    domain_kind: str,
    think_char_len: int = 0,
    num_turns: int = 1,
    max_seq_len: int = 2048,
) -> dict[str, Any] | None:
    cleaned_msgs: list[tuple[str, str, bool]] = []
    for role, txt, tr in messages:
        s = _strip_gear_tags(txt)
        if not s:
            continue
        if guard.check_text(s) is not None:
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
    full_dec = tok.decode(ep["tokens"], skip_special_tokens=False)
    if guard.check_text(full_dec) is not None:
        return None
    return ep


def _extract_harmony_turns(msgs_json_str: str) -> tuple[list[tuple[str, str]], bool]:
    """
    Parses `llm-jp-4.1-thinking-sft-data` Harmony JSON into `[(role, final_text), ...]`
    strictly stripping `channel == 'analysis'` and system metadata.
    """
    raw_msgs = json.loads(msgs_json_str)
    out: list[tuple[str, str]] = []
    for m in raw_msgs:
        role = str(m.get("role", "")).lower()
        ch = m.get("channel")
        c = m.get("content", [])
        if role == "system" or role == "developer":
            continue
        if role == "user":
            txt = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and x.get("text")) if isinstance(c, list) else str(c)
            if txt.strip():
                out.append(("user", txt.strip()))
        elif role == "assistant" and ch == "final":
            txt = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and x.get("text")) if isinstance(c, list) else str(c)
            if txt.strip():
                out.append(("assistant", txt.strip()))
        elif role == "assistant" and ch not in ("analysis", "commentary"):
            txt = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and x.get("text")) if isinstance(c, list) else str(c)
            if txt.strip():
                out.append(("assistant", txt.strip()))
    # Validate alternating user->assistant pairs
    valid_pairs = len(out) >= 2 and out[0][0] == "user" and any(r == "assistant" for r, _ in out)
    return out, valid_pairs


# ---------------------------------------------------------------------------
# Pillar A: Multi-Teacher Natural JA Prose, Creative, Business Email & IF (0 <think>)
# ---------------------------------------------------------------------------

def _build_pillar_a_prose_and_if(
    tok: Tokenizer,
    raw_v5: Path,
    guard: V5BenchmarkLeakGuard,
    *,
    max_seq_len: int = 2048,
    seed: int = 20261501,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str]]]:
    """
    Returns `(ja_chat_eps, if_direct_eps, clean_prose_bank_for_restraint)`.
    Enforces Anti-List Rebalancing (`>= 70%` non-list responses in `ja_chat_replay`).
    """
    rng = random.Random(seed)
    seen_u: set[str] = set()
    nonlist_ja: list[dict[str, Any]] = []
    list_ja: list[dict[str, Any]] = []
    if_eps: list[dict[str, Any]] = []
    prose_bank: list[tuple[str, str]] = []  # (lang, answer_or_qa)

    def _try_add_ja_conv(ep_id: str, msgs: list[tuple[str, str, bool]], *, max_chars: int = 1250, prefer_nonlist: bool = True) -> bool:
        u_first = next((t for r, t, _ in msgs if r == "user"), "")
        a_list = [t for r, t, _ in msgs if r == "assistant"]
        if not u_first or not a_list:
            return False
        k = u_first[:90]
        if k in seen_u:
            return False
        last_u = u_first
        has_any_list = False
        for r, t, _ in msgs:
            if r == "user":
                last_u = t
            elif r == "assistant":
                if len(t) > max_chars or _is_bad_prose_v5(last_u, t, guard, lang="ja", min_len=28):
                    return False
                if _has_list_formatting(t):
                    has_any_list = True
        if has_any_list and prefer_nonlist and not _ASK_LIST_RE.search(u_first):
            # Allow limited natural lists only up to quota later
            pass
        seen_u.add(k)
        ep = _encode_v5(tok, msgs, guard, episode_id=ep_id, domain_kind="ja_chat_replay", think_char_len=0, num_turns=len(a_list), max_seq_len=max_seq_len)
        if ep is None:
            return False
        if has_any_list:
            list_ja.append(ep)
        else:
            nonlist_ja.append(ep)
            if len(msgs) == 2 and len(u_first) <= 220 and 60 <= len(a_list[0]) <= 520:
                prose_bank.append(("ja", u_first + "\n###ANS###\n" + a_list[0]))
        return True

    # 1. Aratako/Japanese-Creative-Writing-39.6k (`3,700` clean paragraph-prose stories without numbered lists)
    df_cr = pd.read_parquet(raw_v5 / "aratako_creative" / "data" / "train-00000-of-00002.parquet")
    cr_idxs = list(range(len(df_cr)))
    rng.shuffle(cr_idxs)
    kept_cr = 0
    for idx in cr_idxs:
        if kept_cr >= 3700:
            break
        u1 = v2._clean_tags_from_general_text(df_cr.iloc[idx]["instruction_1"])
        a1 = v2._clean_tags_from_general_text(df_cr.iloc[idx]["output_1"])
        if not (160 <= len(a1) <= 1100) or _has_list_formatting(a1):
            continue
        if len(u1) > 700:
            continue
        sys_opt = [("system", "あなたは自然で正確な日本語で応答するアシスタントです。", False)] if (idx % 3 == 0) else []
        if _try_add_ja_conv(f"aratako_cr_{idx:05d}", sys_opt + [("user", u1, False), ("assistant", a1, True)], max_chars=1150):
            kept_cr += 1

    # 2. Aratako/Synthetic-JP-Preference-Dataset-Qwen2.5_72B-191k (`5,500` `chosen`, prioritizing non-list & emails/nuance)
    df_pref = pd.read_parquet(raw_v5 / "aratako_jp_pref" / "data" / "train-00000-of-00012.parquet")
    pref_idxs = list(range(len(df_pref)))
    rng.shuffle(pref_idxs)
    pref_nonlist, pref_list = 0, 0
    for idx in pref_idxs:
        if pref_nonlist >= 4400 and pref_list >= 1100:
            break
        u_p = v2._clean_tags_from_general_text(df_pref.iloc[idx]["instruction"])
        a_p = v2._clean_tags_from_general_text(df_pref.iloc[idx]["chosen"])
        if len(u_p) > 700 or len(a_p) > 1250:
            continue
        is_l = _has_list_formatting(a_p)
        if is_l and (pref_list >= 1100 or not _ASK_LIST_RE.search(u_p)):
            continue
        if not is_l and pref_nonlist >= 4400:
            continue
        if _try_add_ja_conv(f"aratako_pref_{idx:05d}", [("user", u_p, False), ("assistant", a_p, True)], max_chars=1250):
            if is_l:
                pref_list += 1
            else:
                pref_nonlist += 1

    # 3. lightblue/tagengo-gpt4 (`1,800` Japanese conversations, non-list prioritized + business emails)
    df_tg = pd.read_parquet(raw_v5 / "tagengo_gpt4" / "data" / "train-00000-of-00001.parquet")
    ja_tg = df_tg[df_tg["language"] == "Japanese"]
    tg_idxs = list(range(len(ja_tg)))
    rng.shuffle(tg_idxs)
    tg_nonlist, tg_list = 0, 0
    for r_i in tg_idxs:
        if tg_nonlist >= 1450 and tg_list >= 350:
            break
        convs = ja_tg.iloc[r_i]["conversations"]
        msgs_c: list[tuple[str, str, bool]] = []
        ok_t = True
        has_l = False
        for m in convs:
            fr = str(m.get("from", "")).lower()
            val = v2._clean_tags_from_general_text(m.get("value", ""))
            if fr in ("human", "user"):
                msgs_c.append(("user", val, False))
            elif fr in ("gpt", "assistant"):
                if _has_list_formatting(val):
                    has_l = True
                msgs_c.append(("assistant", val, True))
        if not msgs_c or msgs_c[0][0] != "user":
            continue
        if has_l and (tg_list >= 350 or not _ASK_LIST_RE.search(msgs_c[0][1])):
            continue
        if not has_l and tg_nonlist >= 1450:
            continue
        if _try_add_ja_conv(f"tagengo_ja_{r_i:05d}", msgs_c, max_chars=1300):
            if has_l:
                tg_list += 1
            else:
                tg_nonlist += 1

    # 4. llm-jp-4.1 multiturn_calm3 (`4,100` multi-turn Japanese, ONLY `channel == final`, analysis stripped!)
    df_c3 = pd.read_parquet(raw_v5 / "llmjp_calm3" / "multiturn_calm3" / "reasoning_high-00000-of-00002.parquet")
    c3_idxs = list(range(len(df_c3)))
    rng.shuffle(c3_idxs)
    c3_nonlist, c3_list = 0, 0
    for idx in c3_idxs:
        if c3_nonlist >= 3200 and c3_list >= 900:
            break
        pairs, ok_p = _extract_harmony_turns(df_c3.iloc[idx]["messages"])
        if not ok_p:
            continue
        msgs_c3 = [(r, v2._clean_tags_from_general_text(t), r == "assistant") for r, t in pairs]
        has_l = any(_has_list_formatting(t) for r, t, _ in msgs_c3 if r == "assistant")
        if has_l and (c3_list >= 900 or not _ASK_LIST_RE.search(msgs_c3[0][1])):
            continue
        if not has_l and c3_nonlist >= 3200:
            continue
        if _try_add_ja_conv(f"llmjp_calm3_{idx:05d}", msgs_c3, max_chars=1200):
            if has_l:
                c3_list += 1
            else:
                c3_nonlist += 1

    # 5. tokyotech-llm/swallow-magpie-ultra-v0.1 (`~1,200` clean non-Math + concise Info/Reasoning/Creative/Advice)
    sw_rows: list[dict[str, Any]] = []
    with (raw_v5 / "swallow_magpie" / "train_ja.jsonl").open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("quality") in ("good", "excellent"):
                sw_rows.append(r)
    # Prioritize non-Math first, then concise non-list Information/Reasoning
    sw_non_math = [r for r in sw_rows if r.get("primary_tag") != "Math"]
    sw_other = [r for r in sw_rows if r.get("primary_tag") == "Math" and not _has_list_formatting(r["output"]["content"]) and len(r["output"]["content"]) <= 700]
    rng.shuffle(sw_non_math)
    rng.shuffle(sw_other)
    kept_sw = 0
    for sw_i, rec in enumerate(sw_non_math + sw_other[:1200]):
        if kept_sw >= 1100:
            break
        inp_l = rec.get("input", [])
        out_d = rec.get("output", {})
        if not inp_l or not isinstance(out_d, dict):
            continue
        u_s = v2._clean_tags_from_general_text(inp_l[-1].get("content", ""))
        a_s = v2._clean_tags_from_general_text(out_d.get("content", ""))
        if _has_list_formatting(a_s) and not _ASK_LIST_RE.search(u_s):
            continue
        if len(u_s) > 650 or len(a_s) > 1050:
            continue
        if _try_add_ja_conv(f"swallow_{sw_i:05d}", [("user", u_s, False), ("assistant", a_s, True)], max_chars=1050):
            kept_sw += 1

    # 6. Clean non-stub Japanese items from `sft_ja_concise_clean.jsonl` (`~500` clean items, NO wikipedia `（）`, NO dolly refusal)
    clean_ja_p = ROOT / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl"
    if clean_ja_p.exists():
        lines_c = clean_ja_p.read_text(encoding="utf-8").splitlines()
        rng.shuffle(lines_c)
        kept_cj = 0
        for c_i, ln in enumerate(lines_c):
            if kept_cj >= 500:
                break
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if rec.get("source") == "wikipedia_ja_qa":
                continue
            ms = rec.get("messages", [])
            if len(ms) != 2:
                continue
            u_s = v2._clean_tags_from_general_text(ms[0].get("content", ""))
            a_s = v2._clean_tags_from_general_text(ms[1].get("content", ""))
            if _has_list_formatting(a_s) or len(a_s) < 40 or len(a_s) > 650:
                continue
            if _try_add_ja_conv(f"ja_clean_v5_{c_i:05d}", [("user", u_s, False), ("assistant", a_s, True)], max_chars=650):
                kept_cj += 1

    # 7. Clean English/JA Instruction Following (`if_direct`, 0 <think>)
    # 7a. `allenai/tulu-3-sft-personas-instruction-following` (`4,500`)
    df_tulu = pd.read_parquet(raw_v5 / "tulu3_if" / "data" / "train-00000-of-00001.parquet")
    tu_idxs = list(range(len(df_tulu)))
    rng.shuffle(tu_idxs)
    kept_tu = 0
    for idx in tu_idxs:
        if kept_tu >= 4500:
            break
        ms = df_tulu.iloc[idx]["messages"]
        if len(ms) < 2:
            continue
        u_t = v2._clean_tags_from_general_text(ms[0].get("content", ""))
        a_t = v2._clean_tags_from_general_text(ms[1].get("content", ""))
        if len(u_t) > 750 or len(a_t) > 1500:
            continue
        if _is_bad_prose_v5(u_t, a_t, guard, lang="en", min_len=16):
            continue
        k = u_t[:90].lower()
        if k in seen_u:
            continue
        seen_u.add(k)
        ep = _encode_v5(tok, [("user", u_t, False), ("assistant", a_t, True)], guard, episode_id=f"tulu3_if_{idx:05d}", domain_kind="if_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            if_eps.append(ep)
            if len(u_t) <= 220 and 50 <= len(a_t) <= 450 and not _has_list_formatting(a_t):
                prose_bank.append(("en", u_t + "\n###ANS###\n" + a_t))
            kept_tu += 1

    # 7b. `llm-jp-4.1` `nemotron_post_v3_if` (`2,600`, strip analysis -> ONLY final) + `nemotron_post_v3_chat` (`900`)
    df_lif = pd.read_parquet(raw_v5 / "llmjp_if" / "nemotron_post_v3_if" / "reasoning_high-00000-of-00001.parquet")
    lif_idxs = list(range(len(df_lif)))
    rng.shuffle(lif_idxs)
    kept_lif = 0
    for idx in lif_idxs:
        if kept_lif >= 2600:
            break
        pairs, ok_p = _extract_harmony_turns(df_lif.iloc[idx]["messages"])
        if not ok_p or len(pairs) != 2:
            continue
        u_t = v2._clean_tags_from_general_text(pairs[0][1])
        a_t = v2._clean_tags_from_general_text(pairs[1][1])
        if len(u_t) > 800 or len(a_t) > 1500:
            continue
        lg = "ja" if _JP_CHAR_RE.search(u_t) else "en"
        if _is_bad_prose_v5(u_t, a_t, guard, lang=lg, min_len=12):
            continue
        k = u_t[:90].lower()
        if k in seen_u:
            continue
        seen_u.add(k)
        ep = _encode_v5(tok, [("user", u_t, False), ("assistant", a_t, True)], guard, episode_id=f"llmjp_if_{idx:05d}", domain_kind="if_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            if_eps.append(ep)
            kept_lif += 1

    df_lch = pd.read_parquet(raw_v5 / "llmjp_chat" / "nemotron_post_v3_chat" / "reasoning_high-00000-of-00001.parquet")
    lch_idxs = list(range(len(df_lch)))
    rng.shuffle(lch_idxs)
    kept_lch = 0
    for idx in lch_idxs:
        if kept_lch >= 900:
            break
        pairs, ok_p = _extract_harmony_turns(df_lch.iloc[idx]["messages"])
        if not ok_p:
            continue
        msgs_lc = [(r, v2._clean_tags_from_general_text(t), r == "assistant") for r, t in pairs]
        u0 = msgs_lc[0][1]
        a_last = msgs_lc[-1][1]
        lg = "ja" if _JP_CHAR_RE.search(u0) else "en"
        if len(u0) > 650 or len(a_last) > 1400 or _is_bad_prose_v5(u0, a_last, guard, lang=lg, min_len=24):
            continue
        k = u0[:90].lower()
        if k in seen_u:
            continue
        seen_u.add(k)
        dom = "ja_chat_replay" if lg == "ja" else "if_direct"
        ep = _encode_v5(tok, msgs_lc, guard, episode_id=f"llmjp_chat_{idx:05d}", domain_kind=dom, think_char_len=0, num_turns=sum(1 for r, _, _ in msgs_lc if r == "assistant"), max_seq_len=max_seq_len)
        if ep is not None:
            if dom == "ja_chat_replay":
                if any(_has_list_formatting(t) for r, t, _ in msgs_lc if r == "assistant"):
                    list_ja.append(ep)
                else:
                    nonlist_ja.append(ep)
            else:
                if_eps.append(ep)
                if len(msgs_lc) == 2 and len(u0) <= 220 and 50 <= len(a_last) <= 450 and not _has_list_formatting(a_last):
                    prose_bank.append(("en", u0 + "\n###ANS###\n" + a_last))
            kept_lch += 1

    # Enforce >= 72% non-list ratio inside `ja_chat_replay`
    max_list_allowed = int(len(nonlist_ja) * 0.36)  # 0.36 / 1.36 = 26.5% list -> 73.5% non-list!
    rng.shuffle(list_ja)
    ja_chat_eps = nonlist_ja + list_ja[:max_list_allowed]
    rng.shuffle(ja_chat_eps)
    print(
        f"[V5 Pillar A] ja_chat_replay={len(ja_chat_eps)} (nonlist={len(nonlist_ja)}, list={min(len(list_ja), max_list_allowed)}, "
        f"nonlist_pct={100.0*len(nonlist_ja)/max(1,len(ja_chat_eps)):.1f}%), if_direct={len(if_eps)}",
        flush=True,
    )
    assert len(nonlist_ja) / max(1, len(ja_chat_eps)) >= 0.65, "Anti-list rebalancing failed!"
    return ja_chat_eps, if_eps, prose_bank


# ---------------------------------------------------------------------------
# Pillar B: Multi-LLM Function Calling (`ToolACE`, `APIGen`, `LLM-jp Agentic`, Grounded Sandbox)
# ---------------------------------------------------------------------------

def _normalize_v5_schema(raw: dict[str, Any], guard: V5BenchmarkLeakGuard) -> dict[str, Any] | None:
    if "function" in raw and isinstance(raw["function"], dict):
        raw = raw["function"]
    name = str(raw.get("name", "")).strip()
    if not name or guard.check_text(name, check_code_signatures=False) is not None:
        return None
    desc = v2._sanitize_text(raw.get("description", ""))
    params = raw.get("parameters", {})

    def _map_type(tp: Any) -> str:
        s = str(tp or "string").split(",")[0].strip().lower()
        return {
            "dict": "object",
            "object": "object",
            "float": "number",
            "number": "number",
            "int": "integer",
            "integer": "integer",
            "tuple": "array",
            "list": "array",
            "array": "array",
            "bool": "boolean",
            "boolean": "boolean",
            "str": "string",
            "string": "string",
            "any": "string",
        }.get(s, "string")

    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}, "required": []}

    # Handle APIGen flat parameter format (`{"arg": {"type": "str", "description": ...}}`)
    if "properties" not in params:
        raw_props = {k: v for k, v in params.items() if isinstance(v, dict)}
        clean_props: dict[str, Any] = {}
        req: list[str] = []
        for pk, pv in raw_props.items():
            t_raw = str(pv.get("type", "string"))
            clean_props[str(pk)] = {
                "type": _map_type(t_raw),
                "description": v2._sanitize_text(pv.get("description", ""))[:180],
            }
            if "enum" in pv and isinstance(pv["enum"], list):
                clean_props[str(pk)]["enum"] = pv["enum"][:12]
            if "optional" not in t_raw.lower() and "default" not in pv:
                req.append(str(pk))
        return {
            "name": name,
            "description": desc[:220],
            "parameters": {"type": "object", "properties": clean_props, "required": req},
        }

    # Standard OpenAI/BFCL/ToolACE format
    props = params.get("properties", {})
    if not isinstance(props, dict):
        props = {}
    clean_props = {}
    for pk, pv in props.items():
        if isinstance(pv, dict):
            cp = {"type": _map_type(pv.get("type", "string"))}
            if pv.get("description"):
                cp["description"] = v2._sanitize_text(pv["description"])[:180]
            if isinstance(pv.get("enum"), list):
                cp["enum"] = pv["enum"][:12]
            if isinstance(pv.get("items"), dict):
                cp["items"] = {"type": _map_type(pv["items"].get("type", "string"))}
            clean_props[str(pk)] = cp
        else:
            clean_props[str(pk)] = {"type": "string"}
    req_raw = params.get("required")
    req = [str(r) for r in req_raw if str(r) in clean_props] if isinstance(req_raw, list) else []
    return {
        "name": name,
        "description": desc[:220],
        "parameters": {"type": "object", "properties": clean_props, "required": req},
    }


def _ast_val(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        if isinstance(node, ast.Name):
            if node.id == "true":
                return True
            if node.id == "false":
                return False
            if node.id == "null":
                return None
            return node.id
        raise


def _parse_toolace_calls(txt: str, valid_names: set[str]) -> list[dict[str, Any]] | None:
    s = str(txt or "").strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return None
    sorted_names = sorted(valid_names, key=len, reverse=True)
    calls: list[dict[str, Any]] = []
    pos = 0
    n = len(inner)
    while pos < n:
        while pos < n and inner[pos] in " ,\n\t":
            pos += 1
        if pos >= n:
            break
        matched_name = None
        for nm in sorted_names:
            if inner.startswith(nm, pos):
                after = pos + len(nm)
                while after < n and inner[after] == " ":
                    after += 1
                if after < n and inner[after] == "(":
                    matched_name = nm
                    pos = after
                    break
        if matched_name is None:
            return None
        # Find balanced closing paren respecting strings
        depth = 0
        in_q: str | None = None
        esc = False
        end_p = -1
        for j in range(pos, n):
            ch = inner[j]
            if in_q is not None:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == in_q:
                    in_q = None
            else:
                if ch in ("'", '"'):
                    in_q = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end_p = j
                        break
        if end_p < 0:
            return None
        arg_s = inner[pos + 1 : end_p].strip()
        pos = end_p + 1
        args_d: dict[str, Any] = {}
        if arg_s:
            try:
                call_node = ast.parse(f"__fn__({arg_s})", mode="eval").body
                if not isinstance(call_node, ast.Call):
                    return None
                for kw in call_node.keywords:
                    if kw.arg:
                        args_d[kw.arg] = _ast_val(kw.value)
            except Exception:
                return None
        calls.append({"name": matched_name, "arguments": args_d})
    return calls if calls else None


def _short_schema_think(calls: list[dict[str, Any]], schema_map: dict[str, dict[str, Any]], rng: random.Random, *, lang: str = "en", is_followup: bool = False) -> str:
    if len(calls) > 1:
        names = ", ".join(c["name"] for c in calls[:3])
        return (
            f"Call {len(calls)} matching tools ({names}) with required arguments."
            if lang == "en"
            else f"必要なツール（{names}）に引数を渡して順に実行します。"
        )
    c = calls[0]
    tn = c["name"]
    keys = ", ".join(sorted((c.get("arguments") or {}).keys())[:4]) or "none"
    desc = str(schema_map.get(tn, {}).get("description", ""))[:55]
    if lang == "ja":
        return f"結果を確認し、'{tn}' ({desc}) に [{keys}] を渡します。" if is_followup else f"スキーマを確認し、'{tn}' に引数 [{keys}] を指定して実行します。"
    if is_followup:
        return f"Use observation and invoke '{tn}' with [{keys}]."
    return rng.choice([
        f"Map request to '{tn}' ({desc}) with [{keys}].",
        f"Select '{tn}' from schemas and pass [{keys}].",
    ])


def _build_pillar_b_tools(
    tok: Tokenizer,
    raw_v5: Path,
    raw_v2: Path,
    guard: V5BenchmarkLeakGuard,
    prose_bank: list[tuple[str, str]],
    *,
    max_seq_len: int = 2048,
    seed: int = 20261502,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, list[str]]]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    dec = json.JSONDecoder()

    # Build rich distractor bank from APIGen + ToolACE + Glaive
    distractor_bank: list[dict[str, Any]] = []
    seen_d: set[str] = set()
    ta_raw = json.loads((raw_v5 / "toolace" / "data.json").read_text(encoding="utf-8"))
    for rec in ta_raw[:1500]:
        s_str = str(rec.get("system", ""))
        p_idx = s_str.find("[{")
        if p_idx >= 0:
            try:
                raw_s, _ = dec.raw_decode(s_str, p_idx)
                for it in raw_s:
                    ns = _normalize_v5_schema(it, guard)
                    if ns and ns["name"] not in seen_d and ns["parameters"]["properties"]:
                        distractor_bank.append(ns)
                        seen_d.add(ns["name"])
            except Exception:
                pass
        if len(distractor_bank) >= 400:
            break

    df_ap = pd.read_parquet(raw_v5 / "apigen" / "data" / "train-00000-of-00001.parquet")
    for idx_a in range(min(3000, len(df_ap))):
        try:
            ts = json.loads(df_ap.iloc[idx_a]["tools"])
            for it in ts:
                ns = _normalize_v5_schema(it, guard)
                if ns and ns["name"] not in seen_d and ns["parameters"]["properties"]:
                    distractor_bank.append(ns)
                    seen_d.add(ns["name"])
        except Exception:
            pass
        if len(distractor_bank) >= 750:
            break

    def _pad_shuffle(schemas: list[dict[str, Any]], min_k: int = 3, max_k: int = 6) -> list[dict[str, Any]]:
        k_t = rng.randint(min_k, max_k)
        res = list(schemas)
        used = {s["name"] for s in res}
        tries = 0
        while len(res) < k_t and distractor_bank and tries < 25:
            tries += 1
            c = rng.choice(distractor_bank)
            if c["name"] not in used:
                res.append(c)
                used.add(c["name"])
        rng.shuffle(res)
        return res

    # 1. Team-ACE/ToolACE (`~5,400`: ~4,200 call episodes + ~1,200 no-call restraint/missing-param)
    rng.shuffle(ta_raw)
    ta_calls_kept, ta_rest_kept = 0, 0
    for idx, rec in enumerate(ta_raw):
        if ta_calls_kept >= 4200 and ta_rest_kept >= 1200:
            break
        s_str = str(rec.get("system", ""))
        p_idx = s_str.find("[{")
        if p_idx < 0:
            continue
        try:
            raw_schemas, _ = dec.raw_decode(s_str, p_idx)
        except Exception:
            continue
        schemas = [ns for s in raw_schemas if isinstance(s, dict) and (ns := _normalize_v5_schema(s, guard)) is not None]
        if not schemas:
            continue
        valid_names = {s["name"] for s in schemas}
        convs = rec.get("conversations", [])
        if not isinstance(convs, list) or len(convs) < 2:
            continue
        u0 = str(convs[0].get("value", "")).strip()
        if not u0 or guard.check_text(u0) is not None or u0[:90].lower() in seen_q:
            continue

        cur_schemas = _pad_shuffle(schemas, min_k=3, max_k=6)
        schema_map = {s["name"]: s for s in cur_schemas}
        msgs: list[tuple[str, str, bool]] = [("system", format_mcp_system_prompt(cur_schemas, lang="en"), False)]
        ok_ep = True
        has_any_call = False
        think_chars = 0
        asst_turns = 0
        calls_seen = 0
        for c in convs:
            fr = str(c.get("from", "")).lower()
            val = v2._sanitize_text(c.get("value", ""))
            if fr == "user":
                if not val or guard.check_text(val) is not None:
                    ok_ep = False
                    break
                msgs.append(("user", val, False))
            elif fr == "tool":
                if not val or guard.check_text(val) is not None:
                    ok_ep = False
                    break
                msgs.append(("tool", val[:1400], False))
            elif fr == "assistant":
                if not val or guard.check_text(val) is not None:
                    ok_ep = False
                    break
                if val.startswith("[") and val.endswith("]"):
                    parsed = _parse_toolace_calls(val, valid_names)
                    if parsed is None:
                        ok_ep = False
                        break
                    has_any_call = True
                    calls_seen += 1
                    asst_turns += 1
                    th = _short_schema_think(parsed, schema_map, rng, lang="en", is_followup=(calls_seen > 1))
                    think_chars += len(th)
                    tc_str = "\n".join(f"<tool_call>{json.dumps(cl, ensure_ascii=False, separators=(',', ':'))}</tool_call>" for cl in parsed)
                    msgs.append(("assistant", f"<think>{th}</think>\n{tc_str}", True))
                else:
                    if "[" in val and any(f"{vn}(" in val for vn in valid_names):
                        ok_ep = False
                        break
                    asst_turns += 1
                    if has_any_call:
                        th = "Synthesize the tool response into a clear final answer."
                        think_chars += len(th)
                        msgs.append(("assistant", f"<think>{th}</think>\n{val}", True))
                    else:
                        msgs.append(("assistant", val, True))
        if not ok_ep or asst_turns == 0:
            continue
        if has_any_call and ta_calls_kept >= 4200:
            continue
        if not has_any_call and ta_rest_kept >= 1200:
            continue
        dom = "tool_exec" if has_any_call else "tool_direct"
        ep = _encode_v5(tok, msgs, guard, episode_id=f"toolace_{idx:05d}", domain_kind=dom, think_char_len=think_chars if has_any_call else 0, num_turns=asst_turns, max_seq_len=max_seq_len)
        if ep is not None:
            seen_q.add(u0[:90].lower())
            out.append(ep)
            if has_any_call:
                ta_calls_kept += 1
            else:
                ta_rest_kept += 1

    # 2. argilla/apigen-function-calling (`6,500`, padded & shuffled)
    ap_idxs = list(range(len(df_ap)))
    rng.shuffle(ap_idxs)
    ap_kept = 0
    for idx in ap_idxs:
        if ap_kept >= 6500:
            break
        row = df_ap.iloc[idx]
        q_str = v2._clean_tags_from_general_text(row["query"])
        if not q_str or len(q_str) > 650 or q_str[:90].lower() in seen_q or guard.check_text(q_str) is not None:
            continue
        try:
            raw_ts = json.loads(row["tools"])
            raw_ans = json.loads(row["answers"])
        except Exception:
            continue
        schemas = [ns for s in raw_ts if isinstance(s, dict) and (ns := _normalize_v5_schema(s, guard)) is not None]
        if not schemas or not isinstance(raw_ans, list) or not raw_ans:
            continue
        valid_names = {s["name"] for s in schemas}
        calls_clean: list[dict[str, Any]] = []
        ok_c = True
        for cl in raw_ans[:4]:
            if not isinstance(cl, dict) or cl.get("name") not in valid_names or not isinstance(cl.get("arguments"), dict):
                ok_c = False
                break
            calls_clean.append({"name": cl["name"], "arguments": cl["arguments"]})
        if not ok_c or not calls_clean:
            continue
        cur_schemas = _pad_shuffle(schemas, min_k=3, max_k=6)
        schema_map = {s["name"]: s for s in cur_schemas}
        th = _short_schema_think(calls_clean, schema_map, rng, lang="en")
        tc_str = "\n".join(f"<tool_call>{json.dumps(cl, ensure_ascii=False, separators=(',', ':'))}</tool_call>" for cl in calls_clean)
        msgs = [
            ("system", format_mcp_system_prompt(cur_schemas, lang="en"), False),
            ("user", q_str, False),
            ("assistant", f"<think>{th}</think>\n{tc_str}", True),
        ]
        ep = _encode_v5(tok, msgs, guard, episode_id=f"apigen_{idx:06d}", domain_kind="tool_exec", think_char_len=len(th), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            seen_q.add(q_str[:90].lower())
            out.append(ep)
            ap_kept += 1

    # 3. llm-jp-4.1 nemotron_agentic_mix_v0.1.1 (JA `~1,250` + EN `~1,250`, subset to called + 3-5 shuffled distractors!)
    for ag_tag, fn, cap, lg_default in (
        ("llmjp_ag_ja", "llmjp_agent_ja/nemotron_agentic_mix_v0.1.1_ja/reasoning_high-00000-of-00001.parquet", 1250, "ja"),
        ("llmjp_ag_en", "llmjp_agent_en/nemotron_agentic_mix_v0.1.1/reasoning_high-00000-of-00001.parquet", 1250, "en"),
    ):
        df_ag = pd.read_parquet(raw_v5 / fn)
        ag_idxs = list(range(len(df_ag)))
        rng.shuffle(ag_idxs)
        ag_kept = 0
        for idx in ag_idxs:
            if ag_kept >= cap:
                break
            raw_ms = json.loads(df_ag.iloc[idx]["messages"])
            all_schemas: list[dict[str, Any]] = []
            for m in raw_ms:
                if m.get("role") == "developer" and isinstance(m.get("content"), list):
                    for item in m["content"]:
                        if isinstance(item, dict) and "tools" in item:
                            t_list = item["tools"].get("functions", {}).get("tools", [])
                            for t_obj in t_list:
                                ns = _normalize_v5_schema(t_obj, guard)
                                if ns is not None:
                                    all_schemas.append(ns)
            if not all_schemas:
                continue
            called_names = {
                (str(m.get("recipient", "")).split("functions.", 1)[1] if str(m.get("recipient", "")).startswith("functions.") else str(m.get("recipient", "")))
                for m in raw_ms
                if str(m.get("role", "")).lower() == "assistant" and m.get("channel") == "commentary"
            }
            all_by_name = {s["name"]: s for s in all_schemas}
            if called_names and not called_names.issubset(all_by_name.keys()):
                continue
            kept_schemas = [all_by_name[nm] for nm in sorted(called_names)]
            other_schemas = [s for s in all_schemas if s["name"] not in called_names]
            rng.shuffle(other_schemas)
            n_dist = rng.randint(3, 5)
            schemas = kept_schemas + other_schemas[:n_dist]
            if len(schemas) < 3:
                schemas = _pad_shuffle(schemas, min_k=3, max_k=6)
            else:
                rng.shuffle(schemas)
            valid_names = {s["name"] for s in schemas}
            schema_map = {s["name"]: s for s in schemas}

            msgs: list[tuple[str, str, bool]] = [("system", format_mcp_system_prompt(schemas, lang=lg_default), False)]
            ok_ag = True
            has_call = False
            think_chars = 0
            asst_turns = 0
            calls_seen = 0
            last_analysis = ""
            u_first = ""
            for m in raw_ms:
                role = str(m.get("role", "")).lower()
                ch = m.get("channel")
                c = m.get("content", [])
                txt = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and x.get("text")) if isinstance(c, list) else str(c)
                txt = v2._sanitize_text(txt)
                if role in ("system", "developer"):
                    continue
                if role == "user":
                    if not txt or guard.check_text(txt) is not None:
                        ok_ag = False
                        break
                    if not u_first:
                        u_first = txt
                    msgs.append(("user", txt, False))
                    last_analysis = ""
                elif role == "assistant" and ch == "analysis":
                    last_analysis = txt
                elif role == "assistant" and ch == "commentary":
                    rec_p = str(m.get("recipient", ""))
                    t_name = rec_p.split("functions.", 1)[1] if rec_p.startswith("functions.") else rec_p
                    try:
                        args_obj = json.loads(txt)
                    except Exception:
                        ok_ag = False
                        break
                    if t_name not in valid_names or not isinstance(args_obj, dict):
                        ok_ag = False
                        break
                    has_call = True
                    calls_seen += 1
                    asst_turns += 1
                    cl = {"name": t_name, "arguments": args_obj}
                    th = last_analysis if (10 <= len(last_analysis) <= 220) else _short_schema_think([cl], schema_map, rng, lang=lg_default, is_followup=(calls_seen > 1))
                    think_chars += len(th)
                    msgs.append(("assistant", f"<think>{th}</think>\n<tool_call>{json.dumps(cl, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
                    last_analysis = ""
                elif role == "tool":
                    if not txt or guard.check_text(txt) is not None:
                        ok_ag = False
                        break
                    msgs.append(("tool", txt[:800], False))
                elif role == "assistant" and ch == "final":
                    if not txt or guard.check_text(txt) is not None:
                        ok_ag = False
                        break
                    asst_turns += 1
                    if has_call:
                        th = "ツール実行結果を統合して回答します。" if lg_default == "ja" else "Synthesize the verified tool observations into the final answer."
                        think_chars += len(th)
                        msgs.append(("assistant", f"<think>{th}</think>\n{txt}", True))
                    else:
                        msgs.append(("assistant", txt, True))
                    last_analysis = ""
            if not ok_ag or not u_first or u_first[:90].lower() in seen_q or asst_turns == 0:
                continue
            dom = "tool_exec" if has_call else "tool_direct"
            ep = _encode_v5(tok, msgs, guard, episode_id=f"{ag_tag}_{idx:05d}", domain_kind=dom, think_char_len=think_chars if has_call else 0, num_turns=asst_turns, max_seq_len=max_seq_len)
            if ep is not None:
                seen_q.add(u_first[:90].lower())
                out.append(ep)
                ag_kept += 1

    # 4. Curated Glaive (`1,500`) + Hermes (`1,000`) + PROVE (`500`)
    glaive_json = raw_v2 / "glaive_v2" / "glaive-function-calling-v2.json"
    v4_dist = v4._build_v4_distractor_bank(glaive_json)
    glv_eps = v4._convert_glaive_v4(glaive_json, tok, v4_dist, max_total=1500, max_seq_len=max_seq_len, seed=seed + 11)
    her_eps = v4._convert_hermes_v4(
        [
            raw_v2 / "hermes" / "func-calling.json",
            raw_v2 / "hermes" / "glaive-function-calling-5k.json",
            raw_v2 / "hermes" / "func-calling-singleturn.json",
        ],
        tok,
        v4_dist,
        max_total=1000,
        max_seq_len=max_seq_len,
        seed=seed + 12,
    )
    prv_eps = v4._build_prove_mcp_v4(tok, num_triplets=350, max_seq_len=max_seq_len, seed=seed + 13)[:500]
    for e in glv_eps + her_eps + prv_eps:
        txt = tok.decode(e["tokens"], skip_special_tokens=False)
        if guard.check_text(txt) is None:
            out.append(e)

    # 5. Compressed Grounded Sandbox Core (`~7,500` total)
    posix_eps = v4._build_v4_posix_sft(tok, num_clean=1350, num_recovery=450, max_seq_len=max_seq_len, seed=seed + 21)
    srch_eps = v4._build_v4_search_open_sft(tok, num_2hop=1300, num_recovery=300, max_seq_len=max_seq_len, seed=seed + 22)
    calc_eps = v4._build_v4_calc_sft(tok, num_episodes=1400, max_seq_len=max_seq_len, seed=seed + 23)
    comp_eps = v4._build_v4_composite_sft(tok, num_search_calc=750, num_bash_calc=750, max_seq_len=max_seq_len, seed=seed + 24)
    for e in posix_eps + srch_eps + calc_eps + comp_eps:
        txt = tok.decode(e["tokens"], skip_special_tokens=False)
        if guard.check_text(txt) is None:
            out.append(e)

    # 6. Multi-tool-present JA/EN Restraint (`~1,500` using rich multi-LLM `prose_bank`!) + RLVR restraint prompts
    rng.shuffle(prose_bank)
    rl_rest_prompts: list[tuple[str, str, list[str]]] = []
    rest_kept = 0
    for idx_r, (lg, qa_pair) in enumerate(prose_bank):
        u_t, a_t = qa_pair.split("\n###ANS###\n", 1)
        if any(k in u_t.lower() for k in ("計算", "ツール", "スケジュール", "在庫", "発注", "bash", "ファイル", "ログ", "calculate", "api")):
            continue
        if rest_kept < 1500:
            bundle = build_v4_tool_bundle(rng, lang=lg, use_canonical_names=(idx_r % 2 == 0), n_extra_distractors=rng.choice([0, 1]))
            sys_p = format_mcp_system_prompt(bundle["schemas"], lang=lg)
            ep = _encode_v5(tok, [("system", sys_p, False), ("user", u_t, False), ("assistant", a_t, True)], guard, episode_id=f"v5_rest_{lg}_{idx_r:05d}", domain_kind="tool_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                out.append(ep)
                rest_kept += 1
        elif len(rl_rest_prompts) < 160:
            if lg == "ja":
                kws = [w for w in re.findall(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,5}", a_t) if len(w) >= 2 and w not in u_t][:4]
            else:
                kws = [w for w in re.findall(r"[A-Za-z]{4,}", a_t) if w.lower() not in u_t.lower()][:4]
            if kws:
                rl_rest_prompts.append((lg, u_t, kws))

    print(
        f"[V5 Pillar B] ToolACE={ta_calls_kept}+{ta_rest_kept}, APIGen={ap_kept}, LLMjpAgent={sum(1 for e in out if e['episode_id'].startswith('llmjp_ag_'))}, "
        f"Glaive+Hermes+PROVE={len(glv_eps)+len(her_eps)+len(prv_eps)}, SandboxCore={len(posix_eps)+len(srch_eps)+len(calc_eps)+len(comp_eps)}, Restraint={rest_kept}",
        flush=True,
    )
    return out, rl_rest_prompts


# ---------------------------------------------------------------------------
# Pillar C: Clean Code Generation (`code_direct` + `code_completion_replay`) & Concise CoT
# ---------------------------------------------------------------------------

def _split_py_func_docstring(code: str) -> tuple[str, str] | None:
    lines = str(code or "").splitlines()
    if len(lines) < 3 or not lines[0].lstrip().startswith("def "):
        return None
    # Check if docstring exists right after def
    joined = "\n".join(lines)
    m = re.match(r"^(def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*(?:->\s*[^:]+)?:\s*\n\s+(?:\"\"\".*?\"\"\"|\'\'\'.*?\'\'\')\s*\n)(.*)$", joined, re.DOTALL)
    if m:
        return m.group(1), m.group(2)
    return None


def _build_pillar_c_code_and_cot(
    tok: Tokenizer,
    raw_v5: Path,
    raw_v2: Path,
    guard: V5BenchmarkLeakGuard,
    *,
    max_seq_len: int = 2048,
    seed: int = 20261503,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    code_eps: list[dict[str, Any]] = []
    comp_eps: list[dict[str, Any]] = []
    cot_eps: list[dict[str, Any]] = []
    seen_code: set[str] = set()

    sys_code_en = "You are an expert Python programmer. Output concise, valid Python 3 code inside a ```python code block."
    sys_code_ja = "あなたはPythonの専門家です。正確で簡潔なPython 3コードを ```python ... ``` ブロック内に出力してください。"

    # 1. OpenCoder-LLM/opc-sft-stage2 (`educational_instruct`: ~4,400 chat + ~1,400 raw code completion)
    df_oe = pd.read_parquet(raw_v5 / "opc_edu" / "educational_instruct" / "train-00000-of-00001.parquet")
    oe_idxs = list(range(len(df_oe)))
    rng.shuffle(oe_idxs)
    oe_chat_kept, oe_comp_kept = 0, 0
    for idx in oe_idxs:
        if oe_chat_kept >= 4400 and oe_comp_kept >= 1400:
            break
        row = df_oe.iloc[idx]
        inst = v2._clean_tags_from_general_text(row["instruction"])
        code = str(row["code"] or "").strip()
        ep_name = str(row["entry_point"] or "").strip()
        t_list = list(row["testcase"]) if row["testcase"] is not None else []
        if not inst or not code or len(inst) > 650 or len(code) > 1400:
            continue
        if guard.check_text(inst) is not None or guard.check_text(code) is not None:
            continue
        if ep_name in guard.code_entrypoints or code[:80] in seen_code:
            continue
        seen_code.add(code[:80])

        # Build clean docstring-wrapped signature if code doesn't already have one
        doc_clean = inst.replace('"""', "'").strip()
        split_res = _split_py_func_docstring(code)
        if split_res is not None:
            hdr_doc, body_only = split_res
        else:
            c_lines = code.splitlines()
            if not c_lines[0].lstrip().startswith("def ") or len(c_lines) < 2:
                continue
            hdr_doc = c_lines[0] + f'\n    """{doc_clean}"""\n'
            body_only = "\n".join(c_lines[1:])

        if oe_chat_kept < 4400:
            mode = oe_chat_kept % 4
            if mode == 0:
                # HumanEval-aligned prompt format!
                up = f"Complete the following Python 3 function cleanly inside a ```python code block (include the function definition and body).\n\n{hdr_doc}"
                ans = f"```python\n{code}\n```"
                sys_m = sys_code_en
            elif mode == 1 and t_list:
                # MBPP-aligned prompt format!
                up = f"Write a Python 3 function implementing the task inside a ```python code block.\nYour function must pass this test:\n{t_list[0]}\n\nTask: {inst}"
                ans = f"```python\n{code}\n```"
                sys_m = sys_code_en
            else:
                up = inst
                ans = f"```python\n{code}\n```"
                sys_m = sys_code_en
            ep = _encode_v5(tok, [("system", sys_m, False), ("user", up, False), ("assistant", ans, True)], guard, episode_id=f"opc_edu_{idx:06d}", domain_kind="code_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                code_eps.append(ep)
                oe_chat_kept += 1
        elif oe_comp_kept < 1400 and body_only.strip():
            # Raw non-chat code completion episode (`hdr_doc` -> `body_only + <|endoftext|>`)
            h_ids = [t for t in tok.encode(hdr_doc, add_special_tokens=False).ids if t != EOS_TOKEN_ID and t not in _FORBIDDEN_GEAR_SET]
            b_ids = [t for t in tok.encode(body_only.rstrip() + "\n", add_special_tokens=False).ids if t != EOS_TOKEN_ID and t not in _FORBIDDEN_GEAR_SET]
            full_ids = h_ids + b_ids + [EOS_TOKEN_ID]
            mask = [False] * len(h_ids) + [True] * len(b_ids) + [False]
            if 8 <= len(full_ids) <= max_seq_len + 1 and any(mask[1:]):
                full_dec_comp = tok.decode(full_ids, skip_special_tokens=False)
                if guard.check_text(full_dec_comp) is None:
                    comp_eps.append({
                        "episode_id": f"opc_raw_comp_{idx:06d}",
                        "domain_kind": "code_completion_replay",
                        "tokens": full_ids,
                        "loss_mask": mask,
                        "think_char_len": 0,
                        "num_turns": 1,
                    })
                    oe_comp_kept += 1

    # 2. OpenCoder `evol_instruct` (`1,400` Python coding instructions)
    df_ev = pd.read_parquet(raw_v5 / "opc_evol" / "evol_instruct" / "train-00000-of-00001.parquet")
    ev_idxs = list(range(len(df_ev)))
    rng.shuffle(ev_idxs)
    ev_kept = 0
    for idx in ev_idxs:
        if ev_kept >= 1400:
            break
        inst = v2._clean_tags_from_general_text(df_ev.iloc[idx]["instruction"])
        out_s = v2._clean_tags_from_general_text(df_ev.iloc[idx]["output"])
        if "```python" not in out_s.lower() or len(inst) > 650 or len(out_s) > 1500:
            continue
        if _is_bad_prose_v5(inst, out_s, guard, lang="en", min_len=32):
            continue
        if inst[:80].lower() in seen_code:
            continue
        seen_code.add(inst[:80].lower())
        ep = _encode_v5(tok, [("system", sys_code_en, False), ("user", inst, False), ("assistant", out_s, True)], guard, episode_id=f"opc_evol_{idx:06d}", domain_kind="code_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            code_eps.append(ep)
            ev_kept += 1

    # 3. Aratako/Synthetic-JP-EN-Coding-Dataset-801k (`2,200` Japanese Python coding + JHumanEval-style completions)
    df_ac = pd.read_parquet(raw_v5 / "aratako_code" / "data" / "train-00000-of-00013.parquet")
    ac_idxs = list(range(len(df_ac)))
    rng.shuffle(ac_idxs)
    ac_kept = 0
    py_block_re = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    for idx in ac_idxs:
        if ac_kept >= 2200:
            break
        inst = v2._clean_tags_from_general_text(df_ac.iloc[idx]["instruction"])
        out_s = v2._clean_tags_from_general_text(df_ac.iloc[idx]["output"])
        if "```python" not in out_s.lower() or len(inst) > 600 or len(out_s) > 1350:
            continue
        if _is_bad_prose_v5(inst, out_s, guard, lang="ja", min_len=32):
            continue
        if inst[:80] in seen_code:
            continue
        seen_code.add(inst[:80])

        # Every 4th item with clean single function -> JHumanEval-aligned completion format!
        m_py = py_block_re.search(out_s)
        if ac_kept % 4 == 0 and m_py is not None:
            code_blk = m_py.group(1).strip()
            split_j = _split_py_func_docstring(code_blk)
            if split_j is not None and len(code_blk) <= 1000:
                hdr_j, _ = split_j
                up_j = f"以下のPython 3関数を完成させてください。実装コード全体を ```python ... ``` ブロック内に出力してください。\n\n{hdr_j}"
                ans_j = f"```python\n{code_blk}\n```"
                ep = _encode_v5(tok, [("system", sys_code_en, False), ("user", up_j, False), ("assistant", ans_j, True)], guard, episode_id=f"aratako_jhe_{idx:05d}", domain_kind="code_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
                if ep is not None:
                    code_eps.append(ep)
                    ac_kept += 1
                    continue

        ep = _encode_v5(tok, [("system", sys_code_ja, False), ("user", inst, False), ("assistant", out_s, True)], guard, episode_id=f"aratako_code_{idx:05d}", domain_kind="code_direct", think_char_len=0, num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            code_eps.append(ep)
            ac_kept += 1

    # Add ~1,100 raw code/text completion spans from pretrain_1b.uint16.bin (`def ` / `import ` / `class ` spans)
    mm_pt = np.memmap(ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", dtype=np.uint16, mode="r")
    pt_code_kept = 0
    tries_pt = 0
    while pt_code_kept < 1100 and tries_pt < 25000:
        tries_pt += 1
        off = rng.randrange(0, len(mm_pt) - 768 - 2)
        arr = [int(x) for x in mm_pt[off : off + 768].tolist()]
        if any(t in _FORBIDDEN_GEAR_SET or t == EOS_TOKEN_ID or t == PAD_ID for t in arr):
            continue
        dec_s = tok.decode(arr, skip_special_tokens=True)
        if ("def " in dec_s or "import " in dec_s or "return " in dec_s) and guard.check_text(dec_s) is None:
            t_arr = arr + [EOS_TOKEN_ID]
            m_arr = [True] * len(arr) + [False]
            comp_eps.append({
                "episode_id": f"pt_code_comp_{pt_code_kept:04d}",
                "domain_kind": "code_completion_replay",
                "tokens": t_arr,
                "loss_mask": m_arr,
                "think_char_len": 0,
                "num_turns": 1,
            })
            pt_code_kept += 1

    # 4. Concise CoT Reasoning (`cot_reasoning`, ~6,600 episodes)
    gsm8k_ja_pq = raw_v2 / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet"
    gsm8k_en_pq = raw_v2 / "gsm8k" / "main" / "train-00000-of-00001.parquet"
    bespoke_pq = raw_v2 / "bespoke" / "data" / "train-00000-of-00001.parquet"

    df_ja = pd.read_parquet(gsm8k_ja_pq)
    df_en = pd.read_parquet(gsm8k_en_pq)
    calc_pat = re.compile(r"<<([^<>]+)=([^<>]+)>>")
    ja_idxs = list(range(min(len(df_ja), len(df_en))))
    rng.shuffle(ja_idxs)
    kept_gj = 0
    for idx in ja_idxs:
        if kept_gj >= 2400:
            break
        q_ja = v2._clean_tags_from_general_text(df_ja.iloc[idx]["question"])
        raw_ja_a = str(df_ja.iloc[idx]["answer"]).replace(",", "").strip()
        raw_en_a = str(df_en.iloc[idx]["answer"]).strip()
        if not q_ja or "####" not in raw_en_a or guard.check_text(q_ja) is not None:
            continue
        try:
            g_ja, g_en = float(raw_ja_a), float(raw_en_a.rsplit("####", 1)[1].replace(",", "").strip())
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
        ep = _encode_v5(tok, [("user", u_ja, False), ("assistant", f"<think>{th_ja}</think>\n最終回答: {gold_str}", True)], guard, episode_id=f"gsm8k_ja_v5_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(th_ja), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_gj += 1

    strip_calc = re.compile(r"<<[^>]*>>")
    en_idxs = list(range(len(df_en)))
    rng.shuffle(en_idxs)
    kept_ge = 0
    for idx in en_idxs:
        if kept_ge >= 1600:
            break
        q = v2._sanitize_text(df_en.iloc[idx]["question"])
        raw_a = v2._sanitize_text(df_en.iloc[idx]["answer"])
        if "####" not in raw_a or guard.check_text(q) is not None:
            continue
        rationale, fin = raw_a.rsplit("####", 1)
        rationale, fin = strip_calc.sub("", rationale).strip(), fin.strip()
        if not rationale or not fin or len(rationale) > 700:
            continue
        ep = _encode_v5(tok, [("user", q, False), ("assistant", f"<think>{rationale}</think>\nFinal answer: {fin}", True)], guard, episode_id=f"gsm8k_en_v5_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(rationale), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_ge += 1

    for j_i in range(1200):
        q, th, ans, _ = v2._generate_verified_ja_math_cot_pair(rng, 200_000 + j_i)
        if guard.check_text(q) is not None:
            continue
        ep = _encode_v5(tok, [("user", q, False), ("assistant", f"<think>{th}</think>\n{ans}", True)], guard, episode_id=f"prog_ja_v5_{j_i:05d}", domain_kind="cot_reasoning", think_char_len=len(th), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)

    df_b = pd.read_parquet(bespoke_pq)
    besp_idxs = list(range(len(df_b)))
    rng.shuffle(besp_idxs)
    kept_b = 0
    for idx in besp_idxs:
        if kept_b >= 550:
            break
        convs = df_b.iloc[idx]["conversations"]
        if len(convs) != 2:
            continue
        u_r = v2._clean_tags_from_general_text(convs[0]["value"])
        a_r = str(convs[1]["value"])
        if "<|begin_of_thought|>" not in a_r or "<|end_of_thought|>" not in a_r:
            continue
        th_c = v2._clean_tags_from_general_text(a_r.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0])
        sol_c = v2._clean_tags_from_general_text(a_r.split("<|end_of_thought|>", 1)[1])
        if not u_r or not th_c or not sol_c or len(th_c) > 900 or len(sol_c) > 900:
            continue
        ep = _encode_v5(tok, [("user", u_r, False), ("assistant", f"<think>{th_c}</think>\n{sol_c}", True)], guard, episode_id=f"bespoke_v5_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(th_c), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_b += 1

    # Concise llmjp_math_ja (`<= 1400` char analysis) + Swallow-Magpie concise JA Math (`~900`)
    df_mj = pd.read_parquet(raw_v5 / "llmjp_math_ja" / "nemotron3_sft_multilingual_v2_math_ja_stackoverflow" / "reasoning_high-00000-of-00001.parquet")
    kept_mj = 0
    for idx in range(len(df_mj)):
        if kept_mj >= 120:
            break
        raw_ms = json.loads(df_mj.iloc[idx]["messages"])
        u_s, an_s, fin_s = "", "", ""
        for m in raw_ms:
            c = m.get("content", [])
            txt = "\n".join(str(x.get("text", "")) for x in c if isinstance(x, dict) and x.get("text")) if isinstance(c, list) else str(c)
            if m.get("role") == "user":
                u_s = v2._clean_tags_from_general_text(txt)
            elif m.get("role") == "assistant" and m.get("channel") == "analysis":
                an_s = v2._clean_tags_from_general_text(txt)
            elif m.get("role") == "assistant" and m.get("channel") == "final":
                fin_s = v2._clean_tags_from_general_text(txt)
        if u_s and an_s and fin_s and len(an_s) <= 1350 and len(fin_s) <= 500:
            ep = _encode_v5(tok, [("user", u_s, False), ("assistant", f"<think>{an_s}</think>\n{fin_s}", True)], guard, episode_id=f"llmjp_math_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(an_s), num_turns=1, max_seq_len=max_seq_len)
            if ep is not None:
                cot_eps.append(ep)
                kept_mj += 1

    sw_math_rows = []
    with (raw_v5 / "swallow_magpie" / "train_ja.jsonl").open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("primary_tag") == "Math" and r.get("quality") in ("good", "excellent"):
                sw_math_rows.append(r)
    rng.shuffle(sw_math_rows)
    kept_sm = 0
    boxed_re = re.compile(r"\\boxed\{([^{}]+)\}")
    for idx, rec in enumerate(sw_math_rows):
        if kept_sm >= 900:
            break
        u_s = v2._clean_tags_from_general_text(rec["input"][-1].get("content", ""))
        a_s = v2._clean_tags_from_general_text(rec["output"].get("content", ""))
        m_bx = boxed_re.search(a_s)
        if not u_s or not a_s or not m_bx or len(u_s) > 450 or len(a_s) > 750:
            continue
        fin_val = m_bx.group(1).strip()
        if len(fin_val) > 48:
            continue
        ep = _encode_v5(tok, [("user", u_s, False), ("assistant", f"<think>{a_s}</think>\n最終回答: {fin_val}", True)], guard, episode_id=f"swallow_math_{idx:05d}", domain_kind="cot_reasoning", think_char_len=len(a_s), num_turns=1, max_seq_len=max_seq_len)
        if ep is not None:
            cot_eps.append(ep)
            kept_sm += 1

    print(
        f"[V5 Pillar C] code_direct={len(code_eps)} (opc_edu={oe_chat_kept}, evol={ev_kept}, aratako={ac_kept}), "
        f"code_completion_replay={len(comp_eps)} (opc={oe_comp_kept}, pt={pt_code_kept}), cot_reasoning={len(cot_eps)}",
        flush=True,
    )
    return code_eps, comp_eps, cot_eps


# ---------------------------------------------------------------------------
# Pillar D: Multi-Format Long-Context `8k` Anchor (`long_ctx_8k_v5.npz`, 240 seqs)
# ---------------------------------------------------------------------------

def _build_long_ctx_8k_v5(
    tok: Tokenizer,
    pretrain_bin: Path,
    guard: V5BenchmarkLeakGuard,
    *,
    num_pretrain_8k: int = 80,
    num_niah_8k: int = 160,
    ctx_len: int = 8192,
    seed: int = 20261505,
) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    mm = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")
    pool_len = len(mm)
    span = ctx_len + 1

    inps: list[np.ndarray] = []
    tgts: list[np.ndarray] = []

    # 1. 80 raw 8k pretrain spans (full LM loss)
    for _ in range(num_pretrain_8k):
        st = int(np_rng.integers(0, pool_len - span - 1))
        arr = np.asarray(mm[st : st + span], dtype=np.int64)
        inp = arr[:-1]
        tgt = np.where((arr[1:] != EOS_TOKEN_ID) & (arr[1:] != PAD_ID), arr[1:], -100)
        if (tgt != -100).any():
            inps.append(inp)
            tgts.append(tgt)

    # 2. 160 diverse 8k multi-format NIAH & Long-Doc QA chat sequences (loss masked strictly to assistant answer + <|im_end|>!)
    u_pre = [IM_START_ID] + tok.encode("user\n", add_special_tokens=False).ids
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    asst_hdr = [IM_START_ID] + tok.encode("assistant\n", add_special_tokens=False).ids

    def _sample_clean_bg(need_toks: int) -> list[int]:
        buf: list[int] = []
        while len(buf) < need_toks + 128:
            st = int(np_rng.integers(0, pool_len - 1024 - 1))
            seg = [int(t) for t in mm[st : st + 1024].tolist() if int(t) > 10 and int(t) not in _FORBIDDEN_GEAR_SET]
            buf.extend(seg)
        return buf[:need_toks]

    def _gen_needle_qa(idx: int) -> tuple[str, str, str, str | None]:
        fam = idx % 12
        is_ja = (idx % 2 == 0)
        if fam == 0:
            val = str(uuid.UUID(int=rng.getrandbits(128)))
            return (
                f"\n[System Record] Trace UUID assigned to this session: {val}.\n" if not is_ja else f"\n【セッション記録】割り当てられたUUIDは {val} です。\n",
                "What trace UUID was assigned in the [System Record] above? Reply with only the UUID." if not is_ja else "上記の【セッション記録】に記載されたUUIDのみを正確に答えてください。",
                val,
                None,
            )
        if fam == 1:
            val = str(rng.randint(10000, 99999))
            return (
                f"\n[Telemetry Note] Station beacon ID is {val}.\n" if not is_ja else f"\n【計測メモ】基地局ビーコン番号は {val} に設定されています。\n",
                "What is the 5-digit station beacon ID mentioned in the [Telemetry Note]? Reply with only the number." if not is_ja else "上記の【計測メモ】にある5桁の基地局ビーコン番号を数字のみで答えてください。",
                val,
                None,
            )
        if fam == 2:
            val = str(rng.randint(1000000, 999999999))
            return (
                f"\n[Ledger Entry] Confirmation serial number: {val}.\n" if not is_ja else f"\n【台帳記録】照合シリアル番号: {val}\n",
                "Extract the confirmation serial number from the [Ledger Entry] above." if not is_ja else "上記の【台帳記録】に記載されている照合シリアル番号は何ですか？番号のみ答えてください。",
                val,
                None,
            )
        if fam == 3:
            val = "0x" + "".join(rng.choices("0123456789abcdef", k=10))
            return (
                f"\n[Digest] Verification digest = {val}.\n" if not is_ja else f"\n【検証ダイジェスト】ハッシュ値 = {val}\n",
                "What is the hex verification digest listed in the document?" if not is_ja else "文書内の【検証ダイジェスト】に記載された16進ハッシュ値は何ですか？",
                val,
                None,
            )
        if fam == 4:
            val = "ZX9-" + "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=6))
            return (
                f"\n[Vault Notice] Emergency override token: {val}.\n" if not is_ja else f"\n【保管通知】緊急解除トークンは {val} です。\n",
                "State the emergency override token from the [Vault Notice]." if not is_ja else "上記の【保管通知】にある緊急解除トークンをそのまま答えてください。",
                val,
                None,
            )
        if fam == 5:
            val = "TOKEN_" + "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=8))
            return (
                f"\n[API Config] Ephemeral bearer marker = {val}.\n" if not is_ja else f"\n【API設定】一時ベアラ識別子は {val} です。\n",
                "What is the ephemeral bearer marker in the [API Config]?" if not is_ja else "【API設定】に記載されている一時ベアラ識別子を答えてください。",
                val,
                None,
            )
        if fam == 6:
            val = "KEY:" + "".join(rng.choices("ABCDEF0123456789", k=8))
            return (
                f"\n[KMS Snapshot] Active slot -> {val}\n" if not is_ja else f"\n【鍵管理情報】有効スロット -> {val}\n",
                "Provide the active slot key string from [KMS Snapshot]." if not is_ja else "【鍵管理情報】の有効スロットの文字列を答えてください。",
                val,
                None,
            )
        if fam == 7:
            val = f"{rng.randint(100,999)}-{rng.randint(1000,9999)}"
            return (
                f"\n整理番号: {val}（審査窓口B）\n",
                "文書中に記載された「整理番号」を番号のみで答えてください。",
                val,
                None,
            )
        if fam == 8:
            val = "".join(rng.choices("KLMNPQRSTUV23456789", k=7))
            return (
                f"\n秘密コード: {val} を控えてください。\n",
                "文書内の「秘密コード」の値のみを正確に回答してください。",
                val,
                None,
            )
        if fam == 9:
            val = f"reg_{rng.randint(1000,9999)}_{rng.choice(['north','south','east','west'])}"
            return (
                f'\n{{"audit_ref": "{val}", "tier": "silver"}}\n',
                "What is the value of `audit_ref` in the JSON snippet above?" if not is_ja else "文書内のJSONにある `audit_ref` の値は何ですか？値のみ答えてください。",
                val,
                None,
            )
        if fam == 10:
            node = f"nd-{rng.randint(10,99)}"
            val = f"TK{rng.randint(10000,99999)}"
            return (
                f"\nnode_id | token | zone\n{node} | {val} | asia-east\n",
                f"In the table above, what is the `token` for `{node}`?" if not is_ja else f"上記の表で `{node}` の `token` は何ですか？値のみ答えてください。",
                val,
                None,
            )
        # fam == 11: Multi-needle 2-key distractor query (ask ONLY for Beta!)
        val_a = str(rng.randint(10000, 99999))
        val_b = str(rng.randint(10000, 99999))
        while val_b == val_a:
            val_b = str(rng.randint(10000, 99999))
        if is_ja:
            return (
                f"\n【第一観測値】Alpha-Code = {val_a}\n",
                "文書内にある Beta-Code の5桁の数値のみを答えてください。",
                val_b,
                f"\n【第二観測値】Beta-Code = {val_b}\n",
            )
        return (
            f"\n[Reading Alpha] Alpha-Code = {val_a}\n",
            "What is the exact 5-digit Beta-Code inside the document? Reply with only the value.",
            val_b,
            f"\n[Reading Beta] Beta-Code = {val_b}\n",
        )

    for n_i in range(num_niah_8k):
        seq_cap = 4096 if (n_i % 4 == 0) else (6144 if (n_i % 4 == 1) else ctx_len)
        needle1, q_ask, ans_val, needle2 = _gen_needle_qa(n_i)
        assert guard.check_text(needle1 + "\n" + q_ask + "\n" + (needle2 or "")) is None

        n1_ids = [t for t in tok.encode(needle1, add_special_tokens=False).ids if t > 10 and t not in _FORBIDDEN_GEAR_SET]
        n2_ids = [t for t in tok.encode(needle2, add_special_tokens=False).ids if t > 10 and t not in _FORBIDDEN_GEAR_SET] if needle2 else []
        q_post = tok.encode(f"\n\n{q_ask}\n", add_special_tokens=False).ids + [IM_END_ID] + nl_ids + asst_hdr
        ans_ids = [t for t in tok.encode(f"{ans_val}\n", add_special_tokens=False).ids if t != EOS_TOKEN_ID and t not in _FORBIDDEN_GEAR_SET] + [IM_END_ID]

        overhead = len(u_pre) + len(n1_ids) + len(n2_ids) + len(q_post) + len(ans_ids) + 1  # +1 for terminal EOS
        need_bg = max(256, min(seq_cap, ctx_len) - overhead)
        bg = _sample_clean_bg(need_bg)
        depth = 0.05 + 0.90 * ((n_i + 0.5) / float(num_niah_8k))
        ins1 = max(16, min(len(bg) - 16, int(len(bg) * depth)))
        if n2_ids:
            depth2 = (depth + 0.37) % 0.90 + 0.05
            ins2 = max(16, min(len(bg) - 16, int(len(bg) * depth2)))
            lo, hi = (ins1, ins2) if ins1 <= ins2 else (ins2, ins1)
            f1, f2 = (n1_ids, n2_ids) if ins1 <= ins2 else (n2_ids, n1_ids)
            prompt_ids = u_pre + bg[:lo] + f1 + bg[lo:hi] + f2 + bg[hi:] + q_post
        else:
            prompt_ids = u_pre + bg[:ins1] + n1_ids + bg[ins1:] + q_post

        full_seq = prompt_ids + ans_ids + [EOS_TOKEN_ID]
        if len(full_seq) > ctx_len + 1:
            excess = len(full_seq) - (ctx_len + 1)
            bg = bg[excess:]
            ins1 = max(8, min(len(bg) - 8, ins1 - excess))
            if n2_ids:
                ins2 = max(8, min(len(bg) - 8, ins2 - excess))
                lo, hi = (ins1, ins2) if ins1 <= ins2 else (ins2, ins1)
                f1, f2 = (n1_ids, n2_ids) if ins1 <= ins2 else (n2_ids, n1_ids)
                prompt_ids = u_pre + bg[:lo] + f1 + bg[lo:hi] + f2 + bg[hi:] + q_post
            else:
                prompt_ids = u_pre + bg[:ins1] + n1_ids + bg[ins1:] + q_post
            full_seq = prompt_ids + ans_ids + [EOS_TOKEN_ID]

        inp_full = np.full((ctx_len,), PAD_ID, dtype=np.int64)
        tgt_full = np.full((ctx_len,), -100, dtype=np.int64)
        arr = np.asarray(full_seq, dtype=np.int64)
        l_eff = len(arr) - 1
        inp_full[:l_eff] = arr[:-1]
        # Mask STRICTLY to the assistant answer + <|im_end|>!
        ans_start_in_tgt = len(prompt_ids) - 1
        tgt_full[ans_start_in_tgt : ans_start_in_tgt + len(ans_ids)] = arr[len(prompt_ids) : len(prompt_ids) + len(ans_ids)]
        inps.append(inp_full)
        tgts.append(tgt_full)

    perm = np_rng.permutation(len(inps))
    return np.stack(inps)[perm], np.stack(tgts)[perm]


# ---------------------------------------------------------------------------
# Surgical FTPO Contrastive Pairs (`~240` pairs)
# ---------------------------------------------------------------------------

def _build_v5_surgical_ftpo_pairs(tok: Tokenizer, guard: V5BenchmarkLeakGuard, *, max_len: int = 1280, seed: int = 20261520) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []

    # 1. V4 Tool Selection & POSIX Verb Contrast Pairs (`~96` pairs)
    v4_pairs = v4._build_v4_surgical_ftpo_pairs(tok, max_len=max_len, seed=seed)
    pairs.extend(v4_pairs[:96])

    # 2. Japanese Naturalness, Anti-Refusal, Anti-List-Collapse Pairs (`80` pairs)
    ja_sys = "あなたは自然で正確な日本語で応答するアシスタントです。"
    mail_specs = [
        (
            "取引先の高橋様宛てに、明日のオンライン会議のURLと事前資料を送付する丁寧で簡潔なビジネスメールを書いてください。",
            "件名：明日のお打ち合わせ用URLおよび事前資料のご送付\n\n高橋様\n\nお世話になっております。株式会社青空の山本でございます。\n明日のオンライン会議につきまして、接続URLと事前資料をお送りいたします。お時間になりましたら下記URLよりご入室ください。\n\n何卒よろしくお願い申し上げます。",
            "申し訳ありませんが、私は日本語の文章を書くのが得意ではありません。そのため、以下のポイントを参考にビジネスメールを作成してください：\n1. 丁寧な挨拶を書く\n2. URLを記載する",
        ),
        (
            "社内の鈴木部長宛てに、月次報告書の提出が1日遅れることのお詫びと提出予定日時を伝えるビジネスメールを作成してください。",
            "件名：月次報告書のご提出遅延のお詫びと予定日のご連絡\n\n鈴木部長\n\nお疲れ様です。企画部の田中です。\n本日提出予定の月次報告書につきまして、最終数値の確認に時間を要しており、明日午前11時までにご提出させていただきたく存じます。ご迷惑をおかけし誠に申し訳ございません。",
            "申し訳ありませんが、私はビジネスメールの代筆は得意ではありません。お詫びメールを書く際は以下の点に注意しましょう：\n- 件名を明確にする\n- 理由を説明する",
        ),
        (
            "顧客の山田様へ、発注いただいた商品の出荷完了と追跡番号をお知らせする丁寧なメール文面を作成してください。",
            "件名：ご注文商品の出荷完了のお知らせ（追跡番号のご案内）\n\n山田様\n\nいつもご利用いただき誠にありがとうございます。カスタマーサポートの中村です。\nご注文いただきました商品を本日出荷いたしましたので、追跡番号（JP-481920）をご案内申し上げます。お届けまで今しばらくお待ちください。",
            "<think>要件を整理します。山田様への出荷通知メールを作成します。</think>\n- 件名：「山田様宛」\n- 本文：\n- お名前\n- 追跡番号",
        ),
    ]
    creative_specs = [
        (
            "雨上がりの夕方、古い商店街に提灯の明かりが灯り始める情景を、小説の書き出し風に3文で描写してください。",
            "アスファルトに残った水たまりが、夕焼けの茜色を鈍く弾き返していた。アーケードの奥から、焼鳥の煙に混じって湿った風の匂いが漂ってくる。軒先の赤い提灯がひとつ、またひとつと息を吹き返すように灯り、商店街の夜が静かに始まった。",
            "<think>要件を整理します: 雨上がりの商店街の情景描写です。</think>\n私は商店街の情景を書き出します。\n1. 2020年の春。\n2. 2020年の夏。\n3. 2020年の秋。",
        ),
        (
            "冬の早朝、無人駅のホームで始発電車を待つ短い情景を、叙情的に3〜4文で書いてください。",
            "吐く息が白くほどけ、凍てついたホームの蛍光灯の下へ消えていく。線路の向こうでは、薄紫色の空が少しずつ輪郭を帯び始めていた。遠くからレールの低い振動が伝わってきたころ、ようやく踏切の警報機が控えめな音を鳴らし始めた。",
            "無人駅のホームで待つ情景は以下の通りです：\n1. 冬は寒い。\n2. 始発電車は早い。\n3. ホームには誰もいない。\n4. 電車が来る。",
        ),
        (
            "真夏の午後、図書館の窓際の席で古い辞典をめくる静かな時間を3文程度で描写してください。",
            "ブラインドの隙間から差し込む強い日差しが、机の木目に細長い光の縞を落としていた。厚い紙をめくるたびに、少し乾いた古いインクと紙の匂いが静かに立ち上る。館内に響くのは、ページを繰る微かな音と遠い空調の唸りだけだった。",
            "<think>小説の描写を作成します。</think>\n1. 図書館に行く。\n2. 席に座る。\n3. 辞典を開く。",
        ),
    ]
    explain_specs = [
        (
            "「共感」と「同情」の意味の違いを、短い具体例を交えて分かりやすく説明してください。",
            "「共感」は相手の立場や感情を自分のことのように感じ取り、気持ちを分かち合う姿勢を指します。たとえば、友人が合格を喜ぶ姿を見て自分まで嬉しくなるのが共感です。一方、「同情」は相手がつらい状況にあるときにかわいそうだと思い寄り添う気持ちで、災害のニュースを見て心を痛めるような場面で使われます。",
            "共感：共感は相手と同じ気持ちになることです。例えば、相手と同じ気持ちになることです。\n同情：同情は相手と同じ気持ちになることです。つまり共感と同情は同じ意味です。",
        ),
        (
            "HTTPにおけるGETメソッドとPOSTメソッドの主な違いを、簡潔な文章で説明してください。",
            "GETはサーバーからデータを取得する際に使われ、パラメータはURLの末尾に付与されるためブックマークやキャッシュが容易です。一方、POSTは新規データの登録や更新などサーバー側の状態を変える処理に用いられ、送信データはリクエストボディに格納されるため大きなデータや秘匿情報の送信に適しています。",
            "GETはGETのデータを取得するメソッドで、POSTはPOSTのデータを送信するメソッドです。\n1) GET A: 10\n2) POST B: 20\n3) GET C: 30",
        ),
    ]
    all_ja_specs = (mail_specs * 10) + (creative_specs * 10) + (explain_specs * 12)
    for idx_j, (u_p, good_a, bad_a) in enumerate(all_ja_specs[:80]):
        p_ids = encode_chat_prompt(tok, ja_sys if idx_j % 2 == 0 else "", u_p)
        c_ids = tok.encode(f"{good_a}\n", add_special_tokens=False).ids + [IM_END_ID]
        r_ids = tok.encode(f"{bad_a}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(c_ids), len(r_ids)) <= max_len:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": c_ids, "rejected_ids": r_ids})

    # 3. Code & Strict Instruction-Following Contrast Pairs (`64` pairs)
    code_specs = [
        (
            "You are an expert Python programmer. Output concise, valid Python 3 code inside a ```python code block.",
            "Complete the following Python 3 function cleanly inside a ```python code block (include the function definition and body).\n\ndef clamp_value(x: float, lo: float, hi: float) -> float:\n    \"\"\"Clamp x into [lo, hi].\"\"\"\n",
            '```python\ndef clamp_value(x: float, lo: float, hi: float) -> float:\n    """Clamp x into [lo, hi]."""\n    return max(lo, min(hi, x))\n```',
            "<think>Call python tool to clamp value.</think>\n<tool_call>{\"name\":\"python_calc\",\"arguments\":{\"expression\":\"min(max(x,lo),hi)\"}}</tool_call>",
        ),
        (
            "You are an expert Python programmer. Output concise, valid Python 3 code inside a ```python code block.",
            "以下のPython 3関数を完成させてください。実装コード全体を ```python ... ``` ブロック内に出力してください。\n\ndef count_vowels(text: str) -> int:\n    \"\"\"Count ASCII vowels in text.\"\"\"\n",
            '```python\ndef count_vowels(text: str) -> int:\n    """Count ASCII vowels in text."""\n    return sum(1 for ch in text.lower() if ch in "aeiou")\n```',
            "1. 文字列を受け取る。\n2. 母音を数える。\n3. 結果を返す。",
        ),
    ]
    if_specs = [
        (
            "",
            "次の情報をJSONオブジェクトのみで出力してください。前置きや補足説明は一切書かないでください。キーは name（文字列）と active（真偽値）です。名前は「東京ノード」、有効状態は true です。",
            '{"name": "東京ノード", "active": true}',
            '以下がご指定のJSONデータです：\n```json\n{"name": "東京ノード", "active": true}\n```\nご確認ください。',
        ),
        (
            "",
            "箇条書きや番号付きリストを使わずに、ちょうど2文だけでクラウド移行の利点を説明してください。",
            "クラウド移行により初期のハードウェア投資を抑え、需要の増減に応じて計算資源を柔軟に拡張できます。また、運用保守の自動化や複数拠点での冗長化によって可用性と事業継続性を高められます。",
            "クラウド移行の利点は以下の通りです：\n1. コスト削減\n2. スケーラビリティ\n3. 高可用性",
        ),
        (
            "",
            "Explain in English using only lowercase letters why backups matter. Do not use any uppercase letters.",
            "regular backups protect important data against hardware failures, accidental deletions, and security incidents, allowing systems to recover quickly without permanent loss.",
            "Backups are essential because they protect your data against hardware failures and accidental deletions.",
        ),
    ]
    for k in range(32):
        sys_c, u_c, g_c, b_c = code_specs[k % len(code_specs)]
        p_ids = encode_chat_prompt(tok, sys_c, u_c)
        c_ids = tok.encode(f"{g_c}\n", add_special_tokens=False).ids + [IM_END_ID]
        r_ids = tok.encode(f"{b_c}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(c_ids), len(r_ids)) <= max_len:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": c_ids, "rejected_ids": r_ids})
    for k in range(32):
        sys_f, u_f, g_f, b_f = if_specs[k % len(if_specs)]
        p_ids = encode_chat_prompt(tok, sys_f, u_f)
        c_ids = tok.encode(f"{g_f}\n", add_special_tokens=False).ids + [IM_END_ID]
        r_ids = tok.encode(f"{b_f}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(c_ids), len(r_ids)) <= max_len:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": c_ids, "rejected_ids": r_ids})

    clean_pairs = [
        fp for fp in pairs
        if guard.check_text(tok.decode(fp["prompt_ids"] + fp["chosen_ids"] + fp["rejected_ids"], skip_special_tokens=False)) is None
    ]
    rng.shuffle(clean_pairs)
    return clean_pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Post-Training V5 Multi-LLM Distilled Corpus into data/posttrain_v5/")
    ap.add_argument("--tok-path", default=str(ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"))
    ap.add_argument("--raw-v5", default=str(ROOT / "data" / "posttrain_v5" / "_raw"))
    ap.add_argument("--raw-v2", default=str(ROOT / "data" / "posttrain_v2" / "_raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "posttrain_v5"))
    ap.add_argument("--max-seq-len", type=int, default=2048)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    raw_v5 = Path(args.raw_v5)
    raw_v2 = Path(args.raw_v2)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tok_path)

    print("[V5 Data] Initializing 8-suite V5BenchmarkLeakGuard...", flush=True)
    guard = V5BenchmarkLeakGuard(ROOT, load_hf=True)
    print(f"[V5 Data] LeakGuard indexed: {guard.suite_counts} | code_entrypoints={len(guard.code_entrypoints)}", flush=True)

    print("[V5 Data] 1/5 Building Pillar A (Multi-Teacher JA Prose, Creative & Verifiable IF, 0 <think>)...", flush=True)
    ja_eps, if_eps, prose_bank = _build_pillar_a_prose_and_if(tok, raw_v5, guard, max_seq_len=args.max_seq_len)

    print("[V5 Data] 2/5 Building Pillar B (ToolACE, APIGen, LLM-jp Agentic + Grounded Sandbox Core)...", flush=True)
    tool_eps, rl_rest_prompts = _build_pillar_b_tools(tok, raw_v5, raw_v2, guard, prose_bank, max_seq_len=args.max_seq_len)

    print("[V5 Data] 3/5 Building Pillar C (Direct Code, Raw Code Completion, Concise CoT)...", flush=True)
    code_eps, comp_eps, cot_eps = _build_pillar_c_code_and_cot(tok, raw_v5, raw_v2, guard, max_seq_len=args.max_seq_len)

    print("[V5 Data] 4/5 Building Pillar D (Pretrain Replay + Multi-Format 8k NIAH + RL/Eval Math)...", flush=True)
    rng_pt = random.Random(20261599)
    mm_pt = np.memmap(ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", dtype=np.uint16, mode="r")
    pt_eps: list[dict[str, Any]] = []
    pt_span = min(1536, args.max_seq_len)
    pt_tries = 0
    while len(pt_eps) < 800 and pt_tries < 15000:
        pt_tries += 1
        off = rng_pt.randrange(0, len(mm_pt) - pt_span - 2)
        raw_span = [int(x) for x in mm_pt[off : off + pt_span].tolist()]
        if any((tid in _FORBIDDEN_GEAR_SET or tid in (EOS_TOKEN_ID, PAD_ID)) for tid in raw_span):
            continue
        dec_pt = tok.decode(raw_span, skip_special_tokens=True)
        if guard.check_text(dec_pt) is not None:
            continue
        t_arr = raw_span + [EOS_TOKEN_ID]
        m_arr = [True] * len(raw_span) + [False]
        pt_eps.append({"episode_id": f"pretrain_v5_{len(pt_eps):04d}", "domain_kind": "pretrain_ja_replay", "tokens": t_arr, "loss_mask": m_arr, "think_char_len": 0, "num_turns": 1})

    lc_inps, lc_tgts = _build_long_ctx_8k_v5(
        tok, ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", guard, num_pretrain_8k=80, num_niah_8k=160, ctx_len=8192
    )

    rl_math, eval_math_64 = v2._build_rl_and_eval_math_pools(
        tok,
        gsm8k_ja_train_pq=raw_v2 / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet",
        gsm8k_en_train_pq=raw_v2 / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        gsm8k_ja_test_pq=raw_v2 / "gsm8k_ja" / "data" / "test-00000-of-00001.parquet",
        gsm8k_en_test_pq=raw_v2 / "gsm8k" / "main" / "test-00000-of-00001.parquet",
    )
    rl_math = [r for r in rl_math if guard.check_text(r["user_prompt"]) is None]

    print("[V5 Data] 5/5 Building Surgical FTPO Pairs & Running Full 8-Suite Zero-Leak Audit...", flush=True)
    ftpo_pairs = _build_v5_surgical_ftpo_pairs(tok, guard)

    all_sft = ja_eps + if_eps + tool_eps + code_eps + comp_eps + cot_eps + pt_eps
    random.Random(20261598).shuffle(all_sft)

    gear_token_count = sum(1 for e in all_sft for tid in e["tokens"] if tid in _FORBIDDEN_GEAR_SET)
    fox_violations = 0
    audit_inputs: list[tuple[str, str]] = []
    for e in all_sft:
        toks_e = e["tokens"]
        if EOS_TOKEN_ID in toks_e[:-1] or toks_e[-1] != EOS_TOKEN_ID:
            fox_violations += 1
        if e["domain_kind"] != "pretrain_ja_replay":
            txt = tok.decode(toks_e, skip_special_tokens=False)
            audit_inputs.append((e["episode_id"], txt))

    for idx_f, fp in enumerate(ftpo_pairs):
        audit_inputs.append((f"ftpo_{idx_f}", tok.decode(fp["prompt_ids"] + fp["chosen_ids"], skip_special_tokens=False)))

    leak_report = guard.audit_items(audit_inputs, check_code_signatures=True)
    leak_report["gear_token_count"] = gear_token_count
    leak_report["fox_violations"] = fox_violations

    assert gear_token_count == 0, f"Found {gear_token_count} forbidden gear tokens!"
    assert fox_violations == 0, f"Found {fox_violations} FoX EOS violations!"
    assert leak_report["leak_count"] == 0, f"Found benchmark contamination leaks: {leak_report['sample_leaks']}!"

    torch.save(all_sft, out_dir / "tokenized_sft_v5.pt")
    torch.save(ftpo_pairs, out_dir / "ftpo_surgical_pairs_v5.pt")
    np.savez(out_dir / "long_ctx_8k_v5.npz", inps=lc_inps, tgts=lc_tgts)

    with (out_dir / "restraint_rl_prompts_v5.jsonl").open("w", encoding="utf-8") as fh:
        for lg, up, kws in rl_rest_prompts:
            fh.write(json.dumps({"lang": lg, "user_prompt": up, "keywords": kws}, ensure_ascii=False) + "\n")
    with (out_dir / "rl_math_train_v5.jsonl").open("w", encoding="utf-8") as fh:
        for r in rl_math:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out_dir / "eval_math_cot_64.jsonl").open("w", encoding="utf-8") as fh:
        for r in eval_math_64:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    dom_counts = Counter(e["domain_kind"] for e in all_sft)
    dom_sup = Counter()
    for e in all_sft:
        dom_sup[e["domain_kind"]] += sum(1 for mk in e["loss_mask"][1:] if mk)
    tot_sup = max(1, sum(dom_sup.values()))
    dom_pct = {k: round(100.0 * v / tot_sup, 2) for k, v in dom_sup.items()}

    summary = {
        "total_sft_episodes": len(all_sft),
        "max_seq_len": int(args.max_seq_len),
        "domain_counts": dict(dom_counts),
        "domain_supervised_tokens": dict(dom_sup),
        "domain_supervised_pct": dom_pct,
        "total_supervised_tokens": int(sum(dom_sup.values())),
        "surgical_ftpo_pairs": len(ftpo_pairs),
        "restraint_rl_prompts": len(rl_rest_prompts),
        "rl_math_train_count": len(rl_math),
        "eval_math_cot_64_count": len(eval_math_64),
        "long_ctx_8k_count": int(len(lc_inps)),
        **leak_report,
    }
    (out_dir / "dataset_summary_v5.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "leak_audit_v5.json").write_text(json.dumps(leak_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V5 Data] DONE -> {out_dir}\n{json.dumps(summary, indent=2, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
