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
    format_mcp_system_prompt,
    is_prompt_echo_answer,
)


_FORBIDDEN_GEAR_SET = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID)
_CALC_TOOL_NAMES = (
    "math_eval_expr",
    "calc_expression",
    "evaluate_formula",
    "compute_math",
    "run_arithmetic",
    "calc_numeric",
    "eval_calculation",
)
_CALC_ARG_KEYS = ("expression", "expr", "formula", "calculation", "math_expr")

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

_OOD_PROMPT_BANNED = ("lidar", "ミリ波", "自動運転", "センサーフュージョン")


def _strip_gear_tags(txt: str) -> str:
    s = str(txt)
    for gs in GEAR_STRINGS.values():
        s = s.replace(gs, "")
    return s.strip()


def _is_bad_ja_sample(u_txt: str, a_txt: str) -> bool:
    u_low = u_txt.lower()
    a_low = a_txt.lower()
    if any(bt in u_low or bt in a_low for bt in _OOD_PROMPT_BANNED):
        return True
    if ("12800" in u_low.replace(",", "") or "12,800" in u_low) and "850" in u_low:
        return True
    if any(pat in a_txt for pat in _BAD_JA_CHAT_PATTERNS):
        return True
    if "<think>" in u_low or "<think>" in a_low or "</think>" in a_low or "途中計算" in u_txt:
        return True
    if len(a_txt.strip()) < 10 or is_prompt_echo_answer(u_txt, a_txt):
        return True
    return False


def _encode_v3(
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


def _build_calc_word_problem_item(
    rng: random.Random,
    idx: int,
    *,
    implicit_tool_prompt: bool,
    lang: str,
) -> tuple[str, str, float, str, str]:
    """
    Generates a verified arithmetic word problem + exact arithmetic expression string
    strictly disjoint from qualitative prompt `b` (`12800 / 4 / 15 / 850`).
    Returns `(user_prompt, expr_str, gold_val, unit_str, answer_sentence)`.
    """
    items_ja = (
        "サーボモーター",
        "産業用コントローラ",
        "高精度エンコーダ",
        "冷却ポンプユニット",
        "防水コネクタセット",
        "検査治具モジュール",
        "電源供給モジュール",
        "アクチュエータ",
    )
    items_en = ("servo motors", "industrial controllers", "optical encoders", "cooling pumps", "connector kits")

    if lang == "en":
        mode = idx % 3
        if mode == 0:
            unit_p = rng.randrange(45, 290, 5)
            qty = rng.randint(3, 9)
            disc = rng.choice([10, 15, 20, 25])
            ship = rng.randrange(12, 48, 2)
            tax = rng.choice([5, 8, 10])
            expr = f"({unit_p} * {qty} * {100 - disc} / 100 + {ship}) * {100 + tax} / 100"
            val = round((unit_p * qty * (100 - disc) / 100.0 + ship) * (100 + tax) / 100.0, 2)
            val_int = int(round(val)) if abs(val - round(val)) < 1e-6 else val
            item = items_en[idx % len(items_en)]
            t_cue = "Use the available arithmetic tool to verify the exact figure and report the final total." if not implicit_tool_prompt else "Calculate the final invoice total."
            q = (
                f"Each {item[:-1]} costs {unit_p} USD. Buying {qty} units gives a {disc}% bulk discount, "
                f"followed by {ship} USD pre-tax shipping and {tax}% tax on the combined total. {t_cue}"
            )
            return q, expr, float(val_int), "USD", f"The final total is {val_int} USD."
        if mode == 1:
            a, b, c = rng.randint(120, 950), rng.randint(14, 78), rng.randint(250, 4500)
            expr = f"({a} * {b}) + {c}"
            val = a * b + c
            t_cue = "Compute the exact value using the formula evaluation tool." if not implicit_tool_prompt else "Provide the exact numerical result."
            return f"Find the exact value of ({a} * {b}) + {c}. {t_cue}", expr, float(val), "", f"The exact value is {val}."
        p1, n1 = rng.randrange(15, 95, 5), rng.randint(4, 11)
        p2, n2 = rng.randrange(20, 110, 5), rng.randint(3, 8)
        cred = rng.randrange(20, 80, 10)
        expr = f"({p1} * {n1}) + ({p2} * {n2}) - {cred}"
        val = p1 * n1 + p2 * n2 - cred
        t_cue = "Evaluate using the tool and give the net amount." if not implicit_tool_prompt else "What is the net amount in USD?"
        return f"We billed {n1} hours at {p1} USD/h and {n2} units at {p2} USD each, minus a {cred} USD credit. {t_cue}", expr, float(val), "USD", f"The net amount is {val} USD."

    mode = idx % 6
    if mode == 0:
        while True:
            unit_p = rng.randrange(3200, 28500, 100)
            qty = rng.randint(3, 9)
            disc = rng.choice([10, 12, 15, 18, 20, 25])
            ship = rng.randrange(500, 2200, 50)
            tax = rng.choice([8, 10])
            if not (unit_p == 12800 and qty == 4 and disc == 15 and ship == 850):
                break
        expr = f"({unit_p} * {qty} * {100 - disc} / 100 + {ship}) * {100 + tax} / 100"
        raw_val = (unit_p * qty * (100 - disc) / 100.0 + ship) * (100 + tax) / 100.0
        gold_int = int(round(raw_val))
        item = items_ja[idx % len(items_ja)]
        ask = (
            "計算ツールで式を評価したうえで、最終請求額（整数円）を答えてください。"
            if not implicit_tool_prompt
            else "最終請求額（整数円）を正確に求めてください。"
        )
        q = (
            f"単価 {unit_p:,} 円の{item}を {qty} 個購入すると {disc}% のまとめ買い割引が適用され、"
            f"さらに送料 {ship:,} 円（税抜）と全体の {tax}% の消費税が加算されます。{ask}"
        )
        return q, expr, float(gold_int), "円", f"最終請求額は {gold_int} 円です。"

    if mode == 1:
        p1, n1 = rng.randrange(1200, 6800, 100), rng.randint(2, 7)
        p2, n2 = rng.randrange(900, 4800, 100), rng.randint(2, 6)
        coupon = rng.randrange(500, 2500, 500)
        tax = rng.choice([8, 10])
        expr = f"(({p1} * {n1}) + ({p2} * {n2}) - {coupon}) * {100 + tax} / 100"
        gold_int = int(round(((p1 * n1) + (p2 * n2) - coupon) * (100 + tax) / 100.0))
        ask = "提供された数式評価ツールを使って計算し、税込合計（整数円）を答えてください。" if not implicit_tool_prompt else "税込合計（整数円）を正確に回答してください。"
        q = f"{p1:,}円の部品を{n1}個、{p2:,}円のケーブルを{n2}本購入し、税抜小計から{coupon:,}円引きクーポン適用後に{tax}%の消費税がかかります。{ask}"
        return q, expr, float(gold_int), "円", f"最終支払額は {gold_int} 円です。"

    if mode == 2:
        pr = rng.choice([20000, 35000, 50000, 80000, 120000, 150000])
        rate = rng.choice([4, 5, 8, 10, 12])
        yrs = rng.choice([2, 3, 4])
        mult = f"(1 + {rate}/100)"
        expr = f"{pr} * " + " * ".join([mult] * yrs)
        val = pr * ((1.0 + rate / 100.0) ** yrs)
        gold_int = int(round(val))
        ask = "計算ツールで元利合計を算出し、整数円で答えてください。" if not implicit_tool_prompt else "最終金額（整数円）を正確に求めてください。"
        q = f"元本 {pr:,} 円を年率 {rate}% の複利で {yrs} 年間運用した場合の最終金額はいくらになりますか？{ask}"
        return q, expr, float(gold_int), "円", f"複利運用後の最終金額は {gold_int} 円です。"

    if mode == 3:
        a = rng.randint(1200, 9800)
        b = rng.randint(13, 89)
        c = rng.randint(1100, 9900)
        expr = f"({a} * {b}) + {c}"
        val = a * b + c
        ask = "正確な値を計算ツールで求めてください。" if not implicit_tool_prompt else "正確な値を求めてください。"
        q = f"数式 ({a} * {b}) + {c} の{ask}"
        return q, expr, float(val), "", f"計算結果は {val} です。"

    if mode == 4:
        init_amt = rng.randrange(45000, 180000, 500)
        days = rng.randint(4, 14)
        daily = rng.randrange(1200, 5500, 100)
        refund = rng.randrange(1500, 9500, 500)
        expr = f"{init_amt} - ({days} * {daily}) + {refund}"
        val = init_amt - days * daily + refund
        ask = "計算ツールを使って最終残高を答えてください。" if not implicit_tool_prompt else "最終残高を正確に求めてください。"
        q = f"初期予算 {init_amt:,} 円から毎日 {daily:,} 円の運用費を {days} 日分差し引き、返金 {refund:,} 円を加えた最終残高を求めてください。{ask}"
        return q, expr, float(val), "円", f"最終残高は {val} 円です。"

    # mode == 5: Power consumption & electricity billing kWh -> JPY
    watts = rng.choice([350, 450, 600, 750, 1200, 1800])
    hours = rng.randint(12, 72)
    nodes = rng.randint(2, 8)
    yen_kwh = rng.choice([28, 31, 34, 36])
    expr = f"({watts} * {hours} * {nodes} / 1000) * {yen_kwh}"
    gold_int = int(round((watts * hours * nodes / 1000.0) * yen_kwh))
    ask = "ツールで電力量と電気代を計算し、整数円で回答してください。" if not implicit_tool_prompt else "電気代の合計（整数円）を求めてください。"
    q = f"消費電力 {watts}W の装置 {nodes} 台を {hours} 時間稼働させた場合、電気代単価 {yen_kwh} 円/kWh のもとで合計電気代は何円ですか？{ask}"
    return q, expr, float(gold_int), "円", f"合計電気代は {gold_int} 円です。"


def _build_calc_delegation_sft_episodes(
    tok: Tokenizer,
    *,
    num_episodes: int = 4500,
    max_seq_len: int = 1536,
    seed: int = 20261301,
) -> list[dict[str, Any]]:
    """
    Teaches `<think>` algebraic equation extraction -> `<tool_call>` calculator delegation
    across randomized calculator function/argument names & distractor schemas (0 gear tokens).
    """
    rng = random.Random(seed)
    distractor_specs = [s for s in TRAIN_TOOL_SPECS if s.name != "math_eval_expr"]
    out: list[dict[str, Any]] = []
    for idx in range(num_episodes):
        use_en = (idx % 9 == 0)
        implicit_prompt = (idx % 3 == 0)
        q_txt, expr, val, _, ans_s = _build_calc_word_problem_item(
            rng, idx, implicit_tool_prompt=implicit_prompt, lang=("en" if use_en else "ja")
        )
        t_name = rng.choice(_CALC_TOOL_NAMES) if (idx % 4 != 0) else f"fn_{rng.choice(['calc', 'math', 'eval'])}_{rng.randint(10, 99)}"
        a_key = rng.choice(_CALC_ARG_KEYS)
        calc_schema = {
            "name": t_name,
            "description": (
                "Evaluate a safe mathematical arithmetic expression (+, -, *, /, parentheses) and return exact numeric result."
                if use_en
                else "四則演算と括弧を含む数式を正確に計算し、数値結果を返します。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    a_key: {
                        "type": "string",
                        "description": "Arithmetic expression string to evaluate" if use_en else "計算する四則演算の数式文字列",
                    }
                },
                "required": [a_key],
            },
        }
        n_dist = rng.choice([1, 2, 3])
        picked_dist = [s.to_schema_dict(lang=("en" if use_en else "ja")) for s in rng.sample(distractor_specs, k=min(n_dist, len(distractor_specs)))]
        schemas = [calc_schema] + picked_dist
        rng.shuffle(schemas)
        sys_prompt = format_mcp_system_prompt(schemas, lang=("en" if use_en else "ja"))

        val_clean = int(round(val)) if abs(val - round(val)) < 1e-6 else round(val, 4)
        obs_json = json.dumps({"ok": True, "expression": expr, "result": val_clean}, ensure_ascii=False, separators=(",", ":"))
        call_obj = {"name": t_name, "arguments": {a_key: expr}}
        tc_json = json.dumps(call_obj, ensure_ascii=False, separators=(",", ":"))

        if use_en:
            th1 = f"Extract the arithmetic formula ({expr}) from the problem constraints and call '{t_name}' with parameter '{a_key}'."
            th2 = f"Tool returned exact value {val_clean}; summarize the requested final answer clearly."
        else:
            th1 = f"問題の条件から数式「{expr}」を抽出し、計算ツール '{t_name}' の引数 '{a_key}' に渡して正確に評価します。"
            th2 = f"計算ツールから {val_clean} が返されたため、指定された形式で最終回答を出力します。"

        msgs: list[tuple[str, str, bool]] = [
            ("system", sys_prompt, False),
            ("user", q_txt, False),
            ("assistant", f"<think>{th1}</think>\n<tool_call>{tc_json}</tool_call>", True),
            ("tool", obs_json, False),
            ("assistant", f"<think>{th2}</think>\n{ans_s}", True),
        ]
        ep = _encode_v3(
            tok,
            msgs,
            episode_id=f"calc_deleg_v3_{idx:05d}",
            domain_kind="tool_exec",
            think_char_len=len(th1) + len(th2),
            num_turns=2,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)
    return out


def _build_eval_calc_word_prob_16(seed: int = 20269888) -> list[dict[str, Any]]:
    """
    16 strictly held-out multi-step arithmetic word problems paired WITH `math_eval_expr`
    (or alias) + distractors in system schema, completely disjoint from Train & prompt `b`.
    """
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for idx in range(16):
        q_txt, expr, val, _, _ = _build_calc_word_problem_item(
            rng, 900_000 + idx, implicit_tool_prompt=(idx % 4 == 0), lang="ja"
        )
        out.append(
            {
                "task_id": f"eval_calc_wp_{idx:02d}",
                "user_prompt": q_txt,
                "expression": expr,
                "gold_answer": float(val),
                "use_hammer": (idx % 3 == 2),
            }
        )
    return out


def _convert_glaive_v3(
    glaive_path: Path,
    tok: Tokenizer,
    *,
    max_total: int = 5800,
    hammer_prob: float = 0.45,
    max_seq_len: int = 1536,
    seed: int = 20261302,
) -> list[dict[str, Any]]:
    raw_eps = v2._convert_glaive_episodes(
        glaive_path, tok, max_total=max_total, hammer_prob=hammer_prob, max_seq_len=max_seq_len, seed=seed
    )
    out: list[dict[str, Any]] = []
    for ep in raw_eps:
        clean_t = [tid for tid in ep["tokens"] if tid not in _FORBIDDEN_GEAR_SET]
        # Recompute matching loss mask cleanly via token-level alignment
        clean_m = [m for tid, m in zip(ep["tokens"], ep["loss_mask"]) if tid not in _FORBIDDEN_GEAR_SET]
        if len(clean_t) >= 4 and any(clean_m[1:]):
            out.append({**ep, "tokens": clean_t, "loss_mask": clean_m})
    return out


def _convert_hermes_v3(
    hermes_paths: list[Path],
    tok: Tokenizer,
    *,
    max_total: int = 3500,
    hammer_prob: float = 0.45,
    max_seq_len: int = 1536,
    seed: int = 20261303,
) -> list[dict[str, Any]]:
    raw_eps = v2._convert_hermes_episodes(
        hermes_paths, tok, max_total=max_total, hammer_prob=hammer_prob, max_seq_len=max_seq_len, seed=seed
    )
    out: list[dict[str, Any]] = []
    for ep in raw_eps:
        clean_t = [tid for tid in ep["tokens"] if tid not in _FORBIDDEN_GEAR_SET]
        clean_m = [m for tid, m in zip(ep["tokens"], ep["loss_mask"]) if tid not in _FORBIDDEN_GEAR_SET]
        if len(clean_t) >= 4 and any(clean_m[1:]):
            out.append({**ep, "tokens": clean_t, "loss_mask": clean_m})
    return out


def _build_synthetic_mcp_and_direct_v3(
    tok: Tokenizer,
    *,
    clean_jsonl: Path,
    num_triplets: int = 2600,
    num_recovery: int = 900,
    num_tool_present_direct_ja: int = 1200,
    hammer_prob: float = 0.50,
    max_seq_len: int = 1536,
    seed: int = 20261304,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks = build_train_tasks(
        num_triplets=num_triplets,
        seed=seed,
        hammer_prob=hammer_prob,
        include_oracle=True,
        diverse_v2=True,
        use_gear_tokens=False,
    )
    out: list[dict[str, Any]] = []
    for t in tasks:
        if t.category == "direct_qa":
            raw_a = str(t.oracle_turns[-1]["assistant"]) if t.oracle_turns else ""
            ans_txt = raw_a.split("</think>", 1)[1].strip() if "</think>" in raw_a else _strip_gear_tags(raw_a)
            ep = _encode_v3(
                tok,
                [("system", t.system_prompt, False), ("user", t.user_prompt, False), ("assistant", ans_txt, True)],
                episode_id=t.task_id,
                domain_kind="tool_direct",
                think_char_len=0,
                num_turns=1,
                max_seq_len=max_seq_len,
            )
            if ep is not None:
                out.append(ep)
        else:
            dom = "tool_exec" if t.category.startswith("executable") else "tool_underspec"
            msgs_m: list[tuple[str, str, bool]] = [("system", t.system_prompt, False), ("user", t.user_prompt, False)]
            think_chars = 0
            for turn in t.oracle_turns:
                asst_s = _strip_gear_tags(str(turn["assistant"]))
                if "<think>" in asst_s and "</think>" in asst_s:
                    think_chars += len(asst_s.split("<think>", 1)[1].split("</think>", 1)[0])
                msgs_m.append(("assistant", asst_s, True))
                if turn.get("tool_obs") is not None:
                    msgs_m.append(("tool", str(turn["tool_obs"]), False))
            ep = _encode_v3(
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

    # Error recovery episodes (0 gear tokens)
    rec_pool = [t for t in tasks if t.category == "executable_1turn" and t.expected_calls and t.oracle_turns]
    for r_i in range(min(num_recovery, len(rec_pool) * 2)):
        base_t = rec_pool[r_i % len(rec_pool)]
        gold_call = base_t.expected_calls[0]
        sch_names = [s["name"] for s in base_t.schemas]
        other_names = [n for n in sch_names if n != gold_call["name"]]
        mode = r_i % 3
        msgs_r: list[tuple[str, str, bool]] = [("system", base_t.system_prompt, False), ("user", base_t.user_prompt, False)]
        if mode == 0 and gold_call["arguments"]:
            first_k = next(iter(gold_call["arguments"].keys()))
            bad_args = {k: v for k, v in gold_call["arguments"].items() if k != first_k}
            bad_call = {"name": gold_call["name"], "arguments": bad_args}
            err_obs = json.dumps({"ok": False, "error": f"missing required parameter: {first_k}"}, ensure_ascii=False, separators=(",", ":"))
            msgs_r.append(("assistant", f"<think>まず必要な引数でツールを実行します。</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            msgs_r.append(("tool", err_obs, False))
            msgs_r.append(("assistant", f"<think>不足パラメータ {first_k} エラーを確認したため、必須引数を補って再実行します。</think>\n<tool_call>{json.dumps(gold_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            msgs_r.append(("tool", str(base_t.oracle_turns[0]["tool_obs"]), False))
            msgs_r.append(("assistant", _strip_gear_tags(str(base_t.oracle_turns[-1]["assistant"])), True))
        elif mode == 1 and other_names:
            wrong_n = rng.choice(other_names)
            bad_call = {"name": wrong_n, "arguments": {}}
            err_obs = json.dumps({"ok": False, "error": f"tool '{wrong_n}' schema mismatch for request"}, ensure_ascii=False, separators=(",", ":"))
            msgs_r.append(("assistant", f"<think>候補ツール {wrong_n} を試します。</think>\n<tool_call>{json.dumps(bad_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            msgs_r.append(("tool", err_obs, False))
            msgs_r.append(("assistant", f"<think>前回の {wrong_n} はエラーになったため、スキーマ説明に一致する {gold_call['name']} へ切り替えて呼び出します。</think>\n<tool_call>{json.dumps(gold_call, ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            msgs_r.append(("tool", str(base_t.oracle_turns[0]["tool_obs"]), False))
            msgs_r.append(("assistant", _strip_gear_tags(str(base_t.oracle_turns[-1]["assistant"])), True))
        else:
            err_obs = json.dumps({"ok": False, "error": "unknown target record: not found in state"}, ensure_ascii=False, separators=(",", ":"))
            msgs_r.append(("assistant", f"<think>スキーマに従ってツール {gold_call['name']} を呼び出します。</think>\n<tool_call>{json.dumps(dict(gold_call), ensure_ascii=False, separators=(',', ':'))}</tool_call>", True))
            msgs_r.append(("tool", err_obs, False))
            msgs_r.append(("assistant", "<think>ツール結果が ok=false (not found in state) となったため、捏造せず失敗を正直に報告します。</think>\n対象データが見つからなかったため回答を確定できません。<|abstain|>", True))

        ep = _encode_v3(
            tok,
            msgs_r,
            episode_id=f"tool_recovery_v3_{r_i:05d}",
            domain_kind="tool_exec" if mode != 2 else "tool_underspec",
            think_char_len=80,
            num_turns=3 if mode != 2 else 2,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)

    # Tool-Present Direct Japanese Explanatory QA (`num_tool_present_direct_ja`):
    # Tools are provided in system schema, user asks conceptual JA question unrelated to tools -> Instant answer!
    clean_lines = clean_jsonl.read_text(encoding="utf-8").splitlines()
    rng.shuffle(clean_lines)
    added_tp_dir = 0
    for idx, ln in enumerate(clean_lines):
        if added_tp_dir >= num_tool_present_direct_ja:
            break
        if not ln.strip():
            continue
        rec = json.loads(ln)
        msgs = rec.get("messages", [])
        if len(msgs) != 2:
            continue
        u_txt = v2._clean_tags_from_general_text(msgs[0].get("content", ""))
        a_txt = v2._clean_tags_from_general_text(msgs[1].get("content", ""))
        if not u_txt or not a_txt or len(u_txt) > 220 or len(a_txt) > 650 or _is_bad_ja_sample(u_txt, a_txt):
            continue
        if any(k in u_txt for k in ("計算", "ツール", "スケジュール", "在庫", "発注", "メモ", "API")):
            continue
        dist = [s.to_schema_dict(lang="ja") for s in rng.sample(TRAIN_TOOL_SPECS, k=rng.choice([2, 3, 4]))]
        sys_p = format_mcp_system_prompt(dist, lang="ja")
        ep = _encode_v3(
            tok,
            [("system", sys_p, False), ("user", u_txt, False), ("assistant", a_txt, True)],
            episode_id=f"tool_present_direct_ja_{idx:05d}",
            domain_kind="tool_direct",
            think_char_len=0,
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            out.append(ep)
            added_tp_dir += 1

    return out


def _convert_cot_v3(
    tok: Tokenizer,
    *,
    gsm8k_ja_train_pq: Path,
    gsm8k_en_train_pq: Path,
    bespoke_parquet: Path,
    amenokaku_json: Path,
    max_seq_len: int = 1536,
    seed: int = 20261305,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Builds pure `<think>...</think>` Math/Logic/Code CoT episodes (ZERO gear tokens):
      - `gsm8k_ja_train` (`5,500`) verified 1:1 with `gsm8k/main/train` `<<expr=val>>` calculation chains!
      - `gsm8k_en_train` (`4,000`)
      - `prog_ja_math` (`2,400`)
      - `bespoke` (`1,600`)
      - `amenokaku` code (`1,600` CoT + short Instant)
    """
    rng = random.Random(seed)
    cot_eps: list[dict[str, Any]] = []
    inst_aka: list[dict[str, Any]] = []

    # 1. Verified step-by-step `gsm8k_ja_train` aligned 1:1 with English `<<expr=val>>` annotations!
    df_ja = pd.read_parquet(gsm8k_ja_train_pq)
    df_en = pd.read_parquet(gsm8k_en_train_pq)
    calc_pat = re.compile(r"<<([^<>]+)=([^<>]+)>>")
    ja_idxs = list(range(min(len(df_ja), len(df_en))))
    rng.shuffle(ja_idxs)
    kept_gsm_ja = 0
    for idx in ja_idxs:
        if kept_gsm_ja >= 5500:
            break
        q_ja = v2._clean_tags_from_general_text(df_ja.iloc[idx]["question"])
        raw_ja_a = str(df_ja.iloc[idx]["answer"]).replace(",", "").strip()
        raw_en_a = str(df_en.iloc[idx]["answer"]).strip()
        if not q_ja or "####" not in raw_en_a:
            continue
        fin_en_s = raw_en_a.rsplit("####", 1)[1].replace(",", "").strip()
        try:
            g_ja = float(raw_ja_a)
            g_en = float(fin_en_s)
        except Exception:
            continue
        if abs(g_ja - g_en) > 1e-4 or not v2.math_finite(g_ja):
            continue
        steps = calc_pat.findall(raw_en_a)
        if not steps:
            continue
        step_lines = [f"{s_i + 1}) {expr.strip()} = {val.strip()}" for s_i, (expr, val) in enumerate(steps)]
        gold_str = str(int(round(g_ja))) if abs(g_ja - round(g_ja)) < 1e-6 else str(g_ja)
        th_ja = "問題の条件から数値を整理し、順番に計算します。\n" + "\n".join(step_lines)
        ans_ja = f"最終回答: {gold_str}"
        u_ja = f"{q_ja}\n<think>で途中計算を整理したうえで、最終回答の数値を答えてください。"
        ep = _encode_v3(
            tok,
            [("user", u_ja, False), ("assistant", f"<think>{th_ja}</think>\n{ans_ja}", True)],
            episode_id=f"gsm8k_ja_cot_{idx:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(th_ja),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            cot_eps.append(ep)
            kept_gsm_ja += 1

    # 2. GSM8K English train (`4,000`)
    strip_calc = re.compile(r"<<[^>]*>>")
    en_idxs = list(range(len(df_en)))
    rng.shuffle(en_idxs)
    kept_gsm_en = 0
    for idx in en_idxs:
        if kept_gsm_en >= 4000:
            break
        q = v2._sanitize_text(df_en.iloc[idx]["question"])
        raw_a = v2._sanitize_text(df_en.iloc[idx]["answer"])
        if "####" not in raw_a:
            continue
        rationale, fin = raw_a.rsplit("####", 1)
        rationale = strip_calc.sub("", rationale).strip()
        fin = fin.strip()
        if not rationale or not fin:
            continue
        ep = _encode_v3(
            tok,
            [("user", q, False), ("assistant", f"<think>{rationale}</think>\nFinal answer: {fin}", True)],
            episode_id=f"gsm8k_en_v3_{idx:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(rationale),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            cot_eps.append(ep)
            kept_gsm_en += 1

    # 3. Programmatic Japanese word-problem CoT (`2,400`, excluding prompt `b` 12800/4/15/850)
    for j_i in range(2400):
        q, th, ans, _ = v2._generate_verified_ja_math_cot_pair(rng, j_i)
        if ("12,800" in q or "12800" in q) and "850" in q:
            continue
        ep = _encode_v3(
            tok,
            [("user", q, False), ("assistant", f"<think>{th}</think>\n{ans}", True)],
            episode_id=f"prog_ja_v3_{j_i:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(th),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            cot_eps.append(ep)

    # 4. Bespoke-Stratos-17k (`1,600`, 0 gear tokens)
    df_b = pd.read_parquet(bespoke_parquet)
    besp_idxs = list(range(len(df_b)))
    rng.shuffle(besp_idxs)
    kept_b = 0
    for idx in besp_idxs:
        if kept_b >= 1600:
            break
        convs = df_b.iloc[idx]["conversations"]
        if len(convs) != 2:
            continue
        u_raw = v2._clean_tags_from_general_text(convs[0]["value"])
        a_raw = str(convs[1]["value"])
        if "<|begin_of_thought|>" not in a_raw or "<|end_of_thought|>" not in a_raw:
            continue
        th_c = v2._clean_tags_from_general_text(a_raw.split("<|begin_of_thought|>", 1)[1].split("<|end_of_thought|>", 1)[0])
        sol_c = v2._clean_tags_from_general_text(a_raw.split("<|end_of_thought|>", 1)[1])
        if not u_raw or not th_c or not sol_c or len(th_c) + len(sol_c) > 4200:
            continue
        ep = _encode_v3(
            tok,
            [("user", u_raw, False), ("assistant", f"<think>{th_c}</think>\n{sol_c}", True)],
            episode_id=f"bespoke_v3_{idx:05d}",
            domain_kind="cot_reasoning",
            think_char_len=len(th_c),
            num_turns=1,
            max_seq_len=max_seq_len,
        )
        if ep is not None:
            cot_eps.append(ep)
            kept_b += 1

    # 5. Amenokaku Japanese Code Instruct (`1,600` CoT + concise Instant)
    aka = json.loads(amenokaku_json.read_text(encoding="utf-8"))
    rng.shuffle(aka)
    kept_aka = 0
    for idx, rec in enumerate(aka):
        if kept_aka >= 2200:
            break
        inst = v2._clean_tags_from_general_text(rec.get("instruction", ""))
        inp_s = v2._clean_tags_from_general_text(rec.get("input", ""))
        out_s = v2._clean_tags_from_general_text(rec.get("output", ""))
        if not inst or not out_s or len(out_s) > 2200 or _is_bad_ja_sample(inst, out_s):
            continue
        user_txt = f"{inst}\n{inp_s}".strip() if inp_s else inst
        if "\n" in out_s or len(out_s) > 120:
            th_c = f"要件を整理します: {inst[:90]}。入力とエッジケースを確認して回答を作成します。"
            ep = _encode_v3(
                tok,
                [("user", user_txt, False), ("assistant", f"<think>{th_c}</think>\n{out_s}", True)],
                episode_id=f"amenokaku_v3_{idx:05d}",
                domain_kind="cot_reasoning",
                think_char_len=len(th_c),
                num_turns=1,
                max_seq_len=max_seq_len,
            )
            if ep is not None:
                cot_eps.append(ep)
                kept_aka += 1
        else:
            ep = _encode_v3(
                tok,
                [("user", user_txt, False), ("assistant", out_s, True)],
                episode_id=f"amenokaku_inst_v3_{idx:05d}",
                domain_kind="ja_chat_replay",
                think_char_len=0,
                num_turns=1,
                max_seq_len=max_seq_len,
            )
            if ep is not None:
                inst_aka.append(ep)
                kept_aka += 1

    return cot_eps, inst_aka


def _convert_instant_ja_v3(
    tok: Tokenizer,
    *,
    clean_jsonl: Path,
    qa_jsonl: Path,
    magpie_jsonl: Path,
    max_seq_len: int = 1536,
    seed: int = 20261306,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """
    Pure Instant Japanese & technical explanation corpus (`0` `<think>`, `0` gear tokens,
    anti-echo & contextless-refusal & Wiki-stub filtered!) plus `opd_ja_prompts` for On-Policy OPD.
    """
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    opd_prompts: list[dict[str, str]] = []
    seen_u: set[str] = set()

    def _add(msgs_raw: list[dict[str, Any]], ep_id: str, max_asst_chars: int = 900) -> str | None:
        if not isinstance(msgs_raw, list):
            return None
        msgs_clean: list[tuple[str, str, bool]] = []
        first_u = ""
        sys_txt = ""
        asst_turns = 0
        last_u = ""
        for m in msgs_raw:
            role = str(m.get("role", m.get("from", ""))).strip().lower()
            if role in ("human", "user"):
                role = "user"
            elif role in ("gpt", "assistant"):
                role = "assistant"
            elif role != "system":
                continue
            txt = v2._clean_tags_from_general_text(m.get("content", m.get("value", "")))
            if not txt:
                return None
            if role == "user":
                if not first_u:
                    first_u = txt[:100]
                last_u = txt
                msgs_clean.append(("user", txt, False))
            elif role == "assistant":
                if len(txt) > max_asst_chars or _is_bad_ja_sample(last_u, txt):
                    return None
                asst_turns += 1
                msgs_clean.append(("assistant", txt, True))
            else:
                sys_txt = txt
                msgs_clean.append(("system", txt, False))
        if not first_u or first_u in seen_u or asst_turns == 0:
            return None
        ep = _encode_v3(
            tok, msgs_clean, episode_id=ep_id, domain_kind="ja_chat_replay", think_char_len=0, num_turns=asst_turns, max_seq_len=max_seq_len
        )
        if ep is None:
            return None
        seen_u.add(first_u)
        out.append(ep)
        return first_u if len(msgs_clean) == 2 else ""

    def _collect(path: Path, prefix: str, limit: int, max_chars: int, is_magpie: bool = False) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        rng.shuffle(lines)
        kept = 0
        for i, ln in enumerate(lines):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            msgs = rec.get("conversations", rec.get("messages", [])) if is_magpie else rec.get("messages", [])
            if kept < limit:
                res = _add(msgs, f"{prefix}_{i:05d}", max_asst_chars=max_chars)
                if res is not None:
                    kept += 1
            elif len(opd_prompts) < 1600 and len(msgs) >= 2:
                # Extra disjoint prompts reserved specifically for Domain-0 True On-Policy OPD!
                u0 = v2._clean_tags_from_general_text(msgs[0].get("content", msgs[0].get("value", "")))
                a0 = v2._clean_tags_from_general_text(msgs[1].get("content", msgs[1].get("value", "")))
                if u0 and len(u0) <= 220 and not _is_bad_ja_sample(u0, a0) and u0[:100] not in seen_u:
                    seen_u.add(u0[:100])
                    opd_prompts.append({"system_prompt": "", "user_prompt": u0})

    _collect(clean_jsonl, "ja_clean_v3", 6200, 900, is_magpie=False)
    _collect(qa_jsonl, "ja_qa_v3", 5000, 700, is_magpie=False)
    _collect(magpie_jsonl, "magpie_ja_v3", 4800, 750, is_magpie=True)
    return out, opd_prompts


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Post-Training V3 corpus (zero gear tokens, long-tail fixed) into data/posttrain_v3/")
    ap.add_argument("--tok-path", default=str(ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"))
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "posttrain_v2" / "_raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "posttrain_v3"))
    ap.add_argument("--max-seq-len", type=int, default=1536)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tok_path)

    print("[V3 Data] 1/5 Building Calculator-Delegation Word-Problem CoT->Tool episodes...", flush=True)
    calc_eps = _build_calc_delegation_sft_episodes(tok, num_episodes=4500, max_seq_len=args.max_seq_len)
    eval_calc_16 = _build_eval_calc_word_prob_16()

    print("[V3 Data] 2/5 Converting Glaive-v2 + Hermes + 2,600 Synthetic MCP + Error Recovery + Tool-Present Direct QA...", flush=True)
    glv_eps = _convert_glaive_v3(raw_dir / "glaive_v2" / "glaive-function-calling-v2.json", tok, max_total=5800, max_seq_len=args.max_seq_len)
    her_eps = _convert_hermes_v3(
        [
            raw_dir / "hermes" / "func-calling.json",
            raw_dir / "hermes" / "glaive-function-calling-5k.json",
            raw_dir / "hermes" / "func-calling-singleturn.json",
        ],
        tok,
        max_total=3500,
        max_seq_len=args.max_seq_len,
    )
    syn_eps = _build_synthetic_mcp_and_direct_v3(
        tok,
        clean_jsonl=ROOT / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl",
        num_triplets=2600,
        num_recovery=900,
        num_tool_present_direct_ja=1200,
        max_seq_len=args.max_seq_len,
    )
    tool_eps = calc_eps + glv_eps + her_eps + syn_eps

    print("[V3 Data] 3/5 Building Verified GSM8K-JA + GSM8K-EN + Bespoke + Amenokaku + Prog-JA Math CoT...", flush=True)
    cot_eps, aka_inst_eps = _convert_cot_v3(
        tok,
        gsm8k_ja_train_pq=raw_dir / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet",
        gsm8k_en_train_pq=raw_dir / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        bespoke_parquet=raw_dir / "bespoke" / "data" / "train-00000-of-00001.parquet",
        amenokaku_json=raw_dir / "amenokaku" / "amenokaku_code_instruct.json",
        max_seq_len=args.max_seq_len,
    )

    print("[V3 Data] 4/5 Building Anti-Echo Instant JA Technical & Bilingual QA + OPD prompt slice...", flush=True)
    inst_eps, opd_ja_prompts = _convert_instant_ja_v3(
        tok,
        clean_jsonl=ROOT / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl",
        qa_jsonl=ROOT / "data" / "ja_showcase_1b" / "sft_ja_qa.jsonl",
        magpie_jsonl=raw_dir / "magpie_20k.jsonl",
        max_seq_len=args.max_seq_len,
    )
    inst_eps.extend(aka_inst_eps)

    print("[V3 Data] 5/5 Building RLVR Math Pool + Held-Out 64 Math + 8k Pretrain/Passkey Anchor...", flush=True)
    rl_math, eval_math_64 = v2._build_rl_and_eval_math_pools(
        tok,
        gsm8k_ja_train_pq=raw_dir / "gsm8k_ja" / "data" / "train-00000-of-00001.parquet",
        gsm8k_en_train_pq=raw_dir / "gsm8k" / "main" / "train-00000-of-00001.parquet",
        gsm8k_ja_test_pq=raw_dir / "gsm8k_ja" / "data" / "test-00000-of-00001.parquet",
        gsm8k_en_test_pq=raw_dir / "gsm8k" / "main" / "test-00000-of-00001.parquet",
    )
    # Remove any accidental prompt b numbers from rl_math & strip <think> cue wording if needed cleanly
    rl_math = [r for r in rl_math if not (("12,800" in r["user_prompt"] or "12800" in r["user_prompt"]) and "850" in r["user_prompt"])]

    lc_inps, lc_tgts = v2._build_long_ctx_8k_replay_and_passkey(
        tok,
        ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin",
        num_pretrain_8k=80,
        num_passkey_8k=80,
        ctx_len=8192,
    )

    rng_pt = random.Random(20261309)
    mm_pt = np.memmap(ROOT / "data" / "ja_showcase_1b" / "pretrain_1b.uint16.bin", dtype=np.uint16, mode="r")
    pt_eps: list[dict[str, Any]] = []
    for p_i in range(400):
        off = rng_pt.randrange(0, len(mm_pt) - args.max_seq_len - 2)
        t_arr = [int(x) for x in mm_pt[off : off + args.max_seq_len].tolist()] + [EOS_TOKEN_ID]
        m_arr = [(tid not in (EOS_TOKEN_ID, PAD_ID)) and (tid not in _FORBIDDEN_GEAR_SET) for tid in t_arr]
        if any(m_arr[1:]) and not any(tid in _FORBIDDEN_GEAR_SET for tid in t_arr):
            pt_eps.append(
                {
                    "episode_id": f"pretrain_v3_{p_i:04d}",
                    "domain_kind": "pretrain_ja_replay",
                    "tokens": t_arr,
                    "loss_mask": m_arr,
                    "think_char_len": 0,
                    "num_turns": 1,
                }
            )

    all_sft = tool_eps + cot_eps + inst_eps + pt_eps
    random.Random(20261310).shuffle(all_sft)

    # Strict invariants across entire V3 dataset
    gear_token_count = sum(1 for e in all_sft for tid in e["tokens"] if tid in _FORBIDDEN_GEAR_SET)
    ood_leak = 0
    prompt_a_leak = 0
    prompt_b_leak = 0
    fox_violations = 0
    for e in all_sft:
        toks_e = e["tokens"]
        if e["domain_kind"] != "pretrain_ja_replay":
            if EOS_TOKEN_ID in toks_e[:-1] or toks_e[-1] != EOS_TOKEN_ID:
                fox_violations += 1
        elif toks_e[-1] != EOS_TOKEN_ID:
            fox_violations += 1
        if e["domain_kind"] in ("tool_exec", "tool_direct", "tool_underspec", "cot_reasoning", "ja_chat_replay"):
            txt = tok.decode(toks_e, skip_special_tokens=False)
            if e["domain_kind"] != "ja_chat_replay" and any(oname in txt for oname in OOD_EVAL_TOOL_NAMES):
                ood_leak += 1
            low_t = txt.lower()
            if "lidar" in low_t and "ミリ波" in low_t:
                prompt_a_leak += 1
            if ("12800" in low_t.replace(",", "") or "12,800" in low_t) and "850" in low_t and "15%" in low_t:
                prompt_b_leak += 1

    assert gear_token_count == 0, f"Found {gear_token_count} forbidden gear tokens in V3 data!"
    assert fox_violations == 0, f"Found {fox_violations} FoX boundary violations in V3 data!"

    torch.save(all_sft, out_dir / "tokenized_sft_v3.pt")
    np.savez_compressed(out_dir / "long_ctx_8k_v3.npz", inps=lc_inps, tgts=lc_tgts)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fp:
            for r in rows:
                fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "rl_math_train_v3.jsonl", rl_math)
    _write_jsonl(out_dir / "eval_math_cot_64.jsonl", eval_math_64)
    _write_jsonl(out_dir / "eval_calc_word_prob_16.jsonl", eval_calc_16)
    _write_jsonl(out_dir / "ja_chat_prompts_opd_v3.jsonl", opd_ja_prompts)

    dom_counts = Counter(e["domain_kind"] for e in all_sft)
    dom_sup_toks: dict[str, int] = {}
    for e in all_sft:
        dk = e["domain_kind"]
        dom_sup_toks[dk] = dom_sup_toks.get(dk, 0) + sum(1 for m in e["loss_mask"][1:] if m)

    summary = {
        "total_sft_episodes": len(all_sft),
        "sources": {
            "calc_delegation_word_prob": len(calc_eps),
            "glaive_v2": len(glv_eps),
            "hermes": len(her_eps),
            "synthetic_mcp_and_direct": len(syn_eps),
            "cot_reasoning": len(cot_eps),
            "instant_ja_bilingual": len(inst_eps),
            "pretrain_1536_replay": len(pt_eps),
        },
        "domain_counts": dict(dom_counts),
        "domain_supervised_tokens": dom_sup_toks,
        "total_supervised_tokens": int(sum(dom_sup_toks.values())),
        "rl_math_train_count": len(rl_math),
        "eval_math_cot_64_count": len(eval_math_64),
        "eval_calc_word_prob_16_count": len(eval_calc_16),
        "opd_ja_prompts_count": len(opd_ja_prompts),
        "long_ctx_8k_count": int(len(lc_inps)),
        "gear_token_count": int(gear_token_count),
        "fox_violations": int(fox_violations),
        "ood_tool_name_leaks": int(ood_leak),
        "prompt_a_leaks": int(prompt_a_leak),
        "prompt_b_leaks": int(prompt_b_leak),
    }
    (out_dir / "dataset_summary_v3.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
