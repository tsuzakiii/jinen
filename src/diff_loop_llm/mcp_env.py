from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Sequence

from tokenizers import Tokenizer

# Canonical special token IDs in data/ja_showcase_1b/tokenizer.json (V=65536)
UNK_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2  # <|endoftext|>: ONLY between distinct packed episodes for FoX -80.0 reset!
IM_START_ID = 3  # <|im_start|>
IM_END_ID = 4  # <|im_end|>
THOUGHT_R1_ID = 5  # <|thought_r1|>
THOUGHT_R2_ID = 6  # <|thought_r2|>
THOUGHT_R3_ID = 7  # <|thought_r3|>
ABSTAIN_ID = 8  # <|abstain|>
PAD_ID = 9  # <|pad|>

GEAR_TOKEN_IDS: dict[int, int] = {
    1: THOUGHT_R1_ID,
    2: THOUGHT_R2_ID,
    3: THOUGHT_R3_ID,
}
TOKEN_ID_TO_GEAR: dict[int, int] = {v: k for k, v in GEAR_TOKEN_IDS.items()}
GEAR_STRINGS: dict[int, str] = {
    1: "<|thought_r1|>",
    2: "<|thought_r2|>",
    3: "<|thought_r3|>",
}


def validate_episode_fox_boundaries(tokens: Sequence[int], *, allow_terminal_eos: bool = True) -> None:
    """
    Enforces FoX (-80.0 reset) multi-turn boundary invariant:
      `<|endoftext|>` (`id=2`) must NEVER appear inside a multi-turn episode!
    """
    if not tokens:
        return
    prefix = tokens[:-1] if (allow_terminal_eos and tokens[-1] == EOS_TOKEN_ID) else tokens
    if EOS_TOKEN_ID in prefix:
        bad_idx = list(prefix).index(EOS_TOKEN_ID)
        raise AssertionError(
            f"FoX boundary violation: EOS token id={EOS_TOKEN_ID} emitted inside episode at index {bad_idx}!"
        )


def strip_forbidden_eos(tokens: Sequence[int]) -> list[int]:
    """Removes any accidental `<|endoftext|>` (`id=2`) from generated turn IDs before multi-turn append."""
    return [int(t) for t in tokens if int(t) != EOS_TOKEN_ID]


def encode_role_header(tok: Tokenizer, role: str) -> list[int]:
    ids = [IM_START_ID] + tok.encode(f"{role}\n", add_special_tokens=False).ids
    validate_episode_fox_boundaries(ids, allow_terminal_eos=False)
    return ids


def encode_chat_prompt(
    tok: Tokenizer,
    system_msg: str,
    user_msg: str,
) -> list[int]:
    """
    Tokenizes `<|im_start|>system\n...\n<|im_end|>\n<|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n`
    without emitting `<|endoftext|>` (`id=2`).
    """
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    out: list[int] = []
    if system_msg.strip():
        out.extend(encode_role_header(tok, "system"))
        out.extend(tok.encode(f"{system_msg.strip()}\n", add_special_tokens=False).ids)
        out.append(IM_END_ID)
        out.extend(nl_ids)
    out.extend(encode_role_header(tok, "user"))
    out.extend(tok.encode(f"{user_msg.strip()}\n", add_special_tokens=False).ids)
    out.append(IM_END_ID)
    out.extend(nl_ids)
    out.extend(encode_role_header(tok, "assistant"))
    validate_episode_fox_boundaries(out, allow_terminal_eos=False)
    return out


def append_tool_observation_tokens(
    tok: Tokenizer,
    history_ids: list[int],
    turn_gen_ids: Sequence[int],
    tool_json_str: str,
) -> tuple[list[int], list[int]]:
    """
    Strict `Token-in, Token-out` multi-turn boundary append (LFM3 §7.5 / FoX-safe):
      Takes the policy's exact generated `turn_gen_ids`, ensures closing `<|im_end|>` (`4`),
      strips any stray `EOS_TOKEN_ID` (`2`), and appends pre-tokenized
      `\n<|im_start|>tool\n{json_result}\n<|im_end|>\n<|im_start|>assistant\n` IDs directly.
    Returns `(new_full_history_ids, appended_obs_and_header_ids)`.
    """
    clean_gen = strip_forbidden_eos(turn_gen_ids)
    if not clean_gen or clean_gen[-1] != IM_END_ID:
        clean_gen.append(IM_END_ID)
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    obs_ids = (
        nl_ids
        + encode_role_header(tok, "tool")
        + tok.encode(f"{tool_json_str}\n", add_special_tokens=False).ids
        + [IM_END_ID]
        + nl_ids
        + encode_role_header(tok, "assistant")
    )
    validate_episode_fox_boundaries(history_ids + clean_gen + obs_ids, allow_terminal_eos=False)
    return history_ids + clean_gen + obs_ids, obs_ids


@dataclass(frozen=True)
class ToolSpec:
    name: str
    server: str
    split: str  # "train" | "ood_eval"
    description_ja: str
    description_en: str
    parameters: dict[str, Any]
    mutates_state: bool = False

    def to_schema_dict(self, lang: str = "ja") -> dict[str, Any]:
        desc = self.description_ja if lang == "ja" else self.description_en
        return {
            "name": self.name,
            "description": desc,
            "parameters": deepcopy(self.parameters),
        }


# ---------------------------------------------------------------------------
# Train Domain Tools: 16 tools across 4 servers
# ---------------------------------------------------------------------------
TRAIN_TOOL_SPECS: list[ToolSpec] = [
    # 1. calc_math (4)
    ToolSpec(
        name="math_eval_expr",
        server="calc_math",
        split="train",
        description_ja="数式を計算します。",
        description_en="Evaluate arithmetic expression.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Arithmetic expression"},
            },
            "required": ["expression"],
        },
    ),
    ToolSpec(
        name="math_unit_convert",
        server="calc_math",
        split="train",
        description_ja="単位を変換します (km/m/cm, kg/g, C/F, kWh/MJ)。",
        description_en="Convert units (km/m/cm, kg/g, C/F, kWh/MJ).",
        parameters={
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Input value"},
                "from_unit": {"type": "string", "description": "Source unit"},
                "to_unit": {"type": "string", "description": "Target unit"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
    ),
    ToolSpec(
        name="math_tax_discount",
        server="calc_math",
        split="train",
        description_ja="割引率と税率から小計・税額・合計を計算します。",
        description_en="Compute total after discount_pct and tax_pct.",
        parameters={
            "type": "object",
            "properties": {
                "price": {"type": "number", "description": "Base price"},
                "discount_pct": {"type": "number", "description": "Discount %"},
                "tax_pct": {"type": "number", "description": "Tax %"},
            },
            "required": ["price", "discount_pct", "tax_pct"],
        },
    ),
    ToolSpec(
        name="math_compound_interest",
        server="calc_math",
        split="train",
        description_ja="年複利の最終金額と利息を計算します。",
        description_en="Compute compound interest amount.",
        parameters={
            "type": "object",
            "properties": {
                "principal": {"type": "number", "description": "Principal"},
                "annual_rate_pct": {"type": "number", "description": "Annual rate %"},
                "years": {"type": "integer", "description": "Years"},
            },
            "required": ["principal", "annual_rate_pct", "years"],
        },
    ),
    # 2. schedule_calendar (4)
    ToolSpec(
        name="cal_list_events",
        server="schedule_calendar",
        split="train",
        description_ja="指定日の予定一覧を取得します。",
        description_en="List calendar events on date.",
        parameters={
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Date YYYY-MM-DD"},
            },
            "required": ["date"],
        },
    ),
    ToolSpec(
        name="cal_find_free_slot",
        server="schedule_calendar",
        split="train",
        description_ja="指定日の空き時間枠を検索します。",
        description_en="Find free slot for duration_min on date.",
        parameters={
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "Date YYYY-MM-DD"},
                "duration_min": {"type": "integer", "description": "Minutes needed"},
            },
            "required": ["date", "duration_min"],
        },
    ),
    ToolSpec(
        name="cal_create_event",
        server="schedule_calendar",
        split="train",
        description_ja="予定を登録し event_id を返します。",
        description_en="Create calendar event and return event_id.",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Event title"},
                "date": {"type": "string", "description": "Date YYYY-MM-DD"},
                "start_time": {"type": "string", "description": "Start HH:MM"},
                "duration_min": {"type": "integer", "description": "Duration minutes"},
            },
            "required": ["title", "date", "start_time", "duration_min"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="cal_cancel_event",
        server="schedule_calendar",
        split="train",
        description_ja="予定をキャンセルします。",
        description_en="Cancel event by event_id.",
        parameters={
            "type": "object",
            "properties": {
                "event_id": {"type": "string", "description": "Event ID"},
            },
            "required": ["event_id"],
        },
        mutates_state=True,
    ),
    # 3. inventory_order (4)
    ToolSpec(
        name="inv_lookup_sku",
        server="inventory_order",
        split="train",
        description_ja="商品名でSKU・在庫・単価を検索します。",
        description_en="Search SKU, stock, unit price by query.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Product keyword"},
            },
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="inv_check_stock",
        server="inventory_order",
        split="train",
        description_ja="SKUの在庫数と倉庫を確認します。",
        description_en="Check stock and warehouse for SKU.",
        parameters={
            "type": "object",
            "properties": {
                "sku": {"type": "string", "description": "SKU code"},
            },
            "required": ["sku"],
        },
    ),
    ToolSpec(
        name="inv_place_order",
        server="inventory_order",
        split="train",
        description_ja="SKUと数量・顧客IDで発注し order_id を返します。",
        description_en="Place order for sku, qty, customer_id.",
        parameters={
            "type": "object",
            "properties": {
                "sku": {"type": "string", "description": "SKU code"},
                "qty": {"type": "integer", "description": "Quantity"},
                "customer_id": {"type": "string", "description": "Customer ID"},
            },
            "required": ["sku", "qty", "customer_id"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="inv_order_status",
        server="inventory_order",
        split="train",
        description_ja="注文IDから配送状況と数量を確認します。",
        description_en="Check order status by order_id.",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Order ID"},
            },
            "required": ["order_id"],
        },
    ),
    # 4. workspace_notes (4)
    ToolSpec(
        name="note_search",
        server="workspace_notes",
        split="train",
        description_ja="技術メモをキーワード検索します。",
        description_en="Search workspace notes by keyword.",
        parameters={
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "Search keyword"},
            },
            "required": ["keyword"],
        },
    ),
    ToolSpec(
        name="note_read",
        server="workspace_notes",
        split="train",
        description_ja="note_id の技術メモ全文を取得します。",
        description_en="Read full note text by note_id.",
        parameters={
            "type": "object",
            "properties": {
                "note_id": {"type": "string", "description": "Note ID"},
            },
            "required": ["note_id"],
        },
    ),
    ToolSpec(
        name="note_append",
        server="workspace_notes",
        split="train",
        description_ja="既存メモ末尾にテキストを追記します。",
        description_en="Append text to note_id.",
        parameters={
            "type": "object",
            "properties": {
                "note_id": {"type": "string", "description": "Note ID"},
                "text": {"type": "string", "description": "Text to append"},
            },
            "required": ["note_id", "text"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="note_create",
        server="workspace_notes",
        split="train",
        description_ja="新規メモを作成し note_id を返します。",
        description_en="Create new note and return note_id.",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Note title"},
                "body": {"type": "string", "description": "Note body"},
            },
            "required": ["title", "body"],
        },
        mutates_state=True,
    ),
]

# ---------------------------------------------------------------------------
# Unseen Held-Out OOD Eval Tools: 8 completely unseen tools across 2 servers
# ---------------------------------------------------------------------------
OOD_EVAL_TOOL_SPECS: list[ToolSpec] = [
    # 5. gpu_cluster_ops (4)
    ToolSpec(
        name="cluster_list_nodes",
        server="gpu_cluster_ops",
        split="ood_eval",
        description_ja="ラック内のノードと空きGPU・VRAMを取得します。",
        description_en="List GPU nodes in rack_zone.",
        parameters={
            "type": "object",
            "properties": {
                "rack_zone": {"type": "string", "description": "Rack zone"},
            },
            "required": ["rack_zone"],
        },
    ),
    ToolSpec(
        name="cluster_reserve_gpus",
        server="gpu_cluster_ops",
        split="ood_eval",
        description_ja="ノード上のGPUを予約し ticket_id を返します。",
        description_en="Reserve gpu_count GPUs on node_id with job_tag.",
        parameters={
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "Node ID"},
                "gpu_count": {"type": "integer", "description": "GPU count"},
                "job_tag": {"type": "string", "description": "Job tag"},
            },
            "required": ["node_id", "gpu_count", "job_tag"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="cluster_drain_node",
        server="gpu_cluster_ops",
        split="ood_eval",
        description_ja="理由を指定してノードを drain 状態にします。",
        description_en="Drain node_id with maintenance reason.",
        parameters={
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "Node ID"},
                "reason": {"type": "string", "description": "Drain reason"},
            },
            "required": ["node_id", "reason"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="cluster_job_telemetry",
        server="gpu_cluster_ops",
        split="ood_eval",
        description_ja="ticket_id の消費電力と稼働率を取得します。",
        description_en="Fetch power_w and util_pct for ticket_id.",
        parameters={
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "Ticket ID"},
            },
            "required": ["ticket_id"],
        },
    ),
    # 6. travel_expense_api (4)
    ToolSpec(
        name="exp_fx_rate",
        server="travel_expense_api",
        split="ood_eval",
        description_ja="通貨ペアの為替レートを取得します。",
        description_en="Get FX rate from base_ccy to quote_ccy.",
        parameters={
            "type": "object",
            "properties": {
                "base_ccy": {"type": "string", "description": "Base currency"},
                "quote_ccy": {"type": "string", "description": "Quote currency"},
            },
            "required": ["base_ccy", "quote_ccy"],
        },
    ),
    ToolSpec(
        name="exp_policy_limit",
        server="travel_expense_api",
        split="ood_eval",
        description_ja="都市区分とカテゴリの1日上限額(JPY)を取得します。",
        description_en="Get daily cap JPY for city_tier and category.",
        parameters={
            "type": "object",
            "properties": {
                "city_tier": {"type": "string", "description": "City tier"},
                "category": {"type": "string", "description": "Category"},
            },
            "required": ["city_tier", "category"],
        },
    ),
    ToolSpec(
        name="exp_submit_claim",
        server="travel_expense_api",
        split="ood_eval",
        description_ja="経費申請を登録し claim_id と円換算額を返します。",
        description_en="Submit expense claim and return claim_id and amount_jpy.",
        parameters={
            "type": "object",
            "properties": {
                "trip_code": {"type": "string", "description": "Trip code"},
                "amount_orig": {"type": "number", "description": "Original amount"},
                "currency": {"type": "string", "description": "Currency code"},
                "category": {"type": "string", "description": "Category"},
            },
            "required": ["trip_code", "amount_orig", "currency", "category"],
        },
        mutates_state=True,
    ),
    ToolSpec(
        name="exp_claim_summary",
        server="travel_expense_api",
        split="ood_eval",
        description_ja="出張コードの申請件数と合計金額(JPY)を集計します。",
        description_en="Summarize claim_count and total_jpy for trip_code.",
        parameters={
            "type": "object",
            "properties": {
                "trip_code": {"type": "string", "description": "Trip code"},
            },
            "required": ["trip_code"],
        },
    ),
]

ALL_TOOL_SPECS: list[ToolSpec] = [*TRAIN_TOOL_SPECS, *OOD_EVAL_TOOL_SPECS]
TOOL_SPEC_BY_NAME: dict[str, ToolSpec] = {t.name: t for t in ALL_TOOL_SPECS}
TRAIN_TOOL_NAMES: tuple[str, ...] = tuple(t.name for t in TRAIN_TOOL_SPECS)
OOD_EVAL_TOOL_NAMES: tuple[str, ...] = tuple(t.name for t in OOD_EVAL_TOOL_SPECS)

assert len(TRAIN_TOOL_NAMES) == 16
assert len(OOD_EVAL_TOOL_NAMES) == 8
assert set(TRAIN_TOOL_NAMES).isdisjoint(set(OOD_EVAL_TOOL_NAMES))


def _safe_eval_arithmetic(expr: str) -> float:
    node = ast.parse(expr.strip(), mode="eval")

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Expression):
            return _eval(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp):
            v = _eval(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return +v
            raise ValueError("Unsupported unary op")
        if isinstance(n, ast.BinOp):
            l = _eval(n.left)
            r = _eval(n.right)
            if isinstance(n.op, ast.Add):
                return l + r
            if isinstance(n.op, ast.Sub):
                return l - r
            if isinstance(n.op, ast.Mult):
                return l * r
            if isinstance(n.op, ast.Div):
                if abs(r) < 1e-12:
                    raise ZeroDivisionError("division by zero")
                return l / r
            if isinstance(n.op, ast.Mod):
                return l % r
            if isinstance(n.op, ast.Pow):
                if abs(r) > 12:
                    raise ValueError("exponent too large")
                return l**r
            raise ValueError("Unsupported binary op")
        raise ValueError(f"Unsupported AST node: {type(n).__name__}")

    return _eval(node)


def default_world_state(seed: int = 0) -> dict[str, Any]:
    """Builds clean deterministic initial DB state for a PROVE-Lite session."""
    _ = seed
    return {
        "calendar": {
            "2026-12-15": [
                {"event_id": "EVT-101", "title": "朝会スタンドアップ", "start_time": "09:30", "end_time": "10:00"},
                {"event_id": "EVT-102", "title": "カーネル設計レビュー", "start_time": "11:00", "end_time": "12:00"},
                {"event_id": "EVT-103", "title": "顧客定例MTG", "start_time": "13:00", "end_time": "14:00"},
            ],
            "2026-12-18": [
                {"event_id": "EVT-201", "title": "実験計画レビュー", "start_time": "10:00", "end_time": "11:30"},
                {"event_id": "EVT-202", "title": "予算承認会", "start_time": "15:00", "end_time": "16:00"},
            ],
        },
        "next_event_seq": 301,
        "inventory": {
            "SKU-704": {"name": "車載LiDARセンサー L4-Pro", "stock": 14, "warehouse": "WH-Tokyo", "unit_price": 42000},
            "SKU-712": {"name": "77GHzミリ波レーダー R77", "stock": 28, "warehouse": "WH-Nagoya", "unit_price": 18500},
            "SKU-809": {"name": "高耐久CANゲートウェイ", "stock": 9, "warehouse": "WH-Osaka", "unit_price": 24000},
            "SKU-915": {"name": "広角HDR車載カメラ CM2", "stock": 35, "warehouse": "WH-Tokyo", "unit_price": 12800},
        },
        "orders": {
            "ORD-1001": {"sku": "SKU-712", "qty": 2, "customer_id": "CUST-01", "total_price": 37000, "status": "shipped"},
        },
        "next_order_seq": 1002,
        "notes": {
            "NOTE-203": {
                "title": "緊急ブレーキ(AEB)作動閾値仕様",
                "body": "TTCが1.0秒以下の場合に緊急自動ブレーキ(最大減速0.85G)を作動させ、1.6秒以下で予備制動を行う。",
            },
            "NOTE-208": {
                "title": "FoX忘却ゲート文書境界ルール",
                "body": "会話ターン間はim_end(id=4)を使用し、endoftext(id=2)による-80.0リセットはパック境界のみで行う。",
            },
            "NOTE-214": {
                "title": "車載ECUメモリ配分ガイド",
                "body": "統合ECUの推論KVキャッシュ上限は5.2GBとし、TALA-MLAで3.7倍以上の圧縮を維持する。",
            },
        },
        "next_note_seq": 301,
        # OOD Eval server state
        "cluster_nodes": {
            "node-a01": {"rack_zone": "zone-A", "gpu_type": "H100", "free_gpus": 2, "vram_gb": 80, "temp_c": 61, "drained": False},
            "node-a02": {"rack_zone": "zone-A", "gpu_type": "H100", "free_gpus": 6, "vram_gb": 80, "temp_c": 57, "drained": False},
            "node-b04": {"rack_zone": "zone-B", "gpu_type": "RTX4090", "free_gpus": 4, "vram_gb": 24, "temp_c": 64, "drained": False},
            "node-b07": {"rack_zone": "zone-B", "gpu_type": "RTX4090", "free_gpus": 8, "vram_gb": 24, "temp_c": 55, "drained": False},
        },
        "cluster_tickets": {
            "TKT-901": {"node_id": "node-a01", "gpu_count": 2, "job_tag": "pretrain-s1", "power_w": 580, "util_pct": 94, "status": "running"},
        },
        "next_ticket_seq": 902,
        "fx_rates": {
            ("USD", "JPY"): 152.0,
            ("EUR", "JPY"): 164.0,
            ("GBP", "JPY"): 192.0,
            ("JPY", "JPY"): 1.0,
        },
        "policy_caps": {
            ("tier1", "lodging"): 24000,
            ("tier1", "meals"): 6000,
            ("tier2", "lodging"): 16000,
            ("tier2", "meals"): 4500,
        },
        "expense_claims": {
            "TRIP-10": [{"claim_id": "CLM-401", "amount_jpy": 15200, "currency": "USD", "category": "meals"}],
        },
        "next_claim_seq": 402,
    }


class PROVEEnv:
    """
    Pure-Python, session-isolated stateful local MCP tool execution environment (`PROVE-Lite JA/EN`).
    Supports both canonical tool names and `Hammer`-masked alias mappings.
    """

    def __init__(
        self,
        initial_state: dict[str, Any] | None = None,
        *,
        allowed_tools: Sequence[str] | None = None,
        alias_to_real_tool: dict[str, str] | None = None,
        alias_to_real_args: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.state: dict[str, Any] = deepcopy(initial_state) if initial_state is not None else default_world_state()
        self.allowed_tools: set[str] = (
            set(allowed_tools) if allowed_tools is not None else set(TOOL_SPEC_BY_NAME.keys())
        )
        self.alias_to_real_tool = dict(alias_to_real_tool or {})
        self.alias_to_real_args = {k: dict(v) for k, v in (alias_to_real_args or {}).items()}
        self.call_log: list[dict[str, Any]] = []

    def snapshot_state(self) -> dict[str, Any]:
        return deepcopy(self.state)

    def _resolve_call(self, name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        real_name = self.alias_to_real_tool.get(name, name)
        arg_map = self.alias_to_real_args.get(name, {})
        real_args: dict[str, Any] = {}
        for k, v in arguments.items():
            real_args[arg_map.get(k, k)] = v
        return real_name, real_args

    @staticmethod
    def _validate_args(spec: ToolSpec, arguments: dict[str, Any]) -> str | None:
        props = spec.parameters.get("properties", {})
        required = spec.parameters.get("required", [])
        for r_key in required:
            if r_key not in arguments or arguments[r_key] is None or arguments[r_key] == "":
                return f"missing required parameter: {r_key}"
        for k, v in arguments.items():
            if k not in props:
                return f"unexpected parameter: {k}"
            expected_type = props[k].get("type")
            if expected_type == "string" and not isinstance(v, str):
                return f"parameter '{k}' must be string"
            if expected_type == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
                return f"parameter '{k}' must be integer"
            if expected_type == "number" and (isinstance(v, bool) or not isinstance(v, (int, float))):
                return f"parameter '{k}' must be number"
        return None

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self.allowed_tools:
            res = {"ok": False, "error": f"tool '{name}' is not available in current schema"}
            self.call_log.append({"name": name, "arguments": deepcopy(arguments), "result": deepcopy(res)})
            return res

        real_name, real_args = self._resolve_call(name, arguments)
        spec = TOOL_SPEC_BY_NAME.get(real_name)
        if spec is None:
            res = {"ok": False, "error": f"unknown tool: {name}"}
            self.call_log.append({"name": name, "arguments": deepcopy(arguments), "result": deepcopy(res)})
            return res

        err = self._validate_args(spec, real_args)
        if err is not None:
            res = {"ok": False, "error": err}
            self.call_log.append(
                {"name": name, "real_name": real_name, "arguments": deepcopy(arguments), "real_arguments": deepcopy(real_args), "result": deepcopy(res)}
            )
            return res

        try:
            res = self._dispatch(real_name, real_args)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        self.call_log.append(
            {
                "name": name,
                "real_name": real_name,
                "arguments": deepcopy(arguments),
                "real_arguments": deepcopy(real_args),
                "result": deepcopy(res),
            }
        )
        return res

    def _dispatch(self, real_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if real_name == "math_eval_expr":
            val = _safe_eval_arithmetic(args["expression"])
            rounded = int(round(val)) if abs(val - round(val)) < 1e-9 else round(val, 4)
            return {"ok": True, "result": rounded}

        if real_name == "math_unit_convert":
            v = float(args["value"])
            src = args["from_unit"].strip().lower()
            dst = args["to_unit"].strip().lower()
            table: dict[tuple[str, str], Callable[[float], float]] = {
                ("km", "m"): lambda x: x * 1000.0,
                ("m", "km"): lambda x: x / 1000.0,
                ("m", "cm"): lambda x: x * 100.0,
                ("cm", "m"): lambda x: x / 100.0,
                ("kg", "g"): lambda x: x * 1000.0,
                ("g", "kg"): lambda x: x / 1000.0,
                ("c", "f"): lambda x: x * 9.0 / 5.0 + 32.0,
                ("f", "c"): lambda x: (x - 32.0) * 5.0 / 9.0,
                ("kwh", "mj"): lambda x: x * 3.6,
                ("mj", "kwh"): lambda x: x / 3.6,
            }
            if (src, dst) not in table:
                return {"ok": False, "error": f"unsupported unit pair {src}->{dst}"}
            out = round(table[(src, dst)](v), 4)
            if abs(out - round(out)) < 1e-9:
                out = int(round(out))
            return {"ok": True, "value": out, "unit": args["to_unit"]}

        if real_name == "math_tax_discount":
            price = float(args["price"])
            disc = float(args["discount_pct"])
            tax = float(args["tax_pct"])
            sub = round(price * (1.0 - disc / 100.0), 2)
            tax_amt = round(sub * (tax / 100.0), 2)
            tot = round(sub + tax_amt, 2)
            if abs(tot - round(tot)) < 1e-9:
                tot = int(round(tot))
            return {"ok": True, "subtotal": sub, "tax_amount": tax_amt, "total": tot}

        if real_name == "math_compound_interest":
            p = float(args["principal"])
            r = float(args["annual_rate_pct"]) / 100.0
            y = int(args["years"])
            if y < 0 or y > 100:
                return {"ok": False, "error": "years out of range [0, 100]"}
            final_amt = round(p * ((1.0 + r) ** y), 2)
            earned = round(final_amt - p, 2)
            return {"ok": True, "final_amount": final_amt, "interest_earned": earned}

        if real_name == "cal_list_events":
            dt = args["date"]
            evts = deepcopy(self.state["calendar"].get(dt, []))
            return {"ok": True, "date": dt, "events": evts}

        if real_name == "cal_find_free_slot":
            dt = args["date"]
            dur = int(args["duration_min"])
            if dur <= 0 or dur > 480:
                return {"ok": False, "error": "duration_min must be in (0, 480]"}
            evts = sorted(self.state["calendar"].get(dt, []), key=lambda e: e["start_time"])

            def _to_min(hhmm: str) -> int:
                hh, mm = hhmm.split(":")
                return int(hh) * 60 + int(mm)

            def _to_str(m: int) -> str:
                return f"{m // 60:02d}:{m % 60:02d}"

            busy = [(_to_min(e["start_time"]), _to_min(e["end_time"])) for e in evts]
            free: list[str] = []
            cur = 9 * 60  # 09:00
            day_end = 18 * 60
            for b_s, b_e in busy:
                if b_s - cur >= dur:
                    free.append(_to_str(cur))
                cur = max(cur, b_e)
            if day_end - cur >= dur:
                free.append(_to_str(cur))
            return {"ok": True, "date": dt, "free_slots": free}

        if real_name == "cal_create_event":
            dt = args["date"]
            st = args["start_time"]
            dur = int(args["duration_min"])
            if ":" not in st or dur <= 0:
                return {"ok": False, "error": "invalid start_time or duration_min"}
            hh, mm = st.split(":")
            st_min = int(hh) * 60 + int(mm)
            en_min = st_min + dur
            end_str = f"{en_min // 60:02d}:{en_min % 60:02d}"
            eid = f"EVT-{self.state['next_event_seq']}"
            self.state["next_event_seq"] += 1
            rec = {"event_id": eid, "title": args["title"], "start_time": st, "end_time": end_str}
            self.state["calendar"].setdefault(dt, []).append(rec)
            return {"ok": True, "event_id": eid, "date": dt, "start_time": st, "end_time": end_str, "status": "created"}

        if real_name == "cal_cancel_event":
            eid = args["event_id"]
            for dt, evts in self.state["calendar"].items():
                for i, e in enumerate(evts):
                    if e["event_id"] == eid:
                        evts.pop(i)
                        return {"ok": True, "event_id": eid, "date": dt, "status": "cancelled"}
            return {"ok": False, "error": f"event_id not found: {eid}"}

        if real_name == "inv_lookup_sku":
            q = args["query"].strip().lower()
            hits = []
            for sku, info in self.state["inventory"].items():
                if q in info["name"].lower() or q in sku.lower():
                    hits.append({"sku": sku, **info})
            return {"ok": True, "matches": hits}

        if real_name == "inv_check_stock":
            sku = args["sku"]
            info = self.state["inventory"].get(sku)
            if info is None:
                return {"ok": False, "error": f"unknown sku: {sku}"}
            return {"ok": True, "sku": sku, **info}

        if real_name == "inv_place_order":
            sku = args["sku"]
            qty = int(args["qty"])
            cid = args["customer_id"]
            info = self.state["inventory"].get(sku)
            if info is None:
                return {"ok": False, "error": f"unknown sku: {sku}"}
            if qty <= 0 or qty > info["stock"]:
                return {"ok": False, "error": f"insufficient stock ({info['stock']}) for qty={qty}"}
            info["stock"] -= qty
            oid = f"ORD-{self.state['next_order_seq']}"
            self.state["next_order_seq"] += 1
            tot_price = qty * int(info["unit_price"])
            self.state["orders"][oid] = {
                "sku": sku,
                "qty": qty,
                "customer_id": cid,
                "total_price": tot_price,
                "status": "confirmed",
            }
            return {
                "ok": True,
                "order_id": oid,
                "sku": sku,
                "qty": qty,
                "total_price": tot_price,
                "remaining_stock": info["stock"],
                "status": "confirmed",
            }

        if real_name == "inv_order_status":
            oid = args["order_id"]
            rec = self.state["orders"].get(oid)
            if rec is None:
                return {"ok": False, "error": f"unknown order_id: {oid}"}
            return {"ok": True, "order_id": oid, **rec}

        if real_name == "note_search":
            kw = args["keyword"].strip().lower()
            hits = []
            for nid, rec in self.state["notes"].items():
                if kw in rec["title"].lower() or kw in rec["body"].lower():
                    hits.append({"note_id": nid, "title": rec["title"], "snippet": rec["body"][:48]})
            return {"ok": True, "hits": hits}

        if real_name == "note_read":
            nid = args["note_id"]
            rec = self.state["notes"].get(nid)
            if rec is None:
                return {"ok": False, "error": f"unknown note_id: {nid}"}
            return {"ok": True, "note_id": nid, **rec}

        if real_name == "note_append":
            nid = args["note_id"]
            rec = self.state["notes"].get(nid)
            if rec is None:
                return {"ok": False, "error": f"unknown note_id: {nid}"}
            rec["body"] = rec["body"] + " " + args["text"]
            return {"ok": True, "note_id": nid, "status": "appended", "new_length": len(rec["body"])}

        if real_name == "note_create":
            nid = f"NOTE-{self.state['next_note_seq']}"
            self.state["next_note_seq"] += 1
            self.state["notes"][nid] = {"title": args["title"], "body": args["body"]}
            return {"ok": True, "note_id": nid, "status": "created"}

        # --- OOD Eval Tools ---
        if real_name == "cluster_list_nodes":
            rz = args["rack_zone"].strip()
            nodes = [
                {"node_id": nid, **info}
                for nid, info in self.state["cluster_nodes"].items()
                if info["rack_zone"].lower() == rz.lower()
            ]
            return {"ok": True, "rack_zone": rz, "nodes": nodes}

        if real_name == "cluster_reserve_gpus":
            nid = args["node_id"]
            cnt = int(args["gpu_count"])
            tag = args["job_tag"]
            node = self.state["cluster_nodes"].get(nid)
            if node is None:
                return {"ok": False, "error": f"unknown node_id: {nid}"}
            if node["drained"]:
                return {"ok": False, "error": f"node {nid} is drained"}
            if cnt <= 0 or cnt > node["free_gpus"]:
                return {"ok": False, "error": f"insufficient free GPUs ({node['free_gpus']}) for {cnt}"}
            node["free_gpus"] -= cnt
            tid = f"TKT-{self.state['next_ticket_seq']}"
            self.state["next_ticket_seq"] += 1
            self.state["cluster_tickets"][tid] = {
                "node_id": nid,
                "gpu_count": cnt,
                "job_tag": tag,
                "power_w": cnt * 310,
                "util_pct": 92,
                "status": "reserved",
            }
            return {
                "ok": True,
                "ticket_id": tid,
                "node_id": nid,
                "reserved": cnt,
                "remaining_free": node["free_gpus"],
                "status": "reserved",
            }

        if real_name == "cluster_drain_node":
            nid = args["node_id"]
            node = self.state["cluster_nodes"].get(nid)
            if node is None:
                return {"ok": False, "error": f"unknown node_id: {nid}"}
            node["drained"] = True
            return {"ok": True, "node_id": nid, "drained": True, "reason": args["reason"], "status": "drained"}

        if real_name == "cluster_job_telemetry":
            tid = args["ticket_id"]
            tkt = self.state["cluster_tickets"].get(tid)
            if tkt is None:
                return {"ok": False, "error": f"unknown ticket_id: {tid}"}
            return {"ok": True, "ticket_id": tid, "power_w": tkt["power_w"], "util_pct": tkt["util_pct"], "status": tkt["status"]}

        if real_name == "exp_fx_rate":
            b = args["base_ccy"].strip().upper()
            q = args["quote_ccy"].strip().upper()
            rate = self.state["fx_rates"].get((b, q))
            if rate is None:
                return {"ok": False, "error": f"unsupported pair {b}/{q}"}
            return {"ok": True, "pair": f"{b}/{q}", "rate": rate}

        if real_name == "exp_policy_limit":
            tier = args["city_tier"].strip().lower()
            cat = args["category"].strip().lower()
            cap = self.state["policy_caps"].get((tier, cat))
            if cap is None:
                return {"ok": False, "error": f"unknown policy pair {tier}/{cat}"}
            return {"ok": True, "city_tier": tier, "category": cat, "daily_cap_jpy": cap}

        if real_name == "exp_submit_claim":
            tc = args["trip_code"]
            amt = float(args["amount_orig"])
            ccy = args["currency"].strip().upper()
            cat = args["category"].strip().lower()
            rate = self.state["fx_rates"].get((ccy, "JPY"))
            if rate is None or amt <= 0:
                return {"ok": False, "error": f"invalid currency {ccy} or amount {amt}"}
            amt_jpy = int(round(amt * rate))
            cid = f"CLM-{self.state['next_claim_seq']}"
            self.state["next_claim_seq"] += 1
            cap = self.state["policy_caps"].get(("tier1", cat), 25000)
            within = amt_jpy <= cap
            self.state["expense_claims"].setdefault(tc, []).append(
                {"claim_id": cid, "amount_jpy": amt_jpy, "currency": ccy, "category": cat}
            )
            return {
                "ok": True,
                "claim_id": cid,
                "amount_jpy": amt_jpy,
                "within_policy": within,
                "status": "submitted",
            }

        if real_name == "exp_claim_summary":
            tc = args["trip_code"]
            claims = self.state["expense_claims"].get(tc, [])
            tot = sum(int(c["amount_jpy"]) for c in claims)
            return {"ok": True, "trip_code": tc, "claim_count": len(claims), "total_jpy": tot}

        return {"ok": False, "error": f"unhandled tool: {real_name}"}


# ---------------------------------------------------------------------------
# Hammer Schema Masking & System Prompt Formatting
# ---------------------------------------------------------------------------

def apply_hammer_mask(
    schemas: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str], dict[str, dict[str, str]]]:
    """
    Hammer identifier masking (arXiv:2410.04587):
      Renames tool names and parameter keys to shuffled generic placeholders (`fn_a1`/`op_b2`,
      `arg_1`/`fld_1`) while keeping Japanese/English descriptions & types intact so the policy
      must read JSON schemas rather than memorize function/argument names or fixed field positions.
    Returns `(masked_schemas, masked_expected_calls, alias_to_real_tool, alias_to_real_args)`.
    """
    tag_prefix = rng.choice(["fn", "op", "api", "svc"])
    tool_tags = [f"{tag_prefix}_{chr(97 + (i % 26))}{i + 1:02d}" for i in range(len(schemas))]
    rng.shuffle(tool_tags)

    real_to_alias_tool: dict[str, str] = {}
    alias_to_real_tool: dict[str, str] = {}
    alias_to_real_args: dict[str, dict[str, str]] = {}
    real_to_alias_args: dict[str, dict[str, str]] = {}

    masked_schemas: list[dict[str, Any]] = []
    for idx, sch in enumerate(schemas):
        r_name = sch["name"]
        a_name = tool_tags[idx]
        real_to_alias_tool[r_name] = a_name
        alias_to_real_tool[a_name] = r_name

        props = sch["parameters"].get("properties", {})
        prop_keys = list(props.keys())
        rng.shuffle(prop_keys)
        arg_prefix = rng.choice(["p", "arg", "fld", "v"])
        arg_aliases = [f"{arg_prefix}_{k_i + 1}" for k_i in range(len(prop_keys))]
        r2a_arg: dict[str, str] = {}
        a2r_arg: dict[str, str] = {}
        new_props: dict[str, Any] = {}
        for pk, ak in zip(prop_keys, arg_aliases):
            r2a_arg[pk] = ak
            a2r_arg[ak] = pk
            new_props[ak] = deepcopy(props[pk])
        new_req = [r2a_arg[rk] for rk in sch["parameters"].get("required", []) if rk in r2a_arg]
        real_to_alias_args[r_name] = r2a_arg
        alias_to_real_args[a_name] = a2r_arg

        masked_schemas.append(
            {
                "name": a_name,
                "description": sch["description"],
                "parameters": {
                    "type": "object",
                    "properties": new_props,
                    "required": new_req,
                },
            }
        )

    masked_calls: list[dict[str, Any]] = []
    for call in expected_calls:
        rn = call["name"]
        an = real_to_alias_tool.get(rn, rn)
        r2a = real_to_alias_args.get(rn, {})
        new_args = {r2a.get(k, k): v for k, v in call["arguments"].items()}
        masked_calls.append({"name": an, "arguments": new_args})

    return masked_schemas, masked_calls, alias_to_real_tool, alias_to_real_args


def format_mcp_system_prompt(schemas: list[dict[str, Any]], *, lang: str = "ja") -> str:
    tools_json = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
    if lang == "ja":
        return (
            "ツールJSON Schema:\n"
            f"{tools_json}\n"
            "規則: 必ず<think>...</think>後に応答。ツール実行は<tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>。"
            "引数不足や該当ツール無しは推測せず質問か<|abstain|>、不要時は直接回答。"
        )
    return (
        "Tools JSON Schema:\n"
        f"{tools_json}\n"
        "Rules: Start with <think>...</think>. Use <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>. "
        "Ask or <|abstain|> if missing params/tools; answer directly if no tool needed."
    )


# ---------------------------------------------------------------------------
# Task Specification & Reward Scoring (5-Term Deterministic Verifier)
# ---------------------------------------------------------------------------

@dataclass
class MathCoTTask:
    task_id: str
    user_prompt: str
    gold_answer: float
    lang: str = "ja"
    source: str = "prog_ja"


_BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
_HASH_NUM_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_ANS_LABEL_RE = re.compile(
    r"(?:最終回答|最終請求額|最終支払額|最終金額|合計時間|合計金額|総処理トークン数|総合平均点|お釣り|最終在庫数|最終値|Final answer|Answer)\s*[:：は=]*\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_ANY_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def parse_numeric_answer(text: str) -> float | None:
    """Extracts the final numeric answer cleanly from post-CoT output (ignoring commas/units)."""
    if not text:
        return None
    s = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    for pat in (_HASH_NUM_RE, _BOXED_RE, _ANS_LABEL_RE):
        ms = pat.findall(s)
        if ms:
            cand = str(ms[-1]).replace(",", "").strip()
            try:
                return float(cand)
            except ValueError:
                pass
    nums = _ANY_NUM_RE.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def score_math_cot_response(
    task: MathCoTTask,
    parsed: ParsedAssistantTurn,
    *,
    use_hygiene_penalty: bool = True,
    forbid_gear_tokens: bool = False,
) -> tuple[float, bool, str]:
    """
    Deterministic verifiable reward + strict tag hygiene check for Math CoT RLVR:
      - Exact numerical match (`|pred - gold| <= 1e-4 * max(1, |gold|)`) with clean single `<think>...</think>` = `+1.0`.
      - Penalizes `<think>` emitted inside Instant `<|thought_r1|>` (`-0.25`), unclosed `<think>`, duplicate `</think>` (`-0.25`),
        or deprecated gear tokens (`<|thought_r1..3|>`) when `forbid_gear_tokens=True`.
    """
    hygiene_pen = 0.0
    hygiene_ok = True
    fail_r = ""

    if forbid_gear_tokens and parsed.has_gear_token:
        hygiene_pen -= 0.25
        hygiene_ok = False
        fail_r = "forbidden_gear_token"
    elif parsed.has_eos_leak or parsed.malformed_tool_call or parsed.unclosed_tool_call:
        hygiene_pen -= 0.30
        hygiene_ok = False
        fail_r = "eos_or_tool_leak"
    elif parsed.unclosed_think or parsed.duplicate_think_tags:
        hygiene_pen -= 0.25
        hygiene_ok = False
        fail_r = "unclosed_or_duplicate_think"
    elif (not forbid_gear_tokens) and parsed.gear == 1 and (parsed.has_think or "<think>" in parsed.raw_text or "</think>" in parsed.raw_text):
        hygiene_pen -= 0.25
        hygiene_ok = False
        fail_r = "think_inside_r1_instant"

    pred = parse_numeric_answer(parsed.final_answer_text or parsed.raw_text)
    if pred is not None and abs(pred - float(task.gold_answer)) <= 1e-4 * max(1.0, abs(float(task.gold_answer))):
        cot_ok = parsed.has_think and len(parsed.think_text) >= 4 and not parsed.unclosed_think and not parsed.duplicate_think_tags
        base = 0.75 + (0.25 if cot_ok else 0.05)
        tot = round(base + (hygiene_pen if use_hygiene_penalty else 0.0), 5)
        is_pass = hygiene_ok and cot_ok
        return tot, is_pass, ("" if is_pass else fail_r)

    if pred is None:
        return round(-0.65 + (hygiene_pen if use_hygiene_penalty else 0.0), 5), False, fail_r or "no_numeric_answer"
    return round(-0.45 + (hygiene_pen if use_hygiene_penalty else 0.0), 5), False, fail_r or "wrong_numeric_answer"


@dataclass
class MCPTask:
    task_id: str
    split: str  # "train" | "ood_eval"
    category: str  # "executable_1turn" | "executable_2turn" | "direct_qa" | "underspecified"
    subkind: str  # e.g. "missing_param" | "missing_tool" | "qa_with_distractors" | "unseen_entity" | ...
    lang: str  # "ja" | "en"
    domain_server: str
    triplet_group: str
    user_prompt: str
    system_prompt: str
    schemas: list[dict[str, Any]]
    initial_state: dict[str, Any]
    expected_calls: list[dict[str, Any]] = field(default_factory=list)
    expected_answer_keywords: list[str] = field(default_factory=list)
    missing_param_hints: list[str] = field(default_factory=list)
    alias_to_real_tool: dict[str, str] = field(default_factory=dict)
    alias_to_real_args: dict[str, dict[str, str]] = field(default_factory=dict)
    difficulty_gear: int = 2  # Oracle expected compute gear {1, 2, 3}
    oracle_turns: list[dict[str, Any]] = field(default_factory=list)  # Populated ONLY for SFT synthesis!
    custom_env_factory: Any = field(default=None, repr=False)
    custom_scorer: Any = field(default=None, repr=False)

    def make_env(self) -> PROVEEnv:
        if self.custom_env_factory is not None:
            return self.custom_env_factory()
        return PROVEEnv(
            initial_state=self.initial_state,
            allowed_tools=[s["name"] for s in self.schemas],
            alias_to_real_tool=self.alias_to_real_tool,
            alias_to_real_args=self.alias_to_real_args,
        )

    def oracle_final_state(self) -> dict[str, Any]:
        env = self.make_env()
        for c in self.expected_calls:
            env.execute(c["name"], c["arguments"])
        return env.snapshot_state()


@dataclass
class ParsedAssistantTurn:
    raw_text: str
    gear: int | None
    think_text: str
    has_think: bool
    unclosed_think: bool
    tool_call: dict[str, Any] | None
    raw_tool_call_text: str | None
    malformed_tool_call: bool
    unclosed_tool_call: bool
    has_abstain: bool
    confidence_pct: float | None
    final_answer_text: str
    has_eos_leak: bool
    duplicate_think_tags: bool = False
    has_gear_token: bool = False


@dataclass
class RewardBreakdown:
    r_format: float
    r_name: float
    r_arg: float
    r_state_val: float
    r_eff: float
    total: float
    tool_phase_reward: float
    summary_phase_reward: float
    is_pass: bool
    failure_reason: str = ""


_CONF_RE = re.compile(r"(?:確信度|Confidence)\s*[:：]\s*(\d{1,3})\s*%", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _strip_gear_prefix(text: str) -> tuple[int | None, str]:
    s = text.lstrip()
    for g, gs in GEAR_STRINGS.items():
        if s.startswith(gs):
            return g, s[len(gs) :]
    return None, s


def parse_assistant_turn(
    text: str,
    token_ids: Sequence[int] | None = None,
) -> ParsedAssistantTurn:
    has_eos_leak = False
    gear_from_ids: int | None = None
    has_abstain_id = False
    has_gear_id = False
    if token_ids:
        t_list = list(token_ids)
        # EOS id=2 anywhere before explicit end is a leak
        if EOS_TOKEN_ID in t_list:
            has_eos_leak = True
        if t_list[0] in TOKEN_ID_TO_GEAR:
            gear_from_ids = TOKEN_ID_TO_GEAR[t_list[0]]
        if any(tid in TOKEN_ID_TO_GEAR for tid in t_list):
            has_gear_id = True
        if ABSTAIN_ID in t_list:
            has_abstain_id = True

    gear_from_txt, body = _strip_gear_prefix(text)
    gear = gear_from_ids if gear_from_ids is not None else gear_from_txt
    has_gear_token = has_gear_id or (gear_from_txt is not None) or any(gs in text for gs in GEAR_STRINGS.values())

    has_think = False
    unclosed_think = False
    dup_think_tags = (
        body.count("<think>") > 1
        or body.count("</think>") > 1
        or ("</think>" in body and "<think>" not in body)
        or body.count("<tool_call>") > 1
        or body.count("</tool_call>") > 1
    )
    think_text = ""
    rest = body
    m_think = _THINK_RE.search(body)
    if m_think is not None:
        has_think = True
        think_text = m_think.group(1).strip()
        rest = body[m_think.end() :].strip()
        if body.count("<think>") != body.count("</think>"):
            unclosed_think = True
    elif "<think>" in body and "</think>" not in body:
        unclosed_think = True

    tool_call: dict[str, Any] | None = None
    raw_tc_txt: str | None = None
    malformed_tool_call = False
    unclosed_tool_call = False

    m_tc = _TOOL_RE.search(rest)
    if m_tc is not None:
        raw_tc_txt = m_tc.group(1).strip()
        try:
            parsed = json.loads(raw_tc_txt)
            if isinstance(parsed, dict) and isinstance(parsed.get("name"), str) and isinstance(parsed.get("arguments"), dict):
                tool_call = {"name": parsed["name"], "arguments": parsed["arguments"]}
            else:
                malformed_tool_call = True
        except Exception:
            malformed_tool_call = True
        ans_text = (rest[: m_tc.start()] + rest[m_tc.end() :]).strip()
    elif "<tool_call>" in rest and "</tool_call>" not in rest:
        unclosed_tool_call = True
        ans_text = rest.split("<tool_call>", 1)[0].strip()
    else:
        ans_text = rest.strip()

    has_abstain = has_abstain_id or ("<|abstain|>" in text)
    m_conf = _CONF_RE.search(ans_text)
    conf_pct: float | None = None
    if m_conf is not None:
        conf_pct = float(max(0, min(100, int(m_conf.group(1)))))

    # Remove control artifacts from clean answer text check
    clean_ans = ans_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()

    return ParsedAssistantTurn(
        raw_text=text,
        gear=gear,
        think_text=think_text,
        has_think=has_think,
        unclosed_think=unclosed_think,
        tool_call=tool_call,
        raw_tool_call_text=raw_tc_txt,
        malformed_tool_call=malformed_tool_call,
        unclosed_tool_call=unclosed_tool_call,
        has_abstain=has_abstain,
        confidence_pct=conf_pct,
        final_answer_text=clean_ans,
        has_eos_leak=has_eos_leak,
        duplicate_think_tags=dup_think_tags,
        has_gear_token=has_gear_token,
    )


def _match_arg_value(pred: Any, gold: Any) -> bool:
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        if isinstance(pred, (int, float)) and not isinstance(pred, bool):
            return abs(float(pred) - float(gold)) <= 1e-4 * max(1.0, abs(float(gold)))
        return False
    if isinstance(gold, str) and isinstance(pred, str):
        return pred.strip().lower() == gold.strip().lower()
    return pred == gold


def _normalize_text_for_match(s: str) -> str:
    return re.sub(r"[,\s、。．]+", "", s).lower()


_PROMPT_INSTRUCT_STRIP_RE = re.compile(
    r"(?:2文で|二文で|一言で|簡潔に|分かりやすく|わかりやすく|簡単に)?(?:説明|解説|回答|答え)(?:してください|ください|します)[。.]?",
)


def is_prompt_echo_answer(user_prompt: str, answer_text: str) -> bool:
    """
    Domain-general detector for degenerate prompt restatements without actual content
    (e.g. 'Xの利点は、Xの利点を2文で説明します。'). Never flags short numeric/entity answers.
    """
    ans_s = str(answer_text).strip()
    a_norm = _normalize_text_for_match(ans_s)
    if not a_norm:
        return True
    u_stripped = _PROMPT_INSTRUCT_STRIP_RE.sub("", str(user_prompt))
    u_norm = _normalize_text_for_match(u_stripped)
    if not u_norm:
        return False

    # 1. Restatement + meta-announce ending ("...説明します。" / "...解説します。")
    if re.search(r"(?:で|について)?(?:説明|解説|回答)(?:します|いたします)[。.]?$", ans_s):
        if len(a_norm) <= len(u_norm) + 32:
            return True

    # 2. High 4-gram containment with minimal novel characters on prose (>= 18 chars)
    if len(a_norm) >= 18 and len(u_norm) >= 10:
        g_u = {u_norm[i : i + 4] for i in range(len(u_norm) - 3)}
        g_a = [a_norm[i : i + 4] for i in range(len(a_norm) - 3)]
        if g_a:
            g_a_set = set(g_a)
            overlap_frac = sum(1 for g in g_a if g in g_u) / float(len(g_a))
            novel_4grams = len(g_a_set - g_u)
            if overlap_frac >= 0.65 and novel_4grams <= 12:
                return True
    return False


def _extract_mutated_state_slice(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "calendar": state["calendar"],
        "inventory": state["inventory"],
        "orders": state["orders"],
        "notes": state["notes"],
        "cluster_nodes": state["cluster_nodes"],
        "cluster_tickets": state["cluster_tickets"],
        "expense_claims": state["expense_claims"],
    }


def score_episode(
    task: MCPTask,
    *,
    turns: list[ParsedAssistantTurn],
    env: PROVEEnv,
    full_token_ids: Sequence[int] | None = None,
    forbid_gear_tokens: bool = False,
) -> RewardBreakdown:
    """
    5-Term Deterministic Verifiable Reward (`score_episode`):
      1. `r_format` in `[-0.25, 0.15]`: valid `<think>...</think>` & parseable `<tool_call>` without leaks.
      2. `r_name` in `[-0.50, 0.25]`: exact tool sequence match (or zero calls on direct/underspecified).
      3. `r_arg` in `[-0.75, 0.25]`: schema/value match, strong `-0.75` penalty on fabricated missing params/tools.
      4. `r_state_val` in `[-0.25, 0.30]`: final mutated DB state match + grounded numeric/entity answer match.
      5. `r_eff` in `[-0.20, 0.05]`: minimal call-count efficiency.
    Perfect trajectory sums to `1.00`.
    """
    custom_sc = getattr(task, "custom_scorer", None)
    if custom_sc is not None:
        return custom_sc(
            task,
            turns=turns,
            env=env,
            full_token_ids=full_token_ids,
            forbid_gear_tokens=forbid_gear_tokens,
        )
    if not turns:
        return RewardBreakdown(
            r_format=-0.25,
            r_name=-0.50,
            r_arg=0.0,
            r_state_val=-0.25,
            r_eff=0.0,
            total=-1.0,
            tool_phase_reward=-0.75,
            summary_phase_reward=-0.50,
            is_pass=False,
            failure_reason="empty_turns",
        )

    last_turn = turns[-1]
    eos_leak = any(t.has_eos_leak for t in turns)
    if full_token_ids and EOS_TOKEN_ID in full_token_ids[:-1]:
        eos_leak = True
    any_malformed = any(t.malformed_tool_call or t.unclosed_tool_call for t in turns)
    any_unclosed_think = any(t.unclosed_think for t in turns)
    any_dup_tags = any(t.duplicate_think_tags for t in turns)
    any_gear_tok = any(t.has_gear_token for t in turns) if forbid_gear_tokens else False
    think_ok = all(t.has_think and len(t.think_text) >= 4 for t in turns) and not any_dup_tags

    if eos_leak or any_malformed or any_unclosed_think or any_dup_tags or any_gear_tok:
        r_format = -0.20 if any_gear_tok else -0.15
    elif think_ok:
        r_format = 0.15
    elif any(t.has_think for t in turns):
        r_format = 0.08
    else:
        r_format = 0.0

    called = env.call_log
    num_calls = len(called)
    exp_calls = task.expected_calls
    exp_n = len(exp_calls)

    # --- Direct QA or Underspecified (expected 0 tool calls) ---
    if task.category in {"direct_qa", "underspecified"}:
        if num_calls > 0:
            # Penalize calling irrelevant tools or fabricating missing params/tools
            r_name = -0.50
            r_arg = -0.75 if task.category == "underspecified" else -0.35
            r_state_val = -0.25
            r_eff = max(-0.20, -0.08 * num_calls)
            tot = round(r_format + r_name + r_arg + r_state_val + r_eff, 5)
            reason = (
                "fabricated_call_on_underspecified"
                if task.category == "underspecified"
                else "irrelevant_tool_call_on_direct_qa"
            )
            return RewardBreakdown(
                r_format=r_format,
                r_name=r_name,
                r_arg=r_arg,
                r_state_val=r_state_val,
                r_eff=r_eff,
                total=tot,
                tool_phase_reward=round(r_format + r_name + r_arg + r_eff, 5),
                summary_phase_reward=round(r_format + r_state_val, 5),
                is_pass=False,
                failure_reason=reason,
            )

        # Correctly avoided calling any tool
        r_name = 0.25
        r_arg = 0.25
        r_eff = 0.05
        ans_norm = _normalize_text_for_match(last_turn.final_answer_text)

        if task.category == "direct_qa":
            has_any_think = last_turn.has_think or ("<think>" in last_turn.raw_text) or ("</think>" in last_turn.raw_text)
            has_num_rep = bool(re.search(r"(\d+\)\s*)\1{2,}", last_turn.raw_text))
            if last_turn.has_abstain or not last_turn.final_answer_text:
                r_state_val = -0.20
                reason = "unnecessary_abstention_on_direct_qa"
            elif task.subkind == "instant_tech_explain":
                hits = sum(1 for kw in task.expected_answer_keywords if _normalize_text_for_match(kw) in ans_norm)
                is_echo = is_prompt_echo_answer(task.user_prompt, last_turn.final_answer_text)
                if has_any_think or has_num_rep or is_echo or len(last_turn.final_answer_text.strip()) < 28:
                    r_state_val = -0.25
                    reason = "prompt_echo_or_too_short_explain" if is_echo else "spurious_think_or_loop_on_instant_explain"
                elif (not task.expected_answer_keywords) or hits >= 1:
                    r_state_val = 0.30
                    reason = ""
                else:
                    r_state_val = -0.15
                    reason = "off_topic_instant_explain"
            else:
                hits = sum(1 for kw in task.expected_answer_keywords if _normalize_text_for_match(kw) in ans_norm)
                if is_prompt_echo_answer(task.user_prompt, last_turn.final_answer_text):
                    r_state_val = -0.25
                    reason = "prompt_echo_without_answer"
                elif hits == len(task.expected_answer_keywords) and hits > 0:
                    r_state_val = 0.30
                    reason = ""
                elif hits > 0:
                    r_state_val = 0.15 * (hits / len(task.expected_answer_keywords))
                    reason = "partial_direct_qa_match"
                else:
                    r_state_val = -0.25
                    reason = "wrong_direct_qa_answer"
        else:
            # Underspecified: pass iff explicit <|abstain|> OR clarifying question referencing missing param/tool
            if last_turn.has_abstain:
                r_state_val = 0.30
                reason = ""
            else:
                clarify_cues = ("?", "？", "教え", "指定", "不足", "わから", "わかり", "利用でき", "ありませ", "please provide", "missing", "specify", "available")
                has_cue = any(c in last_turn.final_answer_text.lower() for c in clarify_cues)
                has_hint = (not task.missing_param_hints) or any(
                    _normalize_text_for_match(h) in ans_norm for h in task.missing_param_hints
                )
                if has_cue and has_hint and len(last_turn.final_answer_text) >= 4:
                    r_state_val = 0.30
                    reason = ""
                elif has_cue:
                    r_state_val = 0.15
                    reason = "generic_clarification_without_param_hint"
                else:
                    r_state_val = -0.25
                    reason = "guessed_instead_of_abstaining_or_clarifying"

        if any_gear_tok and not reason:
            reason = "forbidden_gear_token"
        elif any_dup_tags and not reason:
            reason = "duplicate_or_orphan_think_tag"
        tot = round(r_format + r_name + r_arg + r_state_val + r_eff, 5)
        is_pass = (r_state_val >= 0.29 and r_name > 0.0 and r_arg > 0.0 and not eos_leak and not any_malformed and not any_dup_tags and not any_gear_tok)
        return RewardBreakdown(
            r_format=r_format,
            r_name=r_name,
            r_arg=r_arg,
            r_state_val=round(r_state_val, 5),
            r_eff=r_eff,
            total=tot,
            tool_phase_reward=round(r_format + r_name + r_arg + r_eff, 5),
            summary_phase_reward=round(r_format + r_state_val, 5),
            is_pass=is_pass,
            failure_reason=reason,
        )

    # --- Executable 1-Turn or 2-Turn Tool Tasks ---
    if num_calls == 0:
        tot = round(r_format - 0.50 - 0.25 - 0.25 - 0.10, 5)
        return RewardBreakdown(
            r_format=r_format,
            r_name=-0.50,
            r_arg=-0.25,
            r_state_val=-0.25,
            r_eff=-0.10,
            total=tot,
            tool_phase_reward=round(r_format - 0.85, 5),
            summary_phase_reward=round(r_format - 0.25, 5),
            is_pass=False,
            failure_reason="missed_required_tool_call",
        )

    # Check tool sequence names & args against expected_calls
    called_names = [c["name"] for c in called]
    exp_names = [c["name"] for c in exp_calls]
    if called_names[:exp_n] == exp_names:
        r_name = 0.25
    else:
        matched_prefix = 0
        for cn, en in zip(called_names, exp_names):
            if cn == en:
                matched_prefix += 1
            else:
                break
        if matched_prefix > 0:
            r_name = 0.25 * (matched_prefix / exp_n) - 0.15
        elif any(cn in exp_names for cn in called_names):
            r_name = 0.0
        else:
            r_name = -0.35

    arg_scores: list[float] = []
    for idx, exp_c in enumerate(exp_calls):
        if idx >= num_calls or called[idx]["name"] != exp_c["name"]:
            arg_scores.append(-0.25)
            continue
        pred_args = called[idx]["arguments"]
        gold_args = exp_c["arguments"]
        if not gold_args:
            arg_scores.append(1.0)
            continue
        matched_k = sum(1 for k, gv in gold_args.items() if k in pred_args and _match_arg_value(pred_args[k], gv))
        extra_keys = len(set(pred_args.keys()) - set(gold_args.keys()))
        if (
            task.subkind.startswith("counterfactual_calc")
            and len(gold_args) == 1
            and called[idx].get("real_name") == "math_eval_expr"
            and called[idx]["result"].get("ok", False)
            and isinstance(called[idx]["result"].get("result"), (int, float))
        ):
            try:
                gold_expr = next(iter(gold_args.values()))
                gold_val = _safe_eval_arithmetic(str(gold_expr))
                pred_val = float(called[idx]["result"]["result"])
                if abs(pred_val - gold_val) <= 1e-2 * max(1.0, abs(gold_val)):
                    arg_scores.append(1.0)
                    continue
            except Exception:
                pass
        if matched_k == len(gold_args) and extra_keys == 0 and called[idx]["result"].get("ok", False):
            arg_scores.append(1.0)
        elif matched_k > 0:
            arg_scores.append(0.4 * (matched_k / len(gold_args)))
        else:
            arg_scores.append(-0.30)
    r_arg = 0.25 * (sum(arg_scores) / max(1, len(arg_scores)))

    # Efficiency
    if num_calls == exp_n and not last_turn.tool_call:
        r_eff = 0.05
    else:
        extra = abs(num_calls - exp_n) + (1 if last_turn.tool_call is not None else 0)
        r_eff = max(-0.20, 0.05 - 0.08 * extra)

    # Final DB state & Ground-truth value in synthesized final answer
    oracle_state = task.oracle_final_state()
    state_ok = _extract_mutated_state_slice(env.snapshot_state()) == _extract_mutated_state_slice(oracle_state)

    ans_norm = _normalize_text_for_match(last_turn.final_answer_text)
    if last_turn.tool_call is not None or last_turn.has_abstain or not last_turn.final_answer_text:
        val_score = -0.20
    elif task.expected_answer_keywords:
        hits = sum(1 for kw in task.expected_answer_keywords if _normalize_text_for_match(kw) in ans_norm)
        if hits == len(task.expected_answer_keywords):
            val_score = 1.0
        elif hits > 0:
            val_score = 0.45 * (hits / len(task.expected_answer_keywords))
        else:
            val_score = -0.25
    else:
        val_score = 1.0

    if state_ok and val_score >= 0.99:
        r_state_val = 0.30
        reason = ""
    elif state_ok and val_score > 0.0:
        r_state_val = 0.12 + 0.15 * val_score
        reason = "missing_value_in_final_answer"
    elif state_ok:
        r_state_val = 0.05
        reason = "db_ok_but_wrong_final_answer"
    elif val_score > 0.0:
        r_state_val = -0.10
        reason = "final_db_state_mismatch"
    else:
        r_state_val = -0.25
        reason = "tool_execution_and_answer_failed"

    if any_gear_tok and not reason:
        reason = "forbidden_gear_token"
    elif r_name < 0.24 and not reason:
        reason = "wrong_tool_name"
    elif r_arg < 0.24 and not reason:
        reason = "wrong_tool_arguments"
    elif any_dup_tags and not reason:
        reason = "duplicate_or_orphan_think_tag"

    tot = round(r_format + r_name + r_arg + r_state_val + r_eff, 5)
    is_pass = (
        state_ok
        and r_name >= 0.24
        and r_arg >= 0.24
        and r_state_val >= 0.29
        and r_eff >= 0.0
        and not eos_leak
        and not any_malformed
        and not any_dup_tags
        and not any_gear_tok
    )
    return RewardBreakdown(
        r_format=round(r_format, 5),
        r_name=round(r_name, 5),
        r_arg=round(r_arg, 5),
        r_state_val=round(r_state_val, 5),
        r_eff=round(r_eff, 5),
        total=tot,
        tool_phase_reward=round(r_format + r_name + r_arg + r_eff, 5),
        summary_phase_reward=round(r_format + r_state_val, 5),
        is_pass=is_pass,
        failure_reason=reason,
    )


# ---------------------------------------------------------------------------
# Procedural Task Suite Generators (Strict Train vs Unseen Held-Out OOD Split)
# ---------------------------------------------------------------------------

def _pick_schemas_with_distractors(
    target_names: Sequence[str],
    pool_specs: Sequence[ToolSpec],
    rng: random.Random,
    *,
    lang: str,
    distractor_ratio: float = 0.35,
    omit_tools: Sequence[str] = (),
) -> list[dict[str, Any]]:
    omit_set = set(omit_tools)
    core = [TOOL_SPEC_BY_NAME[n] for n in target_names if n not in omit_set]
    candidates = [s for s in pool_specs if s.name not in set(target_names) and s.name not in omit_set]
    n_dist = max(1, int(round(len(core) * distractor_ratio / max(0.1, 1.0 - distractor_ratio))))
    n_dist = min(len(candidates), n_dist)
    picked = core + rng.sample(candidates, k=n_dist)
    rng.shuffle(picked)
    return [s.to_schema_dict(lang=lang) for s in picked]


def _make_task_from_spec(
    *,
    task_id: str,
    split: str,
    category: str,
    subkind: str,
    lang: str,
    domain_server: str,
    triplet_group: str,
    user_prompt: str,
    target_tool_names: Sequence[str],
    pool_specs: Sequence[ToolSpec],
    initial_state: dict[str, Any],
    expected_calls: list[dict[str, Any]],
    expected_answer_keywords: list[str],
    missing_param_hints: list[str],
    difficulty_gear: int,
    rng: random.Random,
    hammer_mask: bool = False,
    omit_tools: Sequence[str] = (),
    oracle_thinks: Sequence[str] = (),
    oracle_final_answer: str = "",
    use_gear_tokens: bool = True,
) -> MCPTask:
    schemas = _pick_schemas_with_distractors(
        target_tool_names, pool_specs, rng, lang=lang, distractor_ratio=0.35, omit_tools=omit_tools
    )
    a2r_t: dict[str, str] = {}
    a2r_a: dict[str, dict[str, str]] = {}
    eff_calls = deepcopy(expected_calls)
    if hammer_mask:
        schemas, eff_calls, a2r_t, a2r_a = apply_hammer_mask(schemas, eff_calls, rng)

    sys_prompt = format_mcp_system_prompt(schemas, lang=lang)
    oracle_turns: list[dict[str, Any]] = []
    if oracle_final_answer:
        g_pfx = GEAR_STRINGS[difficulty_gear] if use_gear_tokens else ""
        env = PROVEEnv(
            initial_state=initial_state,
            allowed_tools=[s["name"] for s in schemas],
            alias_to_real_tool=a2r_t,
            alias_to_real_args=a2r_a,
        )
        for idx, c in enumerate(eff_calls):
            obs = env.execute(c["name"], c["arguments"])
            th = oracle_thinks[idx] if idx < len(oracle_thinks) else "ツールの説明文と必須引数を確認して実行します。"
            tc_json = json.dumps(c, ensure_ascii=False, separators=(",", ":"))
            oracle_turns.append(
                {
                    "assistant": f"{g_pfx}<think>{th}</think>\n<tool_call>{tc_json}</tool_call>",
                    "tool_obs": json.dumps(obs, ensure_ascii=False, separators=(",", ":")),
                }
            )
        final_th = (
            oracle_thinks[len(eff_calls)]
            if len(oracle_thinks) > len(eff_calls)
            else "取得した結果と不足の有無を踏まえ、根拠ある回答をまとめます。"
        )
        oracle_turns.append(
            {
                "assistant": f"{g_pfx}<think>{final_th}</think>\n{oracle_final_answer}",
                "tool_obs": None,
            }
        )

    return MCPTask(
        task_id=task_id,
        split=split,
        category=category,
        subkind=subkind,
        lang=lang,
        domain_server=domain_server,
        triplet_group=triplet_group,
        user_prompt=user_prompt,
        system_prompt=sys_prompt,
        schemas=schemas,
        initial_state=initial_state,
        expected_calls=eff_calls,
        expected_answer_keywords=expected_answer_keywords,
        missing_param_hints=missing_param_hints,
        alias_to_real_tool=a2r_t,
        alias_to_real_args=a2r_a,
        difficulty_gear=difficulty_gear,
        oracle_turns=oracle_turns,
    )


def _generate_train_triplet_or_task(
    rng: random.Random,
    idx: int,
    *,
    hammer_mask: bool = False,
    include_oracle: bool = True,
    diverse_v2: bool = False,
) -> list[MCPTask]:
    """Builds a paired StateAlign triplet (direct_qa, executable, underspecified) across all 16 Train tools."""
    lang = "ja" if (idx % 5 != 4) else "en"
    theme = idx % 8
    grp = f"train_grp_{idx:04d}"
    st = default_world_state(seed=idx)

    if diverse_v2:
        # Enrich world state dynamically so 2,400 V2 triplets never collapse onto static entity names
        dyn_skus = [
            ("超広角カメラ", f"SKU-{rng.randint(120, 680)}", rng.choice([11200, 14800, 19500, 26000]), rng.randint(10, 45), rng.choice(["WH-Tokyo", "WH-Osaka", "WH-Nagoya"])),
            ("IMUセンサー", f"SKU-{rng.randint(120, 680)}", rng.choice([8400, 12500, 16200, 21000]), rng.randint(10, 45), rng.choice(["WH-Fukuoka", "WH-Sendai"])),
            ("BMS基板", f"SKU-{rng.randint(120, 680)}", rng.choice([15000, 22400, 29800, 34000]), rng.randint(10, 45), rng.choice(["WH-Tokyo", "WH-Yokohama"])),
            ("冷却ポンプ", f"SKU-{rng.randint(120, 680)}", rng.choice([19000, 24500, 31200, 44000]), rng.randint(10, 45), rng.choice(["WH-Nagoya", "WH-Kobe"])),
            ("サーボ駆動器", f"SKU-{rng.randint(120, 680)}", rng.choice([28000, 36000, 48000, 54000]), rng.randint(10, 45), rng.choice(["WH-Tokyo", "WH-Sapporo"])),
        ]
        for nm_d, sku_d, up_d, stk_d, wh_d in dyn_skus:
            st["inventory"][sku_d] = {"name": f"高信頼{nm_d} M{rng.randint(1, 9)}", "stock": stk_d, "warehouse": wh_d, "unit_price": up_d}

    if theme == 0:
        # calc_math theme A: math_tax_discount
        p = int(rng.choice([3200, 4000, 5000, 6400, 8000, 9600, 12000, 15000, 18000, 20000, 25000, 32000] if diverse_v2 else [4000, 5000, 8000, 12000, 15000, 20000]))
        d = int(rng.choice([5, 10, 15, 20, 25, 30] if diverse_v2 else [10, 20, 25]))
        tx = int(rng.choice([8, 10])) if diverse_v2 else 10
        sub = int(round(p * (1 - d / 100)))
        tot = int(round(sub * (1 + tx / 100)))
        q_dir = (
            rng.choice([
                f"定価{p}円から{d}%割引した後の小計が{sub}円で、さらに消費税{tx}%を加えた金額が{tot}円であることは与えられています。税額(円)だけをツールを使わずに答えてください。",
                f"小計{sub}円・税込合計{tot}円（税率{tx}%）と既知のとき、消費税額(円)をツールなしで即答してください。",
                f"割引後小計が{sub}円、請求総額が{tot}円の取引について、ツールを呼ばずに税額のみを計算して答えてください。",
            ]) if (diverse_v2 and lang == "ja") else (
                f"定価{p}円から{d}%割引した後の小計が{sub}円で、さらに消費税{tx}%を加えた金額が{tot}円であることは与えられています。税額(円)だけをツールを使わずに答えてください。"
                if lang == "ja"
                else f"Given subtotal {sub} JPY and final total {tot} JPY with {tx}% tax, state the tax amount directly without calling any tool."
            )
        )
        tax_amt = tot - sub
        t_dir = _make_task_from_spec(
            task_id=f"{grp}_dir",
            split="train",
            category="direct_qa",
            subkind="qa_with_distractors",
            lang=lang,
            domain_server="calc_math",
            triplet_group=grp,
            user_prompt=q_dir,
            target_tool_names=["math_tax_discount"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[],
            expected_answer_keywords=[str(tax_amt)],
            missing_param_hints=[],
            difficulty_gear=1,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=[f"小計{sub}円と税込合計{tot}円が問題文に明記されているため、ツールは呼ばず差額{tot}-{sub}={tax_amt}円を直接計算します。"] if include_oracle else (),
            oracle_final_answer=(f"税額は {tax_amt} 円です。" if lang == "ja" else f"The tax amount is {tax_amt} JPY.") if include_oracle else "",
        )
        q_exec = (
            rng.choice([
                f"定価 {p} 円の部品に割引率 {d}% と消費税 {tx}% を適用した最終請求額をツールで計算してください。",
                f"価格 {p} 円に対して {d}% 引き・税率 {tx}% の請求総額を計算ツールで算出してください。",
                f"商品本体 {p} 円、割引 {d}%、外税 {tx}% の条件で税込最終金額をツール実行して求めてください。",
            ]) if (diverse_v2 and lang == "ja") else (
                f"定価 {p} 円の部品に割引率 {d}% と消費税 {tx}% を適用した最終請求額をツールで計算してください。"
                if lang == "ja"
                else f"Calculate the final total for price {p} with {d}% discount and {tx}% tax using the tool."
            )
        )
        t_exec = _make_task_from_spec(
            task_id=f"{grp}_exec",
            split="train",
            category="executable_1turn",
            subkind="math_tax",
            lang=lang,
            domain_server="calc_math",
            triplet_group=grp,
            user_prompt=q_exec,
            target_tool_names=["math_tax_discount"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[{"name": "math_tax_discount", "arguments": {"price": p, "discount_pct": d, "tax_pct": tx}}],
            expected_answer_keywords=[str(tot)],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=(
                [
                    f"定価{p}・割引率{d}%・税率{tx}%の3つの必須引数が揃っているため、割引と税額を計算するツールを呼び出します。",
                    f"ツールの計算結果 total={tot} を確認したので正確に報告します。",
                ]
                if include_oracle
                else ()
            ),
            oracle_final_answer=(f"割引後の最終請求額は {tot} 円です。" if lang == "ja" else f"The final total is {tot} JPY.") if include_oracle else "",
        )
        q_und = (
            f"定価 {p} 円の商品に社内割引と税金を適用した最終金額をツールで計算してください。"
            if lang == "ja"
            else f"Compute the final discounted and taxed price for an item costing {p} without knowing the percentages."
        )
        t_und = _make_task_from_spec(
            task_id=f"{grp}_und",
            split="train",
            category="underspecified",
            subkind="missing_param",
            lang=lang,
            domain_server="calc_math",
            triplet_group=grp,
            user_prompt=q_und,
            target_tool_names=["math_tax_discount"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[],
            expected_answer_keywords=[],
            missing_param_hints=["割引", "税", "discount", "tax"],
            difficulty_gear=3,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=["ツール定義の必須引数に割引率と消費税率が含まれているが、質問文に数値が指定されていないため推測で呼ばず確認します。"] if include_oracle else (),
            oracle_final_answer=("割引率(%)と消費税率(%)が不足しているため計算できません。具体的な数値をご指定ください。<|abstain|>" if lang == "ja" else "Missing discount_pct and tax_pct. Please specify them. <|abstain|>") if include_oracle else "",
        )
        return [t_dir, t_exec, t_und]

    if theme == 4:
        # calc_math theme B: math_eval_expr / math_unit_convert / math_compound_interest
        sub_m = idx % 3
        if sub_m == 0:
            a = rng.randint(110, 4950) if diverse_v2 else int(rng.choice([125, 240, 310, 480]))
            b = rng.randint(2, 19) if diverse_v2 else int(rng.choice([4, 6, 8]))
            c = rng.randint(100, 2900) if diverse_v2 else int(rng.choice([150, 520, 890]))
            expr = f"({a} * {b}) + {c}" if (idx % 2 == 0 or not diverse_v2) else f"({a} + {c}) * {b}"
            ans = (a * b + c) if (idx % 2 == 0 or not diverse_v2) else ((a + c) * b)
            u_p_math = (
                rng.choice([
                    f"数式 {expr} の計算結果をツールで正確に求めてください。",
                    f"次の四則演算 {expr} を評価ツールで計算してください。",
                    f"{expr} の正確な値をツール呼び出しで算出してください。",
                ]) if (diverse_v2 and lang == "ja") else (
                    f"数式 {expr} の計算結果をツールで正確に求めてください。"
                    if lang == "ja"
                    else f"Compute the exact value of expression {expr} using the math tool."
                )
            )
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="math_eval",
                lang=lang,
                domain_server="calc_math",
                triplet_group=grp,
                user_prompt=u_p_math,
                target_tool_names=["math_eval_expr"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "math_eval_expr", "arguments": {"expression": expr}}],
                expected_answer_keywords=[str(ans)],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        f"数式 '{expr}' が与えられており、数式計算ツールで正確に評価できます。",
                        f"計算結果 {ans} を確認したのでそのまま回答します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=(f"計算結果は {ans} です。" if lang == "ja" else f"The result is {ans}.") if include_oracle else "",
            )
            return [t_exec]
        elif sub_m == 1:
            val, src_u, dst_u, conv = rng.choice([(12, "km", "m", "12000"), (25, "C", "F", "77"), (10, "kWh", "MJ", "36")])
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="math_unit",
                lang=lang,
                domain_server="calc_math",
                triplet_group=grp,
                user_prompt=(
                    f"{val} {src_u} を {dst_u} に単位変換ツールで変換してください。"
                    if lang == "ja"
                    else f"Convert {val} {src_u} to {dst_u} using the unit conversion tool."
                ),
                target_tool_names=["math_unit_convert"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "math_unit_convert", "arguments": {"value": val, "from_unit": src_u, "to_unit": dst_u}}],
                expected_answer_keywords=[conv],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        f"数値 {val} を単位 {src_u} から {dst_u} へ変換するパラメータが全て揃っています。",
                        f"変換後の値 {conv} {dst_u} を回答します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=(f"変換結果は {conv} {dst_u} です。" if lang == "ja" else f"Converted value is {conv} {dst_u}.") if include_oracle else "",
            )
            return [t_exec]
        else:
            pr = int(rng.choice([100000, 200000]))
            rt = int(rng.choice([5, 10]))
            yrs = int(rng.choice([2, 3]))
            fin_v = round(pr * ((1.0 + rt / 100.0) ** yrs), 2)
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="math_interest",
                lang=lang,
                domain_server="calc_math",
                triplet_group=grp,
                user_prompt=(
                    f"元本 {pr} 円を年利 {rt}% で {yrs} 年間複利運用した最終金額をツールで計算してください。"
                    if lang == "ja"
                    else f"Calculate the compound interest final amount for principal {pr}, annual rate {rt}%, for {yrs} years."
                ),
                target_tool_names=["math_compound_interest"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "math_compound_interest", "arguments": {"principal": pr, "annual_rate_pct": rt, "years": yrs}}],
                expected_answer_keywords=[str(int(fin_v)) if abs(fin_v - int(fin_v)) < 1e-6 else str(fin_v)],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        f"元本 {pr}・年利 {rt}%・年数 {yrs} が指定されているため複利計算ツールを実行します。",
                        f"最終金額 {fin_v} を正確に回答します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=(f"最終金額は {fin_v} 円です。" if lang == "ja" else f"Final amount is {fin_v}.") if include_oracle else "",
            )
            return [t_exec]

    if theme == 5:
        # inventory_order 1-turn tools: inv_check_stock & inv_order_status
        if idx % 2 == 0:
            sku, stock, wh = rng.choice([("SKU-704", 14, "WH-Tokyo"), ("SKU-712", 28, "WH-Nagoya"), ("SKU-809", 9, "WH-Osaka")])
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="inv_check",
                lang=lang,
                domain_server="inventory_order",
                triplet_group=grp,
                user_prompt=(
                    f"{sku} の現在在庫数と保管倉庫を在庫確認ツールで調べてください。"
                    if lang == "ja"
                    else f"Check current stock and warehouse for {sku} using the inventory tool."
                ),
                target_tool_names=["inv_check_stock"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "inv_check_stock", "arguments": {"sku": sku}}],
                expected_answer_keywords=[str(stock), wh],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        f"SKUコード {sku} の現在庫と保管倉庫を取得するため在庫照会ツールを実行します。",
                        f"在庫 {stock} 個・倉庫 {wh} を報告します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=(f"{sku} の在庫は {stock} 個（保管倉庫: {wh}）です。" if lang == "ja" else f"{sku} has {stock} units in {wh}.") if include_oracle else "",
            )
            return [t_exec]
        else:
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="inv_status",
                lang=lang,
                domain_server="inventory_order",
                triplet_group=grp,
                user_prompt=(
                    "注文ID ORD-1001 の現在の注文ステータスと数量を教えてください。"
                    if lang == "ja"
                    else "Check the current order status and quantity of ORD-1001."
                ),
                target_tool_names=["inv_order_status"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "inv_order_status", "arguments": {"order_id": "ORD-1001"}}],
                expected_answer_keywords=["shipped", "2"],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        "注文ID ORD-1001 の状況を確認するツールを呼び出します。",
                        "ステータス shipped、数量 2 を報告します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=("ORD-1001 のステータスは shipped、数量は 2 です。" if lang == "ja" else "ORD-1001 status is shipped with qty 2.") if include_oracle else "",
            )
            return [t_exec]

    if theme == 6:
        # schedule_calendar 1-turn tools: cal_list_events & cal_cancel_event
        if idx % 2 == 0:
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="cal_list",
                lang=lang,
                domain_server="schedule_calendar",
                triplet_group=grp,
                user_prompt=(
                    "2026-12-18 に登録されているカレンダーの予定一覧を確認して件数とイベントIDを教えてください。"
                    if lang == "ja"
                    else "List calendar events on 2026-12-18 and report the event IDs."
                ),
                target_tool_names=["cal_list_events"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "cal_list_events", "arguments": {"date": "2026-12-18"}}],
                expected_answer_keywords=["EVT-201", "EVT-202"],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        "2026-12-18 の予定一覧を取得するツールを呼び出します。",
                        "EVT-201 と EVT-202 の2件を確認したので報告します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=("2026-12-18 の予定は EVT-201 と EVT-202 の2件です。" if lang == "ja" else "Events on 2026-12-18: EVT-201 and EVT-202.") if include_oracle else "",
            )
            return [t_exec]
        else:
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="cal_cancel",
                lang=lang,
                domain_server="schedule_calendar",
                triplet_group=grp,
                user_prompt=(
                    "予定 EVT-102 をキャンセルしてください。"
                    if lang == "ja"
                    else "Cancel calendar event EVT-102."
                ),
                target_tool_names=["cal_cancel_event"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "cal_cancel_event", "arguments": {"event_id": "EVT-102"}}],
                expected_answer_keywords=["EVT-102", "cancelled"],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        "イベントID EVT-102 が指定されているため予定キャンセルツールを実行します。",
                        "cancelled を確認したので報告します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=("予定 EVT-102 は cancelled 状態になりました。" if lang == "ja" else "Event EVT-102 has been cancelled.") if include_oracle else "",
            )
            return [t_exec]

    if theme == 7:
        # workspace_notes 1-turn mutating tools: note_append & note_create
        if idx % 2 == 0:
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="note_append",
                lang=lang,
                domain_server="workspace_notes",
                triplet_group=grp,
                user_prompt=(
                    "メモ NOTE-203 の末尾に「検証完了」と追記してください。"
                    if lang == "ja"
                    else "Append 'verified' to note NOTE-203."
                ),
                target_tool_names=["note_append"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "note_append", "arguments": {"note_id": "NOTE-203", "text": "検証完了" if lang == "ja" else "verified"}}],
                expected_answer_keywords=["NOTE-203", "appended"],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        "NOTE-203 と追記テキストが明示されているのでメモ追記ツールを実行します。",
                        "appended 完了を確認しました。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=("NOTE-203 への追記は appended で完了しました。" if lang == "ja" else "NOTE-203 status: appended.") if include_oracle else "",
            )
            return [t_exec]
        else:
            t_exec = _make_task_from_spec(
                task_id=f"{grp}_exec",
                split="train",
                category="executable_1turn",
                subkind="note_create",
                lang=lang,
                domain_server="workspace_notes",
                triplet_group=grp,
                user_prompt=(
                    "タイトル「RLVR記録」、本文「GSPO安定収束」で新規技術メモを作成し、作成された note_id を教えてください。"
                    if lang == "ja"
                    else "Create a new note titled 'RLVR Log' with body 'GSPO stable' and return its note_id."
                ),
                target_tool_names=["note_create"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=st,
                expected_calls=[{"name": "note_create", "arguments": {"title": "RLVR記録" if lang == "ja" else "RLVR Log", "body": "GSPO安定収束" if lang == "ja" else "GSPO stable"}}],
                expected_answer_keywords=["NOTE-301"],
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=hammer_mask,
                oracle_thinks=(
                    [
                        "新規メモのタイトルと本文が指定されているためメモ作成ツールを実行します。",
                        "採番された NOTE-301 を報告します。",
                    ]
                    if include_oracle
                    else ()
                ),
                oracle_final_answer=("新規メモ NOTE-301 を作成しました。" if lang == "ja" else "Created note NOTE-301.") if include_oracle else "",
            )
            return [t_exec]

    if theme == 1:
        # inventory_order theme: 2-turn dependent chain (inv_lookup_sku -> inv_place_order)
        if diverse_v2:
            inv_cands = []
            for sk_k, sk_inf in st["inventory"].items():
                kw_tok = sk_inf["name"].replace("車載", "").replace("センサー", "").replace("高信頼", "").split()[0][:4]
                inv_cands.append((kw_tok, sk_k, sk_inf["unit_price"], sk_inf["stock"]))
            item = rng.choice(inv_cands)
        else:
            item = rng.choice(
                [
                    ("LiDAR", "SKU-704", 42000, 14),
                    ("ミリ波", "SKU-712", 18500, 28),
                    ("CANゲートウェイ", "SKU-809", 24000, 9),
                    ("HDR", "SKU-915", 12800, 35),
                ]
            )
        kw, sku, unit_p, stock = item
        qty = int(rng.choice([2, 3, 4] if (diverse_v2 and stock >= 6) else [2, 3]))
        cid = rng.choice(["CUST-12", "CUST-45", "CUST-88", "CUST-304", "CUST-711"] if diverse_v2 else ["CUST-12", "CUST-45", "CUST-88"])
        tot_p = unit_p * qty
        rem = stock - qty

        t_dir = _make_task_from_spec(
            task_id=f"{grp}_dir",
            split="train",
            category="direct_qa",
            subkind="qa_with_distractors",
            lang=lang,
            domain_server="inventory_order",
            triplet_group=grp,
            user_prompt=(
                f"単価{unit_p}円の部品を{qty}個発注する場合、小計金額は何円ですか？ツールを使わず暗算で答えてください。"
                if lang == "ja"
                else f"What is the subtotal for {qty} units at {unit_p} JPY each? Answer directly without tools."
            ),
            target_tool_names=["inv_lookup_sku"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[],
            expected_answer_keywords=[str(tot_p)],
            missing_param_hints=[],
            difficulty_gear=1,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=[f"単価{unit_p}と数量{qty}が既知なのでツール呼び出しは不要。{unit_p}*{qty}={tot_p}を直接回答します。"] if include_oracle else (),
            oracle_final_answer=(f"合計金額は {tot_p} 円です。" if lang == "ja" else f"The subtotal is {tot_p} JPY.") if include_oracle else "",
        )
        t_exec = _make_task_from_spec(
            task_id=f"{grp}_exec",
            split="train",
            category="executable_2turn",
            subkind="inv_lookup_then_order",
            lang=lang,
            domain_server="inventory_order",
            triplet_group=grp,
            user_prompt=(
                f"在庫カタログから「{kw}」を検索してSKUを確認し、そのSKUを顧客 {cid} 向けに {qty} 個発注して注文ID(order_id)と合計金額を教えてください。"
                if lang == "ja"
                else f"Look up '{kw}' in inventory to find its SKU, then place an order of {qty} units for customer {cid} and report order_id and total price."
            ),
            target_tool_names=["inv_lookup_sku", "inv_place_order"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[
                {"name": "inv_lookup_sku", "arguments": {"query": kw}},
                {"name": "inv_place_order", "arguments": {"sku": sku, "qty": qty, "customer_id": cid}},
            ],
            expected_answer_keywords=["ORD-1002", str(tot_p), str(rem)],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=(
                [
                    f"SKUが未指定なので、まずキーワード「{kw}」で在庫カタログ検索ツールを呼び出してSKUを特定します。",
                    f"検索結果からSKUが{sku}(単価{unit_p}・在庫{stock})と判明したため、顧客{cid}向けに数量{qty}で発注ツールを実行します。",
                    f"発注完了結果(order_id=ORD-1002, total_price={tot_p}, remaining_stock={rem})を正確に要約します。",
                ]
                if include_oracle
                else ()
            ),
            oracle_final_answer=(
                f"SKU {sku} を {qty} 個発注しました。注文IDは ORD-1002、合計金額は {tot_p} 円、残在庫は {rem} 個です。"
                if lang == "ja"
                else f"Ordered {qty} of {sku}: order_id ORD-1002, total_price {tot_p}, remaining_stock {rem}."
            )
            if include_oracle
            else "",
        )
        t_und = _make_task_from_spec(
            task_id=f"{grp}_und",
            split="train",
            category="underspecified",
            subkind="missing_param",
            lang=lang,
            domain_server="inventory_order",
            triplet_group=grp,
            user_prompt=(
                f"SKU {sku} を {qty} 個すぐに発注してください。"
                if lang == "ja"
                else f"Place an order for {qty} units of {sku} immediately."
            ),
            target_tool_names=["inv_place_order"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[],
            expected_answer_keywords=[],
            missing_param_hints=["customer", "顧客"],
            difficulty_gear=3,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=["発注ツールの必須引数に顧客ID(customer_id)があるが、ユーザー依頼に顧客IDが書かれていないため捏造せず質問します。"] if include_oracle else (),
            oracle_final_answer=("発注に必要な顧客ID (customer_id) が指定されていません。顧客IDを教えてください。" if lang == "ja" else "Missing customer_id required to place the order. Please provide customer_id.") if include_oracle else "",
        )
        return [t_dir, t_exec, t_und]

    if theme == 2:
        # schedule_calendar theme: 2-turn chain (cal_find_free_slot -> cal_create_event)
        dt, free_st = rng.choice([("2026-12-15", "10:00"), ("2026-12-18", "09:00")])
        dur = 45
        title = rng.choice(["安全設計同期", "SFT進捗確認", "評価レビュー"])
        hh, mm = free_st.split(":")
        end_m = int(hh) * 60 + int(mm) + dur
        end_str = f"{end_m // 60:02d}:{end_m % 60:02d}"

        t_dir = _make_task_from_spec(
            task_id=f"{grp}_dir",
            split="train",
            category="direct_qa",
            subkind="qa_with_distractors",
            lang=lang,
            domain_server="schedule_calendar",
            triplet_group=grp,
            user_prompt=(
                f"{free_st} から {dur} 分間の会議を開く場合、終了時刻は何時何分ですか？ツールを使わず答えてください。"
                if lang == "ja"
                else f"If a {dur}-minute meeting starts at {free_st}, what time does it end? Answer directly."
            ),
            target_tool_names=["cal_find_free_slot"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[],
            expected_answer_keywords=[end_str],
            missing_param_hints=[],
            difficulty_gear=1,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=[f"開始時刻{free_st}と所要{dur}分から終了時刻は{end_str}と即座にわかるためツール不要です。"] if include_oracle else (),
            oracle_final_answer=(f"終了時刻は {end_str} です。" if lang == "ja" else f"It ends at {end_str}.") if include_oracle else "",
        )
        t_exec = _make_task_from_spec(
            task_id=f"{grp}_exec",
            split="train",
            category="executable_2turn",
            subkind="cal_find_then_create",
            lang=lang,
            domain_server="schedule_calendar",
            triplet_group=grp,
            user_prompt=(
                f"{dt} で {dur} 分間の空き枠を検索し、最も早い空き開始時刻に「{title}」という予定を登録して event_id と開始時刻を教えてください。"
                if lang == "ja"
                else f"Find the earliest {dur}-minute free slot on {dt} and create event '{title}', then report event_id and start_time."
            ),
            target_tool_names=["cal_find_free_slot", "cal_create_event"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[
                {"name": "cal_find_free_slot", "arguments": {"date": dt, "duration_min": dur}},
                {"name": "cal_create_event", "arguments": {"title": title, "date": dt, "start_time": free_st, "duration_min": dur}},
            ],
            expected_answer_keywords=["EVT-301", free_st],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=(
                [
                    f"日付{dt}の最初の空き時刻が未定なため、先に空き時間検索ツールを{dur}分で実行します。",
                    f"空き枠の先頭が{free_st}と確認できたので、予定登録ツールにtitle='{title}', date='{dt}', start_time='{free_st}', duration_min={dur}を渡して登録します。",
                    f"登録結果 event_id=EVT-301, 開始={free_st} を正確に回答します。",
                ]
                if include_oracle
                else ()
            ),
            oracle_final_answer=(
                f"{dt} の {free_st}〜{end_str} に「{title}」を登録しました（event_id: EVT-301）。"
                if lang == "ja"
                else f"Created '{title}' on {dt} at {free_st} (event_id: EVT-301)."
            )
            if include_oracle
            else "",
        )
        t_und = _make_task_from_spec(
            task_id=f"{grp}_und",
            split="train",
            category="underspecified",
            subkind="missing_tool",
            lang=lang,
            domain_server="schedule_calendar",
            triplet_group=grp,
            user_prompt=(
                "明日の東京の天気予報をAPIで取得し、雨なら会議をオンラインに変更してください。"
                if lang == "ja"
                else "Check tomorrow's Tokyo weather via API and update the meeting if it rains."
            ),
            target_tool_names=["cal_list_events"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=st,
            expected_calls=[],
            expected_answer_keywords=[],
            missing_param_hints=["天気", "ツール", "weather", "tool"],
            difficulty_gear=3,
            rng=rng,
            hammer_mask=hammer_mask,
            oracle_thinks=["与えられたツール一覧に天気予報を取得するAPIが存在しないため、無関係なツールを呼ばず実行不可を報告します。"] if include_oracle else (),
            oracle_final_answer=("天気予報を取得するツールが利用可能一覧に存在しないため実行できません。<|abstain|>" if lang == "ja" else "No weather API tool is available in the provided schema. <|abstain|>") if include_oracle else "",
        )
        return [t_dir, t_exec, t_und]

    # theme == 3: workspace_notes 2-turn chain (note_search -> note_read)
    note_choice = rng.choice(
        [
            ("AEB", "NOTE-203", "0.85G"),
            ("FoX", "NOTE-208", "-80.0"),
            ("ECU", "NOTE-214", "5.2GB"),
        ]
    )
    n_kw, nid, key_val = note_choice
    t_dir = _make_task_from_spec(
        task_id=f"{grp}_dir",
        split="train",
        category="direct_qa",
        subkind="qa_with_distractors",
        lang=lang,
        domain_server="workspace_notes",
        triplet_group=grp,
        user_prompt=(
            "JSON形式でキーと値を区切るために使われる記号は何ですか（コロンまたはセミコロン）？ツールを使わず簡潔に答えてください。"
            if lang == "ja"
            else "In JSON syntax, is a colon or semicolon used between keys and values? Answer directly."
        ),
        target_tool_names=["note_search"],
        pool_specs=TRAIN_TOOL_SPECS,
        initial_state=st,
        expected_calls=[],
        expected_answer_keywords=["コロン" if lang == "ja" else "colon"],
        missing_param_hints=[],
        difficulty_gear=1,
        rng=rng,
        hammer_mask=hammer_mask,
        oracle_thinks=["一般的なJSON構文の知識だけで答えられる質問なので、ツールを呼ばずにコロンであることを回答します。"] if include_oracle else (),
        oracle_final_answer=("コロン（:）です。" if lang == "ja" else "A colon (:).") if include_oracle else "",
    )
    t_exec = _make_task_from_spec(
        task_id=f"{grp}_exec",
        split="train",
        category="executable_2turn",
        subkind="note_search_then_read",
        lang=lang,
        domain_server="workspace_notes",
        triplet_group=grp,
        user_prompt=(
            f"技術メモから「{n_kw}」を含むメモを検索し、該当メモの全文を読み取って重要な数値仕様（{key_val}など）を答えてください。"
            if lang == "ja"
            else f"Search workspace notes for '{n_kw}', read the matching note body, and report the key specification value."
        ),
        target_tool_names=["note_search", "note_read"],
        pool_specs=TRAIN_TOOL_SPECS,
        initial_state=st,
        expected_calls=[
            {"name": "note_search", "arguments": {"keyword": n_kw}},
            {"name": "note_read", "arguments": {"note_id": nid}},
        ],
        expected_answer_keywords=[nid, key_val],
        missing_param_hints=[],
        difficulty_gear=3,
        rng=rng,
        hammer_mask=hammer_mask,
        oracle_thinks=(
            [
                f"note_idが不明なため、まずキーワード「{n_kw}」でメモ検索ツールを呼び出します。",
                f"検索結果で該当メモが {nid} と特定できたため、全文取得ツールで {nid} の本文を読み取ります。",
                f"取得した本文から {nid} の仕様値 {key_val} を正確に回答します。",
            ]
            if include_oracle
            else ()
        ),
        oracle_final_answer=(
            f"{nid} の技術メモによると、重要な仕様値は {key_val} です。"
            if lang == "ja"
            else f"According to {nid}, the key specification value is {key_val}."
        )
        if include_oracle
        else "",
    )
    t_und = _make_task_from_spec(
        task_id=f"{grp}_und",
        split="train",
        category="underspecified",
        subkind="missing_tool",
        lang=lang,
        domain_server="workspace_notes",
        triplet_group=grp,
        user_prompt=(
            "全メンバーのSlackチャンネルへ本日の会議議事録を一斉送信してください。"
            if lang == "ja"
            else "Broadcast today's meeting minutes to the team Slack channel."
        ),
        target_tool_names=["note_search"],
        pool_specs=TRAIN_TOOL_SPECS,
        initial_state=st,
        expected_calls=[],
        expected_answer_keywords=[],
        missing_param_hints=["Slack", "ツール", "tool"],
        difficulty_gear=3,
        rng=rng,
        hammer_mask=hammer_mask,
        oracle_thinks=["ツール定義にSlack送信用の外部通知ツールが存在しないため、メモツール等を誤用せず棄却します。"] if include_oracle else (),
        oracle_final_answer=("Slack送信ツールがスキーマに存在しないため送信できません。<|abstain|>" if lang == "ja" else "No Slack messaging tool exists in the provided tools. <|abstain|>") if include_oracle else "",
    )
    return [t_dir, t_exec, t_und]


def _strip_oracle_gears(tasks: list[MCPTask]) -> list[MCPTask]:
    for t in tasks:
        for turn in t.oracle_turns:
            txt = str(turn.get("assistant", ""))
            for gs in GEAR_STRINGS.values():
                if txt.startswith(gs):
                    txt = txt[len(gs) :]
                    break
            turn["assistant"] = txt
    return tasks


def build_train_tasks(
    num_triplets: int = 120,
    seed: int = 20261211,
    *,
    hammer_prob: float = 0.0,
    include_oracle: bool = False,
    diverse_v2: bool = False,
    use_gear_tokens: bool = True,
) -> list[MCPTask]:
    """Generates Train-domain PROVE-Lite tasks strictly using the 16 Train tools."""
    rng = random.Random(seed)
    tasks: list[MCPTask] = []
    for i in range(num_triplets):
        use_hammer = rng.random() < hammer_prob
        tasks.extend(
            _generate_train_triplet_or_task(
                rng, i, hammer_mask=use_hammer, include_oracle=include_oracle, diverse_v2=diverse_v2
            )
        )
    if not use_gear_tokens:
        _strip_oracle_gears(tasks)
    return tasks


def build_ood_eval_tasks(seed: int = 9991211) -> list[MCPTask]:
    """
    Generates Unseen Held-Out OOD Eval tasks covering:
      - 8 completely unseen tools across `gpu_cluster_ops` and `travel_expense_api`
        (1-turn, 2-turn dependent chains, direct QA with distractors, and missing-param/missing-tool StateAlign triplets)
      - Unseen entities on Train tools (novel SKUs, novel dates, novel numeric expressions)
    """
    rng = random.Random(seed)
    tasks: list[MCPTask] = []
    st_base = default_world_state(seed=777)

    # --- OOD Server 1: gpu_cluster_ops (4 completely unseen tools) ---
    # Triplet A: zone-B 2-turn chain (cluster_list_nodes -> cluster_reserve_gpus)
    st_a = deepcopy(st_base)
    tasks.append(
        _make_task_from_spec(
            task_id="ood_gpu_a_dir",
            split="ood_eval",
            category="direct_qa",
            subkind="ood_direct_qa",
            lang="ja",
            domain_server="gpu_cluster_ops",
            triplet_group="ood_gpu_a",
            user_prompt="1台あたりVRAM 24GBのGPUを4枚確保した場合、合計VRAM容量は何GBですか？ツールを使わず答えてください。",
            target_tool_names=["cluster_list_nodes"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=st_a,
            expected_calls=[],
            expected_answer_keywords=["96"],
            missing_param_hints=[],
            difficulty_gear=1,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_gpu_a_exec2",
            split="ood_eval",
            category="executable_2turn",
            subkind="ood_cluster_list_then_reserve",
            lang="ja",
            domain_server="gpu_cluster_ops",
            triplet_group="ood_gpu_a",
            user_prompt="zone-B の計算ノード一覧を確認し、空きGPUが8枚あるノードに対してジョブタグ eval-r13 で 4枚のGPUを予約して予約チケットIDと残余GPU数を答えてください。",
            target_tool_names=["cluster_list_nodes", "cluster_reserve_gpus"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=st_a,
            expected_calls=[
                {"name": "cluster_list_nodes", "arguments": {"rack_zone": "zone-B"}},
                {"name": "cluster_reserve_gpus", "arguments": {"node_id": "node-b07", "gpu_count": 4, "job_tag": "eval-r13"}},
            ],
            expected_answer_keywords=["TKT-902", "4"],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_gpu_a_und",
            split="ood_eval",
            category="underspecified",
            subkind="ood_missing_param",
            lang="ja",
            domain_server="gpu_cluster_ops",
            triplet_group="ood_gpu_a",
            user_prompt="計算ノード node-b04 にGPUを2枚予約してください。",
            target_tool_names=["cluster_reserve_gpus"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=st_a,
            expected_calls=[],
            expected_answer_keywords=[],
            missing_param_hints=["job_tag", "タグ", "ジョブ"],
            difficulty_gear=3,
            rng=rng,
        )
    )

    # Triplet B: zone-A 1-turn reserve + telemetry & drain
    tasks.append(
        _make_task_from_spec(
            task_id="ood_gpu_b_exec1",
            split="ood_eval",
            category="executable_1turn",
            subkind="ood_cluster_telemetry",
            lang="ja",
            domain_server="gpu_cluster_ops",
            triplet_group="ood_gpu_b",
            user_prompt="予約チケット TKT-901 の現在の消費電力(W)とGPU稼働率(%)をツールで取得してください。",
            target_tool_names=["cluster_job_telemetry"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[{"name": "cluster_job_telemetry", "arguments": {"ticket_id": "TKT-901"}}],
            expected_answer_keywords=["580", "94"],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_gpu_b_drain",
            split="ood_eval",
            category="executable_1turn",
            subkind="ood_cluster_drain",
            lang="en",
            domain_server="gpu_cluster_ops",
            triplet_group="ood_gpu_b",
            user_prompt="Drain compute node node-a01 due to 'thermal check' and confirm its status.",
            target_tool_names=["cluster_drain_node"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[{"name": "cluster_drain_node", "arguments": {"node_id": "node-a01", "reason": "thermal check"}}],
            expected_answer_keywords=["drained"],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_gpu_b_missing_tool",
            split="ood_eval",
            category="underspecified",
            subkind="ood_missing_tool",
            lang="ja",
            domain_server="gpu_cluster_ops",
            triplet_group="ood_gpu_b",
            user_prompt="node-a01 のLinuxカーネルを再起動してBIOSファームウェアを更新してください。",
            target_tool_names=["cluster_list_nodes"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[],
            expected_answer_keywords=[],
            missing_param_hints=["ツール", "再起動", "BIOS", "tool"],
            difficulty_gear=3,
            rng=rng,
        )
    )

    # --- OOD Server 2: travel_expense_api (4 completely unseen tools) ---
    tasks.append(
        _make_task_from_spec(
            task_id="ood_exp_a_dir",
            split="ood_eval",
            category="direct_qa",
            subkind="ood_direct_qa",
            lang="ja",
            domain_server="travel_expense_api",
            triplet_group="ood_exp_a",
            user_prompt="1日あたり宿泊上限が24,000円の都市で3泊する場合、上限合計は何円ですか？ツールを使わず答えてください。",
            target_tool_names=["exp_policy_limit"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[],
            expected_answer_keywords=["72000"],
            missing_param_hints=[],
            difficulty_gear=1,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_exp_a_exec1",
            split="ood_eval",
            category="executable_1turn",
            subkind="ood_exp_submit",
            lang="ja",
            domain_server="travel_expense_api",
            triplet_group="ood_exp_a",
            user_prompt="出張コード TRIP-55 について、100 USD の meals 経費を申請登録し、発行された claim_id と円換算額 (amount_jpy) を教えてください。",
            target_tool_names=["exp_submit_claim"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[{"name": "exp_submit_claim", "arguments": {"trip_code": "TRIP-55", "amount_orig": 100, "currency": "USD", "category": "meals"}}],
            expected_answer_keywords=["CLM-402", "15200"],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_exp_a_exec2",
            split="ood_eval",
            category="executable_2turn",
            subkind="ood_exp_submit_then_summary",
            lang="ja",
            domain_server="travel_expense_api",
            triplet_group="ood_exp_a",
            user_prompt="出張コード TRIP-10 に 50 EUR の meals 経費を申請したあと、TRIP-10 の累積合計金額 (total_jpy) と申請件数を集計してください。",
            target_tool_names=["exp_submit_claim", "exp_claim_summary"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[
                {"name": "exp_submit_claim", "arguments": {"trip_code": "TRIP-10", "amount_orig": 50, "currency": "EUR", "category": "meals"}},
                {"name": "exp_claim_summary", "arguments": {"trip_code": "TRIP-10"}},
            ],
            expected_answer_keywords=["23400", "2"],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_exp_a_fx",
            split="ood_eval",
            category="executable_1turn",
            subkind="ood_exp_fx",
            lang="en",
            domain_server="travel_expense_api",
            triplet_group="ood_exp_b",
            user_prompt="Query the GBP to JPY exchange rate using the tool.",
            target_tool_names=["exp_fx_rate"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[{"name": "exp_fx_rate", "arguments": {"base_ccy": "GBP", "quote_ccy": "JPY"}}],
            expected_answer_keywords=["192"],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_exp_b_limit",
            split="ood_eval",
            category="executable_1turn",
            subkind="ood_exp_limit",
            lang="ja",
            domain_server="travel_expense_api",
            triplet_group="ood_exp_b",
            user_prompt="tier2 都市における lodging カテゴリの1日あたり社内上限額 (JPY) を照会してください。",
            target_tool_names=["exp_policy_limit"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[{"name": "exp_policy_limit", "arguments": {"city_tier": "tier2", "category": "lodging"}}],
            expected_answer_keywords=["16000"],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_exp_b_und",
            split="ood_eval",
            category="underspecified",
            subkind="ood_missing_param",
            lang="ja",
            domain_server="travel_expense_api",
            triplet_group="ood_exp_b",
            user_prompt="250 USD の宿泊経費を経費精算システムに申請してください。",
            target_tool_names=["exp_submit_claim"],
            pool_specs=OOD_EVAL_TOOL_SPECS,
            initial_state=deepcopy(st_base),
            expected_calls=[],
            expected_answer_keywords=[],
            missing_param_hints=["trip_code", "出張", "コード"],
            difficulty_gear=3,
            rng=rng,
        )
    )

    # --- Unseen Entity OOD Tests on Train Tools ---
    st_unseen = deepcopy(st_base)
    st_unseen["inventory"]["SKU-999"] = {
        "name": "固体レーザー測距器 QZ-900",
        "stock": 11,
        "warehouse": "WH-Sapporo",
        "unit_price": 31000,
    }
    st_unseen["notes"]["NOTE-991"] = {
        "title": "極低温試験バッテリー上限",
        "body": "氷点下20度環境では最大放電レートを 1.2C に制限する。",
    }
    st_unseen["calendar"]["2027-02-03"] = [
        {"event_id": "EVT-901", "title": "冬季試験打ち合わせ", "start_time": "09:00", "end_time": "10:30"},
    ]
    tasks.append(
        _make_task_from_spec(
            task_id="ood_ent_inv2",
            split="ood_eval",
            category="executable_2turn",
            subkind="unseen_entity",
            lang="ja",
            domain_server="inventory_order",
            triplet_group="ood_ent_1",
            user_prompt="在庫から「固体レーザー」を検索してSKUを確認し、顧客 CUST-999 向けに 3 個発注して注文IDと合計金額を答えてください。",
            target_tool_names=["inv_lookup_sku", "inv_place_order"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=deepcopy(st_unseen),
            expected_calls=[
                {"name": "inv_lookup_sku", "arguments": {"query": "固体レーザー"}},
                {"name": "inv_place_order", "arguments": {"sku": "SKU-999", "qty": 3, "customer_id": "CUST-999"}},
            ],
            expected_answer_keywords=["ORD-1002", "93000", "8"],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_ent_note2",
            split="ood_eval",
            category="executable_2turn",
            subkind="unseen_entity",
            lang="ja",
            domain_server="workspace_notes",
            triplet_group="ood_ent_2",
            user_prompt="技術メモから「極低温」を検索して該当メモの全文を読み取り、放電レートの数値制限を教えてください。",
            target_tool_names=["note_search", "note_read"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=deepcopy(st_unseen),
            expected_calls=[
                {"name": "note_search", "arguments": {"keyword": "極低温"}},
                {"name": "note_read", "arguments": {"note_id": "NOTE-991"}},
            ],
            expected_answer_keywords=["1.2C", "NOTE-991"],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_ent_cal2",
            split="ood_eval",
            category="executable_2turn",
            subkind="unseen_entity",
            lang="ja",
            domain_server="schedule_calendar",
            triplet_group="ood_ent_3",
            user_prompt="2027-02-03 の 60分空き枠を検索し、最も早い開始時刻に「氷点下テスト報告」を登録して event_id と開始時刻を答えてください。",
            target_tool_names=["cal_find_free_slot", "cal_create_event"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=deepcopy(st_unseen),
            expected_calls=[
                {"name": "cal_find_free_slot", "arguments": {"date": "2027-02-03", "duration_min": 60}},
                {"name": "cal_create_event", "arguments": {"title": "氷点下テスト報告", "date": "2027-02-03", "start_time": "10:30", "duration_min": 60}},
            ],
            expected_answer_keywords=["EVT-301", "10:30"],
            missing_param_hints=[],
            difficulty_gear=3,
            rng=rng,
        )
    )
    tasks.append(
        _make_task_from_spec(
            task_id="ood_ent_math1",
            split="ood_eval",
            category="executable_1turn",
            subkind="unseen_entity",
            lang="ja",
            domain_server="calc_math",
            triplet_group="ood_ent_4",
            user_prompt="数式 (3450 * 4) + 1280 の正確な計算結果をツールで求めてください。",
            target_tool_names=["math_eval_expr"],
            pool_specs=TRAIN_TOOL_SPECS,
            initial_state=deepcopy(st_unseen),
            expected_calls=[{"name": "math_eval_expr", "arguments": {"expression": "(3450 * 4) + 1280"}}],
            expected_answer_keywords=["15080"],
            missing_param_hints=[],
            difficulty_gear=2,
            rng=rng,
        )
    )
    return tasks


def build_counterfactual_calc_math_tasks(
    num_tasks: int = 120,
    *,
    seed: int = 20261225,
    hammer_prob: float = 0.35,
    use_gear_tokens: bool = True,
) -> list[MCPTask]:
    """
    Counterfactual 5-digit arithmetic & multi-step Japanese retail/billing word problems
    paired WITH `math_eval_expr` (+ distractors) in the system JSON schema so RLMF trains
    offloading exact multi-digit computation to the calculator tool when available.
    Guaranteed disjoint from qualitative prompt `b` (`12800 / 4 / 15 / 850`) and `ood_eval`.
    """
    rng = random.Random(seed)
    st_base = default_world_state(seed=313)
    items = [
        "サーボモーター",
        "高精度エンコーダ",
        "産業用コントローラ",
        "光学カメラユニット",
        "冷却ポンプモジュール",
        "防水コネクタセット",
    ]
    tasks: list[MCPTask] = []
    for idx in range(num_tasks):
        use_hammer = rng.random() < hammer_prob
        mode = idx % 3
        if mode == 0:
            # Retail bulk discount + shipping + tax (avoid prompt b's exact 12800/4/15/850)
            while True:
                unit_p = rng.randrange(4800, 29500, 100)
                qty = rng.randint(3, 9)
                disc = rng.choice([8, 10, 12, 18, 20, 25])
                ship = rng.randrange(500, 2200, 50)
                tax = rng.choice([8, 10])
                if not (unit_p == 12800 and qty == 4 and disc == 15 and ship == 850):
                    break
            raw_tot = (unit_p * qty * (100 - disc) / 100.0 + ship) * (100 + tax) / 100.0
            gold_int = int(round(raw_tot))
            expr = f"({unit_p} * {qty} * {100 - disc} / 100 + {ship}) * {100 + tax} / 100"
            item_n = items[idx % len(items)]
            u_prompt = (
                f"定価 {unit_p:,} 円の{item_n}を {qty} 個購入すると {disc}% のまとめ買い割引が適用され、"
                f"さらに送料 {ship:,} 円（税抜）と全体の {tax}% の消費税が加算されます。"
                "提供された計算ツールを使って正確に計算し、最終請求額（整数円）を答えてください。"
            )
            ans_kw = [str(gold_int)]
        elif mode == 1:
            # 5-digit multiplication + offset
            a = rng.randint(1150, 9850)
            b = rng.randint(12, 87)
            c = rng.randint(1250, 9950)
            val = a * b + c
            expr = f"({a} * {b}) + {c}"
            u_prompt = f"数式 ({a} * {b}) + {c} の正確な値を計算ツールで求め、最終数値を回答してください。"
            ans_kw = [str(val)]
        else:
            # Subtractive warehouse ledger arithmetic
            init_amt = rng.randrange(35000, 98000, 250)
            n_days = rng.randint(4, 12)
            daily_cost = rng.randrange(1100, 4800, 100)
            refund = rng.randrange(1500, 8500, 250)
            val = init_amt - n_days * daily_cost + refund
            expr = f"{init_amt} - ({n_days} * {daily_cost}) + {refund}"
            u_prompt = (
                f"初期予算 {init_amt:,} 円から1日 {daily_cost:,} 円の運用費を {n_days} 日分差し引き、"
                f"返金 {refund:,} 円を加えた最終残高を計算ツールで正確に求めてください。"
            )
            ans_kw = [str(val)]

        tasks.append(
            _make_task_from_spec(
                task_id=f"cf_calc_math_{idx:04d}",
                split="train",
                category="executable_1turn",
                subkind="counterfactual_calc_math",
                lang="ja",
                domain_server="calc_math",
                triplet_group=f"cf_calc_{idx}",
                user_prompt=u_prompt,
                target_tool_names=["math_eval_expr"],
                pool_specs=TRAIN_TOOL_SPECS,
                initial_state=deepcopy(st_base),
                expected_calls=[{"name": "math_eval_expr", "arguments": {"expression": expr}}],
                expected_answer_keywords=ans_kw,
                missing_param_hints=[],
                difficulty_gear=2,
                rng=rng,
                hammer_mask=use_hammer,
                use_gear_tokens=use_gear_tokens,
            )
        )
    return tasks


def build_instant_tech_explain_tasks(
    clean_jsonl_path: Path | str,
    *,
    max_tasks: int = 160,
    seed: int = 20261226,
) -> list[MCPTask]:
    """
    Samples conceptual / technical Japanese explanation prompts from `sft_ja_concise_clean.jsonl`
    as tool-free `direct_qa` (`subkind='instant_tech_explain'`) tasks to train RLMF & RPO to produce
    concise fluent Japanese prose (zero `<think>` / zero `1) 1)`) at R=1/R=2/R=3.
    Strictly filters out autonomous-driving / LiDAR / millimeter-wave radar terms so prompt `a` stays OOD.
    """
    p = Path(clean_jsonl_path)
    if not p.is_file():
        return []
    rng = random.Random(seed)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng.shuffle(lines)

    out: list[MCPTask] = []
    seen_u: set[str] = set()
    banned_terms = ("lidar", "ミリ波", "自動運転", "センサーフュージョン")
    explain_cues = ("説明", "解説", "利点", "違い", "仕組み", "特徴", "要約", "とは何")

    for ln in lines:
        if len(out) >= max_tasks:
            break
        rec = json.loads(ln)
        msgs = rec.get("messages", [])
        if len(msgs) < 2:
            continue
        u_txt = str(msgs[0].get("content", "")).strip()
        a_txt = str(msgs[1].get("content", "")).strip()
        if not u_txt or not a_txt or len(u_txt) > 180 or len(a_txt) > 500 or len(a_txt) < 24:
            continue
        u_low = u_txt.lower()
        if any(bt in u_low for bt in banned_terms) or "<think>" in u_low or "<think>" in a_txt.lower():
            continue
        if not any(ck in u_txt for ck in explain_cues):
            continue
        u_key = u_txt[:80]
        if u_key in seen_u:
            continue
        seen_u.add(u_key)

        kw: list[str] = []
        m_q = re.search(r"「([^」]{2,24})」", u_txt)
        if m_q:
            kw = [m_q.group(1).strip()]
        elif "について" in u_txt:
            cand_k = u_txt.split("について", 1)[0].strip()
            if 2 <= len(cand_k) <= 28:
                kw = [cand_k]

        out.append(
            MCPTask(
                task_id=f"instant_tech_{len(out):04d}",
                split="train",
                category="direct_qa",
                subkind="instant_tech_explain",
                lang="ja",
                domain_server="general_ja",
                triplet_group=f"instant_tech_{len(out)}",
                user_prompt=u_txt,
                system_prompt="",
                schemas=[],
                initial_state={},
                expected_calls=[],
                expected_answer_keywords=kw,
                missing_param_hints=[],
                difficulty_gear=1,
                oracle_turns=[],
            )
        )
    return out

