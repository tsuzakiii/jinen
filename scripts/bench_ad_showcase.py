from __future__ import annotations

import argparse
import collections
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import (  # noqa: E402
    DiffLoopLM,
    IncrementalDecodeSession,
    chunked_linear_ce,
    count_parameters,
    estimate_diff_loop_flops,
)
from eval_and_ablate import bootstrap_ci, load_checkpoint  # noqa: E402


CURATED_AD_JA_PROMPTS: list[dict[str, str]] = [
    # 7 Grounded In-Context Automotive Log / Spec Reading QA Prompts (Zero coined research jargon)
    {
        "id": "can_diag_log",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "車載ネットワーク診断",
        "title": "CAN通信診断ログからの異常ノード・原因特定",
        "prompt": (
            "以下の車載CANバス診断ログを読み、通信異常が発生しているノード名と推定原因を簡潔に答えてください。\n\n"
            "[診断ログ]\n"
            "- 10:02:11.040 Brake_ECU (ID:0x0A1): 正常 (周期10ms, エラー0)\n"
            "- 10:02:11.050 Steer_ECU (ID:0x0B2): 正常 (周期10ms, エラー0)\n"
            "- 10:02:11.085 RearRadar_R (ID:0x1C4): Bus-Off発生 (CRCエラー連続32回, コネクタ電圧3.1Vへ低下)\n"
            "- 10:02:11.100 FrontCam_M (ID:0x1D0): 正常 (周期33ms, エラー0)"
        ),
    },
    {
        "id": "weather_sensor_priority",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "悪天候センサー選択",
        "title": "濃霧・豪雨時の信頼度仕様表からの優先センサー判定",
        "prompt": (
            "以下の悪天候時センサー信頼度テーブルに基づき、濃霧（視程30m）かつ豪雨の環境で前方車両の距離計測に最優先で使うべきセンサーと、除外すべきセンサーを答えてください。\n\n"
            "[センサー信頼度仕様]\n"
            "- 単眼カメラ: 晴天=高 / 豪雨=低 / 濃霧=極低（視界不良で検出不可）\n"
            "- 近赤外LiDAR: 晴天=高 / 豪雨=中 / 濃霧=低（水滴によるレーザー散乱）\n"
            "- 77GHzミリ波レーダー: 晴天=中 / 豪雨=高 / 濃霧=高（電波透過性が高く距離・相対速度が安定）"
        ),
    },
    {
        "id": "aeb_ttc_decision",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "衝突被害軽減ブレーキ",
        "title": "先行車急減速テレメトリとTTC閾値からのAEB作動判定",
        "prompt": (
            "以下のAEB（衝突被害軽減ブレーキ）作動仕様と現在の車両テレメトリから、現在どの制御段階を作動させるべきか理由とともに答えてください。\n\n"
            "[作動仕様]\n"
            "- TTC（衝突余裕時間）= 車間距離 ÷ 相対速度\n"
            "- TTC 2.5秒以下: 前方衝突警報（FCW）\n"
            "- TTC 1.6秒以下: 予備制動（緩減速）\n"
            "- TTC 1.0秒以下: 緊急自動ブレーキ（最大減速）\n"
            "[現在テレメトリ]\n"
            "車間距離: 18.0m / 相対速度（接近）: 20.0m/s（TTC = 0.90秒） / ドライバー制動入力: なし"
        ),
    },
    {
        "id": "ecu_memory_budget",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "車載ECUリソース設計",
        "title": "統合ECUメモリ配分表からの上限超過ボトルネック特定",
        "prompt": (
            "以下の車載統合ECUメモリ使用量レポートを見て、メモリ上限（8.0GB）を超過している最大の要因項目と超過量を答えてください。\n\n"
            "[ECUメモリ計測値（上限 8.0GB）]\n"
            "- OS・通信ミドルウェア: 0.9GB\n"
            "- カメラ物体検出ネットワーク重み: 1.4GB\n"
            "- マルチストリーム推論KVキャッシュ（8カメラ分）: 5.8GB\n"
            "- 経路計画・制御バッファ: 0.7GB\n"
            "（合計使用量: 8.8GB）"
        ),
    },
    {
        "id": "hdr_tunnel_log",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "車載カメラ露光制御",
        "title": "トンネル出口露光ログからの白飛び区間と復旧設定の要約",
        "prompt": (
            "以下の車載カメラ露光ログから、白飛びにより信号機認識が失敗した時刻区間と、認識復旧に有効だった設定変更を簡潔に答えてください。\n\n"
            "[カメラ露光ログ]\n"
            "- 14:15:02.0 (トンネル内): 単一露光 16ms / 輝度正常 / 信号認識: 対象なし\n"
            "- 14:15:04.5〜14:15:05.2 (トンネル出口): 単一露光 16ms / 飽和画素率 84%（白飛び発生） / 信号認識: 失敗\n"
            "- 14:15:05.3 (出口通過中): HDR多重露光（短露光0.5ms＋長露光8ms）へ切替 / 飽和画素率 3% / 信号認識: 成功（青信号）"
        ),
    },
    {
        "id": "odd_mrm_rule",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "運行設計領域・安全縮退",
        "title": "ODD気象・路面ルールからのMRM（最小リスクマヌーバ）移行判定",
        "prompt": (
            "以下の自動運転ODD（運行設計領域）運用ルールに照らして、現在の走行環境でシステムが取るべき動作を答えてください。\n\n"
            "[ODD運用ルール]\n"
            "- 条件A: 降水量 20mm/h未満 かつ 風速 15m/s未満（路面凍結なし）→ 自動運転継続（最高80km/h）\n"
            "- 条件B: 降水量 20〜30mm/h（路面凍結なし）→ 速度上限50km/hへ制限して自動運転継続\n"
            "- 条件C: 降水量 30mm/h超 または 路面凍結検知 → ドライバーへ権限移譲要求を発出し、応答がない場合は最小リスクマヌーバ（路肩への安全減速停止）を実行\n"
            "[現在の走行環境]\n"
            "降水量: 12mm/h / 風速: 8m/s / 外気温: -3℃ / 路面状態センサー: ブラックアイスバーン（路面凍結）検知"
        ),
    },
    {
        "id": "v2x_blindspot_alert",
        "kind": "grounded_log_qa",
        "badge": "文脈読解・車載ログ診断",
        "category": "V2X協調安全",
        "title": "路側機V2X死角アラートからの危険対象と推奨行動の読み取り",
        "prompt": (
            "以下の路側機（RSU）から受信したV2X交差点警戒パケットの内容を読み、死角から接近している危険対象と自車への推奨行動を簡潔にまとめてください。\n\n"
            "[V2X受信パケット #RSU-408]\n"
            "- 交差点: 市役所前北（左方ビル死角あり）\n"
            "- 検出対象: 電動自転車（左方交差道路から時速22kmで進入中、交差点到着予測1.8秒後）\n"
            "- 通信遅延: 18ms（有効期限内）\n"
            "- 推奨行動: 停止線手前で時速15km以下へ減速し一時停止準備"
        ),
    },
    # 5 Foundational Engineering & General Japanese Explanation Prompts
    {
        "id": "multi_sensor_reason",
        "kind": "foundational_ja",
        "badge": "基礎技術・日本語説明",
        "category": "センサーフュージョン基礎",
        "title": "カメラとレーダーなど複数種類のセンサーを組み合わせる理由",
        "prompt": "自動運転車でカメラやレーダーなど特性の異なる複数のセンサーを組み合わせて使う主な理由を簡潔に説明してください。",
    },
    {
        "id": "gps_urban_tunnel_error",
        "kind": "foundational_ja",
        "badge": "基礎技術・日本語説明",
        "category": "測位・ナビゲーション基礎",
        "title": "トンネル内や高層ビル街でGPS測位誤差が大きくなる理由",
        "prompt": "自動車がトンネルの中や高層ビルが立ち並ぶ都市部を走行するとき、GPSによる位置測定の誤差が大きくなったり受信できなくなったりする理由を説明してください。",
    },
    {
        "id": "abs_braking_role",
        "kind": "foundational_ja",
        "badge": "基礎技術・日本語説明",
        "category": "車両安全制御基礎",
        "title": "急ブレーキ時におけるABS（アンチロック・ブレーキ・システム）の役割",
        "prompt": "自動車のABS（アンチロック・ブレーキ・システム）は、滑りやすい路面での急ブレーキ時にどのような現象を防ぎ、どのような安全上の効果をもたらしますか。",
    },
    {
        "id": "embedded_memory_benefit",
        "kind": "foundational_ja",
        "badge": "基礎技術・日本語説明",
        "category": "組込みソフトウェア基礎",
        "title": "車載・組込み機器でメモリ使用量を小さく抑えるメリット",
        "prompt": "自動車の制御コンピュータ（ECU）などの組込みシステムにおいて、ソフトウェアのメモリ使用量を小さく抑えることにはどのようなメリットがありますか。",
    },
    {
        "id": "night_rain_pedestrian",
        "kind": "foundational_ja",
        "badge": "基礎技術・日本語説明",
        "category": "夜間・悪天候認識基礎",
        "title": "夜間や雨天時に車載カメラでの歩行者認識が難しくなる理由",
        "prompt": "夜間や雨の日の道路において、車載カメラによる歩行者の認識が昼間の晴天時より難しくなる主な理由を説明してください。",
    },
]


JA_AD_MQAR_SENSORS: list[tuple[str, str]] = [
    ("CAN_101", "【CAN_101】車速="),
    ("CAN_204", "【CAN_204】操舵角="),
    ("LIDAR_03", "【LIDAR_03】車間="),
    ("RADAR_07", "【RADAR_07】相対速="),
    ("CAM_02", "【CAM_02】輝度="),
    ("ECU_09", "【ECU_09】温度="),
    ("BMS_11", "【BMS_11】充電率="),
    ("IMU_05", "【IMU_05】横加速度="),
    ("V2X_08", "【V2X_08】通信遅延="),
    ("BRK_06", "【BRK_06】制動液圧="),
    ("EPS_04", "【EPS_04】操舵トルク="),
    ("GNSS_12", "【GNSS_12】捕捉衛星="),
]


def compute_exact_kv_cache_bytes_per_token(model: DiffLoopLM, active_loops: int | None = None, bf16: bool = True) -> dict[str, int]:
    """
    Computes exact per-token KV cache bytes allocated during autoregressive decoding (`IncrementalDecodeSession`).
    """
    cfg = model.config
    loops = cfg.num_loops if active_loops is None else active_loops
    if cfg.use_loop_shared_mla:
        kv_write_layers = cfg.begin_layers + cfg.middle_layers + cfg.end_layers
    else:
        kv_write_layers = cfg.begin_layers + cfg.middle_layers * loops + cfg.end_layers
    eff_layers = cfg.begin_layers + cfg.middle_layers * loops + cfg.end_layers
    elem_bytes = 2 if bf16 else 4

    if cfg.kv_mode == "tala_mla":
        base_b = cfg.tala_base_dim * elem_bytes
        stage_mult = 2 if cfg.use_canon_qk else 1
        per_layer_kv_b = (stage_mult * cfg.tala_stage_dim + cfg.tala_rope_dim) * elem_bytes
        pure_kv = base_b + kv_write_layers * per_layer_kv_b
    else:
        pure_kv = kv_write_layers * 2 * cfg.n_kv_heads * cfg.head_dim * elem_bytes

    q_per_kv = (cfg.n_heads // cfg.n_kv_heads) + (1 if cfg.attn_mode == "asym_diff" else 0)
    total_q_heads = cfg.n_kv_heads * q_per_kv
    fox_b = (kv_write_layers * total_q_heads * 4) if cfg.use_fox else 0
    return {
        "effective_layers": eff_layers,
        "kv_write_slots": kv_write_layers,
        "pure_kv_bytes_per_token": pure_kv,
        "fox_state_bytes_per_token": fox_b,
        "total_cache_bytes_per_token": pure_kv + fox_b,
    }


@torch.no_grad()
def _populate_session_via_b1_prefill(
    model: DiffLoopLM,
    sess: IncrementalDecodeSession,
    prompt_ids: torch.Tensor,
    *,
    dec_dtype: torch.dtype,
    device: str,
    active_loops: int | None,
    offload_engram: bool,
) -> torch.Tensor:
    """
    Populates `sess` (`B >= 8`, `T_p >= 1024`) by running one genuine `B=1` `prefill()` on `prompt_ids[:1]`
    and broadcasting the resulting trained-model KV latents and `FoX` `cum_c` decay profiles across `B`.
    Avoids sequential multi-chunk `B * T_p` prefill while preserving real `FoX` pruning & Peak Decode VRAM.
    """
    bsz, prompt_len = prompt_ids.shape
    b1_sess = IncrementalDecodeSession(
        model,
        batch_size=1,
        max_seq_len=sess.max_seq_len,
        active_loops=active_loops,
        dtype=dec_dtype,
        device=device,
        use_cuda_graph=False,
        offload_engram_to_cpu=offload_engram,
    )
    logits_1 = b1_sess.prefill(prompt_ids[:1, :prompt_len], last_token_only=True)

    if sess.c_base_cache is not None and b1_sess.c_base_cache is not None:
        sess.c_base_cache[:, :prompt_len, :].copy_(b1_sess.c_base_cache[:, :prompt_len, :].expand(bsz, -1, -1))
    for dst, src in zip(sess.s_stage_caches, b1_sess.s_stage_caches):
        dst[:, :prompt_len, :].copy_(src[:, :prompt_len, :].expand(bsz, -1, -1))
    for dst, src in zip(sess.s_stage_v_caches, b1_sess.s_stage_v_caches):
        dst[:, :prompt_len, :].copy_(src[:, :prompt_len, :].expand(bsz, -1, -1))
    for dst, src in zip(sess.k_pe_caches, b1_sess.k_pe_caches):
        dst[:, :prompt_len, :].copy_(src[:, :prompt_len, :].expand(bsz, -1, -1))
    for dst, src in zip(sess.k_caches, b1_sess.k_caches):
        dst[:, :prompt_len, :, :].copy_(src[:, :prompt_len, :, :].expand(bsz, -1, -1, -1))
    for dst, src in zip(sess.v_caches, b1_sess.v_caches):
        dst[:, :prompt_len, :, :].copy_(src[:, :prompt_len, :, :].expand(bsz, -1, -1, -1))
    for dst, src in zip(sess.cum_c_caches, b1_sess.cum_c_caches):
        dst[:, :, :prompt_len].copy_(src[:, :, :prompt_len].expand(bsz, -1, -1))
    for dst, src in zip(sess.running_c, b1_sess.running_c):
        dst.copy_(src.expand(bsz, -1))
    for dst, src in zip(sess.prev_loop_exits, b1_sess.prev_loop_exits):
        dst.copy_(src.expand(bsz, -1, -1))
    for dst, src in zip(sess.canon_qk_prev1, b1_sess.canon_qk_prev1):
        dst.copy_(src.expand(bsz, -1, -1))
    for dst, src in zip(sess.canon_qk_prev2, b1_sess.canon_qk_prev2):
        dst.copy_(src.expand(bsz, -1, -1))
    if sess._engram_prev_ids_cpu is not None and b1_sess._engram_prev_ids_cpu is not None:
        sess._engram_prev_ids_cpu.copy_(b1_sess._engram_prev_ids_cpu.expand(bsz, -1))
    if sess._engram_prev_ids_dev is not None and b1_sess._engram_prev_ids_dev is not None:
        sess._engram_prev_ids_dev.copy_(b1_sess._engram_prev_ids_dev.expand(bsz, -1))

    sess.pos = prompt_len
    logits_out = logits_1.expand(bsz, -1, -1).contiguous()
    del b1_sess
    return logits_out


@torch.no_grad()
def _time_single_decode_point(
    model: DiffLoopLM,
    device: str,
    *,
    batch_size: int,
    prompt_len: int,
    warmup_steps: int,
    timed_steps: int,
    active_loops: int | None,
    ja_chars_per_token: float,
    offload_engram_to_cpu: bool | None = None,
) -> dict[str, Any]:
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dec_dtype = torch.bfloat16 if is_cuda else torch.float32
    eff_warmup = max(warmup_steps, 96) if (is_cuda and batch_size == 1) else warmup_steps
    max_seq = prompt_len + eff_warmup + timed_steps + 8
    v_sz = model.config.vocab_size
    offload_eng = bool(is_cuda and model.config.use_engram) if offload_engram_to_cpu is None else bool(offload_engram_to_cpu)

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if batch_size == 1:
            # Prime GPU to steady P0 boost clock before B=1 microsecond timing
            _a = torch.randn((2048, 2048), device=device, dtype=dec_dtype)
            _b = torch.randn((2048, 2048), device=device, dtype=dec_dtype)
            for _ in range(64):
                _c = _a @ _b
            torch.cuda.synchronize()
            del _a, _b, _c
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    try:
        sess = IncrementalDecodeSession(
            model,
            batch_size=batch_size,
            max_seq_len=max_seq,
            active_loops=active_loops,
            dtype=dec_dtype,
            device=device,
            use_cuda_graph=is_cuda,
            offload_engram_to_cpu=offload_eng,
        )
        cb = sess.cache_bytes()
        if batch_size >= 8 and prompt_len >= 1024:
            prompt_ids = torch.randint(10, v_sz, (1, prompt_len), device=device, dtype=torch.long)
            logits = _populate_session_via_b1_prefill(
                model,
                sess,
                prompt_ids.expand(batch_size, -1),
                dec_dtype=dec_dtype,
                device=device,
                active_loops=active_loops,
                offload_engram=offload_eng,
            )
        else:
            prompt_ids = torch.randint(10, v_sz, (batch_size, prompt_len), device=device, dtype=torch.long)
            logits = sess.prefill(prompt_ids, last_token_only=True)
        nxt = logits[:, -1:, :].argmax(dim=-1)
        del prompt_ids, logits

        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        # Explicit warmup (captures CUDA Graph + clears GPU clock ramp + warms caches)
        for _ in range(eff_warmup):
            step_lg = sess.decode_step(nxt)
            nxt = step_lg[:, -1:, :].argmax(dim=-1)

        if is_cuda:
            torch.cuda.synchronize()
            alloc_mb = torch.cuda.memory_allocated() / (1024**2)
        else:
            alloc_mb = 0.0
        t0 = time.perf_counter()

        for _ in range(timed_steps):
            step_lg = sess.decode_step(nxt)
            nxt = step_lg[:, -1:, :].argmax(dim=-1)

        if is_cuda:
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        peak_decode_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if is_cuda else 0.0

        ms_per_step = (dt * 1000.0) / float(timed_steps)
        tok_per_sec = (batch_size * timed_steps) / dt
        out = {
            "batch_size": batch_size,
            "context_length": prompt_len,
            "latency_ms_per_token": round(ms_per_step, 3),
            "tokens_per_sec": round(tok_per_sec, 1),
            "ja_chars_per_sec": round(tok_per_sec * ja_chars_per_token, 1),
            "pure_kv_cache_mb": round(cb["kv_cache_bytes_total"] / (1024**2), 1),
            "total_kv_cache_mb": round(cb["total_cache_bytes"] / (1024**2), 1),
            "allocated_vram_mb": round(alloc_mb, 1),
            "peak_vram_mb": round(peak_decode_mb, 1),
            "peak_decode_vram_mb": round(peak_decode_mb, 1),
            "cuda_graphed": bool(is_cuda),
            "oom": False,
        }
        del sess
        if is_cuda:
            torch.cuda.empty_cache()
        return out
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            if is_cuda:
                torch.cuda.empty_cache()
            return {
                "batch_size": batch_size,
                "context_length": prompt_len,
                "oom": True,
            }
        raise


@torch.no_grad()
def benchmark_warmed_up_decode(
    model: DiffLoopLM,
    device: str,
    *,
    active_loops: int | None = None,
    ja_chars_per_token: float = 1.65,
    prompt_len: int = 256,
    warmup_steps: int = 32,
    timed_steps: int = 64,
    batch_sizes: tuple[int, ...] = (1, 32, 64),
    vram_kv_budget_gb: float = 8.0,
) -> dict[str, Any]:
    """
    Warmed-up decode benchmark (`32` warmup steps + CUDA Graph + `torch.cuda.synchronize()` before `perf_counter()`),
    using `last_token_only=True` prefill so VRAM reflects genuine KV-cache + decode steady state.
    """
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dec_dtype = torch.bfloat16 if is_cuda else torch.float32
    orig_dtype = next(model.parameters()).dtype
    kv_accounting = compute_exact_kv_cache_bytes_per_token(model, active_loops=active_loops, bf16=is_cuda)
    results_by_b: dict[str, Any] = {}

    try:
        if dec_dtype != orig_dtype:
            model.to(dtype=dec_dtype)

        for bsz in batch_sizes:
            if not is_cuda and bsz > 4:
                continue
            results_by_b[f"B{bsz}"] = _time_single_decode_point(
                model,
                device,
                batch_size=bsz,
                prompt_len=prompt_len,
                warmup_steps=warmup_steps,
                timed_steps=timed_steps,
                active_loops=active_loops,
                ja_chars_per_token=ja_chars_per_token,
            )
    finally:
        if next(model.parameters()).dtype != orig_dtype:
            model.to(dtype=orig_dtype)
        if is_cuda:
            torch.cuda.empty_cache()

    budget_bytes = int(vram_kv_budget_gb * (1024**3))
    bpt_pure = max(1, kv_accounting["pure_kv_bytes_per_token"])
    bpt_tot = max(1, kv_accounting["total_cache_bytes_per_token"])
    capacity = {
        "kv_budget_gb": vram_kv_budget_gb,
        "max_concurrent_streams_ctx4096_pure_kv": budget_bytes // (4096 * bpt_pure),
        "max_concurrent_streams_ctx4096_total_cache": budget_bytes // (4096 * bpt_tot),
        "max_context_tokens_b32_pure_kv": budget_bytes // (32 * bpt_pure),
        "max_context_tokens_b32_total_cache": budget_bytes // (32 * bpt_tot),
    }
    return {
        "kv_cache": kv_accounting,
        "decode_throughput": results_by_b,
        "ecu_capacity_scaling": capacity,
    }


@torch.no_grad()
def benchmark_context_length_scaling(
    model: DiffLoopLM,
    device: str,
    *,
    active_loops: int | None = None,
    ja_chars_per_token: float = 1.65,
    b32_contexts: tuple[int, ...] = (256, 1024, 2048, 4096, 8192),
    b64_contexts: tuple[int, ...] = (4096, 8192),
    b1_contexts: tuple[int, ...] = (256, 2048, 8192),
    warmup_steps: int = 32,
    timed_steps: int = 64,
) -> dict[str, Any]:
    """
    Measures warmed-up CUDA-Graphed `decode_step` bandwidth & VRAM scaling across context lengths
    `ctx in {256, 1024, 2048, 4096, 8192}` at `B=32` (plus `B=64` at `ctx in {4096, 8192}` and `B=1`).
    """
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dec_dtype = torch.bfloat16 if is_cuda else torch.float32
    orig_dtype = next(model.parameters()).dtype

    b32_curve: list[dict[str, Any]] = []
    b64_curve: list[dict[str, Any]] = []
    b1_curve: list[dict[str, Any]] = []

    try:
        if dec_dtype != orig_dtype:
            model.to(dtype=dec_dtype)

        eff_b32 = 32 if is_cuda else 2
        for ctx in b32_contexts:
            b32_curve.append(
                _time_single_decode_point(
                    model,
                    device,
                    batch_size=eff_b32,
                    prompt_len=ctx,
                    warmup_steps=warmup_steps,
                    timed_steps=timed_steps,
                    active_loops=active_loops,
                    ja_chars_per_token=ja_chars_per_token,
                )
            )

        if is_cuda:
            for ctx in b64_contexts:
                b64_curve.append(
                    _time_single_decode_point(
                        model,
                        device,
                        batch_size=64,
                        prompt_len=ctx,
                        warmup_steps=warmup_steps,
                        timed_steps=timed_steps,
                        active_loops=active_loops,
                        ja_chars_per_token=ja_chars_per_token,
                    )
                )

        for ctx in b1_contexts:
            b1_curve.append(
                _time_single_decode_point(
                    model,
                    device,
                    batch_size=1,
                    prompt_len=ctx,
                    warmup_steps=warmup_steps,
                    timed_steps=timed_steps,
                    active_loops=active_loops,
                    ja_chars_per_token=ja_chars_per_token,
                )
            )
    finally:
        if next(model.parameters()).dtype != orig_dtype:
            model.to(dtype=orig_dtype)
        if is_cuda:
            torch.cuda.empty_cache()

    return {
        "B32": b32_curve,
        "B64": b64_curve,
        "B1": b1_curve,
    }


@torch.no_grad()
def evaluate_holdout_loss_and_bpb(
    model: DiffLoopLM,
    bin_path: Path,
    tok: Tokenizer,
    device: str,
    *,
    active_loops: int | None = None,
    context_length: int = 1024,
    batch_size: int = 4,
    num_batches: int = 48,
    seed: int = 20261210,
) -> dict[str, Any]:
    tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
    eff_ctx = min(context_length, max(64, (len(tokens) - 2) // max(1, batch_size)))
    max_start = len(tokens) - eff_ctx - 1
    rng = np.random.default_rng(seed)
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    v_sz = model.config.vocab_size

    batch_losses: list[float] = []
    total_nll = 0.0
    total_scored_tokens = 0
    total_utf8_bytes = 0

    for _ in range(num_batches):
        starts = rng.integers(0, max_start, size=batch_size)
        rows = np.stack([np.asarray(tokens[int(s) : int(s) + eff_ctx + 1], dtype=np.int64) for s in starts])
        if v_sz < 65_536:
            rows = rows % v_sz

        for r_idx in range(batch_size):
            tgt_ids = [int(t) for t in rows[r_idx, 1:] if int(t) != 2]
            total_utf8_bytes += len(tok.decode(tgt_ids, skip_special_tokens=True).encode("utf-8"))

        batch_t = torch.from_numpy(rows).to(device=device)
        inp, tgt = batch_t[:, :-1], batch_t[:, 1:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            feat = model.forward_features(inp, active_loops=active_loops)
            loss = chunked_linear_ce(feat, model.lm_head.weight, tgt, chunk_size=model.config.ce_chunk_tokens)
        l_val = float(loss.item())
        batch_losses.append(l_val)
        n_tok = int(tgt.numel())
        total_nll += l_val * n_tok
        total_scored_tokens += n_tok

    mean_nll = total_nll / max(1, total_scored_tokens)
    bpb = (total_nll / math.log(2.0)) / float(max(1, total_utf8_bytes))
    return {
        "nll": round(mean_nll, 5),
        "ppl": round(float(math.exp(min(20.0, mean_nll))), 2),
        "bpb": round(bpb, 5),
        "scored_tokens": total_scored_tokens,
        "scored_utf8_bytes": total_utf8_bytes,
        "ci95": bootstrap_ci(np.asarray(batch_losses, dtype=np.float64)),
    }


@torch.no_grad()
def evaluate_ja_1400tok_retrieval(
    models_map: dict[str, tuple[DiffLoopLM, int | None]],
    ja_holdout_bin: Path,
    tok: Tokenizer,
    device: str,
    *,
    num_trials: int = 24,
) -> dict[str, dict[str, float]]:
    """
    1,400-Token Japanese In-Context Exact Copy / Single-Telemetry Retrieval Probe.
    """
    val_tokens = np.memmap(ja_holdout_bin, dtype=np.uint16, mode="r")
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    first_m = next(iter(models_map.values()))[0]
    v_sz = first_m.config.vocab_size
    eos_id = int(first_m.config.eos_token_id)

    seq_len = min(2048, max(256, len(val_tokens) // 4))
    if seq_len >= 1600:
        needle_pos = 96
        query_pos = 1496  # Exact 1,400-token retrieval distance!
        needle_len = 24
        prompt_prefix = 8
    else:
        needle_pos = 16
        query_pos = max(64, seq_len - 48)
        needle_len = 12
        prompt_prefix = 4

    scrub_ids = tok.encode("、", add_special_tokens=False).ids
    scrub_tok = int(scrub_ids[0]) if scrub_ids else 15

    rng = np.random.default_rng(20261211)
    trial_batches: list[torch.Tensor] = []
    bsz = 2
    for _ in range(max(1, num_trials // bsz)):
        starts = rng.integers(0, max(1, len(val_tokens) - seq_len - 2), size=bsz)
        arr = np.stack([np.asarray(val_tokens[int(s) : int(s) + seq_len], dtype=np.int64) for s in starts])
        if v_sz < 65_536:
            arr = arr % v_sz
        arr[arr == eos_id] = scrub_tok

        for b_i in range(bsz):
            code_num = int(rng.integers(1000, 9999))
            vel_num = int(rng.integers(15, 95))
            ja_needle_txt = f"【車両テレメトリID:{code_num}/目標速度:{vel_num}km/h/経路状態:正常追従確認】"
            n_ids = [t % v_sz for t in tok.encode(ja_needle_txt, add_special_tokens=False).ids if t != eos_id]
            while len(n_ids) < needle_len:
                n_ids.extend(n_ids)
            n_arr = np.asarray(n_ids[:needle_len], dtype=np.int64)
            arr[b_i, needle_pos : needle_pos + needle_len] = n_arr
            arr[b_i, query_pos : query_pos + needle_len] = n_arr

        trial_batches.append(torch.from_numpy(arr) if not device.startswith("cuda") else torch.from_numpy(arr))

    eval_start = query_pos + prompt_prefix - 1
    eval_end = query_pos + needle_len - 1
    out: dict[str, dict[str, float]] = {}

    for label, (model, act_loops) in models_map.items():
        orig_dev = next(model.parameters()).device
        if str(orig_dev) != device and not (orig_dev.type == "cuda" and device.startswith("cuda")):
            model.to(device)
        nlls: list[float] = []
        accs: list[float] = []
        for seq_cpu in trial_batches:
            seq = seq_cpu.to(device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                feat = model.forward_features(seq, active_loops=act_loops)
                pred_logits = model.lm_head(feat[:, eval_start:eval_end, :]).float()
            targets = seq[:, eval_start + 1 : eval_end + 1]
            nll = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), targets.reshape(-1))
            acc = (pred_logits.argmax(dim=-1) == targets).float().mean()
            nlls.append(float(nll.item()))
            accs.append(float(acc.item()))
        out[label] = {
            "distance_tokens": int(query_pos - needle_pos),
            "top1_acc": round(float(np.mean(accs)), 5),
            "nll": round(float(np.mean(nlls)), 5),
        }
    return out


def _build_ja_ad_mqar_trials(
    val_tokens: np.ndarray,
    tok: Tokenizer,
    *,
    v_sz: int,
    eos_id: int,
    distractor_tokens: int,
    num_trials: int,
    num_queries: int = 4,
    seed: int = 20261212,
) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """
    Builds Japanese Automotive Multi-Sensor Associative Recall (`ja_ad_mqar`) trials:
      - 12 distinct interleaved `[SENSOR_ID]=<unique 2-digit value 11..98>` pairs in Japanese telemetry header
      - `distractor_tokens` of `<EOS>`-scrubbed unseen Japanese prose
      - `4` randomly queried sensor IDs in shuffled order (`【LIDAR_03】車間=??`)
      - Returns exact token spans `(val_start, val_end)` for each 2-digit target value (`0` BPE boundary ambiguity).
    """
    rng = np.random.default_rng(seed + distractor_tokens)
    scrub_ids = tok.encode("、", add_special_tokens=False).ids
    scrub_tok = int(scrub_ids[0]) if scrub_ids else 15

    hdr_open = [t % v_sz for t in tok.encode("[車載センサフレーム記録]\n", add_special_tokens=False).ids if t != eos_id]
    sep_ids = [t % v_sz for t in tok.encode(" / ", add_special_tokens=False).ids if t != eos_id]
    log_open = [t % v_sz for t in tok.encode("\n[走行ログ]\n", add_special_tokens=False).ids if t != eos_id]
    qry_open = [t % v_sz for t in tok.encode("\n[センサ値照会]\n", add_special_tokens=False).ids if t != eos_id]
    nl_ids = [t % v_sz for t in tok.encode("\n", add_special_tokens=False).ids if t != eos_id]

    eff_dist = min(distractor_tokens, max(32, len(val_tokens) // 4))
    all_vals = np.arange(11, 99, dtype=np.int64)
    trials: list[tuple[np.ndarray, list[tuple[int, int]]]] = []

    for _ in range(num_trials):
        perm_sensors = rng.permutation(len(JA_AD_MQAR_SENSORS))
        chosen_vals = rng.choice(all_vals, size=len(JA_AD_MQAR_SENSORS), replace=False)

        seq_ids: list[int] = list(hdr_open)
        kv_pairs: list[tuple[str, list[int], list[int]]] = []
        for idx_i, s_idx in enumerate(perm_sensors):
            s_code, s_prefix = JA_AD_MQAR_SENSORS[int(s_idx)]
            v_str = f"{int(chosen_vals[idx_i]):02d}"
            p_ids = [t % v_sz for t in tok.encode(s_prefix, add_special_tokens=False).ids if t != eos_id]
            v_ids = [t % v_sz for t in tok.encode(v_str, add_special_tokens=False).ids if t != eos_id]
            if idx_i > 0:
                seq_ids.extend(sep_ids)
            seq_ids.extend(p_ids)
            seq_ids.extend(v_ids)
            kv_pairs.append((s_code, p_ids, v_ids))

        seq_ids.extend(log_open)
        start = int(rng.integers(0, max(1, len(val_tokens) - eff_dist - 2)))
        dist_slice = np.asarray(val_tokens[start : start + eff_dist], dtype=np.int64)
        if v_sz < 65_536:
            dist_slice = dist_slice % v_sz
        dist_slice[dist_slice == eos_id] = scrub_tok
        seq_ids.extend(int(x) for x in dist_slice)

        seq_ids.extend(qry_open)
        q_indices = rng.choice(len(kv_pairs), size=min(num_queries, len(kv_pairs)), replace=False)
        target_spans: list[tuple[int, int]] = []
        for q_i in q_indices:
            _, p_ids, v_ids = kv_pairs[int(q_i)]
            seq_ids.extend(p_ids)
            v_start = len(seq_ids)
            seq_ids.extend(v_ids)
            v_end = len(seq_ids)
            target_spans.append((v_start, v_end))
            seq_ids.extend(nl_ids)

        trials.append((np.asarray(seq_ids, dtype=np.int64), target_spans))

    max_len = max(len(t[0]) for t in trials)
    padded_trials: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    for arr, spans in trials:
        if len(arr) < max_len:
            pad = np.full((max_len - len(arr),), scrub_tok, dtype=np.int64)
            arr = np.concatenate([arr, pad], axis=0)
        padded_trials.append((arr, spans))
    return padded_trials


@torch.no_grad()
def evaluate_ja_ad_mqar(
    models_map: dict[str, tuple[DiffLoopLM, int | None]],
    ja_holdout_bin: Path,
    tok: Tokenizer,
    device: str,
    *,
    distances: tuple[int, ...] = (256, 1024),
    num_trials: int = 48,
    batch_size: int = 4,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Evaluates Japanese Automotive Multi-Sensor Associative Recall (`ja_ad_mqar`) across `d=256` and `d=1024`.
    Reports `exact_acc` (both digits of queried 2-digit sensor value matched), `token_acc`, and `nll`.
    """
    val_tokens = np.memmap(ja_holdout_bin, dtype=np.uint16, mode="r")
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    first_m = next(iter(models_map.values()))[0]
    v_sz = first_m.config.vocab_size
    eos_id = int(first_m.config.eos_token_id)

    trials_by_d: dict[int, list[tuple[np.ndarray, list[tuple[int, int]]]]] = {
        d: _build_ja_ad_mqar_trials(
            val_tokens,
            tok,
            v_sz=v_sz,
            eos_id=eos_id,
            distractor_tokens=d,
            num_trials=num_trials,
        )
        for d in distances
    }

    results: dict[str, dict[str, dict[str, float]]] = {}
    for d in distances:
        d_key = f"d{d}"
        trials = trials_by_d[d]
        results[d_key] = {}

        for label, (model, act_loops) in models_map.items():
            total_nll = 0.0
            total_val_tokens = 0
            correct_val_tokens = 0
            exact_sensor_hits = 0
            total_sensor_queries = 0

            for b0 in range(0, len(trials), batch_size):
                batch_slice = trials[b0 : b0 + batch_size]
                seq_np = np.stack([item[0] for item in batch_slice], axis=0)
                seq_t = torch.from_numpy(seq_np).to(device=device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    feat = model.forward_features(seq_t[:, :-1], active_loops=act_loops)

                for b_i, (_, spans) in enumerate(batch_slice):
                    for v_start, v_end in spans:
                        if v_end <= v_start:
                            continue
                        # Token at `t` is predicted by hidden state at `t - 1`
                        h_span = feat[b_i, v_start - 1 : v_end - 1, :]
                        lg_span = model.lm_head(h_span).float()  # (L_v, V)
                        tgt_span = seq_t[b_i, v_start:v_end]  # (L_v,)
                        loss_sum = F.cross_entropy(lg_span, tgt_span, reduction="sum")
                        preds = lg_span.argmax(dim=-1)
                        n_v = int(tgt_span.numel())
                        total_nll += float(loss_sum.item())
                        total_val_tokens += n_v
                        correct_val_tokens += int((preds == tgt_span).sum().item())
                        if bool((preds == tgt_span).all().item()):
                            exact_sensor_hits += 1
                        total_sensor_queries += 1

            results[d_key][label] = {
                "distractor_tokens": d,
                "scored_queries": total_sensor_queries,
                "exact_acc": round(exact_sensor_hits / float(max(1, total_sensor_queries)), 5),
                "token_acc": round(correct_val_tokens / float(max(1, total_val_tokens)), 5),
                "nll": round(total_nll / float(max(1, total_val_tokens)), 5),
            }
    return results


@torch.no_grad()
def _generate_chat_reply(
    model: DiffLoopLM,
    prompt_ids: list[int],
    device: str,
    *,
    active_loops: int | None = None,
    max_new_tokens: int = 192,
    freq_penalty: float = 0.40,
    presence_penalty: float = 0.25,
    penalty_window: int = 128,
    no_repeat_ngram_size: int = 4,
    temperature: float = 0.20,
    top_p: float = 0.85,
    seed: int = 20261210,
    stop_ids: set[int] = {2, 4},
) -> tuple[list[int], float, bool]:
    """
    Deterministic, count-penalized + 4-gram-guarded low-temperature nucleus chat decoder
    (100% identical hyperparameters across `Modern 12L` and `DiffLoopLM R=1/2/3`).
    """
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dec_dtype = torch.bfloat16 if is_cuda else torch.float32
    orig_dtype = next(model.parameters()).dtype
    v_sz = model.config.vocab_size
    clamped_prompt = [t % v_sz for t in prompt_ids]
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed)
    stopped_cleanly = False

    # Disallow non-stop control tokens: <unk>(0), <bos>(1), <im_start>(3), <thought_*>/<abstain>/<pad>(5..9)
    banned_special = [tid for tid in (0, 1, 3, 5, 6, 7, 8, 9) if tid < v_sz]

    try:
        if dec_dtype != orig_dtype:
            model.to(dtype=dec_dtype)
        sess = IncrementalDecodeSession(
            model,
            batch_size=1,
            max_seq_len=len(clamped_prompt) + max_new_tokens + 8,
            active_loops=active_loops,
            dtype=dec_dtype,
            device=device,
            use_cuda_graph=is_cuda,
            offload_engram_to_cpu=bool(is_cuda and model.config.use_engram),
        )
        p_t = torch.tensor([clamped_prompt], device=device, dtype=torch.long)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        lg = sess.prefill(p_t, last_token_only=True)[:, -1, :].float()
        gen_ids: list[int] = []
        ngram_bans: dict[tuple[int, ...], set[int]] = collections.defaultdict(set)

        for _ in range(max_new_tokens):
            row_lg = lg[0].clone()
            for sp_id in banned_special:
                row_lg[sp_id] = -1e9

            # 1. Count-proportional frequency + presence penalty over recent window
            if gen_ids and (freq_penalty > 0.0 or presence_penalty > 0.0):
                recent = gen_ids[-penalty_window:]
                counts = collections.Counter(recent)
                tok_idx = torch.tensor(list(counts.keys()), device=device, dtype=torch.long)
                pen_vals = torch.tensor(
                    [presence_penalty + freq_penalty * float(c) for c in counts.values()],
                    device=device,
                    dtype=torch.float32,
                )
                row_lg[tok_idx] = row_lg[tok_idx] - pen_vals

            # 2. Strict `no_repeat_ngram_size = 4` + 1-token triple-run & 2-token oscillation (`a,b,a,b` / `.1.1`) guard
            if no_repeat_ngram_size >= 2 and len(gen_ids) >= no_repeat_ngram_size - 1:
                prefix = tuple(gen_ids[-(no_repeat_ngram_size - 1) :])
                for banned_tok in ngram_bans.get(prefix, ()):
                    row_lg[banned_tok] = -1e9
            if len(gen_ids) >= 2 and gen_ids[-1] == gen_ids[-2]:
                row_lg[gen_ids[-1]] = -1e9
            if len(gen_ids) >= 3 and gen_ids[-1] == gen_ids[-3]:
                row_lg[gen_ids[-2]] = -1e9

            # 3. Low-temperature `top_p` sampling with deterministic generator
            if temperature <= 1e-4 or top_p <= 0.0:
                nxt_id = int(row_lg.argmax().item())
            else:
                scaled = row_lg / float(temperature)
                probs = F.softmax(scaled, dim=-1)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                cutoff_mask = (cum_probs - sorted_probs) >= float(top_p)
                cutoff_mask[0] = False
                sorted_probs = sorted_probs.masked_fill(cutoff_mask, 0.0)
                prob_sum = sorted_probs.sum()
                if float(prob_sum.item()) <= 1e-12:
                    nxt_id = int(sorted_idx[0].item())
                else:
                    sorted_probs = sorted_probs / prob_sum
                    sampled_pos = int(torch.multinomial(sorted_probs, num_samples=1, generator=gen_rng).item())
                    nxt_id = int(sorted_idx[sampled_pos].item())

            if nxt_id in stop_ids:
                stopped_cleanly = True
                break

            gen_ids.append(nxt_id)
            if no_repeat_ngram_size >= 2 and len(gen_ids) >= no_repeat_ngram_size:
                ng_prefix = tuple(gen_ids[-no_repeat_ngram_size:-1])
                ngram_bans[ng_prefix].add(gen_ids[-1])

            nxt_t = torch.tensor([[nxt_id]], device=device, dtype=torch.long)
            lg = sess.decode_step(nxt_t)[:, -1, :].float()

        if is_cuda:
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        del sess
    finally:
        if next(model.parameters()).dtype != orig_dtype:
            model.to(dtype=orig_dtype)

    tps = max(1, len(gen_ids)) / dt
    return gen_ids, round(tps, 1), stopped_cleanly


@torch.no_grad()
def _compute_token_uncertainty_trace(
    model: DiffLoopLM,
    prompt_ids: list[int],
    gen_ids: list[int],
    tok: Tokenizer,
    device: str,
    *,
    active_loops: int,
) -> list[dict[str, Any]]:
    if not gen_ids:
        return []
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    v_sz = model.config.vocab_size
    full_seq = [t % v_sz for t in (prompt_ids + gen_ids)]
    inp = torch.tensor([full_seq[:-1]], device=device, dtype=torch.long)
    p_len = len(prompt_ids)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        f_cur = model.forward_features(inp, active_loops=active_loops)[:, p_len - 1 :, :]
        lg_cur = model.lm_head(f_cur).float()[0]
        if active_loops >= 2:
            f_prev = model.forward_features(inp, active_loops=active_loops - 1)[:, p_len - 1 :, :]
            lg_prev = model.lm_head(f_prev).float()[0]
        else:
            lg_prev = None

    log_p = F.log_softmax(lg_cur, dim=-1)
    p = torch.exp(log_p)
    ent = -(p * log_p).sum(dim=-1)
    if lg_prev is not None:
        log_p_prev = F.log_softmax(lg_prev, dim=-1)
        loop_kl = (p * (log_p - log_p_prev)).sum(dim=-1).clamp_min(0.0)
    else:
        loop_kl = torch.zeros_like(ent)

    trace: list[dict[str, Any]] = []
    for idx, tid in enumerate(gen_ids):
        piece_txt = tok.decode([tid], skip_special_tokens=False)
        prob_tok = float(p[idx, tid % v_sz].item())
        trace.append(
            {
                "token_id": tid,
                "text": piece_txt,
                "prob": round(prob_tok, 4),
                "entropy": round(float(ent[idx].item()), 4),
                "loop_kl": round(float(loop_kl[idx].item()), 5),
            }
        )
    return trace


def generate_curated_qa_demos(
    base_model: DiffLoopLM,
    diffloop_model: DiffLoopLM,
    tok: Tokenizer,
    device: str,
    *,
    max_prompts: int = 12,
    max_new_tokens: int = 192,
) -> list[dict[str, Any]]:
    im_start = 3
    im_end = 4
    user_hdr = [im_start] + tok.encode("user\n", add_special_tokens=False).ids
    asst_hdr = [im_end] + tok.encode("\n", add_special_tokens=False).ids + [im_start] + tok.encode("assistant\n", add_special_tokens=False).ids

    demos: list[dict[str, Any]] = []
    for item in CURATED_AD_JA_PROMPTS[:max_prompts]:
        p_ids = user_hdr + tok.encode(f"{item['prompt']}\n", add_special_tokens=False).ids + asst_hdr

        base_ids, base_tps, base_stopped = _generate_chat_reply(
            base_model, p_ids, device, active_loops=None, max_new_tokens=max_new_tokens
        )
        base_text = tok.decode(base_ids, skip_special_tokens=True).strip()

        dl_modes: dict[str, Any] = {}
        max_r = diffloop_model.config.num_loops
        for r_k in range(1, max_r + 1):
            r_ids, r_tps, r_stopped = _generate_chat_reply(
                diffloop_model, p_ids, device, active_loops=r_k, max_new_tokens=max_new_tokens
            )
            r_txt = tok.decode(r_ids, skip_special_tokens=True).strip()
            r_trace = _compute_token_uncertainty_trace(
                diffloop_model, p_ids, r_ids, tok, device, active_loops=r_k
            )
            mean_kl = float(np.mean([t["loop_kl"] for t in r_trace])) if r_trace else 0.0
            max_kl = float(np.max([t["loop_kl"] for t in r_trace])) if r_trace else 0.0
            dl_modes[f"R{r_k}"] = {
                "loops": r_k,
                "text": r_txt,
                "decode_toks_per_sec": r_tps,
                "generated_tokens": len(r_ids),
                "stopped_cleanly": r_stopped,
                "mean_loop_kl": round(mean_kl, 5),
                "max_loop_kl": round(max_kl, 5),
                "tokens": r_trace,
            }

        demos.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "badge": item["badge"],
                "category": item["category"],
                "title": item["title"],
                "prompt": item["prompt"],
                "baseline_modern12l": {
                    "text": base_text,
                    "decode_toks_per_sec": base_tps,
                    "generated_tokens": len(base_ids),
                    "stopped_cleanly": base_stopped,
                },
                "diffloop": dl_modes,
            }
        )
    return demos


def extract_training_curve_summary(metrics_path: Path, bpt_ja: float = 4.1) -> dict[str, Any]:
    if not metrics_path.exists():
        return {"train_points": [], "val_points": [], "total_train_minutes": 0.0, "steady_toks_per_sec": 0.0}

    train_pts: list[dict[str, float]] = []
    val_pts: list[dict[str, float]] = []
    tps_vals: list[float] = []
    last_sec = 0.0

    for raw_ln in metrics_path.read_text(encoding="utf-8").splitlines():
        if not raw_ln.strip():
            continue
        r = json.loads(raw_ln)
        step = int(r.get("step", 0))
        toks = float(r.get("tokens", 0))
        sec = float(r.get("elapsed_train_sec", 0.0))
        if sec > 0:
            last_sec = sec
        tps = r.get("window_tokens_per_sec")
        if tps is not None and step > 1:
            tps_vals.append(float(tps))

        loss_tr = r.get("loss")
        if loss_tr is not None:
            train_pts.append(
                {
                    "step": step,
                    "tokens_m": round(toks / 1e6, 3),
                    "gpu_minutes": round(sec / 60.0, 3),
                    "loss": round(float(loss_tr), 5),
                }
            )
        if "val_holdout_loss" in r:
            vl = float(r["val_holdout_loss"])
            vbpb = float(r.get("val_holdout_bpb", (vl / math.log(2.0)) / max(0.5, bpt_ja)))
            pt: dict[str, float] = {
                "step": step,
                "tokens_m": round(toks / 1e6, 3),
                "gpu_minutes": round(sec / 60.0, 3),
                "val_loss": round(vl, 5),
                "val_bpb": round(vbpb, 5),
            }
            for rk in (1, 3):
                if f"val_holdout_loss_r{rk}" in r:
                    pt[f"val_loss_r{rk}"] = round(float(r[f"val_holdout_loss_r{rk}"]), 5)
                if f"val_holdout_bpb_r{rk}" in r:
                    pt[f"val_bpb_r{rk}"] = round(float(r[f"val_holdout_bpb_r{rk}"]), 5)
            val_pts.append(pt)

    mean_tps = float(np.mean(tps_vals)) if tps_vals else 0.0
    if last_sec <= 0.0 and mean_tps > 0.0 and train_pts:
        last_sec = (train_pts[-1]["tokens_m"] * 1e6) / mean_tps
        for pt in train_pts:
            pt["gpu_minutes"] = round((pt["tokens_m"] * 1e6) / mean_tps / 60.0, 3)
        for pt in val_pts:
            pt["gpu_minutes"] = round((pt["tokens_m"] * 1e6) / mean_tps / 60.0, 3)

    return {
        "train_points": train_pts,
        "val_points": val_pts,
        "total_train_minutes": round(last_sec / 60.0, 2),
        "steady_toks_per_sec": round(mean_tps, 1),
    }


def _compute_speedup_to_target(
    base_curve: dict[str, Any],
    dl_curve: dict[str, Any],
) -> dict[str, Any]:
    b_vals = base_curve.get("val_points", [])
    d_vals = dl_curve.get("val_points", [])
    if not b_vals or not d_vals:
        return {"token_speedup_x": None, "wallclock_speedup_x": None, "target_val_loss": None}

    target_loss = float(b_vals[-1]["val_loss"])
    b_end_tok = max(1e-6, float(b_vals[-1]["tokens_m"]))
    b_end_min = max(1e-6, float(b_vals[-1]["gpu_minutes"]))

    cross_tok: float | None = None
    cross_min: float | None = None
    for idx, pt in enumerate(d_vals):
        cur_l = float(pt.get("val_loss_r3", pt["val_loss"]))
        if cur_l <= target_loss:
            if idx == 0:
                cross_tok = float(pt["tokens_m"])
                cross_min = float(pt["gpu_minutes"])
            else:
                prev = d_vals[idx - 1]
                prev_l = float(prev.get("val_loss_r3", prev["val_loss"]))
                denom = max(1e-6, prev_l - cur_l)
                frac = min(1.0, max(0.0, (prev_l - target_loss) / denom))
                cross_tok = float(prev["tokens_m"]) + frac * (float(pt["tokens_m"]) - float(prev["tokens_m"]))
                cross_min = float(prev["gpu_minutes"]) + frac * (float(pt["gpu_minutes"]) - float(prev["gpu_minutes"]))
            break

    return {
        "target_val_loss": round(target_loss, 5),
        "baseline_final_tokens_m": round(b_end_tok, 2),
        "baseline_final_minutes": round(b_end_min, 2),
        "diffloop_reach_tokens_m": round(cross_tok, 2) if cross_tok is not None else None,
        "diffloop_reach_minutes": round(cross_min, 2) if cross_min is not None else None,
        "token_speedup_x": round(b_end_tok / max(1e-6, cross_tok), 2) if cross_tok is not None else None,
        "wallclock_speedup_x": round(b_end_min / max(1e-6, cross_min), 2) if cross_min is not None else None,
    }


def _get_external_gpu_pids() -> list[int]:
    """Returns PIDs of external CUDA compute (`Type=C`) processes visible to `nvidia-smi` (excluding self/parent)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return []
    exclude = {os.getpid(), os.getppid()}
    pids: list[int] = []
    for ln in out.splitlines():
        m = re.search(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+C\s+", ln)
        if m:
            pid = int(m.group(1))
            if pid not in exclude:
                pids.append(pid)
    return pids


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    showcase_root = repo_root / "runs" / "colab_ja_showcase_1b"
    p = argparse.ArgumentParser(description="Autonomous-Driving & General Japanese Showcase Benchmark Suite (v2).")
    p.add_argument("--data-dir", default=str(repo_root / "data" / "ja_showcase_1b"), help="Directory containing tokenizer.json & holdout_{ja,en,code}.uint16.bin")
    p.add_argument("--baseline-ckpt", default=str(showcase_root / "runs" / "baseline_modern12l_gqa_adamw" / "model-final-step-00015259.pt"), help="Baseline Modern 12L GQA+QKNorm checkpoint (.pt)")
    p.add_argument("--diffloop-ckpt", default=str(showcase_root / "runs" / "diffloop_v2_engram_ja" / "model-final-step-00015259.pt"), help="DiffLoopLM v2 R={1,2,3} checkpoint (.pt)")
    p.add_argument("--baseline-sft-ckpt", default=str(showcase_root / "runs" / "baseline_modern12l_sft_v2" / "model-sft-final.pt"), help="Optional SFT checkpoint for Q&A generation")
    p.add_argument("--diffloop-sft-ckpt", default=str(showcase_root / "runs" / "diffloop_v2_engram_sft" / "model-sft-final.pt"), help="Optional SFT checkpoint for Q&A generation")
    p.add_argument("--baseline-metrics", default=str(showcase_root / "runs" / "baseline_modern12l_gqa_adamw" / "metrics.jsonl"), help="Optional path to baseline pretrain metrics.jsonl")
    p.add_argument("--diffloop-metrics", default=str(showcase_root / "runs" / "diffloop_v2_engram_ja" / "metrics.jsonl"), help="Optional path to diffloop pretrain metrics.jsonl")
    p.add_argument("--train-gpu-name", default="NVIDIA A100-SXM4-80GB", help="Training GPU name for pretrain curve metadata")
    p.add_argument("--out-json", default=str(showcase_root / "reports" / "ad_showcase_results.json"))
    p.add_argument("--out-md", default=str(showcase_root / "reports" / "ad_showcase_report.md"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eval-batches", type=int, default=48)
    p.add_argument("--require-idle-gpu", action="store_true", help="Abort if external CUDA compute processes are active before or after timing.")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    ext_pids_before = _get_external_gpu_pids() if args.device.startswith("cuda") else []
    if ext_pids_before:
        msg = f"[AD Bench] WARNING: External CUDA compute PIDs active before timing: {ext_pids_before}"
        print(msg, flush=True)
        if args.require_idle_gpu:
            raise RuntimeError(msg)

    data_dir = Path(args.data_dir)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    manifest_p = data_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    tok_stats = manifest.get("tokenizer_stats", {})
    ja_chars_per_tok = float(tok_stats.get("fertility", {}).get("ja", {}).get("chars_per_token", 1.65))
    ja_bpt = float(manifest.get("holdouts", {}).get("ja", {}).get("utf8_bytes_per_token", 4.1))

    ev_batches = 4 if args.smoke else args.eval_batches
    dec_warmup = 4 if args.smoke else 32
    dec_timed = 8 if args.smoke else 64
    dec_batches = (1, 4) if args.smoke else (1, 32, 64)
    ctx_b32 = (128, 256) if args.smoke else (256, 1024, 2048, 4096, 8192)
    ctx_b64 = () if args.smoke else (4096, 8192)
    ctx_b1 = (128, 256) if args.smoke else (256, 2048, 8192)
    ret_trials = 4 if args.smoke else 24
    mqar_trials = 4 if args.smoke else 48
    mqar_dists = (64, 128) if args.smoke else (256, 1024)
    qa_count = 3 if args.smoke else 12
    qa_tokens = 32 if args.smoke else 192

    # 1. Benchmark Baseline Modern 12L in clean isolated GPU memory first (fair peak VRAM at B=64, ctx=8192!)
    print("[AD Bench] Loading Baseline Modern 12L for isolated warmed-up decode & context-scaling benchmark...", flush=True)
    base_model = load_checkpoint(Path(args.baseline_ckpt), args.device)
    base_params = count_parameters(base_model)
    emb_params_b = base_model.config.vocab_size * base_model.config.dim
    base_non_emb = base_params["active_unique_params"] - emb_params_b

    hw_bench: dict[str, Any] = {
        "baseline_modern12l": {
            "label": "Modern 12L Transformer (GQA + RoPE + SwiGLU + QK-Norm, AdamW)",
            "parameters": {**base_params, "non_embedding_active_params": base_non_emb},
            "flops": estimate_diff_loop_flops(base_model.config),
            **benchmark_warmed_up_decode(
                base_model,
                args.device,
                active_loops=None,
                ja_chars_per_token=ja_chars_per_tok,
                prompt_len=(128 if args.smoke else 256),
                warmup_steps=dec_warmup,
                timed_steps=dec_timed,
                batch_sizes=dec_batches,
            ),
        }
    }
    ctx_scaling: dict[str, Any] = {
        "baseline_modern12l": benchmark_context_length_scaling(
            base_model,
            args.device,
            active_loops=None,
            ja_chars_per_token=ja_chars_per_tok,
            b32_contexts=ctx_b32,
            b64_contexts=ctx_b64,
            b1_contexts=ctx_b1,
            warmup_steps=dec_warmup,
            timed_steps=dec_timed,
        )
    }
    # Move baseline to CPU while benchmarking DiffLoopLM's long-context VRAM cleanly
    base_model.to("cpu")
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[AD Bench] Loading DiffLoopLM R={1,2,3} for isolated warmed-up decode & context-scaling benchmark...", flush=True)
    dl_model = load_checkpoint(Path(args.diffloop_ckpt), args.device)
    dl_params = count_parameters(dl_model)
    emb_params_d = dl_model.config.vocab_size * dl_model.config.dim
    dl_non_emb = dl_params["active_unique_params"] - emb_params_d
    max_r = dl_model.config.num_loops

    for r_k in range(1, max_r + 1):
        eff_cfg = replace(dl_model.config, num_loops=r_k)
        mode_names = {1: "R=1 (高速反射)", 2: "R=2 (標準・Iso-FLOP)", 3: "R=3 (深思考)"}
        m_key = f"diffloop_r{r_k}"
        hw_bench[m_key] = {
            "label": f"DiffLoopLM {mode_names.get(r_k, f'R={r_k}')}",
            "loops": r_k,
            "parameters": {**dl_params, "non_embedding_active_params": dl_non_emb},
            "flops": estimate_diff_loop_flops(eff_cfg),
            **benchmark_warmed_up_decode(
                dl_model,
                args.device,
                active_loops=r_k,
                ja_chars_per_token=ja_chars_per_tok,
                prompt_len=(128 if args.smoke else 256),
                warmup_steps=dec_warmup,
                timed_steps=dec_timed,
                batch_sizes=dec_batches,
            ),
        }
        ctx_scaling[m_key] = benchmark_context_length_scaling(
            dl_model,
            args.device,
            active_loops=r_k,
            ja_chars_per_token=ja_chars_per_tok,
            b32_contexts=ctx_b32,
            b64_contexts=ctx_b64,
            b1_contexts=ctx_b1,
            warmup_steps=dec_warmup,
            timed_steps=dec_timed,
        )

    # Measure GPU-resident Engram (`offload_engram_to_cpu=False`) decode speed & VRAM parity at key points
    gpu_resident_engram: dict[str, Any] = {}
    if dl_model.config.use_engram and args.device.startswith("cuda") and torch.cuda.is_available():
        print("[AD Bench] Measuring GPU-resident Engram (`offload_engram_to_cpu=False`) at B=1/ctx=256 and B=32/ctx=256,4096...", flush=True)
        dl_model.to(dtype=torch.bfloat16)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        model_vram_offloaded_mib = round(torch.cuda.memory_allocated() / (1024.0**2), 2)
        dl_model.to(device=args.device, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        model_vram_resident_mib = round(torch.cuda.memory_allocated() / (1024.0**2), 2)
        gpu_resident_engram["vram_mib"] = {
            "model_offloaded_0mb_table_mib": model_vram_offloaded_mib,
            "model_gpu_resident_mib": model_vram_resident_mib,
            "engram_table_gpu_mib": round(model_vram_resident_mib - model_vram_offloaded_mib, 2),
        }
        pts = [(1, 128 if args.smoke else 256)]
        if not args.smoke:
            pts.extend([(32, 256), (32, 4096)])
        for r_k in range(1, max_r + 1):
            r_map: dict[str, Any] = {}
            for bsz_g, ctx_g in pts:
                tag_g = f"B{bsz_g}_ctx{ctx_g}"
                r_map[tag_g] = _time_single_decode_point(
                    dl_model,
                    args.device,
                    batch_size=bsz_g,
                    prompt_len=ctx_g,
                    warmup_steps=dec_warmup,
                    timed_steps=dec_timed,
                    active_loops=r_k,
                    ja_chars_per_token=ja_chars_per_tok,
                    offload_engram_to_cpu=False,
                )
            gpu_resident_engram[f"diffloop_r{r_k}"] = r_map
        dl_model.to(device=args.device, dtype=torch.float32)

    # Bring baseline & DiffLoopLM (incl. offloaded Engram table) back to device for holdout & retrieval probes
    base_model.to(args.device)
    dl_model.to(args.device)

    # 2. Language-Stratified Holdout Loss & Exact Bits-Per-Byte (`holdout_ja`, `holdout_en`, `holdout_code`)
    print("[AD Bench] Evaluating unseen language-stratified Loss & Bits-Per-Byte (JA / EN / Code)...", flush=True)
    holdout_eval: dict[str, dict[str, Any]] = {}
    for split_key, fname in [
        ("ja", "holdout_ja.uint16.bin"),
        ("en", "holdout_en.uint16.bin"),
        ("code", "holdout_code.uint16.bin"),
    ]:
        bp = data_dir / fname
        if not bp.exists():
            continue
        split_res: dict[str, Any] = {
            "baseline_modern12l": evaluate_holdout_loss_and_bpb(
                base_model, bp, tok, args.device, num_batches=ev_batches
            )
        }
        for r_k in range(1, max_r + 1):
            split_res[f"diffloop_r{r_k}"] = evaluate_holdout_loss_and_bpb(
                dl_model, bp, tok, args.device, active_loops=r_k, num_batches=ev_batches
            )
        holdout_eval[split_key] = split_res

    # 3. 1,400-Token Single-Telemetry Copy AND Multi-Sensor Associative Recall (`ja_ad_mqar`)
    print("[AD Bench] Running 1,400-token Japanese copy & Multi-Sensor Associative Recall (JA-AD-MQAR)...", flush=True)
    ret_models: dict[str, tuple[DiffLoopLM, int | None]] = {"baseline_modern12l": (base_model, None)}
    for r_k in range(1, max_r + 1):
        ret_models[f"diffloop_r{r_k}"] = (dl_model, r_k)

    ja_retrieval = evaluate_ja_1400tok_retrieval(
        ret_models, data_dir / "holdout_ja.uint16.bin", tok, args.device, num_trials=ret_trials
    )
    ja_ad_mqar = evaluate_ja_ad_mqar(
        ret_models,
        data_dir / "holdout_ja.uint16.bin",
        tok,
        args.device,
        distances=mqar_dists,
        num_trials=mqar_trials,
    )

    del base_model, dl_model
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Curated Japanese AD Q&A Generation + Token-Level `Loop-KL` Uncertainty Map
    print("[AD Bench] Generating 12 curated Autonomous-Driving Japanese Q&A demos + Loop-KL uncertainty traces...", flush=True)
    b_sft_path = Path(args.baseline_sft_ckpt) if args.baseline_sft_ckpt and Path(args.baseline_sft_ckpt).exists() else Path(args.baseline_ckpt)
    d_sft_path = Path(args.diffloop_sft_ckpt) if args.diffloop_sft_ckpt and Path(args.diffloop_sft_ckpt).exists() else Path(args.diffloop_ckpt)
    b_chat = load_checkpoint(b_sft_path, args.device)
    d_chat = load_checkpoint(d_sft_path, args.device)
    qa_demos = generate_curated_qa_demos(
        b_chat, d_chat, tok, args.device, max_prompts=qa_count, max_new_tokens=qa_tokens
    )
    del b_chat, d_chat
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Training Curves & Speedup Multiplier
    b_m_path = Path(args.baseline_metrics) if args.baseline_metrics else (Path(args.baseline_ckpt).parent / "metrics.jsonl")
    d_m_path = Path(args.diffloop_metrics) if args.diffloop_metrics else (Path(args.diffloop_ckpt).parent / "metrics.jsonl")
    b_curve = extract_training_curve_summary(b_m_path, bpt_ja=ja_bpt)
    d_curve = extract_training_curve_summary(d_m_path, bpt_ja=ja_bpt)
    speedup = _compute_speedup_to_target(b_curve, d_curve)

    base_kv_tot = hw_bench["baseline_modern12l"]["kv_cache"]["pure_kv_bytes_per_token"]
    dl2_key = "diffloop_r2" if "diffloop_r2" in hw_bench else "diffloop_r1"
    dl2_kv_pure = hw_bench[dl2_key]["kv_cache"]["pure_kv_bytes_per_token"]
    dl2_kv_tot = hw_bench[dl2_key]["kv_cache"]["total_cache_bytes_per_token"]

    ext_pids_after = _get_external_gpu_pids() if args.device.startswith("cuda") else []
    if ext_pids_after:
        msg = f"[AD Bench] WARNING: External CUDA compute PIDs active after timing: {ext_pids_after}"
        print(msg, flush=True)
        if args.require_idle_gpu:
            raise RuntimeError(msg)

    kpis = {
        "gpu_name": torch.cuda.get_device_name(0) if (args.device.startswith("cuda") and torch.cuda.is_available()) else "CPU",
        "train_gpu_name": args.train_gpu_name,
        "gpu_contention_check": {
            "before_external_pids": ext_pids_before,
            "after_external_pids": ext_pids_after,
            "clean_idle_gpu": (len(ext_pids_before) == 0 and len(ext_pids_after) == 0),
        },
        "vocab_size": tok.get_vocab_size(),
        "ja_chars_per_token": ja_chars_per_tok,
        "kv_compression_pure_x": round(base_kv_tot / float(max(1, dl2_kv_pure)), 2),
        "kv_compression_total_cache_x": round(base_kv_tot / float(max(1, dl2_kv_tot)), 2),
        "baseline_kv_bytes_per_tok": base_kv_tot,
        "diffloop_r2_pure_kv_bytes_per_tok": dl2_kv_pure,
        "diffloop_r2_total_cache_bytes_per_tok": dl2_kv_tot,
        "total_active_param_reduction_pct": round(100.0 * (1.0 - dl_params["active_unique_params"] / float(base_params["active_unique_params"])), 1),
        "non_embedding_trunk_param_reduction_pct": round(100.0 * (1.0 - dl_non_emb / float(max(1, base_non_emb))), 1),
        "training_speedup": speedup,
        "sft_checkpoints": {
            "baseline": str(b_sft_path.parent.name + "/" + b_sft_path.name),
            "diffloop": str(d_sft_path.parent.name + "/" + d_sft_path.name),
        },
    }

    payload = {
        "kpis": kpis,
        "hardware_and_decode": hw_bench,
        "gpu_resident_engram_decode": gpu_resident_engram,
        "context_length_scaling": ctx_scaling,
        "language_holdouts": holdout_eval,
        "ja_1400tok_retrieval": ja_retrieval,
        "ja_ad_mqar": ja_ad_mqar,
        "training_curves": {
            "baseline_modern12l": b_curve,
            "diffloop": d_curve,
        },
        "curated_ja_qa_demos": qa_demos,
    }

    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.out_md:
        md_lines = _render_markdown_summary(payload)
        Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[AD Bench] Saved benchmark results to {out_j}", flush=True)


def _render_markdown_summary(payload: dict[str, Any]) -> list[str]:
    k = payload["kpis"]
    hw = payload["hardware_and_decode"]
    ctx_s = payload.get("context_length_scaling", {})
    ho = payload["language_holdouts"]
    ret = payload["ja_1400tok_retrieval"]
    mqar = payload.get("ja_ad_mqar", {})
    demos = payload.get("curated_ja_qa_demos", [])

    d_keys = sorted(mqar.keys(), key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)
    d0 = d_keys[0] if len(d_keys) >= 1 else "d256"
    d1 = d_keys[1] if len(d_keys) >= 2 else d0

    lines = [
        "# 自動運転・組込み技術者向け比較レポート: Modern 12L Transformer vs DiffLoopLM (Anytime R=1/2/3)",
        "",
        f"- **推論計測GPU**: `{k['gpu_name']}` (事前学習ログGPU: `{k.get('train_gpu_name', 'NVIDIA A100-SXM4-80GB')}`) | **語彙サイズ (`DH-MinGram`)**: `{k['vocab_size']:,}`",
        f"- **KVキャッシュ削減倍率 (`R=2`)**: **`{k['kv_compression_pure_x']:.2f}x`** (潜在KV `{k['baseline_kv_bytes_per_tok']:,} B/tok -> {k['diffloop_r2_pure_kv_bytes_per_tok']:,} B/tok`; FoX状態込み `{k['diffloop_r2_total_cache_bytes_per_tok']:,} B/tok` = `{k['kv_compression_total_cache_x']:.2f}x`)",
        f"- **推論パラメータ削減**: 全体 **`-{k['total_active_param_reduction_pct']:.1f}%`**, 非Embedding幹線 **`-{k['non_embedding_trunk_param_reduction_pct']:.1f}%`**",
        "",
        "## 1. 未見ホールドアウト言語別 Loss / `BPB` & 車載マルチセンサ連想検索 (`JA-AD-MQAR`)",
        "",
        f"| モデル | 日本語 (`holdout_ja`) NLL / `BPB` | 英語 (`holdout_en`) NLL / `BPB` | コード (`holdout_code`) NLL / `BPB` | 1,400-tok 単一コピー Acc (`NLL`) | `JA-AD-MQAR` `{d0}` Exact (`NLL`) | `JA-AD-MQAR` `{d1}` Exact (`NLL`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_key in hw:
        lbl = hw[m_key]["label"]
        ja_s = ho.get("ja", {}).get(m_key, {})
        en_s = ho.get("en", {}).get(m_key, {})
        co_s = ho.get("code", {}).get(m_key, {})
        rt_s = ret.get(m_key, {})
        mq0 = mqar.get(d0, {}).get(m_key, {})
        mq1 = mqar.get(d1, {}).get(m_key, {})
        lines.append(
            f"| **`{lbl}`** | **{ja_s.get('nll', 0.0):.4f}** (`{ja_s.get('bpb', 0.0):.4f}`) | "
            f"{en_s.get('nll', 0.0):.4f} (`{en_s.get('bpb', 0.0):.4f}`) | "
            f"{co_s.get('nll', 0.0):.4f} (`{co_s.get('bpb', 0.0):.4f}`) | "
            f"{100.0 * rt_s.get('top1_acc', 0.0):.1f}% (`{rt_s.get('nll', 0.0):.3f}`) | "
            f"**{100.0 * mq0.get('exact_acc', 0.0):.1f}%** (`{mq0.get('nll', 0.0):.3f}`) | "
            f"**{100.0 * mq1.get('exact_acc', 0.0):.1f}%** (`{mq1.get('nll', 0.0):.3f}`) |"
        )

    lines.extend([
        "",
        "## 2. ウォームアップ済み推論レイテンシ・スループット (`ctx=256`) & 8GB KV予算あたり同時ストリーム容量",
        "",
        "| モデル | Active Params | Fwd FLOPs | 潜在KV (`Total`) B/tok | `B=1` 遅延 (`ms/tok`) | `B=1` 日本語文字/秒 | `B=32` スループット (`tok/s`) | 8GB KV最大同時ストリーム (`ctx=4096`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m_key, info in hw.items():
        act_m = info["parameters"]["active_unique_params"] / 1e6
        fl_m = info["flops"]["forward_flops_per_token_total"] / 1e6
        kv = info["kv_cache"]
        b1 = info["decode_throughput"].get("B1", {})
        b32 = info["decode_throughput"].get("B32", info["decode_throughput"].get("B4", {}))
        cap = info["ecu_capacity_scaling"]
        b32_tps = f"{b32.get('tokens_per_sec', 0.0):,.1f}" if not b32.get("oom") else "OOM"
        lines.append(
            f"| **`{info['label']}`** | {act_m:.1f}M | {fl_m:.1f}M | "
            f"**{kv['pure_kv_bytes_per_token']:,}** (`{kv['total_cache_bytes_per_token']:,}`) | "
            f"**{b1.get('latency_ms_per_token', 0.0):.2f} ms** | {b1.get('ja_chars_per_sec', 0.0):,.0f} 文字/s | "
            f"{b32_tps} | **{cap['max_concurrent_streams_ctx4096_total_cache']} streams** |"
        )

    if ctx_s:
        lines.extend([
            "",
            "## 3. コンテキスト長スケーリング (`ctx = 256 -> 8,192`, `B=32` & `B=64` 帯域・VRAM計測)",
            "",
            "> **技術的トレードオフの注記**: 短文脈 (`ctx=256`) では KV キャッシュ全体が GPU L2 キャッシュ内に収まるため、単一パスで標準 GQA カーネルを呼ぶ `Modern 12L` の方がカーネル起動・反復オーバーヘッドの分だけ僅かに有利になります。一方、車載マルチカメラ時系列ログや長距離走行履歴 (`ctx=2,048〜8,192`, `B=32/64`) では DRAM メモリ帯域と VRAM 容量が支配的となり、`DiffLoopLM` の `3.73x〜5.19x` KV 圧縮が VRAM 消費量を数 GB 単位で削減しつつ長文脈スループット低下を抑えます。",
            "",
            "| モデル | バッチ | コンテキスト長 | スループット (`tok/s`) | ステップ遅延 (`ms`) | 総KVキャッシュ (`MB`) | ピーク推論VRAM (`MB`) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m_key, info in hw.items():
            c_obj = ctx_s.get(m_key, {})
            for b_tag in ("B32", "B64"):
                for pt in c_obj.get(b_tag, []):
                    if pt.get("oom"):
                        lines.append(f"| `{info['label']}` | `{pt['batch_size']}` | `{pt['context_length']}` | **OOM** | — | — | **OOM** |")
                    else:
                        lines.append(
                            f"| `{info['label']}` | `{pt['batch_size']}` | `{pt['context_length']}` | "
                            f"**{pt['tokens_per_sec']:,.1f}** | {pt['latency_ms_per_token']:.2f} ms | "
                            f"**{pt['total_kv_cache_mb']:,.1f} MB** | **{pt['peak_decode_vram_mb']:,.1f} MB** |"
                        )

    if demos:
        lines.extend([
            "",
            "## 4. 車載ログ読解・基礎技術 日本語 Q&A 抜粋 (`Modern 12L` vs `DiffLoopLM R=1/2/3`)",
            "",
        ])
        for d in demos:
            b_rep = d.get("baseline_modern12l", {})
            r2_rep = d.get("diffloop", {}).get("R2", d.get("diffloop", {}).get("R1", {}))
            r3_rep = d.get("diffloop", {}).get("R3", r2_rep)
            lines.extend([
                f"### [{d.get('badge', d['category'])}] {d['title']}",
                f"- **Prompt**: {d['prompt'].replace(chr(10), ' ')}",
                f"- **Modern 12L** (`{b_rep.get('generated_tokens', 0)} tok`, stop=`{b_rep.get('stopped_cleanly', False)}`): {b_rep.get('text', '')}",
                f"- **DiffLoopLM R=2** (`{r2_rep.get('generated_tokens', 0)} tok`, stop=`{r2_rep.get('stopped_cleanly', False)}`, mean KL=`{r2_rep.get('mean_loop_kl', 0.0):.4f}`): {r2_rep.get('text', '')}",
                f"- **DiffLoopLM R=3** (`{r3_rep.get('generated_tokens', 0)} tok`, stop=`{r3_rep.get('stopped_cleanly', False)}`, mean KL=`{r3_rep.get('mean_loop_kl', 0.0):.4f}`): {r3_rep.get('text', '')}",
                "",
            ])

    return lines


if __name__ == "__main__":
    main()
