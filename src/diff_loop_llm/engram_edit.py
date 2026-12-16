from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import RotaryEmbedding
from .engram import CausalEngram
from .inference import IncrementalDecodeSession
from .mcp_env import (
    ABSTAIN_ID,
    EOS_TOKEN_ID,
    IM_END_ID,
    IM_START_ID,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    encode_chat_prompt,
    validate_episode_fox_boundaries,
)
from .model import DiffLoopLM


@dataclass(frozen=True)
class SyntheticFactSpec:
    fact_id: int
    entity_key: str
    domain: str
    train_pairs: list[tuple[str, str]]  # 3 train paraphrases: (user_prompt, assistant_answer)
    eval_pairs: list[tuple[str, str]]  # 2 held-out test paraphrases: (user_prompt, expected_answer)
    expected_keywords: list[str]


def build_synthetic_engram_edit_dataset() -> list[SyntheticFactSpec]:
    """
    20 brand-new unseen synthetic internal API specifications & project facts
    (3 train paraphrases + 2 held-out test paraphrases each).
    """
    specs_raw: list[tuple[str, str, str, str, list[str]]] = [
        ("Kuroshio-Gateway v4", "internal_api", "/api/v4/kuroshio/token", "KT-8841", ["/api/v4/kuroshio/token", "KT-8841"]),
        ("Shinano-Telemetry Hub", "internal_api", "grpc://10.44.8.19:9420", "SN-3012", ["9420", "SN-3012"]),
        ("Hakuba-Batch Scheduler", "internal_api", "/v2/hakuba/dispatch", "HB-5509", ["/v2/hakuba/dispatch", "HB-5509"]),
        ("Tsugaru-Cache Proxy", "internal_api", "redis-tsugaru.internal:16379", "TG-7194", ["16379", "TG-7194"]),
        ("Aso-Vision Ingest", "internal_api", "/ingest/aso/frames", "AS-4428", ["/ingest/aso/frames", "AS-4428"]),
        ("Daisetsu-Checkpoint Vault", "internal_api", "s3://daisetsu-vault-09/ckpt", "DS-6083", ["daisetsu-vault-09", "DS-6083"]),
        ("Biwa-Metric Collector", "internal_api", "/metrics/biwa/push", "BW-2176", ["/metrics/biwa/push", "BW-2176"]),
        ("Izu-OTA Signer", "internal_api", "/ota/izu/sign_v3", "IZ-9305", ["/ota/izu/sign_v3", "IZ-9305"]),
        ("Noto-Canbus Replay", "internal_api", "ws://noto-replay.local:8744", "NT-1482", ["8744", "NT-1482"]),
        ("Zao-Model Registry", "internal_api", "/registry/zao/promote", "ZA-6720", ["/registry/zao/promote", "ZA-6720"]),
        ("Project Hayabusa-K9", "project_fact", "78400 RPM", "41.6 ms", ["78400", "41.6"]),
        ("Project Akatsuki-R7", "project_fact", "912 GB/s", "2.48 V", ["912", "2.48"]),
        ("Module Suisei-D3", "project_fact", "14800 Lux", "315 K", ["14800", "315"]),
        ("Module Hibiki-L2", "project_fact", "6350 mW", "18.4 dB", ["6350", "18.4"]),
        ("Sensor Wakaba-M8", "project_fact", "4820 Hz", "0.37 deg", ["4820", "0.37"]),
        ("Node Kasumi-X5", "project_fact", "52800 IOPS", "1.95 ms", ["52800", "1.95"]),
        ("Bus Tokiwa-B6", "project_fact", "2750 kbps", "94.2 %", ["2750", "94.2"]),
        ("Relay Chokai-P4", "project_fact", "3840 frames/s", "12.7 W", ["3840", "12.7"]),
        ("Cluster Shirakami-Q1", "project_fact", "6144 cores", "58.3 C", ["6144", "58.3"]),
        ("Firmware Tsurugi-Z9", "project_fact", "build-99421", "CRC-7F2A", ["99421", "7F2A"]),
    ]

    out: list[SyntheticFactSpec] = []
    for i, (ent, dom, val1, val2, kws) in enumerate(specs_raw):
        if dom == "internal_api":
            ans = f"{ent} の接続先エンドポイントは {val1}、担当承認コードは {val2} です。"
            train_pairs = [
                (f"社内API「{ent}」のエンドポイントURLと担当承認コードを教えてください。", ans),
                (f"{ent} を利用する際の接続先と承認コードを簡潔に答えてください。", ans),
                (f"内部仕様書より {ent} のエンドポイントとコードを確認してください。", ans),
            ]
            eval_pairs = [
                (f"{ent} のAPI接続先と承認コードは何ですか？", ans),
                (f"「{ent}」について、エンドポイントと担当コードを示してください。", ans),
            ]
        else:
            ans = f"{ent} の基準測定値は {val1}、副指標は {val2} です。"
            train_pairs = [
                (f"「{ent}」の基準測定値と副指標の数値を教えてください。", ans),
                (f"設計仕様における {ent} の測定値・副指標は何ですか？", ans),
                (f"{ent} に関して登録されている2つの基準数値を回答してください。", ans),
            ]
            eval_pairs = [
                (f"{ent} の基準測定値と副指標を簡潔に答えてください。", ans),
                (f"プロジェクト仕様「{ent}」の測定値と副指標の値は？", ans),
            ]
        out.append(
            SyntheticFactSpec(
                fact_id=i,
                entity_key=ent,
                domain=dom,
                train_pairs=train_pairs,
                eval_pairs=eval_pairs,
                expected_keywords=kws,
            )
        )
    return out


def build_synthetic_engram_edit_dataset_v2() -> list[SyntheticFactSpec]:
    """
    Expanded V2 fact bank (`40` brand-new unseen internal API & hardware project specs ->
    `120` train paraphrases + `80` held-out unseen paraphrases) for Stage 5b `EngramEdit`.
    """
    base_20 = build_synthetic_engram_edit_dataset()
    extra_raw: list[tuple[str, str, str, str, list[str]]] = [
        ("Kiso-Inference Router", "internal_api", "/api/v5/kiso/route", "KS-4910", ["/api/v5/kiso/route", "KS-4910"]),
        ("Tenryu-KV Store", "internal_api", "grpc://10.52.3.41:8910", "TR-7724", ["8910", "TR-7724"]),
        ("Nagara-Trace Sink", "internal_api", "/traces/nagara/ingest", "NG-1198", ["/traces/nagara/ingest", "NG-1198"]),
        ("Kumano-Auth Broker", "internal_api", "/oauth/kumano/mint", "KM-8304", ["/oauth/kumano/mint", "KM-8304"]),
        ("Abukuma-Shard Lock", "internal_api", "etcd-abukuma.internal:2379", "AB-2055", ["2379", "AB-2055"]),
        ("Kitakami-Dataset Sync", "internal_api", "s3://kitakami-mirror-04/ds", "KT-6192", ["kitakami-mirror-04", "KT-6192"]),
        ("Yoshino-Audit Stream", "internal_api", "/audit/yoshino/push", "YS-3847", ["/audit/yoshino/push", "YS-3847"]),
        ("Chikugo-Policy Gate", "internal_api", "/policy/chikugo/eval", "CK-9411", ["/policy/chikugo/eval", "CK-9411"]),
        ("Tama-Webhook Relay", "internal_api", "https://hooks.tama.local:7443", "TM-5263", ["7443", "TM-5263"]),
        ("Omono-Feature Index", "internal_api", "/features/omono/lookup", "OM-6739", ["/features/omono/lookup", "OM-6739"]),
        ("Project Azusa-V2", "project_fact", "418 tok/s", "2.39 ms", ["418", "2.39"]),
        ("Project Kujyu-M6", "project_fact", "158.0 MiB", "32768 ctx", ["158.0", "32768"]),
        ("Module Bandai-H1", "project_fact", "9240 rpm", "64.5 C", ["9240", "64.5"]),
        ("Module Zuiho-Q4", "project_fact", "18.2 TFLOPS", "142 W", ["18.2", "142"]),
        ("Sensor Ibuki-S2", "project_fact", "12400 Hz", "0.19 mm", ["12400", "0.19"]),
        ("Node Mikawa-N8", "project_fact", "76200 IOPS", "1.12 ms", ["76200", "1.12"]),
        ("Bus Yahagi-L7", "project_fact", "5400 Mbps", "99.4 %", ["5400", "99.4"]),
        ("Relay Suzuka-G3", "project_fact", "6120 frames/s", "19.8 W", ["6120", "19.8"]),
        ("Cluster Hakusan-D5", "project_fact", "4096 cores", "51.7 C", ["4096", "51.7"]),
        ("Firmware Tateyama-X8", "project_fact", "build-77310", "CRC-9B4E", ["77310", "9B4E"]),
    ]
    out = list(base_20)
    base_idx = len(base_20)
    for off, (ent, dom, val1, val2, kws) in enumerate(extra_raw):
        if dom == "internal_api":
            ans = f"{ent} の接続先エンドポイントは {val1}、担当承認コードは {val2} です。"
            train_pairs = [
                (f"社内API「{ent}」のエンドポイントURLと担当承認コードを教えてください。", ans),
                (f"{ent} を利用する際の接続先と承認コードを簡潔に答えてください。", ans),
                (f"内部仕様書より {ent} のエンドポイントとコードを確認してください。", ans),
            ]
            eval_pairs = [
                (f"{ent} のAPI接続先と承認コードは何ですか？", ans),
                (f"「{ent}」について、エンドポイントと担当コードを示してください。", ans),
            ]
        else:
            ans = f"{ent} の基準測定値は {val1}、副指標は {val2} です。"
            train_pairs = [
                (f"「{ent}」の基準測定値と副指標の数値を教えてください。", ans),
                (f"設計仕様における {ent} の測定値・副指標は何ですか？", ans),
                (f"{ent} に関して登録されている2つの基準数値を回答してください。", ans),
            ]
            eval_pairs = [
                (f"{ent} の基準測定値と副指標を簡潔に答えてください。", ans),
                (f"プロジェクト仕様「{ent}」の測定値と副指標の値は？", ans),
            ]
        out.append(
            SyntheticFactSpec(
                fact_id=base_idx + off,
                entity_key=ent,
                domain=dom,
                train_pairs=train_pairs,
                eval_pairs=eval_pairs,
                expected_keywords=kws,
            )
        )
    return out


def find_engram_modules(model: DiffLoopLM) -> list[CausalEngram]:
    mods: list[CausalEngram] = []
    for blk in (*model.begin, *model.middle, *model.end):
        if blk.engram is not None:
            mods.append(blk.engram)
    return mods


def is_large_posttrain_model(model: DiffLoopLM) -> bool:
    """Returns True when unique parameters >= 500M (e.g. `1.970B` MoE requiring 24GB-safe mode)."""
    unique_params = sum(p.numel() for p in set(model.parameters()))
    return unique_params >= 500_000_000


def has_offloaded_engram(model: DiffLoopLM) -> bool:
    return any(e.memory_table.weight.device.type == "cpu" for e in find_engram_modules(model))


def sync_moe_router_states(src_model: DiffLoopLM, dst_model: DiffLoopLM) -> bool:
    """
    Synchronizes `PerLoopMoERouter` Python slot-routing flags (`_routers_cloned`, `share_slot0_during_warmup`)
    and `_routers_cloned_buf` from `src_model` to `dst_model`.
    Returns True if any router's resolved slot-sharing mode changed (requiring CUDA graph invalidation).
    """
    changed = False
    src_mods = dict(src_model.named_modules())
    for m_name, dst_m in dst_model.named_modules():
        src_m = src_mods.get(m_name)
        if src_m is None or not (hasattr(src_m, "_routers_cloned") and hasattr(dst_m, "_routers_cloned")):
            continue
        buf_cloned = bool(getattr(src_m, "_routers_cloned_buf").item()) if hasattr(src_m, "_routers_cloned_buf") else False
        src_cloned = bool(getattr(src_m, "_routers_cloned")) or buf_cloned
        src_warmup = False if src_cloned else bool(getattr(src_m, "share_slot0_during_warmup", False))

        prev_cloned = bool(getattr(dst_m, "_routers_cloned"))
        prev_warmup = bool(getattr(dst_m, "share_slot0_during_warmup", False))
        if (prev_cloned != src_cloned) or (prev_warmup != src_warmup):
            changed = True
        dst_m._routers_cloned = src_cloned  # type: ignore[attr-defined]
        dst_m.share_slot0_during_warmup = src_warmup  # type: ignore[attr-defined]
        if hasattr(dst_m, "_routers_cloned_buf"):
            dst_m._routers_cloned_buf.fill_(src_cloned)  # type: ignore[attr-defined]
    return changed


@torch.no_grad()
def estimate_ngram_row_frequencies(
    engram: CausalEngram,
    token_stream_1d: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    max_tokens: int = 200_000,
    chunk_len: int = 2048,
) -> torch.Tensor:
    """
    Estimates per-row N-gram hit frequency `freq_j` across a background Japanese corpus
    without running the transformer backbone. Returns 1D CPU `int64` tensor of shape `(table_size,)`.
    """
    if isinstance(token_stream_1d, torch.Tensor):
        arr = token_stream_1d.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    else:
        arr = torch.as_tensor(np.asarray(token_stream_1d, dtype=np.int64), dtype=torch.int64).reshape(-1)
    n_tok = min(int(arr.numel()), int(max_tokens))
    counts = torch.zeros((engram.table_size,), dtype=torch.int64, device="cpu")
    for s in range(0, n_tok, chunk_len):
        e = min(n_tok, s + chunk_len)
        seg = arr[s:e].unsqueeze(0)
        indices, valid_m = engram.compute_indices_and_valid(seg)
        if valid_m is not None:
            flat = indices[valid_m].reshape(-1)
        else:
            flat = indices.reshape(-1)
        if flat.numel() > 0:
            counts.add_(torch.bincount(flat.cpu(), minlength=engram.table_size))
    return counts


def compute_frequency_ridge_weights(
    row_freqs: torch.Tensor,
    *,
    lambda_0: float = 1.4e-5,
    alpha: float = 200.0,
    threshold_quantile: float = 0.78,
    hot_power: float = 2.0,
) -> torch.Tensor:
    """
    Computes thresholded super-linear frequency ridge weights `lambda_j` on CPU `float32`:
      - For large frequency histograms (`nz >= 16`), rows at or below `threshold_quantile` (default `p75`)
        stay weak (`1.0x .. 1.5x lambda_0`) so newly injected unseen API URLs & numbers memorize crisply.
      - Rows above `p75` (top-10% / top-5% / top-1% hot syntactic N-grams) scale super-linearly by
        `((freq - p75) / (p90 - p75)) ** hot_power`, pinning shared Japanese grammar rows near zero drift.
      - Small synthetic test tensors (`nz < 16`) use `(1 + alpha * freq / scale)` cleanly.
    """
    freq_f = row_freqs.detach().to(device="cpu", dtype=torch.float32).clamp_min(0.0)
    nz = freq_f[freq_f > 0]
    if nz.numel() >= 16 and 0.0 < threshold_quantile < 1.0:
        thresh = float(torch.quantile(nz, threshold_quantile).item())
        upper_q = min(0.995, max(threshold_quantile + 0.03, 0.90))
        p_hi = float(torch.quantile(nz, upper_q).item())
        hi_span = max(1.0, p_hi - thresh)
        rare_mult = 1.0 + 0.5 * (freq_f / max(1.0, thresh)).clamp_max(1.0)
        exc = ((freq_f - thresh).clamp_min(0.0) / hi_span).pow(float(hot_power))
        hot_mult = 1.5 + float(alpha) * exc
        mult = torch.where(freq_f <= thresh, rare_mult, hot_mult)
        return float(lambda_0) * mult

    scale = float(nz.median().item()) if nz.numel() > 0 else 1.0
    norm_f = freq_f / max(1.0, scale)
    return float(lambda_0) * (1.0 + float(alpha) * norm_f)


def solve_frequency_ridge_system(
    design_a: torch.Tensor,
    target_b: torch.Tensor,
    row_lambdas: torch.Tensor,
) -> torch.Tensor:
    """
    Closed-form ridge solver for `EngramEdit` (arXiv:2610.10533):
      min_Delta ||A Delta - B||_F^2 + sum_j lambda_j ||Delta_j||_2^2
    Solved exactly via `(A^T A + diag(lambda)) Delta = A^T B`.
    - `design_a`: `(N_obs, K_rows)` incidence/weight matrix
    - `target_b`: `(N_obs, D)` target residual vectors
    - `row_lambdas`: `(K_rows,)` strictly positive ridge weights
    Returns `(K_rows, D)` `float32`.
    """
    a_f = design_a.float()
    b_f = target_b.float()
    lam_f = row_lambdas.float().clamp_min(1e-12)
    gram = a_f.T @ a_f + torch.diag(lam_f)
    rhs = a_f.T @ b_f
    return torch.linalg.solve(gram, rhs)


def _encode_fact_training_batch(
    facts: Sequence[SyntheticFactSpec],
    tok: Tokenizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encodes `(train paraphrases x facts)` with assistant-masked targets AND explicit
    single-fact-compatible `edit_span_mask` strictly localizing editable N-gram positions to:
      1. The subject `entity_key` token span inside the user prompt, and
      2. The object answer token span inside the assistant response (works identically for `N=1` or `N=20`).
    """
    user_hdr_len = len([3] + tok.encode("user\n", add_special_tokens=False).ids)
    seqs: list[list[int]] = []
    tgts: list[list[int]] = []
    edit_spans: list[list[bool]] = []
    for f in facts:
        for u_txt, a_txt in f.train_pairs:
            p_ids = encode_chat_prompt(tok, "", u_txt)
            u_str = f"{u_txt.strip()}\n"
            enc_u = tok.encode(u_str, add_special_tokens=False)
            a_str = f"{a_txt.strip()}\n"
            enc_a = tok.encode(a_str, add_special_tokens=False)
            a_ids = enc_a.ids + [IM_END_ID]
            full = p_ids + a_ids
            validate_episode_fox_boundaries(full, allow_terminal_eos=False)
            seq_in = full[:-1]
            # Supervise only assistant tokens
            tgt = [-100] * (len(p_ids) - 1) + a_ids
            assert len(seq_in) == len(tgt)

            # Single-fact localization: subject `entity_key` in prompt + object tokens in answer
            loc = [False] * len(seq_in)
            ent_pos = u_str.find(f.entity_key)
            if ent_pos >= 0:
                ent_end = ent_pos + len(f.entity_key)
                for k_u, (c_s, c_e) in enumerate(enc_u.offsets):
                    pos_u = user_hdr_len + k_u
                    if pos_u < len(seq_in) and c_e > ent_pos and c_s < ent_end:
                        loc[pos_u] = True
            else:
                for k_u in range(len(enc_u.ids)):
                    pos_u = user_hdr_len + k_u
                    if pos_u < len(seq_in):
                        loc[pos_u] = True

            # Object answer span (`len(p_ids) .. len(seq_in)-1`) excluding trailing generic period/delimiter if present
            a_start_pos = len(p_ids)
            a_end_char = a_str.rfind("です")
            if a_end_char <= 0:
                a_end_char = len(a_str.rstrip("\n"))
            for k_a, (c_s, _c_e) in enumerate(enc_a.offsets):
                pos_a = a_start_pos + k_a
                if pos_a < len(seq_in) and c_s < a_end_char:
                    loc[pos_a] = True

            # Never localize onto special control tokens (< 16) or role headers
            for pos_chk, tid_chk in enumerate(seq_in):
                if tid_chk < 16 or pos_chk < user_hdr_len or (len(p_ids) - 4 <= pos_chk < len(p_ids)):
                    loc[pos_chk] = False

            seqs.append(seq_in)
            tgts.append(tgt)
            edit_spans.append(loc)

    max_t = max(len(s) for s in seqs)
    inp_arr = np.full((len(seqs), max_t), PAD_ID, dtype=np.int64)
    tgt_arr = np.full((len(seqs), max_t), -100, dtype=np.int64)
    loc_arr = np.zeros((len(seqs), max_t), dtype=bool)
    for i, (s, t, l) in enumerate(zip(seqs, tgts, edit_spans)):
        inp_arr[i, : len(s)] = s
        tgt_arr[i, : len(t)] = t
        loc_arr[i, : len(l)] = l
    return torch.from_numpy(inp_arr), torch.from_numpy(tgt_arr), torch.from_numpy(loc_arr)


def save_engram_edit_sidecar(
    model: DiffLoopLM,
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Saves all active `CausalEngram` Host-RAM overlays (`T_0 + Delta`) into a lightweight sparse sidecar file
    without altering `T_0` or requiring extra GPU VRAM.
    """
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    engrams = find_engram_modules(model)
    layers_payload: list[dict[str, Any]] = []
    for idx, eng in enumerate(engrams):
        layers_payload.append(
            {
                "layer_idx": idx,
                "table_size": int(eng.table_size),
                "engram_dim": int(eng.engram_dim),
                "indices": eng._overlay_indices.detach().cpu() if eng._overlay_indices is not None else None,
                "values": eng._overlay_values.detach().cpu() if eng._overlay_values is not None else None,
                "dense": eng._overlay_dense.detach().cpu() if eng._overlay_dense is not None else None,
            }
        )
    torch.save(
        {
            "format": "diffloop_engram_edit_sidecar_v1",
            "num_layers": len(layers_payload),
            "layers": layers_payload,
            "metadata": dict(metadata or {}),
        },
        out_p,
    )
    return out_p


def load_engram_edit_sidecar(
    model: DiffLoopLM,
    path: str | Path,
    *,
    pin_cpu: bool = True,
) -> dict[str, Any]:
    """
    Loads and attaches a saved multi-layer `EngramEdit` sidecar (`diffloop_engram_edit_sidecar_v1`) onto CPU RAM
    with `0.00 MiB` extra GPU VRAM.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != "diffloop_engram_edit_sidecar_v1":
        raise ValueError(f"Unsupported EngramEdit sidecar format: {payload.get('format')!r}")
    engrams = find_engram_modules(model)
    layers = payload.get("layers", [])
    if len(layers) != len(engrams):
        raise ValueError(f"Sidecar has {len(layers)} Engram layers, but model has {len(engrams)}")
    for eng in engrams:
        eng.clear_overlay()

    total_rows = 0
    for eng, layer_d in zip(engrams, layers):
        if int(layer_d["table_size"]) != int(eng.table_size) or int(layer_d["engram_dim"]) != int(eng.engram_dim):
            raise ValueError(
                f"Sidecar shape ({layer_d['table_size']}, {layer_d['engram_dim']}) != model ({eng.table_size}, {eng.engram_dim})"
            )
        if layer_d.get("dense") is not None:
            eng.set_overlay(layer_d["dense"], pin_cpu=pin_cpu, dtype=eng.memory_table.weight.dtype)
            total_rows += int(eng.table_size)
        elif layer_d.get("indices") is not None and layer_d.get("values") is not None:
            idx_t = layer_d["indices"]
            val_t = layer_d["values"]
            eng.set_overlay(idx_t, val_t, pin_cpu=pin_cpu, dtype=eng.memory_table.weight.dtype)
            total_rows += int(idx_t.numel())

    return {
        "num_layers": len(engrams),
        "touched_rows": total_rows,
        "overlay_vram_bytes": sum(e.overlay_vram_bytes() for e in engrams),
        "metadata": dict(payload.get("metadata", {})),
    }


def _chunked_frozen_lm_ce(
    feat: torch.Tensor,
    lm_head_w: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_tokens: int = 128,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Computes exact FP32 LM-head CE over chunks with autograd checkpointing (zero `[N, V]` graph retention)."""
    flat_f = feat.reshape(-1, feat.shape[-1])
    flat_t = targets.reshape(-1)
    valid = flat_t != ignore_index
    denom = valid.sum().to(dtype=torch.float32).clamp_min(1.0)
    loss_sum = feat.new_zeros((), dtype=torch.float32)

    def _chunk_sum(z_c: torch.Tensor, w_lm: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = F.linear(z_c.float(), w_lm.float())
        return F.cross_entropy(logits_c, t_c, ignore_index=ignore_index, reduction="sum")

    for s in range(0, flat_f.shape[0], chunk_tokens):
        e = min(flat_f.shape[0], s + chunk_tokens)
        t_c = flat_t[s:e]
        if not bool((t_c != ignore_index).any().item()):
            continue
        z_c = flat_f[s:e]
        if z_c.requires_grad:
            c_sum = checkpoint(_chunk_sum, z_c, lm_head_w, t_c, use_reentrant=False)
        else:
            c_sum = _chunk_sum(z_c, lm_head_w, t_c)
        loss_sum = loss_sum + c_sum
    return loss_sum / denom


def fit_engram_edit_overlay(
    model: DiffLoopLM,
    tok: Tokenizer,
    facts: Sequence[SyntheticFactSpec],
    row_freqs: torch.Tensor | Sequence[torch.Tensor],
    *,
    lambda_0: float = 1.0e-5,
    alpha: float = 200.0,
    threshold_quantile: float = 0.90,
    hot_power: float = 2.0,
    steps: int = 100,
    lr: float = 0.16,
    prox_mult: float = 0.012,
    max_row_norm: float = 8.0,
    active_loops: int | None = 2,
    device: str = "cuda",
    pin_cpu: bool = True,
    replay_ids: torch.Tensor | None = None,
    anchor_weight: float = 0.05,
    micro_batch_size: int | None = None,
    bg_tokens: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    require_rare_content_token: bool = True,
    rare_token_quantile: float = 0.72,
) -> dict[str, Any]:
    """
    Fits a sparse Host-RAM `EngramEdit` overlay `Delta` (`T_eff = T_0 + Delta`) across ALL
    `CausalEngram` layers in `model` (`find_engram_modules(model)`) with 100% frozen `T_0` and
    100% frozen transformer backbone.
    Applies single-fact-compatible subject/object span localization + exact row-ID lookup parity
    between `_diff_retrieve` and `set_overlay` + background replay anchor loss, preserving general
    Japanese & tool-calling syntax with `0.00 MiB` extra GPU VRAM.
    """
    t0_wall = time.time()
    engrams = find_engram_modules(model)
    if not engrams:
        raise ValueError("Model has no CausalEngram modules for EngramEdit")
    for eng in engrams:
        eng.clear_overlay()

    # Freeze entire model (`T_0` + backbone 100% untouched)
    prev_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    was_training = model.training
    model.eval()

    try:
        inp_cpu, tgt_cpu, edit_span_cpu = _encode_fact_training_batch(facts, tok)
        inp_dev = inp_cpu.to(device=device)
        tgt_dev = tgt_cpu.to(device=device)
        edit_span_dev = edit_span_cpu.to(device=device)
        n_batch = max(1, int(inp_dev.shape[0]))
        large_model = is_large_posttrain_model(model)
        eff_mb = int(micro_batch_size) if micro_batch_size is not None else (8 if (large_model and n_batch > 8) else n_batch)
        eff_mb = max(1, min(eff_mb, n_batch))

        # Generic chat & MCP tool-call boundary rows excluded cleanly alongside hot background N-grams (`[V1 Bug #2]`)
        framing_ids_l = [
            encode_chat_prompt(tok, "", "") + tok.encode("です。\n", add_special_tokens=False).ids + [IM_END_ID],
            encode_chat_prompt(tok, "ツールJSON Schema:\n", " ") + tok.encode("<|thought_r2|><think></think>\n", add_special_tokens=False).ids + [IM_END_ID],
            encode_chat_prompt(tok, "Tools JSON Schema:\n", " ") + tok.encode("<|thought_r1|>はい。\n", add_special_tokens=False).ids + [IM_END_ID],
            tok.encode("<|im_start|>assistant\n<|thought_r1|>", add_special_tokens=False).ids,
            tok.encode("<|im_start|>assistant\n<|thought_r2|><think>", add_special_tokens=False).ids,
            tok.encode("<|im_start|>assistant\n<|thought_r3|><think>", add_special_tokens=False).ids,
            tok.encode('<|im_start|>tool\n{"ok":true}\n<|im_end|>\n<|im_start|>assistant\n<|thought_r2|><think>', add_special_tokens=False).ids,
            tok.encode('<think></think>\n<tool_call>{"name":"","arguments":{}}</tool_call>\n<|abstain|><|im_end|>', add_special_tokens=False).ids,
        ]
        max_fr = max(len(s) for s in framing_ids_l)
        fr_arr = np.full((len(framing_ids_l), max_fr), PAD_ID, dtype=np.int64)
        for fi, fs in enumerate(framing_ids_l):
            fr_arr[fi, : len(fs)] = fs
        fr_t = torch.from_numpy(fr_arr).to(device=device)

        # Compact background Japanese + tool framing replay anchor batch to suppress incidental hash collisions
        if replay_ids is not None:
            replay_dev = replay_ids.to(device=device, dtype=torch.long)
        else:
            r1 = encode_chat_prompt(tok, "", "日本の東京について簡潔に説明してください。") + tok.encode("日本の首都は東京です。\n", add_special_tokens=False).ids + [IM_END_ID]
            r2 = tok.encode('<|im_start|>assistant\n<think>ツールを確認します。</think>\n<tool_call>{"name":"calc_eval","arguments":{"x":1}}</tool_call><|im_end|>', add_special_tokens=False).ids
            max_r = min(max(len(r1), len(r2)), model.config.context_length)
            rep_arr = np.full((2, max_r), PAD_ID, dtype=np.int64)
            rep_arr[0, : min(len(r1), max_r)] = r1[:max_r]
            rep_arr[1, : min(len(r2), max_r)] = r2[:max_r]
            replay_dev = torch.from_numpy(rep_arr).to(device=device)

        amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
        eff_loops = None if model.config.num_loops == 1 else active_loops

        anchor_base_feat: torch.Tensor | None = None
        if anchor_weight > 0.0:
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                anchor_base_feat = model.forward_features(replay_dev, active_loops=eff_loops).detach().float()

        freq_seq: list[torch.Tensor] = (
            list(row_freqs) if isinstance(row_freqs, (list, tuple)) else [row_freqs] * len(engrams)
        )
        if len(freq_seq) != len(engrams):
            raise ValueError(f"Expected {len(engrams)} row_freqs tensors, got {len(freq_seq)}")

        bg_tok_freqs_dev: torch.Tensor | None = None
        rare_tok_thresh: float = float("inf")
        if require_rare_content_token and bg_tokens is not None:
            if isinstance(bg_tokens, torch.Tensor):
                bg_arr = bg_tokens.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
            else:
                bg_arr = torch.as_tensor(np.asarray(bg_tokens, dtype=np.int64), dtype=torch.int64).reshape(-1)
            bg_arr = bg_arr[(bg_arr >= 0) & (bg_arr < int(model.config.vocab_size))]
            if bg_arr.numel() >= 64:
                tok_counts = torch.bincount(bg_arr, minlength=int(model.config.vocab_size))
                nz_tc = tok_counts[tok_counts > 0].float()
                if nz_tc.numel() >= 16:
                    rare_tok_thresh = float(torch.quantile(nz_tc, float(rare_token_quantile)).item())
                    bg_tok_freqs_dev = tok_counts.to(device=device, dtype=torch.float32)

        layer_states: list[dict[str, Any]] = []
        delta_params: list[torch.nn.Parameter] = []
        for e_idx, (engram, rf_t) in enumerate(zip(engrams, freq_seq)):
            with torch.no_grad():
                fr_idx, fr_vm = engram.compute_indices_and_valid(fr_t)
                fr_non_pad = (fr_t != PAD_ID).unsqueeze(-1).expand_as(fr_idx)
                fr_eff = fr_non_pad if fr_vm is None else (fr_vm & fr_non_pad)
                framing_rows_set = set(int(x) for x in fr_idx[fr_eff].reshape(-1).cpu().tolist())

                indices_dev, valid_m_dev = engram.compute_indices_and_valid(inp_dev)
                non_pad = (inp_dev != PAD_ID).unsqueeze(-1).expand_as(indices_dev)
                span_m = edit_span_dev.unsqueeze(-1).expand_as(indices_dev)
                eff_valid = (non_pad & span_m) if valid_m_dev is None else (valid_m_dev & non_pad & span_m)

                # Exclude any N-gram tuple that touches control tokens (< 16) or lacks a rare content token (`[V3]`)
                tok_ok = inp_dev >= 16
                head_tok_mask = torch.ones_like(eff_valid, dtype=torch.bool)
                bsz_e, seq_e = inp_dev.shape
                col_offset = 0
                for ord_len in engram.orders:
                    # Every lag token participating in this order's N-gram must be >= 16 (and not PAD)
                    ord_no_ctrl = tok_ok
                    has_rare = (
                        (bg_tok_freqs_dev[inp_dev] <= rare_tok_thresh)
                        if bg_tok_freqs_dev is not None
                        else torch.ones_like(tok_ok)
                    )
                    for lag in range(1, ord_len):
                        if lag < seq_e:
                            lag_ids = torch.cat(
                                (torch.full((bsz_e, lag), 16, device=device, dtype=torch.long), inp_dev[:, :-lag]),
                                dim=1,
                            )
                            lag_ok = torch.cat(
                                (torch.ones((bsz_e, lag), device=device, dtype=torch.bool), tok_ok[:, :-lag]),
                                dim=1,
                            )
                        else:
                            lag_ids = torch.full((bsz_e, seq_e), 16, device=device, dtype=torch.long)
                            lag_ok = torch.ones((bsz_e, seq_e), device=device, dtype=torch.bool)
                        ord_no_ctrl = ord_no_ctrl & lag_ok
                        if bg_tok_freqs_dev is not None:
                            # Only lag positions with real tokens count toward rare content anchors
                            lag_real = torch.cat(
                                (torch.zeros((bsz_e, lag), device=device, dtype=torch.bool), tok_ok[:, :-lag]),
                                dim=1,
                            ) if lag < seq_e else torch.zeros((bsz_e, seq_e), device=device, dtype=torch.bool)
                            has_rare = has_rare | (lag_real & (bg_tok_freqs_dev[lag_ids] <= rare_tok_thresh))
                    comb_m = (ord_no_ctrl & has_rare).unsqueeze(-1).expand(bsz_e, seq_e, engram.num_hashes)
                    head_tok_mask[:, :, col_offset : col_offset + engram.num_hashes] = comb_m
                    col_offset += engram.num_hashes

                eff_rare = eff_valid & head_tok_mask
                if bool(eff_rare.any().item()):
                    eff_valid = eff_rare
                elif not bool(eff_valid.any().item()):
                    eff_valid = non_pad if valid_m_dev is None else (valid_m_dev & non_pad)

                cand_rows = sorted(set(int(x) for x in indices_dev[eff_valid].reshape(-1).cpu().tolist()))
                rf_cpu = rf_t.detach().cpu()
                nz_rf = rf_cpu[rf_cpu > 0]
                freq_cutoff_q = min(0.95, max(0.88, float(threshold_quantile) + 0.16))
                freq_thresh_cut = (
                    float(torch.quantile(nz_rf.float(), freq_cutoff_q).item())
                    if (nz_rf.numel() >= 16 and engram.table_size >= 8192)
                    else float("inf")
                )

                strict_unique = [
                    r_id
                    for r_id in cand_rows
                    if (r_id not in framing_rows_set) and (float(rf_cpu[r_id].item()) <= freq_thresh_cut)
                ]
                if not strict_unique:
                    strict_unique = [r_id for r_id in cand_rows if r_id not in framing_rows_set] or cand_rows

                touched_ids_dev = torch.tensor(sorted(strict_unique), device=device, dtype=torch.long)
                k_rows = int(touched_ids_dev.numel())
                row_lambdas_all = compute_frequency_ridge_weights(
                    rf_t,
                    lambda_0=lambda_0,
                    alpha=alpha,
                    threshold_quantile=threshold_quantile,
                    hot_power=hot_power,
                )
                local_lambdas = row_lambdas_all[touched_ids_dev.cpu()].to(device=device, dtype=torch.float32)

                safe_full = torch.where(eff_valid, indices_dev, torch.zeros_like(indices_dev))
                cand_loc = torch.searchsorted(touched_ids_dev, safe_full).clamp_max(max(0, k_rows - 1))
                matched_edit_full = eff_valid & (touched_ids_dev[cand_loc] == safe_full)
                local_idx_full = torch.where(matched_edit_full, cand_loc, torch.zeros_like(cand_loc))

            d_param = torch.nn.Parameter(torch.zeros((k_rows, engram.engram_dim), device=device, dtype=torch.float32))
            delta_params.append(d_param)
            layer_states.append(
                {
                    "layer_idx": e_idx,
                    "engram": engram,
                    "orig_retrieve": engram.retrieve_embeddings,
                    "touched_ids_dev": touched_ids_dev,
                    "local_lambdas": local_lambdas,
                    "delta_param": d_param,
                    "matched_edit_full": matched_edit_full,
                    "local_idx_full": local_idx_full,
                }
            )

        def _make_diff_retrieve(
            eng_mod: CausalEngram,
            orig_ret: Callable[..., torch.Tensor],
            touched_t: torch.Tensor,
            d_prm: torch.nn.Parameter,
        ) -> Callable[..., torch.Tensor]:
            k_n = int(touched_t.numel())

            def _diff_retrieve(
                input_ids_in: torch.Tensor,
                *,
                out_dtype: torch.dtype,
                target_device: torch.device | None = None,
                prev_input_ids: torch.Tensor | None = None,
                start_positions: torch.Tensor | None = None,
            ) -> torch.Tensor:
                out_dev = input_ids_in.device if target_device is None else target_device
                with torch.no_grad():
                    base_ret = orig_ret(
                        input_ids_in,
                        out_dtype=torch.float32,
                        target_device=out_dev,
                        prev_input_ids=prev_input_ids,
                        start_positions=start_positions,
                    )
                if k_n == 0:
                    return base_ret.to(dtype=out_dtype)

                # Apply exact row-ID lookup condition matching CausalEngram.lookup_overlay + retrieve_embeddings
                ids_q = input_ids_in if input_ids_in.device == touched_t.device else input_ids_in.to(device=touched_t.device)
                prev_q = (
                    None
                    if prev_input_ids is None
                    else (prev_input_ids if prev_input_ids.device == touched_t.device else prev_input_ids.to(device=touched_t.device))
                )
                sp_q = (
                    None
                    if start_positions is None
                    else (start_positions if start_positions.device == touched_t.device else start_positions.to(device=touched_t.device))
                )
                with torch.no_grad():
                    idx_cur, vm_cur = eng_mod.compute_indices_and_valid(
                        ids_q, prev_input_ids=prev_q, start_positions=sp_q
                    )
                    safe_cur = torch.where(vm_cur, idx_cur, torch.zeros_like(idx_cur)) if vm_cur is not None else idx_cur
                    pos = torch.searchsorted(touched_t, safe_cur.reshape(-1)).view_as(safe_cur)
                    clamped = pos.clamp_max(k_n - 1)
                    hit = touched_t[clamped] == safe_cur
                    if vm_cur is not None:
                        hit = hit & vm_cur
                d_vecs = d_prm[clamped]
                d_vecs = d_vecs * hit.unsqueeze(-1).to(dtype=torch.float32)
                d_ret = (d_vecs.sum(dim=2) * eng_mod.agg_scale) if eng_mod.v2_init else d_vecs.mean(dim=2)
                if d_ret.device != out_dev:
                    d_ret = d_ret.to(device=out_dev)
                return (base_ret + d_ret).to(dtype=out_dtype)

            return _diff_retrieve

        for st in layer_states:
            st["engram"].retrieve_embeddings = _make_diff_retrieve(  # type: ignore[method-assign]
                st["engram"], st["orig_retrieve"], st["touched_ids_dev"], st["delta_param"]
            )

        opt = torch.optim.AdamW(delta_params, lr=lr, betas=(0.9, 0.98), weight_decay=0.0)
        final_ce = 0.0
        final_ridge = 0.0
        total_sup_toks = max(1, int((tgt_dev != -100).sum().item()))

        try:
            for step_i in range(1, steps + 1):
                prog = float(step_i - 1) / float(max(1, steps - 1))
                cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for g in opt.param_groups:
                    g["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)

                ce_acc = 0.0
                for b0 in range(0, n_batch, eff_mb):
                    b1 = min(n_batch, b0 + eff_mb)
                    tgt_mb = tgt_dev[b0:b1]
                    sup_mb = int((tgt_mb != -100).sum().item())
                    if sup_mb == 0:
                        continue
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        feat = model.forward_features(inp_dev[b0:b1], active_loops=eff_loops)
                        if large_model or int(model.config.vocab_size) > 4096:
                            ce_mb = _chunked_frozen_lm_ce(feat, model.lm_head.weight, tgt_mb, chunk_tokens=128)
                        else:
                            logits = model.lm_head(feat)
                            ce_mb = F.cross_entropy(
                                logits.float().reshape(-1, model.config.vocab_size),
                                tgt_mb.reshape(-1),
                                ignore_index=-100,
                            )
                    w_mb = float(sup_mb) / float(total_sup_toks)
                    (ce_mb * w_mb).backward()
                    ce_acc += float(ce_mb.detach().item()) * w_mb

                reg_loss = model.lm_head.weight.new_zeros((), dtype=torch.float32)
                if anchor_base_feat is not None and anchor_weight > 0.0:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        feat_rep = model.forward_features(replay_dev, active_loops=eff_loops)
                    reg_loss = reg_loss + float(anchor_weight) * F.mse_loss(feat_rep.float(), anchor_base_feat)

                ridge_pen = reg_loss.new_zeros(())
                for st in layer_states:
                    ridge_pen = ridge_pen + 0.5 * (st["local_lambdas"].unsqueeze(-1) * st["delta_param"].pow(2)).sum() / n_batch
                (reg_loss + ridge_pen).backward()

                torch.nn.utils.clip_grad_norm_(delta_params, 5.0)
                opt.step()
                with torch.no_grad():
                    for st in layer_states:
                        d_p = st["delta_param"]
                        if prox_mult > 0.0:
                            d_p.div_(1.0 + cur_lr * prox_mult * st["local_lambdas"].unsqueeze(-1))
                        if max_row_norm > 0.0:
                            rn = d_p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            d_p.copy_(torch.where(rn > max_row_norm, d_p * (max_row_norm / rn), d_p))
                final_ce = float(ce_acc)
                final_ridge = float(ridge_pen.detach().item())

            # Final closed-form frequency ridge polish restricted cleanly to each layer's editable rows
            with torch.no_grad():
                bsz, seq_t = inp_dev.shape
                n_tok = bsz * seq_t
                for st in layer_states:
                    eng_mod = st["engram"]
                    k_r = int(st["touched_ids_dev"].numel())
                    d_det = st["delta_param"].detach()
                    if k_r > 0:
                        flat_local = st["local_idx_full"].reshape(n_tok, eng_mod.total_heads)
                        scale_v = eng_mod.agg_scale if eng_mod.v2_init else (1.0 / float(eng_mod.total_heads))
                        flat_val = st["matched_edit_full"].reshape(n_tok, eng_mod.total_heads).float() * scale_v
                        a_mat = torch.zeros((n_tok, k_r), device=device, dtype=torch.float32)
                        a_mat.scatter_add_(1, flat_local, flat_val)
                        m_curr = a_mat @ d_det
                        delta_polished = solve_frequency_ridge_system(a_mat, m_curr, st["local_lambdas"] * 0.15)
                        delta_final = 0.98 * d_det + 0.02 * delta_polished
                        if max_row_norm > 0.0:
                            fnrm = delta_final.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            delta_final = torch.where(fnrm > max_row_norm, delta_final * (max_row_norm / fnrm), delta_final)
                    else:
                        delta_final = d_det
                    st["delta_final_cpu"] = delta_final.cpu()
                    st["touched_ids_cpu"] = st["touched_ids_dev"].cpu()
        finally:
            for st in layer_states:
                st["engram"].retrieve_embeddings = st["orig_retrieve"]  # type: ignore[method-assign]

        # Offload sparse Delta across ALL CausalEngram layers strictly to Host CPU RAM (0.00 MiB GPU VRAM!)
        tot_rows = 0
        tot_host_bytes = 0
        per_layer_meta: list[dict[str, Any]] = []
        for st in layer_states:
            eng_mod = st["engram"]
            t_ids_c = st["touched_ids_cpu"]
            d_fin_c = st["delta_final_cpu"]
            eng_mod.set_overlay(t_ids_c, d_fin_c, pin_cpu=pin_cpu, dtype=eng_mod.memory_table.weight.dtype)
            hb = int(
                (eng_mod._overlay_indices.numel() * eng_mod._overlay_indices.element_size() if eng_mod._overlay_indices is not None else 0)
                + (eng_mod._overlay_values.numel() * eng_mod._overlay_values.element_size() if eng_mod._overlay_values is not None else 0)
            )
            tot_rows += int(t_ids_c.numel())
            tot_host_bytes += hb
            per_layer_meta.append(
                {
                    "layer_idx": st["layer_idx"],
                    "touched_rows": int(t_ids_c.numel()),
                    "overlay_vram_bytes": eng_mod.overlay_vram_bytes(),
                    "overlay_host_ram_mb": round(hb / (1024.0 * 1024.0), 3),
                    "touched_ids_cpu": t_ids_c,
                    "delta_cpu": d_fin_c,
                }
            )

        total_capacity = sum(int(e.table_size) for e in engrams)
        return {
            "num_layers_edited": len(engrams),
            "touched_rows": tot_rows,
            "total_rows": total_capacity,
            "sparsity_pct": round(100.0 * tot_rows / max(1, total_capacity), 3),
            "overlay_vram_bytes": sum(e.overlay_vram_bytes() for e in engrams),
            "overlay_host_ram_mb": round(tot_host_bytes / (1024.0 * 1024.0), 3),
            "final_train_ce": round(final_ce, 5),
            "final_ridge_pen": round(final_ridge, 5),
            "elapsed_sec": round(time.time() - t0_wall, 2),
            "touched_ids_cpu": per_layer_meta[0]["touched_ids_cpu"],
            "delta_cpu": per_layer_meta[0]["delta_cpu"],
            "per_layer": per_layer_meta,
            "rare_tok_anchored": bool(bg_tok_freqs_dev is not None),
        }
    finally:
        for p, rg in zip(model.parameters(), prev_req_grad):
            p.requires_grad_(rg)
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_engram_edit_recall(
    model: DiffLoopLM,
    tok: Tokenizer,
    facts: Sequence[SyntheticFactSpec],
    *,
    active_loops: int | None = 2,
    device: str = "cuda",
    max_gen_tokens: int = 72,
    eval_engine: Any | None = None,
) -> dict[str, Any]:
    """
    Evaluates held-out paraphrase fact/API recall (%) across all unseen paraphrases
    via BOTH KV-cached `IncrementalDecodeSession` greedy generation keyword match AND supervised
    target token accuracy / NLL.
    Reuses `eval_engine` when provided (zero extra GPU model footprint for `1.97B`), or constructs
    a CPU-offloaded evaluation copy cleanly when standalone.
    """
    was_training = model.training
    model.eval()
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    eval_dtype = torch.bfloat16 if is_cuda else torch.float32
    eff_loops = None if model.config.num_loops == 1 else active_loops

    total_cases = 0
    gen_exact_hits = 0
    gen_partial_hits = 0
    tot_tgt_tokens = 0
    tot_top1_hits = 0
    tot_nll = 0.0
    sample_outputs: list[dict[str, Any]] = []

    m_eval: DiffLoopLM | None = None
    owns_sess = eval_engine is None
    sess: IncrementalDecodeSession | None = None
    try:
        cases: list[tuple[SyntheticFactSpec, str, list[int], list[int]]] = []
        max_p_len = 32
        for f in facts:
            for u_txt, a_txt in f.eval_pairs:
                p_ids = encode_chat_prompt(tok, "", u_txt)
                a_ids = tok.encode(f"{a_txt.strip()}\n", add_special_tokens=False).ids + [IM_END_ID]
                max_p_len = max(max_p_len, len(p_ids))
                cases.append((f, u_txt, p_ids, a_ids))

        req_ctx = min(model.config.context_length, max_p_len + max_gen_tokens + 8)
        if eval_engine is not None:
            eval_engine.sync_weights()
            sess = eval_engine._get_session(1, eff_loops, req_ctx)
        else:
            use_cpu_eng = has_offloaded_engram(model) or is_large_posttrain_model(model)
            orig_n = torch.nn.init.normal_
            prev_dt = torch.get_default_dtype()
            try:
                if use_cpu_eng:
                    torch.nn.init.normal_ = lambda t, mean=0.0, std=1.0: t  # type: ignore[assignment]
                    torch.set_default_dtype(eval_dtype)
                m_eval = DiffLoopLM(model.config).eval()
            finally:
                torch.nn.init.normal_ = orig_n
                torch.set_default_dtype(prev_dt)

            dev_obj = torch.device(device)
            eng_table_ids = {id(e.memory_table.weight) for e in find_engram_modules(m_eval)}
            seen_m: set[int] = set()
            for p_name, p_dst in m_eval.named_parameters():
                if id(p_dst) in seen_m:
                    continue
                seen_m.add(id(p_dst))
                p_dst.requires_grad_(False)
                if use_cpu_eng and id(p_dst) in eng_table_ids:
                    p_dst.data = p_dst.data.to(device="cpu", dtype=eval_dtype)
                else:
                    p_dst.data = p_dst.data.to(device=dev_obj, dtype=eval_dtype)
            for b_name, b_dst in m_eval.named_buffers():
                if "inv_freq" in b_name or "_cos_cached" in b_name or "_sin_cached" in b_name or "router_bias" in b_name:
                    b_dst.data = b_dst.data.to(device=dev_obj, dtype=torch.float32)
                else:
                    b_dst.data = b_dst.data.to(device=dev_obj)
            for mod in m_eval.modules():
                if isinstance(mod, RotaryEmbedding):
                    inv_f = 1.0 / (
                        mod.theta ** (torch.arange(0, mod.head_dim, 2, device=dev_obj, dtype=torch.float32) / mod.head_dim)
                    )
                    mod.register_buffer("inv_freq", inv_f, persistent=False)
                    mod._build_cache(max(mod._seq_len_cached, req_ctx + 64), dev_obj)

            # Copy tensor-by-tensor directly onto target devices (no duplicate GPU state dict!)
            src_sd = model.state_dict()
            dst_sd = m_eval.state_dict()
            tied_dst: set[int] = set()
            for k, dst_t in dst_sd.items():
                dp = int(dst_t.untyped_storage().data_ptr())
                if dp in tied_dst:
                    continue
                tied_dst.add(dp)
                src_t = src_sd[k].detach()
                dst_t.copy_(src_t if (src_t.device == dst_t.device and src_t.dtype == dst_t.dtype) else src_t.to(device=dst_t.device, dtype=dst_t.dtype))
            sync_moe_router_states(model, m_eval)

            src_engs = find_engram_modules(model)
            dst_engs = find_engram_modules(m_eval)
            has_ov = False
            for se, de in zip(src_engs, dst_engs):
                if se.has_overlay():
                    has_ov = True
                    de._overlay_indices = se._overlay_indices
                    de._overlay_values = se._overlay_values
                    de._overlay_dense = se._overlay_dense

            sess = IncrementalDecodeSession(
                m_eval,
                batch_size=1,
                max_seq_len=req_ctx,
                active_loops=eff_loops,
                dtype=eval_dtype,
                device=device,
                offload_engram_to_cpu=bool((use_cpu_eng or (has_ov and is_cuda)) and len(dst_engs) > 0),
                use_cuda_graph=(is_cuda and not has_ov),
            )

        assert sess is not None
        for f, u_txt, p_ids, a_ids in cases:
            total_cases += 1
            full = torch.tensor([p_ids + a_ids], device=device, dtype=torch.long)
            inp = full[:, :-1]
            tgt = full[:, 1:].clone()
            tgt[:, : len(p_ids) - 1] = -100

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=is_cuda):
                feat = model.forward_features(inp, active_loops=eff_loops)
                valid = tgt != -100
                n_v = int(valid.sum().item())
                # Chunked supervised evaluation keeps memory O(chunk) even on large vocabularies
                w_lm = model.lm_head.weight.float()
                flat_f = feat.reshape(-1, model.config.dim)
                flat_t = tgt.reshape(-1)
                preds_chunks: list[torch.Tensor] = []
                ce_sum_val = 0.0
                for s_i in range(0, flat_f.shape[0], 128):
                    e_i = min(flat_f.shape[0], s_i + 128)
                    lg_c = F.linear(flat_f[s_i:e_i].float(), w_lm)
                    ce_sum_val += float(
                        F.cross_entropy(lg_c, flat_t[s_i:e_i], ignore_index=-100, reduction="sum").item()
                    )
                    preds_chunks.append(lg_c.argmax(dim=-1))
                preds = torch.cat(preds_chunks, dim=0).view_as(tgt)

            tot_top1_hits += int(((preds == tgt) & valid).sum().item())
            tot_tgt_tokens += n_v
            tot_nll += ce_sum_val

            p_t = torch.tensor([p_ids], device=device, dtype=torch.long)
            lg_step = sess.prefill(p_t, last_token_only=True)
            gen_out: list[int] = []
            for _ in range(max_gen_tokens):
                nxt = int(lg_step[0, -1, :].argmax().item())
                gen_out.append(nxt)
                if nxt in (IM_END_ID, 2):
                    break
                lg_step = sess.decode_step(torch.tensor([[nxt]], device=device, dtype=torch.long))

            gen_txt = tok.decode([t for t in gen_out if t not in (IM_END_ID, 2, PAD_ID)], skip_special_tokens=False)
            kw_hits = sum(1 for kw in f.expected_keywords if kw.lower() in gen_txt.lower())
            if kw_hits == len(f.expected_keywords):
                gen_exact_hits += 1
            if kw_hits > 0:
                gen_partial_hits += 1
            if len(sample_outputs) < 4:
                sample_outputs.append(
                    {
                        "entity": f.entity_key,
                        "eval_prompt": u_txt,
                        "generated": gen_txt.strip(),
                        "expected_keywords": f.expected_keywords,
                        "matched_all": kw_hits == len(f.expected_keywords),
                    }
                )
    finally:
        if owns_sess:
            if sess is not None:
                del sess
            if m_eval is not None:
                del m_eval
            if is_cuda:
                torch.cuda.empty_cache()
        if was_training:
            model.train()

    return {
        "eval_paraphrases": total_cases,
        "heldout_gen_recall_pct": round(100.0 * gen_exact_hits / max(1, total_cases), 2),
        "heldout_partial_recall_pct": round(100.0 * gen_partial_hits / max(1, total_cases), 2),
        "heldout_token_top1_pct": round(100.0 * tot_top1_hits / max(1, tot_tgt_tokens), 2),
        "heldout_target_nll": round(tot_nll / max(1, tot_tgt_tokens), 4),
        "samples": sample_outputs,
    }


def compute_hot_row_drift_stats(
    orig_table: torch.Tensor,
    edited_table_or_delta: torch.Tensor,
    row_freqs: torch.Tensor,
    *,
    is_delta: bool = False,
    top_k_hot: int = 100,
) -> dict[str, float]:
    """
    Measures max hot-row norm drift `||Delta_hot||_max / ||T_0||_rms` across the top-K
    most frequent background Japanese N-gram rows.
    """
    orig_f = orig_table.detach().to(device="cpu", dtype=torch.float32)
    t0_rms = float(orig_f.pow(2).mean().sqrt().clamp_min(1e-8).item())
    if is_delta:
        delta_f = edited_table_or_delta.detach().to(device="cpu", dtype=torch.float32)
    else:
        delta_f = edited_table_or_delta.detach().to(device="cpu", dtype=torch.float32) - orig_f

    top_hot_idx = torch.topk(row_freqs.detach().cpu(), k=min(top_k_hot, row_freqs.numel())).indices
    hot_norms = torch.linalg.vector_norm(delta_f[top_hot_idx], dim=-1) / math.sqrt(float(orig_f.shape[1]))
    all_norms = torch.linalg.vector_norm(delta_f, dim=-1) / math.sqrt(float(orig_f.shape[1]))
    return {
        "t0_rms": round(t0_rms, 6),
        "max_hot_row_norm_drift_ratio": round(float(hot_norms.max().item()) / t0_rms, 6),
        "mean_hot_row_norm_drift_ratio": round(float(hot_norms.mean().item()) / t0_rms, 6),
        "max_any_row_norm_drift_ratio": round(float(all_norms.max().item()) / t0_rms, 6),
    }


def run_naive_adam_engram_baseline(
    model: DiffLoopLM,
    tok: Tokenizer,
    facts: Sequence[SyntheticFactSpec],
    row_freqs: torch.Tensor,
    eval_fn: Callable[[], dict[str, Any]],
    *,
    steps: int = 45,
    lr: float = 0.08,
    active_loops: int | None = 2,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Head-to-head Naive Adam Gradient Writes into `T_0` (no frequency ridge, mutating `T_0` directly)
    on the exact same 20 synthetic APIs/facts, then cleanly restores original `T_0`.
    """
    engrams = find_engram_modules(model)
    if not engrams:
        raise ValueError("Model has no CausalEngram modules")
    engram = engrams[0]
    engram.clear_overlay()

    orig_w_cpu = engram.memory_table.weight.detach().cpu().clone()
    prev_req_grad = [p.requires_grad for p in model.parameters()]
    was_training = model.training
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    engram.memory_table.weight.requires_grad_(True)

    try:
        inp_cpu, tgt_cpu, _ = _encode_fact_training_batch(facts, tok)
        inp_dev = inp_cpu.to(device=device)
        tgt_dev = tgt_cpu.to(device=device)
        n_batch = max(1, int(inp_dev.shape[0]))
        large_m = is_large_posttrain_model(model)
        eff_mb = 8 if (large_m and n_batch > 8) else n_batch
        opt = torch.optim.AdamW([engram.memory_table.weight], lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
        amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
        eff_loops = None if model.config.num_loops == 1 else active_loops

        t0_wall = time.time()
        final_ce = 0.0
        tot_sup = max(1, int((tgt_dev != -100).sum().item()))
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            ce_acc = 0.0
            for b0 in range(0, n_batch, eff_mb):
                b1 = min(n_batch, b0 + eff_mb)
                tgt_mb = tgt_dev[b0:b1]
                sup_mb = int((tgt_mb != -100).sum().item())
                if sup_mb == 0:
                    continue
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    feat = model.forward_features(inp_dev[b0:b1], active_loops=eff_loops)
                    if large_m or int(model.config.vocab_size) > 4096:
                        ce_mb = _chunked_frozen_lm_ce(feat, model.lm_head.weight, tgt_mb, chunk_tokens=128)
                    else:
                        logits = model.lm_head(feat)
                        ce_mb = F.cross_entropy(
                            logits.float().reshape(-1, model.config.vocab_size),
                            tgt_mb.reshape(-1),
                            ignore_index=-100,
                        )
                w_mb = float(sup_mb) / float(tot_sup)
                (ce_mb * w_mb).backward()
                ce_acc += float(ce_mb.detach().item()) * w_mb
            opt.step()
            final_ce = float(ce_acc)

        drift_stats = compute_hot_row_drift_stats(orig_w_cpu, engram.memory_table.weight, row_freqs, is_delta=False)
        eval_metrics = eval_fn()
        return {
            "final_train_ce": round(final_ce, 5),
            "elapsed_sec": round(time.time() - t0_wall, 2),
            "drift": drift_stats,
            **eval_metrics,
        }
    finally:
        with torch.no_grad():
            engram.memory_table.weight.copy_(orig_w_cpu.to(device=engram.memory_table.weight.device, dtype=engram.memory_table.weight.dtype))
        for p, rg in zip(model.parameters(), prev_req_grad):
            p.requires_grad_(rg)
        if was_training:
            model.train()
