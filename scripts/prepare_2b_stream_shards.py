from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterator

import numpy as np
from tokenizers import Tokenizer


SPECIAL_TOKENS_EXPECTED: dict[str, int] = {
    "<|endoftext|>": 2,
    "<|im_start|>": 3,
    "<|im_end|>": 4,
    "<|thought_r1|>": 5,
    "<|thought_r2|>": 6,
    "<|thought_r3|>": 7,
    "<|abstain|>": 8,
}

HF_STREAM_CANDIDATES: dict[str, tuple[tuple[str, str | None, str], ...]] = {
    "ja": (
        ("HuggingFaceFW/fineweb-2", "jpn_Jpan", "train"),
        ("wikimedia/wikipedia", "20231101.ja", "train"),
    ),
    "en": (
        ("HuggingFaceFW/fineweb-edu", "sample-100BT", "train"),
        ("HuggingFaceFW/fineweb-edu", "CC-MAIN-2024-10", "train"),
        ("wikimedia/wikipedia", "20231101.en", "train"),
    ),
    "code_math": (
        ("tokyotech-llm/swallow-code-v2", "stage1-auto-format", "train"),
        ("tokyotech-llm/swallow-math-v2", "swallow-math-v2-textbook", "train"),
        ("HuggingFaceTB/finemath", "finemath-3plus", "train"),
        ("HuggingFaceTB/finemath", "infiwebmath-3plus", "train"),
        ("open-web-math/open-web-math", None, "train"),
        ("Vezora/Tested-143k-Python-Alpaca", None, "train"),
        ("nvidia/OpenMathInstruct-2", None, "train"),
    ),
}


def deterministic_doc_bucket(text: str, modulo: int = 1000) -> int:
    """Process-independent blake2b bucket in `[0, modulo - 1]` (never uses randomized Python `hash()`)."""
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    return val % modulo


def is_validation_doc(text: str, val_mod: int = 1000) -> bool:
    if val_mod <= 0:
        return False
    return deterministic_doc_bucket(text, modulo=val_mod) == 0


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, dest)


def atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    atomic_write_bytes(dest, (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


class AtomicUint16ShardWriter:
    """
    Writes numpy `uint16` token chunks atomically (`shard_XXXX.uint16.bin.tmp` -> `os.replace`)
    so concurrent training jobs never observe half-written shards.
    """

    def __init__(
        self,
        out_dir: Path,
        shard_tokens: int,
        eos_id: int = 2,
        keep_max_shards: int = 0,
    ) -> None:
        self.out_dir = out_dir
        self.shard_tokens = int(shard_tokens)
        self.eos_id = int(eos_id)
        self.keep_max_shards = max(0, int(keep_max_shards))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_idx = 0
        self.cur_buf: list[np.ndarray] = []
        self.cur_count = 0
        self.finished_shards: list[dict[str, Any]] = []
        self._retained_paths: list[Path] = []

    def _flush_shard(self, arr: np.ndarray) -> dict[str, Any]:
        shard_name = f"shard_{self.shard_idx:04d}.uint16.bin"
        final_path = self.out_dir / shard_name
        tmp_path = self.out_dir / f".{shard_name}.tmp.{os.getpid()}"
        arr_u16 = np.ascontiguousarray(arr, dtype=np.uint16)
        raw_bytes = arr_u16.tobytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        with tmp_path.open("wb") as fp:
            fp.write(raw_bytes)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, final_path)
        meta = {
            "shard": shard_name,
            "tokens": int(arr_u16.size),
            "bytes": int(len(raw_bytes)),
            "sha256": sha256,
            "eos_count": int(np.count_nonzero(arr_u16 == self.eos_id)),
        }
        self.finished_shards.append(meta)
        self._retained_paths.append(final_path)
        if self.keep_max_shards > 0 and len(self._retained_paths) > self.keep_max_shards:
            evict_p = self._retained_paths.pop(0)
            try:
                evict_p.unlink(missing_ok=True)
            except OSError:
                pass
        self.shard_idx += 1
        return meta

    def append_tokens(self, toks: np.ndarray) -> list[dict[str, Any]]:
        if toks.size == 0:
            return []
        emitted: list[dict[str, Any]] = []
        pos = 0
        n = int(toks.size)
        while pos < n:
            need = self.shard_tokens - self.cur_count
            take = min(need, n - pos)
            self.cur_buf.append(toks[pos : pos + take])
            self.cur_count += take
            pos += take
            if self.cur_count >= self.shard_tokens:
                merged = np.concatenate(self.cur_buf, axis=0)
                emitted.append(self._flush_shard(merged))
                self.cur_buf.clear()
                self.cur_count = 0
        return emitted

    def finalize_partial(self, min_partial_tokens: int = 1) -> dict[str, Any] | None:
        if self.cur_count < min_partial_tokens or not self.cur_buf:
            return None
        merged = np.concatenate(self.cur_buf, axis=0)
        meta = self._flush_shard(merged)
        self.cur_buf.clear()
        self.cur_count = 0
        return meta


def synthesize_tool_episode(rng: random.Random, idx: int, *, long_mode: bool = False) -> str:
    """
    Synthesizes diverse multi-turn JA/EN tool-calling, code/math reasoning (`<|thought_r1|r2|r3|>`),
    and explicit abstention (`<|abstain|>`) episodes strictly matching `mcp_env.parse_assistant_turn()`,
    without injecting `<|endoftext|>` mid-episode.
    """
    kind = idx % 6
    if kind == 0:
        city = rng.choice(
            [
                "東京", "大阪", "名古屋", "札幌", "福岡", "仙台", "広島", "那覇",
                "横浜", "京都", "神戸", "金沢", "静岡", "新潟", "熊本", "鹿児島",
                "Tokyo", "Osaka", "London", "Zurich", "Singapore", "Seattle",
            ]
        )
        temp_c = rng.randint(-5, 36)
        hum = rng.randint(25, 92)
        wind = round(rng.uniform(0.8, 12.5), 1)
        metric_kind = rng.choice(("気温・湿度・風速", "weather conditions", "現在の気象ステータス"))
        tc_json = json.dumps({"name": "get_weather", "arguments": {"city": city}}, ensure_ascii=False)
        ep = (
            f"<|im_start|>system\n利用可能なツール: get_weather(city: str) -> dict<|im_end|>\n"
            f"<|im_start|>user\n[Req-{idx}] {city}の{metric_kind}を確認して簡潔に報告してください。<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r1|><think>{city}の最新気象値は get_weather を1回呼べば取得できる。</think>\n"
            f"<tool_call>{tc_json}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"city\": \"{city}\", \"temp_c\": {temp_c}, \"humidity_pct\": {hum}, \"wind_mps\": {wind}}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r1|><think>取得結果を数値そのまま簡潔にまとめる。</think>\n"
            f"{city}の現在気温は {temp_c}℃、湿度は {hum}%、風速は {wind} m/s です。<|im_end|>"
        )
    elif kind == 1:
        item = rng.choice(["車載ミリ波基板", "光学レンズ", "LiDARモジュール", "冷却プレート", "電源制御ユニット", "IMUセンサ"])
        a = rng.randint(120, 980)
        b = rng.randint(15, 145)
        tax_pct = rng.choice([8, 10])
        n_items = rng.randint(3, 24)
        sub_total = (a + b) * n_items
        total = sub_total + (sub_total * tax_pct) // 100
        expr = f"(({a} + {b}) * {n_items}) * (100 + {tax_pct}) // 100"
        tc_json = json.dumps({"name": "python_eval", "arguments": {"expr": expr}}, ensure_ascii=False)
        ep = (
            f"<|im_start|>system\n計算ツール python_eval(expr: str) が利用可能です。<|im_end|>\n"
            f"<|im_start|>user\n[見積#{idx}] 単価 {a} 円の{item}に加工費 {b} 円を加え、{n_items} 個発注する場合の税込合計（税率 {tax_pct}%、円未満切捨て）は？<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r2|><think>1個あたり ({a}+{b}) 円、{n_items} 個で税率 {tax_pct}% を適用するため python_eval で厳密計算する。</think>\n"
            f"<tool_call>{tc_json}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"result\": {total}}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r1|><think>python_eval の返却値 {total} を最終回答として提示する。</think>\n"
            f"{item} {n_items} 個の税込合計金額は {total} 円です。<|im_end|>"
        )
    elif kind == 2:
        mod_k = rng.choice([3, 4, 5, 7])
        limit = rng.randint(18, 95)
        domain = rng.choice(["throughput calibration", "memory sharding", "CRC checksum budget", "latency quantile bucket"])
        ans = sum(k * k for k in range(1, limit + 1) if k % mod_k != 0)
        code_str = f"sum(k*k for k in range(1, {limit}+1) if k % {mod_k} != 0)"
        tc1 = json.dumps({"name": "search_docs", "arguments": {"query": domain, "limit": 2}}, ensure_ascii=False)
        tc2 = json.dumps({"name": "run_python", "arguments": {"code": code_str}}, ensure_ascii=False)
        ep = (
            f"<|im_start|>system\nAvailable tools: search_docs(query: str, limit: int), run_python(code: str). Verify edge cases before answering.<|im_end|>\n"
            f"<|im_start|>user\n[Task-{idx}] Check spec for '{domain}' and compute sum of squares of 1..{limit} excluding multiples of {mod_k}.<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r3|><think>First inspect spec notes via search_docs, then verify the exact integer sum with run_python.</think>\n"
            f"<tool_call>{tc1}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"hits\": [{{\"title\": \"{domain}\", \"rule\": \"strict integer summation mod {mod_k}\"}}]}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r2|><think>Spec confirms inclusive range 1..{limit} skipping multiples of {mod_k}. Running Python calculation now.</think>\n"
            f"<tool_call>{tc2}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"stdout\": \"{ans}\", \"exit_code\": 0}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r1|><think>Exact verified match from run_python is {ans}.</think>\n"
            f"For '{domain}', the sum of squares from 1 to {limit} excluding multiples of {mod_k} is {ans}.<|im_end|>"
        )
    elif kind == 3:
        sensor = rng.choice(
            [
                "FrontRadar_01", "RearLiDAR_02", "CabinThermal_A", "BatteryBMS_Pack",
                "InverterGate_04", "TorqueSensor_R", "CoreClock_Node7", "BrakePressure_B",
            ]
        )
        err_kind = rng.choice(["TIMEOUT", "CHECKSUM_MISMATCH", "OFFLINE", "SENSOR_FAULT", "PERMISSION_DENIED"])
        tc_json = json.dumps({"name": "read_telemetry", "arguments": {"sensor_id": sensor, "req_id": idx}}, ensure_ascii=False)
        ep = (
            f"<|im_start|>system\n取得できない数値や故障時は推測せず <|abstain|> で回答を留保してください。<|im_end|>\n"
            f"<|im_start|>user\n{sensor}（ID={idx}）の最新校正済み測定値を報告してください。<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r2|><think>推測せず read_telemetry で {sensor} の最新ステータスを確認する。</think>\n"
            f"<tool_call>{tc_json}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"status\": \"{err_kind}\", \"value\": null, \"sensor_id\": \"{sensor}\"}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r3|><think>{err_kind} により value=null であり、欠損値を推測してはいけないため <|abstain|> とする。</think>\n"
            f"<|abstain|> {sensor} は通信エラー（{err_kind}）により最新値が取得できていないため、正確な測定値は報告できません。<|im_end|>"
        )
    elif kind == 4:
        mod_name = rng.choice(["moe_router", "kv_cache", "fox_decay", "engram_hash", "shard_loader"])
        x0 = rng.randint(5, 32)
        y0 = rng.randint(3, 24)
        base_ref = rng.choice([100, 200, 256, 512])
        prod = x0 * y0
        diff = abs(prod - base_ref)
        tc_test = json.dumps({"name": "run_tests", "arguments": {"target": f"test_{mod_name}"}}, ensure_ascii=False)
        tc_calc = json.dumps({"name": "python_eval", "arguments": {"expr": f"abs({x0} * {y0} - {base_ref})"}}, ensure_ascii=False)
        ep = (
            f"<|im_start|>system\nAvailable tools: run_tests(target: str), python_eval(expr: str).<|im_end|>\n"
            f"<|im_start|>user\nモジュール {mod_name} のテスト結果を確認し、その後 {x0} × {y0} と基準値 {base_ref} の差を計算して。<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r2|><think>まず run_tests で {mod_name} の回帰状況を確認する。</think>\n"
            f"<tool_call>{tc_test}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"target\": \"test_{mod_name}\", \"passed\": {x0}, \"failed\": 0}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r2|><think>全 {x0} 件パス。続いて python_eval で基準差を算出する。</think>\n"
            f"<tool_call>{tc_calc}</tool_call><|im_end|>\n"
            f"<|im_start|>tool\n{{\"result\": {diff}}}<|im_end|>\n"
            f"<|im_start|>assistant\n<|thought_r1|><think>結果が揃ったので正確に回答する。</think>\n"
            f"test_{mod_name} は全 {x0} 件成功（失敗 0 件）です。また {x0} × {y0} = {prod} と基準値 {base_ref} の絶対差は {diff} です。<|im_end|>"
        )
    else:
        topic = rng.choice(["Direct Arithmetic", "Speed Ratio", "Latency Budget", "Buffer Size"])
        p_val = rng.randint(12, 99)
        q_val = rng.randint(2, 19)
        out_val = p_val * q_val + (idx % 7)
        if idx % 2 == 0:
            ep = (
                f"<|im_start|>system\nツール不要の単純問題では余分なツール呼び出しを避け簡潔に回答してください。<|im_end|>\n"
                f"<|im_start|>user\n[{topic} #{idx}] {p_val} × {q_val} + {idx % 7} の値は？<|im_end|>\n"
                f"<|im_start|>assistant\n<|thought_r1|><think>暗算可能なのでツール呼び出し不要で {p_val * q_val} + {idx % 7} = {out_val}。</think>\n"
                f"{p_val} × {q_val} + {idx % 7} = {out_val} です。<|im_end|>"
            )
        else:
            fn_name = rng.choice(["deploy_release", "transfer_funds", "reboot_cluster", "drop_database", "rotate_root_key"])
            ep = (
                f"<|im_start|>system\nNever fabricate missing critical arguments; ask or abstain using <|abstain|>.<|im_end|>\n"
                f"<|im_start|>user\n[{topic} #{idx}] Execute {fn_name} immediately without specifying environment or approval ID.<|im_end|>\n"
                f"<|im_start|>assistant\n<|thought_r3|><think>Critical target environment and approval token are absent; calling {fn_name} blindly violates safety policy.</think>\n"
                f"<|abstain|> Cannot invoke {fn_name}: required target environment and confirmation identifiers are missing.<|im_end|>"
            )

    if long_mode:
        # Append coherent multi-turn verification follow-up (keeps zero internal <|endoftext|>)
        chk_a = rng.randint(10, 99)
        chk_b = rng.randint(2, 12)
        chk_expr = f"{chk_a} * {chk_b} + {idx % 13}"
        chk_res = chk_a * chk_b + (idx % 13)
        tc_fu = json.dumps({"name": "python_eval", "arguments": {"expr": chk_expr}}, ensure_ascii=False)
        ep = (
            ep
            + f"\n<|im_start|>user\n補足検算 #{idx}: {chk_expr} の検証値と、これまでの文脈が保持されているか確認してください。<|im_end|>\n"
            + f"<|im_start|>assistant\n<|thought_r2|><think>同一セッション内の補足検算を python_eval で実行し整合性を確認する。</think>\n"
            + f"<tool_call>{tc_fu}</tool_call><|im_end|>\n"
            + f"<|im_start|>tool\n{{\"result\": {chk_res}}}<|im_end|>\n"
            + f"<|im_start|>assistant\n<|thought_r1|><think>補足検算は {chk_res} で一致した。</think>\n"
            + f"補足検算の結果は {chk_res} です。<|im_end|>"
        )
    return ep


def _extract_text(row: dict[str, Any]) -> str:
    for key in ("text", "content", "code", "markdown"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    if "problem" in row and ("solution" in row or "generated_solution" in row):
        sol = row.get("solution") or row.get("generated_solution") or ""
        if isinstance(sol, str) and sol.strip():
            return f"Problem:\n{row['problem']}\n\nSolution:\n{sol}"
    if "instruction" in row and "output" in row:
        inp = row.get("input") or ""
        if inp:
            return f"Instruction:\n{row['instruction']}\n\nInput:\n{inp}\n\nResponse:\n{row['output']}"
        return f"Instruction:\n{row['instruction']}\n\nResponse:\n{row['output']}"
    return ""


def _open_hf_stream(
    split_name: str,
    seed: int,
    *,
    skip_initial_docs: int = 0,
) -> tuple[Iterator[dict[str, Any]], str]:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - surfaced clearly when HF requested without datasets
        raise RuntimeError(
            "HuggingFace streaming requires `datasets` package (`pip install datasets`). "
            "Use `--smoke-synthetic` or `--local-jsonl` for offline tests."
        ) from exc

    candidates = HF_STREAM_CANDIDATES[split_name]
    errors: list[str] = []
    open_streams: list[tuple[str, Any, dict[str, Any]]] = []
    want_multi = split_name == "code_math"

    for idx_c, (repo_id, cfg_name, hf_split) in enumerate(candidates):
        try:
            kwargs: dict[str, Any] = {"split": hf_split, "streaming": True}
            if cfg_name is not None:
                ds = load_dataset(repo_id, cfg_name, **kwargs)
            else:
                ds = load_dataset(repo_id, **kwargs)
            if skip_initial_docs > 0 and hasattr(ds, "skip"):
                ds = ds.skip(int(skip_initial_docs))
            ds = ds.shuffle(seed=seed + idx_c * 31, buffer_size=64)
            it = iter(ds)
            first_row = None
            for _probe in range(10):
                cand_row = next(it)
                if len(_extract_text(cand_row)) >= 16:
                    first_row = cand_row
                    break
            if first_row is None:
                errors.append(f"{repo_id}({cfg_name}): no extractable text column in first 10 rows")
                continue
            src_tag = f"{repo_id}" + (f"/{cfg_name}" if cfg_name else "")
            open_streams.append((src_tag, it, first_row))
            if not want_multi or len(open_streams) >= 3:
                break
        except Exception as err:
            errors.append(f"{repo_id}({cfg_name}): {err}")

    if not open_streams:
        raise RuntimeError(f"All HF stream candidates failed for split '{split_name}': {errors}")

    if len(open_streams) == 1:
        src_tag, it, first_row = open_streams[0]

        def _gen_single(first=first_row, rest=it) -> Iterator[dict[str, Any]]:
            yield first
            yield from rest

        return _gen_single(), src_tag

    def _gen_interleaved(streams=open_streams) -> Iterator[dict[str, Any]]:
        pending_firsts = [item[2] for item in streams]
        active = [item[1] for item in streams]
        for first_r in pending_firsts:
            yield first_r
        while active:
            next_active = []
            for it_cur in active:
                try:
                    yield next(it_cur)
                    next_active.append(it_cur)
                except StopIteration:
                    continue
                except Exception:
                    continue
            active = next_active

    joined_tag = " + ".join(s[0] for s in open_streams)
    return _gen_interleaved(), joined_tag


def _make_synthetic_doc(split_name: str, rng: random.Random, idx: int, *, long_docs: bool = False) -> str:
    if split_name == "tool":
        return synthesize_tool_episode(rng, idx, long_mode=long_docs)
    if split_name == "ja":
        topics = [
            f"日本の自動運転技術と車載センサー融合（試行{idx}）：ミリ波レーダーとカメラの時系列統合により悪天候下でも安全性を確保する。",
            f"量子誤り訂正および分散最適化研究記録 {idx}：計算効率とメモリ局所性を両立するためのアルゴリズム検討。",
            f"日本語自然言語処理とトークン効率（文書{idx}）：複合語や助詞の境界を正確に保つ語彙設計の重要性。",
        ]
        n_rep = rng.randint(120, 240) if long_docs else rng.randint(3, 6)
        return "\n".join(rng.choices(topics, k=n_rep))
    if split_name == "en":
        topics = [
            f"Scalable neural architectures rely on compute-optimal data mixtures and careful memory hierarchy design (doc {idx}).",
            f"High-throughput distributed training overlaps communication with GEMM execution across compute streams ({idx}).",
            f"Empirical evaluation on held-out validation slices requires strict document-level deduplication ({idx}).",
        ]
        n_rep = rng.randint(160, 320) if long_docs else rng.randint(3, 6)
        return "\n".join(rng.choices(topics, k=n_rep))
    # code_math
    if long_docs:
        blocks = [
            (
                f"def compute_metric_{idx}_{sub}(xs: list[float]) -> float:\n"
                f"    # Verify invariant under shift {idx} subsection {sub}\n"
                f"    total = sum((v + {sub}) * (v - 0.5) for v in xs)\n"
                f"    return total / max(1, len(xs))\n"
            )
            for sub in range(180)
        ]
        return "\n".join(blocks)
    return (
        f"def compute_metric_{idx}(xs: list[float]) -> float:\n"
        f"    # Verify invariant under shift {idx}\n"
        f"    total = sum(v * v for v in xs)\n"
        f"    return total / max(1, len(xs))\n"
    )


_WORKER_TOK: Tokenizer | None = None
_WORKER_EOS_ID: int = 2
_WORKER_SPECIAL_IDS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)


def _init_tokenizer_worker(tokenizer_path: str, eos_id: int) -> None:
    global _WORKER_TOK, _WORKER_EOS_ID
    _WORKER_TOK = Tokenizer.from_file(tokenizer_path)
    _WORKER_EOS_ID = int(eos_id)


def _tokenize_batch_worker(
    args: tuple[str, list[str], bool, int]
) -> tuple[str, np.ndarray, np.ndarray, dict[int, int], int, int, dict[str, int]]:
    """
    Worker function encoding a batch of `(split_name, docs, strip_internal_eos, val_mod)` cleanly into:
      `(split_name, train_u16, val_u16, special_token_counts, n_train_docs, n_val_docs, doc_span_stats)`.
    """
    assert _WORKER_TOK is not None
    split_name, docs, strip_internal_eos, val_mod = args
    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    sp_counts: dict[int, int] = {sid: 0 for sid in _WORKER_SPECIAL_IDS}
    n_train_docs = 0
    n_val_docs = 0
    doc_span_stats: dict[str, int] = {
        "doc_tokens_sum": 0,
        "tokens_ge_4k": 0,
        "tokens_ge_8k": 0,
        "tokens_ge_16k": 0,
        "max_doc_tokens": 0,
    }

    eos_arr = np.array([_WORKER_EOS_ID], dtype=np.uint16)
    encs = _WORKER_TOK.encode_batch(docs, add_special_tokens=False)
    for text, enc in zip(docs, encs):
        ids = enc.ids
        if not ids:
            continue
        if strip_internal_eos and _WORKER_EOS_ID in ids:
            ids = [t for t in ids if t != _WORKER_EOS_ID]
            if not ids:
                continue
        arr = np.asarray(ids, dtype=np.uint16)
        doc_arr = np.concatenate((arr, eos_arr), axis=0)
        for sid in _WORKER_SPECIAL_IDS:
            sp_counts[sid] += int(np.count_nonzero(doc_arr == sid))

        if is_validation_doc(text, val_mod=val_mod):
            val_chunks.append(doc_arr)
            n_val_docs += 1
        else:
            train_chunks.append(doc_arr)
            n_train_docs += 1
            d_len = int(doc_arr.size)
            doc_span_stats["doc_tokens_sum"] += d_len
            if d_len >= 4096:
                doc_span_stats["tokens_ge_4k"] += d_len
            if d_len >= 8192:
                doc_span_stats["tokens_ge_8k"] += d_len
            if d_len >= 16384:
                doc_span_stats["tokens_ge_16k"] += d_len
            if d_len > doc_span_stats["max_doc_tokens"]:
                doc_span_stats["max_doc_tokens"] = d_len

    train_out = np.concatenate(train_chunks, axis=0) if train_chunks else np.empty((0,), dtype=np.uint16)
    val_out = np.concatenate(val_chunks, axis=0) if val_chunks else np.empty((0,), dtype=np.uint16)
    return split_name, train_out, val_out, sp_counts, n_train_docs, n_val_docs, doc_span_stats


def resolve_mixture_fractions(args: argparse.Namespace) -> dict[str, float]:
    if args.stage == "stage2_midtrain":
        default_mix = {"ja": 0.45, "en": 0.25, "code_math": 0.24, "tool": 0.06}
    else:
        default_mix = {"ja": 0.45, "en": 0.25, "code_math": 0.27, "tool": 0.03}

    mix = {
        "ja": default_mix["ja"] if args.ja_frac < 0.0 else args.ja_frac,
        "en": default_mix["en"] if args.en_frac < 0.0 else args.en_frac,
        "code_math": default_mix["code_math"] if args.code_math_frac < 0.0 else args.code_math_frac,
        "tool": default_mix["tool"] if args.tool_frac < 0.0 else args.tool_frac,
    }
    total = sum(mix.values())
    if total <= 0.0 or any(v < 0.0 for v in mix.values()):
        raise ValueError(f"Invalid mixture weights: {mix}")
    return {k: v / total for k, v in mix.items()}


def run_sharding(args: argparse.Namespace) -> dict[str, Any]:
    tok_path = Path(args.tokenizer)
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    tok = Tokenizer.from_file(str(tok_path))
    vocab_sz = tok.get_vocab_size()
    if vocab_sz > 65536:
        raise ValueError(f"Tokenizer vocab_size ({vocab_sz}) exceeds uint16 max 65536")

    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 2
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mix = resolve_mixture_fractions(args)

    max_shards_opt = int(getattr(args, "max_shards", 0))
    eff_max_tokens = (
        min(int(args.max_tokens), max_shards_opt * int(args.shard_tokens))
        if max_shards_opt > 0
        else int(args.max_tokens)
    )
    writer = AtomicUint16ShardWriter(
        out_dir=out_dir,
        shard_tokens=args.shard_tokens,
        eos_id=eos_id,
        keep_max_shards=int(getattr(args, "keep_max_shards", 0)),
    )
    val_buffers: dict[str, list[np.ndarray]] = {"ja": [], "en": [], "code_tool": []}
    val_counts: dict[str, int] = {"ja": 0, "en": 0, "code_tool": 0}
    flushed_val_counts: dict[str, int] = {"ja": 0, "en": 0, "code_tool": 0}
    train_split_tokens: dict[str, int] = {"ja": 0, "en": 0, "code_math": 0, "tool": 0}
    train_doc_counts: dict[str, int] = {"ja": 0, "en": 0, "code_math": 0, "tool": 0}
    special_counts: dict[int, int] = {sid: 0 for sid in _WORKER_SPECIAL_IDS}
    span_totals: dict[str, int] = {
        "doc_tokens_sum": 0,
        "tokens_ge_4k": 0,
        "tokens_ge_8k": 0,
        "tokens_ge_16k": 0,
        "max_doc_tokens": 0,
    }
    source_map: dict[str, str] = {}
    is_stage2 = str(args.stage) == "stage2_midtrain"
    stage_seed_offset = 10_000_000 if is_stage2 else 0
    stage2_skip_docs = int(getattr(args, "stage2_skip_docs", 500)) if is_stage2 else 0

    # Prepare data sources
    local_rows: dict[str, list[str]] = {"ja": [], "en": [], "code_math": [], "tool": []}
    if args.local_jsonl:
        with Path(args.local_jsonl).open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                obj = json.loads(line)
                sp = str(obj.get("split", "ja"))
                if sp not in local_rows:
                    sp = "code_math" if sp in {"code", "math"} else "ja"
                txt = _extract_text(obj)
                if txt:
                    local_rows[sp].append(txt)

    hf_iters: dict[str, Iterator[dict[str, Any]]] = {}
    if not args.smoke_synthetic and not args.local_jsonl:
        for sp in ("ja", "en", "code_math"):
            if mix[sp] > 0.0:
                it, src_tag = _open_hf_stream(
                    sp,
                    seed=args.seed + stage_seed_offset + deterministic_doc_bucket(sp, 1000),
                    skip_initial_docs=stage2_skip_docs,
                )
                hf_iters[sp] = it
                source_map[sp] = src_tag
        source_map["tool"] = "synthesized_multi_turn_tool_reason_abstain"
    else:
        for sp in mix:
            source_map[sp] = "local_jsonl" if args.local_jsonl else "smoke_synthetic"

    rng = random.Random(args.seed + stage_seed_offset)
    doc_counter = 0
    total_train_tokens = 0
    t_start = time.time()

    def _next_docs(split_name: str, batch_docs: int) -> list[str]:
        nonlocal doc_counter
        out: list[str] = []
        if args.local_jsonl and local_rows[split_name]:
            pool = local_rows[split_name]
            for _ in range(batch_docs):
                out.append(pool[doc_counter % len(pool)])
                doc_counter += 1
            return out
        if split_name == "tool" or args.smoke_synthetic:
            for _ in range(batch_docs):
                out.append(_make_synthetic_doc(split_name, rng, doc_counter, long_docs=is_stage2))
                doc_counter += 1
            return out
        it = hf_iters[split_name]
        pull_budget = 4 if is_stage2 else 1
        target_long_chars = 16_000
        for _ in range(batch_docs):
            best_txt = ""
            pulls = 0
            for _retry in range(100):
                try:
                    row = next(it)
                except StopIteration:
                    hf_iters[split_name], source_map[split_name] = _open_hf_stream(
                        split_name,
                        seed=args.seed + stage_seed_offset + doc_counter,
                        skip_initial_docs=stage2_skip_docs,
                    )
                    it = hf_iters[split_name]
                    row = next(it)
                except Exception:
                    time.sleep(1.0)
                    hf_iters[split_name], source_map[split_name] = _open_hf_stream(
                        split_name,
                        seed=args.seed + stage_seed_offset + doc_counter + _retry,
                        skip_initial_docs=stage2_skip_docs,
                    )
                    it = hf_iters[split_name]
                    continue
                txt = _extract_text(row)
                if len(txt) < 16:
                    continue
                if len(txt) > len(best_txt):
                    best_txt = txt
                pulls += 1
                if pulls >= pull_budget or len(best_txt) >= target_long_chars:
                    break
            if best_txt:
                out.append(best_txt)
                doc_counter += 1
        return out

    pending_split_batches: dict[str, int] = {"ja": 0, "en": 0, "code_math": 0, "tool": 0}
    est_tokens_per_batch: dict[str, float] = {sp: float(max(256, int(args.docs_per_batch) * 64)) for sp in mix}

    def _pick_split() -> str:
        # Proportional deficit sampling accounting for in-flight batches so startup balances immediately across splits
        eff_by_sp = {
            sp: train_split_tokens[sp] + pending_split_batches[sp] * est_tokens_per_batch[sp]
            for sp in mix
        }
        tot = max(1.0, float(sum(eff_by_sp.values())))
        best_sp = "ja"
        best_gap = -1e9
        for sp, target_f in mix.items():
            if target_f <= 0.0:
                continue
            gap = target_f - (eff_by_sp[sp] / tot)
            if gap > best_gap:
                best_gap = gap
                best_sp = sp
        return best_sp

    def _write_manifest(completed: bool) -> None:
        actual_fracs = (
            {k: round(v / float(max(1, total_train_tokens)), 5) for k, v in train_split_tokens.items()}
        )
        tot_doc_toks = max(1, int(span_totals["doc_tokens_sum"]))
        tot_docs_all = max(1, sum(int(v) for v in train_doc_counts.values()))
        manifest = {
            "completed": completed,
            "stage": args.stage,
            "vocab_size": vocab_sz,
            "eos_token_id": eos_id,
            "target_mixture": {k: round(v, 5) for k, v in mix.items()},
            "actual_mixture": actual_fracs,
            "sources": source_map,
            "total_train_tokens": total_train_tokens,
            "train_split_tokens": train_split_tokens,
            "train_doc_counts": train_doc_counts,
            "val_split_tokens": val_counts,
            "special_token_counts": {str(k): v for k, v in special_counts.items()},
            "frac_tokens_ge_4k": round(float(span_totals["tokens_ge_4k"]) / float(tot_doc_toks), 5),
            "frac_tokens_ge_8k": round(float(span_totals["tokens_ge_8k"]) / float(tot_doc_toks), 5),
            "frac_tokens_ge_16k": round(float(span_totals["tokens_ge_16k"]) / float(tot_doc_toks), 5),
            "mean_doc_tokens": round(float(span_totals["doc_tokens_sum"]) / float(tot_docs_all), 2),
            "max_doc_tokens": int(span_totals["max_doc_tokens"]),
            "shards": writer.finished_shards,
            "elapsed_sec": round(time.time() - t_start, 2),
        }
        atomic_write_json(out_dir / "manifest.json", manifest)

    def _flush_val_splits(*, force: bool = False) -> None:
        cap = int(args.val_tokens_per_split)
        for v_key, parts in val_buffers.items():
            cur_cnt = val_counts[v_key]
            prev_cnt = flushed_val_counts[v_key]
            target_path = out_dir / f"val_{v_key}.uint16.bin"
            if cur_cnt == 0:
                if force and not target_path.exists():
                    atomic_write_bytes(target_path, b"")
                continue
            hit_cap = cap > 0 and cur_cnt >= cap and prev_cnt < cap
            should_flush = (cur_cnt > prev_cnt) and (
                force or hit_cap or ((cur_cnt - prev_cnt) >= 65_536) or (prev_cnt == 0 and cur_cnt >= 4_096)
            )
            if should_flush:
                v_arr = np.concatenate(parts, axis=0).astype(np.uint16)
                parts[:] = [v_arr]
                atomic_write_bytes(target_path, v_arr.tobytes())
                flushed_val_counts[v_key] = cur_cnt

    def _consume_result(res: tuple[str, np.ndarray, np.ndarray, dict[int, int], int, int, dict[str, int]]) -> None:
        nonlocal total_train_tokens
        sp, tr_arr, va_arr, sp_cnt, n_tr, n_va, d_spans = res
        for sid, c_val in sp_cnt.items():
            special_counts[sid] += c_val
        span_totals["doc_tokens_sum"] += int(d_spans["doc_tokens_sum"])
        span_totals["tokens_ge_4k"] += int(d_spans["tokens_ge_4k"])
        span_totals["tokens_ge_8k"] += int(d_spans["tokens_ge_8k"])
        span_totals["tokens_ge_16k"] += int(d_spans["tokens_ge_16k"])
        span_totals["max_doc_tokens"] = max(span_totals["max_doc_tokens"], int(d_spans["max_doc_tokens"]))
        if va_arr.size > 0:
            v_key = "ja" if sp == "ja" else ("en" if sp == "en" else "code_tool")
            cap = args.val_tokens_per_split
            if val_counts[v_key] < cap:
                take = min(int(va_arr.size), cap - val_counts[v_key])
                val_buffers[v_key].append(va_arr[:take])
                val_counts[v_key] += take
                _flush_val_splits(force=False)

        if tr_arr.size > 0:
            est_tokens_per_batch[sp] = 0.8 * est_tokens_per_batch[sp] + 0.2 * float(tr_arr.size)
            rem = eff_max_tokens - total_train_tokens
            if rem <= 0:
                return
            if int(tr_arr.size) > rem:
                tr_arr = tr_arr[:rem]
            train_split_tokens[sp] += int(tr_arr.size)
            train_doc_counts[sp] += n_tr
            total_train_tokens += int(tr_arr.size)
            emitted = writer.append_tokens(tr_arr)
            if emitted:
                _flush_val_splits(force=True)
                _write_manifest(completed=False)

    num_workers = max(1, int(args.num_workers))
    batch_docs = max(8, int(args.docs_per_batch))

    if num_workers == 1:
        _init_tokenizer_worker(str(tok_path), eos_id)
        while total_train_tokens < eff_max_tokens:
            sp = _pick_split()
            docs = _next_docs(sp, batch_docs)
            if not docs:
                break
            _consume_result(_tokenize_batch_worker((sp, docs, True, args.val_mod)))
    else:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_tokenizer_worker,
            initargs=(str(tok_path), eos_id),
        ) as ex:
            in_flight: list[tuple[Any, str]] = []
            max_queue = num_workers * 2
            while total_train_tokens < eff_max_tokens:
                while len(in_flight) < max_queue and total_train_tokens < eff_max_tokens:
                    sp = _pick_split()
                    docs = _next_docs(sp, batch_docs)
                    if not docs:
                        break
                    pending_split_batches[sp] += 1
                    in_flight.append((ex.submit(_tokenize_batch_worker, (sp, docs, True, args.val_mod)), sp))
                if not in_flight:
                    break
                fut, q_sp = in_flight.pop(0)
                pending_split_batches[q_sp] = max(0, pending_split_batches[q_sp] - 1)
                _consume_result(fut.result())

    # Flush trailing partial shard if non-empty and finalize all disjoint val files
    if args.flush_partial_shard:
        writer.finalize_partial(min_partial_tokens=1)
    _flush_val_splits(force=True)

    _write_manifest(completed=True)
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parallel streaming HF dataset sharder for DiffLoopLM 2.0B (A4 mix).")
    p.add_argument("--tokenizer", default=str(Path(__file__).resolve().parents[1] / "data" / "ja_showcase_1b" / "tokenizer.json"))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--stage", default="stage1", choices=["stage1", "stage2_midtrain"])
    p.add_argument("--ja-frac", type=float, default=-1.0)
    p.add_argument("--en-frac", type=float, default=-1.0)
    p.add_argument("--code-math-frac", type=float, default=-1.0)
    p.add_argument("--tool-frac", type=float, default=-1.0)
    p.add_argument("--max-tokens", type=int, default=18_000_000_000)
    p.add_argument("--max-shards", type=int, default=0, help="Optional cap on shards emitted (0 = unlimited up to max-tokens)")
    p.add_argument("--keep-max-shards", type=int, default=0, help="Optional ring-buffer eviction keeping only newest N shards on disk (0 = keep all)")
    p.add_argument("--shard-tokens", type=int, default=500_000_000)
    p.add_argument("--val-tokens-per-split", type=int, default=10_000_000)
    p.add_argument("--val-mod", type=int, default=1000, help="Deterministic blake2b bucket modulo (`bucket == 0` -> val)")
    p.add_argument("--num-workers", type=int, default=min(64, max(1, (os.cpu_count() or 4) // 2)))
    p.add_argument("--docs-per-batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--stage2-skip-docs", type=int, default=500, help="Initial HF docs skipped on Stage-2 midtrain")
    p.add_argument("--local-jsonl", default="", help="Optional local JSONL file with {'split', 'text'} for offline runs")
    p.add_argument("--smoke-synthetic", action="store_true", help="Run completely offline using synthetic JA/EN/Code/Tool stream")
    p.add_argument("--no-flush-partial-shard", dest="flush_partial_shard", action="store_false", default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = run_sharding(args)
    print(json.dumps({"event": "sharding_completed", "shards": len(manifest["shards"]), "total_train_tokens": manifest["total_train_tokens"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
