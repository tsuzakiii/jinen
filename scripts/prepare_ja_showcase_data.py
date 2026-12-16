from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import unicodedata
from typing import Any, Iterator

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dh_mingram_tokenizer import (  # noqa: E402
    build_dh_mingram_tokenizer,
    stream_hf_sample_texts,
    verify_tokenizer_roundtrip_and_stats,
)


# 12 Evaluation benchmark prompt substrings strictly excluded from SFT to guarantee zero test leakage
BENCHMARK_DECONTAM_SUBSTRINGS: tuple[str, ...] = (
    "LiDARの点群とカメラ画像を統合するアーリーフュージョンとレイトフュージョン",
    "拡張カルマンフィルタ（EKF）における予測ステップと観測更新ステップ",
    "車載CANバスにおいて優先度付きアービトレーション",
    "雨天・濃霧時にミリ波レーダーがLiDARより優位となる物理的理由",
    "自動運転の行動計画におけるTime-to-Collision（TTC）",
    "車載ECUのリアルタイム推論でKVキャッシュメモリ帯域がボトルネック",
    "SLAMにおけるループクロージャ検出が累積オドメトリ誤差",
    "車線維持支援システム（LKAS）におけるPID制御の各項",
    "ダイナミックレンジ（HDR）車載カメラがトンネル出口の逆光",
    "V2X（路車間・車車間通信）がオクルージョン（死角）からの飛び出し",
    "自動運転モデルの不確実性推定（Loop-KLやエントロピー）がフォールバック",
    "組込み推論におけるバッチサイズB=1レイテンシとマルチカメラB=32",
)

_WIKI_MARKUP_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _hash_doc(text: str) -> bytes:
    norm = " ".join(unicodedata.normalize("NFC", text).split())
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=12).digest()


def _clean_wikipedia_ja(title: str, text: str) -> str | None:
    if not text or len(text) < 400:
        return None
    if any(skip in title for skip in ("曖昧さ回避", "一覧", "Category:", "Template:", "Wikipedia:")):
        return None
    txt = _WIKI_MARKUP_RE.sub(r"\1", text).strip()
    # Trim trailing reference/external-link boilerplate sections if present
    for cut_hdr in ("\n脚注\n", "\n参考文献\n", "\n外部リンク\n", "\n関連項目\n"):
        pos = txt.find(cut_hdr)
        if pos >= 350:
            txt = txt[:pos].strip()
    txt = _MULTI_NL_RE.sub("\n\n", txt)
    if len(txt) < 380 or txt.count("。") < 4:
        return None
    return txt


def _is_clean_ja_web(text: str) -> bool:
    if not text or len(text) < 280:
        return False
    periods = text.count("。")
    if periods < 3:
        return False
    if text.count("http://") + text.count("https://") > 4:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    # Filter navigation/menu lists where average non-empty line is tiny and lacks sentence punctuation
    avg_line_len = sum(len(ln) for ln in lines) / float(len(lines))
    if avg_line_len < 22.0 and periods < len(lines) // 2:
        return False
    sample = text[:1000]
    ja_chars = sum(
        1
        for ch in sample
        if (0x3040 <= ord(ch) <= 0x30FF) or (0x4E00 <= ord(ch) <= 0x9FFF)
    )
    return (ja_chars / float(max(1, len(sample)))) >= 0.32


def _generate_structured_ad_json_docs(num_docs: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    sensors = ["lidar_front_128ch", "radar_77ghz_corner", "cam_hdr_stereo", "imu_6dof_mems", "gnss_rtk"]
    weather_modes = ["晴天", "降雨", "濃霧", "夜間逆光", "積雪"]
    maneuvers = ["車線維持", "減速追従", "右折待機", "合流調整", "緊急回避準備"]
    docs: list[str] = []
    for i in range(num_docs):
        n_obj = int(rng.integers(2, 6))
        tracks = []
        for k in range(n_obj):
            dist_m = round(float(rng.uniform(4.5, 115.0)), 2)
            rel_v = round(float(rng.uniform(-18.0, 12.0)), 2)
            ttc = round(dist_m / max(0.5, -rel_v), 2) if rel_v < -0.5 else None
            tracks.append(
                {
                    "track_id": int(100 + k),
                    "class": str(rng.choice(["乗用車", "大型トラック", "二輪車", "歩行者", "パイロン"])),
                    "distance_m": dist_m,
                    "rel_velocity_mps": rel_v,
                    "ttc_sec": ttc,
                    "confidence": round(float(rng.uniform(0.72, 0.995)), 3),
                }
            )
        payload = {
            "frame_id": int(seed * 10000 + i),
            "environment": str(rng.choice(weather_modes)),
            "ego_speed_kmh": round(float(rng.uniform(0.0, 100.0)), 1),
            "active_sensors": list(rng.choice(sensors, size=3, replace=False)),
            "planned_maneuver": str(rng.choice(maneuvers)),
            "kv_budget_kb": 3.2,
            "anytime_loop_depth": int(rng.choice([1, 2, 3])),
            "tracked_objects": tracks,
        }
        docs.append(json.dumps(payload, ensure_ascii=False, indent=2))
    return docs


def _iter_parquet_local_texts(parquet_path: Path, text_col: str = "text", title_col: str | None = None) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    cols = [text_col] if title_col is None else [title_col, text_col]
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        txts = tbl[text_col].to_pylist()
        titles = tbl[title_col].to_pylist() if title_col is not None else [""] * len(txts)
        for ti, tx in zip(titles, txts):
            if isinstance(tx, str) and tx:
                yield (str(ti) if ti is not None else "", tx)


def _fast_download_to_tmp(
    repo_id: str,
    filename: str,
    tmp_dir: Path,
    *,
    workers: int = 12,
    chunk_bytes: int = 8 * 1024 * 1024,
) -> Path:
    """
    Parallel HTTP Range downloader directly into `tmp_dir` (`1x` disk usage, avoiding Windows
    non-symlink `2x` HF Hub cache duplication and running ~2-3x faster via multi-stream Range GETs).
    """
    import requests
    from huggingface_hub import HfFileSystem, hf_hub_download, hf_hub_url

    safe_repo = repo_id.replace("/", "__")
    dest = tmp_dir / safe_repo / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        fs = HfFileSystem()
        total_size = int(fs.info(f"datasets/{repo_id}/{filename}")["size"])
        if total_size < 16 * 1024 * 1024:
            return Path(hf_hub_download(repo_id, filename, repo_type="dataset", local_dir=str(tmp_dir / safe_repo)))

        url = hf_hub_url(repo_id, filename, repo_type="dataset")
        r_probe = requests.get(url, headers={"Range": "bytes=0-15"}, allow_redirects=True, timeout=30)
        if r_probe.status_code != 206:
            return Path(hf_hub_download(repo_id, filename, repo_type="dataset", local_dir=str(tmp_dir / safe_repo)))
        cdn_url = r_probe.url

        part_path = dest.with_suffix(dest.suffix + ".part")
        ranges = [(s, min(total_size - 1, s + chunk_bytes - 1)) for s in range(0, total_size, chunk_bytes)]
        tls = threading.local()

        def _dl_chunk(rng_pair: tuple[int, int]) -> tuple[int, bytes]:
            s_b, e_b = rng_pair
            sess = getattr(tls, "sess", None)
            if sess is None:
                sess = requests.Session()
                tls.sess = sess
            for attempt in range(4):
                resp = sess.get(cdn_url, headers={"Range": f"bytes={s_b}-{e_b}"}, timeout=60)
                if resp.status_code in (200, 206) and len(resp.content) == (e_b - s_b + 1):
                    return s_b, resp.content
                time.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"Range download failed for {repo_id}/{filename} [{s_b}-{e_b}]")

        t0 = time.perf_counter()
        with part_path.open("wb") as fp:
            fp.truncate(total_size)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for s_off, buf in pool.map(_dl_chunk, ranges):
                    fp.seek(s_off)
                    fp.write(buf)
        part_path.replace(dest)
        dt = max(1e-3, time.perf_counter() - t0)
        print(
            f"  [FastDL] {repo_id}/{filename} ({total_size / 1e6:.1f} MB) in {dt:.1f}s ({total_size / 1e6 / dt:.1f} MB/s)",
            flush=True,
        )
        return dest
    except Exception as exc:
        print(f"  [FastDL Fallback] {repo_id}/{filename}: {exc}", flush=True)
        return Path(hf_hub_download(repo_id, filename, repo_type="dataset", local_dir=str(tmp_dir / safe_repo)))


def _iter_remote_parquet_rowgroups_parallel(
    fs_path: str,
    start_rg: int = 0,
    max_rgs: int | None = None,
    workers: int = 10,
) -> Iterator[list[str]]:
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    with fs.open(fs_path, "rb") as f0:
        total_rgs = pq.ParquetFile(f0).num_row_groups

    end_rg = total_rgs if max_rgs is None else min(total_rgs, start_rg + max_rgs)
    rg_indices = list(range(start_rg, end_rg))
    tls = threading.local()
    open_files: list[Any] = []
    lock = threading.Lock()

    def _fetch_rg(rg_idx: int) -> list[str]:
        pf = getattr(tls, "pf", None)
        if pf is None:
            local_fs = HfFileSystem()
            fp = local_fs.open(fs_path, "rb")
            pf = pq.ParquetFile(fp)
            tls.fp = fp
            tls.pf = pf
            with lock:
                open_files.append(fp)
        col = pf.read_row_group(rg_idx, columns=["text"])["text"].to_pylist()
        return [s for s in col if isinstance(s, str) and s]

    batch_step = workers * 2
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for b0 in range(0, len(rg_indices), batch_step):
                sub_rgs = rg_indices[b0 : b0 + batch_step]
                for rows in pool.map(_fetch_rg, sub_rgs):
                    yield rows
    finally:
        for fp in open_files:
            try:
                fp.close()
            except Exception:
                pass


def _encode_docs_to_bin(
    docs_iter: Iterator[str],
    tok: Tokenizer,
    out_bin_path: Path,
    target_tokens: int,
    *,
    eos_id: int = 2,
    exclude_hashes: set[bytes] | None = None,
    record_hashes: set[bytes] | None = None,
    batch_docs: int = 1024,
) -> dict[str, Any]:
    """
    Tokenizes `docs_iter` with 32-core Rust `tok.encode_batch`, appends `<|endoftext|>` (`id=2`)
    after each document, writes exact `target_tokens` `uint16` tokens to `out_bin_path`, and measures
    exact UTF-8 byte count corresponding to the written non-EOS tokens for exact Bits-Per-Byte (`BPB`).
    """
    out_bin_path.parent.mkdir(parents=True, exist_ok=True)
    written_tokens = 0
    written_non_eos_tokens = 0
    written_utf8_bytes = 0
    docs_used = 0
    buf_docs: list[str] = []

    with out_bin_path.open("wb") as bin_fp:
        def _process_batch(batch: list[str]) -> bool:
            nonlocal written_tokens, written_non_eos_tokens, written_utf8_bytes, docs_used
            encs = tok.encode_batch(batch, add_special_tokens=False)
            out_chunks: list[np.ndarray] = []
            for raw_doc, enc in zip(batch, encs):
                if written_tokens >= target_tokens:
                    break
                ids = enc.ids
                if not ids:
                    continue
                rem = target_tokens - written_tokens
                if len(ids) + 1 <= rem:
                    arr = np.empty(len(ids) + 1, dtype=np.uint16)
                    arr[:-1] = np.asarray(ids, dtype=np.uint16)
                    arr[-1] = eos_id
                    out_chunks.append(arr)
                    written_tokens += len(ids) + 1
                    written_non_eos_tokens += len(ids)
                    written_utf8_bytes += len(raw_doc.encode("utf-8"))
                    docs_used += 1
                else:
                    sub_ids = ids[:rem]
                    sub_txt = tok.decode(sub_ids, skip_special_tokens=True)
                    arr = np.asarray(sub_ids, dtype=np.uint16)
                    out_chunks.append(arr)
                    written_tokens += len(sub_ids)
                    written_non_eos_tokens += len(sub_ids)
                    written_utf8_bytes += len(sub_txt.encode("utf-8"))
                    docs_used += 1
                    break
            if out_chunks:
                cat = np.concatenate(out_chunks)
                bin_fp.write(cat.tobytes())
            return written_tokens >= target_tokens

        for raw in docs_iter:
            norm_doc = unicodedata.normalize("NFC", raw).strip()
            if not norm_doc:
                continue
            h = _hash_doc(norm_doc)
            if exclude_hashes is not None and h in exclude_hashes:
                continue
            if record_hashes is not None:
                record_hashes.add(h)
            buf_docs.append(norm_doc)
            if len(buf_docs) >= batch_docs:
                done = _process_batch(buf_docs)
                buf_docs.clear()
                if done:
                    break
        if buf_docs and written_tokens < target_tokens:
            _process_batch(buf_docs)
            buf_docs.clear()

    if written_tokens < target_tokens:
        raise RuntimeError(
            f"Source stream exhausted early for {out_bin_path.name}: wrote {written_tokens:,} / {target_tokens:,} tokens"
        )

    bpt_all = written_utf8_bytes / float(max(1, written_tokens))
    bpt_non_eos = written_utf8_bytes / float(max(1, written_non_eos_tokens))
    return {
        "file": out_bin_path.name,
        "tokens": written_tokens,
        "non_eos_tokens": written_non_eos_tokens,
        "utf8_bytes": written_utf8_bytes,
        "utf8_bytes_per_token": round(bpt_all, 5),
        "utf8_bytes_per_non_eos_token": round(bpt_non_eos, 5),
        "documents": docs_used,
    }


def build_sft_ja_qa_jsonl(
    out_jsonl: Path,
    wiki_local_parquet: Path | None,
    *,
    target_pairs: int = 30_000,
    smoke: bool = False,
) -> dict[str, Any]:
    """
    Constructs `sft_ja_qa.jsonl` (~30,000 permissive Japanese Q&A / instruction conversations):
      - `kunishou/databricks-dolly-15k-ja` (`cc-by-sa-3.0`)
      - `llm-jp/oasst1-21k-ja` (`apache-2.0`)
      - `wikimedia/wikipedia` (`20231101.ja`, `cc-by-sa-3.0` explanatory technical/concept Q&A)
    Strictly filters out any prompt/response overlapping `BENCHMARK_DECONTAM_SUBSTRINGS`.
    """
    from huggingface_hub import hf_hub_download

    pairs: list[dict[str, Any]] = []
    seen_q: set[bytes] = set()

    def _is_contaminated(text: str) -> bool:
        return any(sub in text for sub in BENCHMARK_DECONTAM_SUBSTRINGS)

    def _try_add(messages: list[dict[str, str]], source: str) -> None:
        if len(pairs) >= target_pairs:
            return
        joined = "\n".join(m["content"] for m in messages)
        if _is_contaminated(joined):
            return
        # Ensure clean Japanese presence in assistant response
        asst_txt = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
        if len(asst_txt) < 25 or len(asst_txt) > 2800:
            return
        ja_cnt = sum(1 for c in asst_txt[:400] if (0x3040 <= ord(c) <= 0x30FF) or (0x4E00 <= ord(c) <= 0x9FFF))
        if ja_cnt < 8:
            return
        qh = _hash_doc(messages[0]["content"])
        if qh in seen_q:
            return
        seen_q.add(qh)
        pairs.append({"messages": messages, "source": source})

    if smoke:
        templates = [
            ("自動運転におけるセンサー冗長性の目的を説明してください。", "単一センサーの故障や悪天候による性能低下時にも周囲認識を維持し、システムの安全性を確保するためです。"),
            ("PID制御の比例項・積分項・微分項の役割は何ですか？", "比例項は現在の偏差に比例した操作量を出し、積分項は定常偏差を解消し、微分項は急激な変化を抑えて応答を安定化させます。"),
            ("点群データのダウンサンプリングにボクセルグリッドフィルタを使う利点は何ですか？", "3次元空間を一定サイズのボクセルに分割して代表点を残すため、空間的な形状特徴を保ちながら計算量を均一に削減できます。"),
            ("組込みシステムでリングバッファを使用する理由を教えてください。", "固定長メモリ上で動的アロケーションを行わずにFIFOキューを実装でき、リアルタイム処理の遅延揺らぎを防げるためです。"),
        ]
        for i in range(target_pairs):
            q, a = templates[i % len(templates)]
            pairs.append(
                {
                    "messages": [
                        {"role": "user", "content": f"{q}（例題{i + 1}）" if i >= len(templates) else q},
                        {"role": "assistant", "content": a},
                    ],
                    "source": "smoke_ja_qa",
                }
            )
    else:
        # 1. kunishou/databricks-dolly-15k-ja (CC-BY-SA 3.0)
        sft_tmp = out_jsonl.parent / "_tmp_shards"
        dolly_path = _fast_download_to_tmp(
            "kunishou/databricks-dolly-15k-ja", "databricks-dolly-15k-ja.json", sft_tmp
        )
        dolly_data = json.loads(dolly_path.read_text(encoding="utf-8"))
        for item in dolly_data:
            instr = str(item.get("instruction", "")).strip()
            inp = str(item.get("input", "")).strip()
            out = str(item.get("output", "")).strip()
            if instr and out:
                u_txt = f"{instr}\n\n{inp}" if inp else instr
                _try_add([{"role": "user", "content": u_txt}, {"role": "assistant", "content": out}], "dolly_15k_ja")

        # 2. llm-jp/oasst1-21k-ja (Apache-2.0)
        oasst_path = _fast_download_to_tmp(
            "llm-jp/oasst1-21k-ja", "oasst1-21k-ja.jsonl", sft_tmp
        )
        for raw_ln in oasst_path.read_text(encoding="utf-8").splitlines():
            if len(pairs) >= int(target_pairs * 0.84):
                break
            if not raw_ln.strip():
                continue
            obj = json.loads(raw_ln)
            convs = obj.get("conversations", [])
            msgs: list[dict[str, str]] = []
            for turn in convs[:4]:
                frm = str(turn.get("from", "")).lower()
                role = "user" if frm in {"human", "user"} else ("assistant" if frm in {"gpt", "assistant"} else "")
                val = str(turn.get("value", "")).strip()
                if role and val:
                    msgs.append({"role": role, "content": val})
            if len(msgs) >= 2 and msgs[0]["role"] == "user" and any(m["role"] == "assistant" for m in msgs):
                _try_add(msgs, "oasst1_21k_ja")

        # 3. Wikipedia-JA explanatory concept Q&A pairs (CC-BY-SA 3.0)
        if wiki_local_parquet is not None and wiki_local_parquet.exists():
            q_prompts = [
                "「{title}」とは何ですか？概要と特徴を分かりやすく説明してください。",
                "{title}について、基本的な仕組みや背景を簡潔に解説してください。",
                "技術・一般知識として「{title}」の要点をまとめて教えてください。",
            ]
            w_idx = 0
            for title, raw_txt in _iter_parquet_local_texts(wiki_local_parquet, text_col="text", title_col="title"):
                if len(pairs) >= target_pairs:
                    break
                cleaned = _clean_wikipedia_ja(title, raw_txt)
                if cleaned is None or not title or len(title) > 36:
                    continue
                paras = [p.strip() for p in cleaned.split("\n\n") if len(p.strip()) >= 80]
                if not paras:
                    continue
                lead = "\n\n".join(paras[:2])
                if len(lead) > 900:
                    # Cut cleanly at sentence boundary `。`
                    cut = lead[:900].rfind("。")
                    if cut >= 120:
                        lead = lead[: cut + 1]
                q_str = q_prompts[w_idx % len(q_prompts)].format(title=title.strip())
                w_idx += 1
                _try_add([{"role": "user", "content": q_str}, {"role": "assistant", "content": lead}], "wikipedia_ja_qa")

    rng = np.random.default_rng(20261209)
    order = rng.permutation(len(pairs))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    src_counts: dict[str, int] = {}
    with out_jsonl.open("w", encoding="utf-8") as fp:
        for idx in order:
            rec = pairs[int(idx)]
            src = rec["source"]
            src_counts[src] = src_counts.get(src, 0) + 1
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "file": out_jsonl.name,
        "total_conversations": len(pairs),
        "sources": src_counts,
        "benchmark_decontaminated": True,
    }


def prepare_production_or_smoke(
    out_dir: Path,
    *,
    pretrain_tokens: int,
    holdout_ja_tokens: int,
    holdout_en_tokens: int,
    holdout_code_tokens: int,
    sft_pairs: int,
    vocab_size: int,
    smoke: bool,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    tok_stats_path = out_dir / "tokenizer_stats.json"

    # 1. Build or load DH-MinGram tokenizer
    if not tok_path.exists():
        sample_mb = 2.5 if smoke else 180.0
        ja_s, en_s, code_s = stream_hf_sample_texts(target_mb=sample_mb)
        tok, tok_stats = build_dh_mingram_tokenizer(
            ja_s, en_s, code_s, vocab_size=vocab_size, overshoot_ratio=(1.8 if smoke else 2.4)
        )
        tok.save(str(tok_path))
        tok_stats_path.write_text(json.dumps(tok_stats, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    else:
        tok = Tokenizer.from_file(str(tok_path))
        verify_tokenizer_roundtrip_and_stats(tok)
        tok_stats = json.loads(tok_stats_path.read_text(encoding="utf-8")) if tok_stats_path.exists() else {}

    eos_id = tok.token_to_id("<|endoftext|>")
    assert eos_id == 2, f"Expected <|endoftext|> id=2, got {eos_id}"
    assert tok.token_to_id("<|im_end|>") == 4, "Expected <|im_end|> id=4"

    holdout_hashes: set[bytes] = set()

    # 2. Build Strictly Disjoint Holdout Files FIRST (`holdout_ja`, `holdout_en`, `holdout_code`)
    print("[Dataset] Building strictly disjoint holdout splits (holdout_ja, holdout_en, holdout_code)...", flush=True)

    if smoke:
        ja_h_stream, en_h_stream, code_h_stream = stream_hf_sample_texts(target_mb=1.5)
        h_ja_meta = _encode_docs_to_bin(
            iter(ja_h_stream), tok, out_dir / "holdout_ja.uint16.bin", holdout_ja_tokens, record_hashes=holdout_hashes
        )
        h_en_meta = _encode_docs_to_bin(
            iter(en_h_stream), tok, out_dir / "holdout_en.uint16.bin", holdout_en_tokens, record_hashes=holdout_hashes
        )
        h_code_meta = _encode_docs_to_bin(
            iter(code_h_stream + _generate_structured_ad_json_docs(64, seed=99999)),
            tok,
            out_dir / "holdout_code.uint16.bin",
            holdout_code_tokens,
            record_hashes=holdout_hashes,
        )
        wiki_sft_shard = None
    else:
        tmp_dl = out_dir / "_tmp_shards"
        # Holdout JA (10M tok): 50% Wikipedia shard 00014 (disjoint from train 00000..00013) + 50% FineWeb-2 official test split!
        wiki_hold_path = _fast_download_to_tmp(
            "wikimedia/wikipedia", "20231101.ja/train-00014-of-00015.parquet", tmp_dl
        )
        fw2_test_path = _fast_download_to_tmp(
            "HuggingFaceFW/fineweb-2", "data/jpn_Jpan/test/000_00000.parquet", tmp_dl
        )

        def _iter_holdout_ja() -> Iterator[str]:
            w_iter = (
                cl
                for ti, tx in _iter_parquet_local_texts(wiki_hold_path, "text", "title")
                if (cl := _clean_wikipedia_ja(ti, tx)) is not None
            )
            f_iter = (
                tx
                for _, tx in _iter_parquet_local_texts(fw2_test_path, "text", None)
                if _is_clean_ja_web(tx)
            )
            while True:
                got = False
                for src in (w_iter, f_iter):
                    try:
                        yield next(src)
                        got = True
                    except StopIteration:
                        pass
                if not got:
                    break

        h_ja_meta = _encode_docs_to_bin(
            _iter_holdout_ja(),
            tok,
            out_dir / "holdout_ja.uint16.bin",
            holdout_ja_tokens,
            record_hashes=holdout_hashes,
        )

        # Holdout EN (5M tok): FineWeb-Edu shard 013_00000.parquet (disjoint from train 000_00000.parquet)
        def _iter_holdout_en() -> Iterator[str]:
            for rows in _iter_remote_parquet_rowgroups_parallel(
                "datasets/HuggingFaceFW/fineweb-edu/sample/10BT/013_00000.parquet", start_rg=0, max_rgs=80, workers=10
            ):
                for tx in rows:
                    if len(tx) >= 300:
                        yield tx

        h_en_meta = _encode_docs_to_bin(
            _iter_holdout_en(),
            tok,
            out_dir / "holdout_en.uint16.bin",
            holdout_en_tokens,
            record_hashes=holdout_hashes,
        )

        # Holdout Code (5M tok): codeparrot-clean shard 054 (last shard, disjoint from train 001..003) + structured JSON
        cp_hold_gz = _fast_download_to_tmp(
            "codeparrot/codeparrot-clean", "file-000000000054.json.gz", tmp_dl
        )

        def _iter_holdout_code() -> Iterator[str]:
            json_hold = iter(_generate_structured_ad_json_docs(1200, seed=99999))
            with gzip.open(cp_hold_gz, "rt", encoding="utf-8", errors="ignore") as gf:
                for idx_c, ln in enumerate(gf):
                    rec = json.loads(ln)
                    if rec.get("autogenerated"):
                        continue
                    c = rec.get("content", "")
                    if isinstance(c, str) and 180 <= len(c) <= 45_000:
                        yield c
                    if idx_c % 6 == 0:
                        try:
                            yield next(json_hold)
                        except StopIteration:
                            pass

        h_code_meta = _encode_docs_to_bin(
            _iter_holdout_code(),
            tok,
            out_dir / "holdout_code.uint16.bin",
            holdout_code_tokens,
            record_hashes=holdout_hashes,
        )

    print(
        f"[Dataset] Holdouts complete ({len(holdout_hashes):,} unique doc hashes excluded from pretrain): "
        f"JA={h_ja_meta['tokens']:,} ({h_ja_meta['utf8_bytes_per_token']:.3f} B/tok), "
        f"EN={h_en_meta['tokens']:,} ({h_en_meta['utf8_bytes_per_token']:.3f} B/tok), "
        f"Code={h_code_meta['tokens']:,} ({h_code_meta['utf8_bytes_per_token']:.3f} B/tok)",
        flush=True,
    )

    # 3. Build Interleaved 1.0B Pretrain Corpus (`75% JA / 18% EN / 7% Code+JSON`), strictly excluding `holdout_hashes`!
    ja_target = int(round(pretrain_tokens * 0.75))
    en_target = int(round(pretrain_tokens * 0.18))
    code_target = pretrain_tokens - ja_target - en_target

    pretrain_bin = out_dir / ("pretrain_smoke.uint16.bin" if smoke else "pretrain_1b.uint16.bin")
    print(
        f"[Dataset] Building {pretrain_bin.name} ({pretrain_tokens:,} tokens: "
        f"JA={ja_target:,}, EN={en_target:,}, Code={code_target:,})...",
        flush=True,
    )

    if smoke:
        ja_tr, en_tr, code_tr = stream_hf_sample_texts(target_mb=4.0)
        ja_doc_iter = iter(ja_tr * 4)
        en_doc_iter = iter(en_tr * 4)
        code_doc_iter = iter((code_tr + _generate_structured_ad_json_docs(128, seed=12345)) * 4)
        wiki_sft_shard = None
    else:
        tmp_dl = out_dir / "_tmp_shards"
        # Download clean Wikipedia-JA shards 00000..00005 (~2.03 GB compressed -> ~480M+ clean JA tokens)
        wiki_shards = [
            _fast_download_to_tmp("wikimedia/wikipedia", f"20231101.ja/train-{i:05d}-of-00015.parquet", tmp_dl)
            for i in range(6)
        ]
        wiki_sft_shard = wiki_shards[0]

        def _iter_train_ja() -> Iterator[str]:
            def _wiki_gen() -> Iterator[str]:
                for sh in wiki_shards:
                    for ti, tx in _iter_parquet_local_texts(sh, "text", "title"):
                        cl = _clean_wikipedia_ja(ti, tx)
                        if cl is not None:
                            yield cl

            def _fw2_gen() -> Iterator[str]:
                for shard_idx in (0, 1):
                    rm_path = f"datasets/HuggingFaceFW/fineweb-2/data/jpn_Jpan/train/000_{shard_idx:05d}.parquet"
                    for rows in _iter_remote_parquet_rowgroups_parallel(rm_path, start_rg=0, max_rgs=None, workers=10):
                        for tx in rows:
                            if _is_clean_ja_web(tx):
                                yield tx

            wg = _wiki_gen()
            fg = _fw2_gen()
            w_alive, f_alive = True, True
            while w_alive or f_alive:
                if w_alive:
                    try:
                        yield next(wg)
                    except StopIteration:
                        w_alive = False
                if f_alive:
                    try:
                        yield next(fg)
                    except StopIteration:
                        f_alive = False

        def _iter_train_en() -> Iterator[str]:
            for shard_idx in (0, 1):
                rm_path = f"datasets/HuggingFaceFW/fineweb-edu/sample/10BT/{shard_idx:03d}_00000.parquet"
                for rows in _iter_remote_parquet_rowgroups_parallel(rm_path, start_rg=0, max_rgs=None, workers=10):
                    for tx in rows:
                        if len(tx) >= 300:
                            yield tx

        cp_train_shards = [
            _fast_download_to_tmp("codeparrot/codeparrot-clean", f"file-{i:012d}.json.gz", tmp_dl)
            for i in (1, 2)
        ]

        def _iter_train_code() -> Iterator[str]:
            json_docs = iter(_generate_structured_ad_json_docs(30_000, seed=12345))
            for gz_p in cp_train_shards:
                with gzip.open(gz_p, "rt", encoding="utf-8", errors="ignore") as gf:
                    for idx_c, ln in enumerate(gf):
                        rec = json.loads(ln)
                        if rec.get("autogenerated"):
                            continue
                        c = rec.get("content", "")
                        if isinstance(c, str) and 150 <= len(c) <= 45_000:
                            yield c
                        if idx_c % 5 == 0:
                            try:
                                yield next(json_docs)
                            except StopIteration:
                                pass

        ja_doc_iter = _iter_train_ja()
        en_doc_iter = _iter_train_en()
        code_doc_iter = _iter_train_code()

    # Stream & interleave tokenized chunks in proportional windows (~2.5M tokens per flush window, Document-Shuffled!)
    rng_shuf = np.random.default_rng(20261210)
    written_by_lang = {"ja": 0, "en": 0, "code": 0}
    target_by_lang = {"ja": ja_target, "en": en_target, "code": code_target}
    iters_by_lang = {"ja": ja_doc_iter, "en": en_doc_iter, "code": code_doc_iter}
    bytes_by_lang = {"ja": 0, "en": 0, "code": 0}
    docs_by_lang = {"ja": 0, "en": 0, "code": 0}
    last_report_pct = -5

    with pretrain_bin.open("wb") as out_fp:
        while sum(written_by_lang.values()) < pretrain_tokens:
            window_docs_arrays: list[np.ndarray] = []
            for lang, batch_n in [("ja", 1500 if not smoke else 90), ("en", 360 if not smoke else 24), ("code", 140 if not smoke else 12)]:
                rem_lang = target_by_lang[lang] - written_by_lang[lang]
                if rem_lang <= 0:
                    continue
                raw_batch: list[str] = []
                it = iters_by_lang[lang]
                while len(raw_batch) < batch_n:
                    try:
                        d_txt = unicodedata.normalize("NFC", next(it)).strip()
                    except StopIteration:
                        break
                    if not d_txt:
                        continue
                    if _hash_doc(d_txt) in holdout_hashes:
                        continue
                    raw_batch.append(d_txt)
                if not raw_batch:
                    raise RuntimeError(
                        f"Pretrain iterator for `{lang}` exhausted at {written_by_lang[lang]:,} / {target_by_lang[lang]:,} tokens"
                    )
                encs = tok.encode_batch(raw_batch, add_special_tokens=False)
                for raw_d, enc in zip(raw_batch, encs):
                    rem_l = target_by_lang[lang] - written_by_lang[lang]
                    if rem_l <= 0:
                        break
                    ids = enc.ids
                    if not ids:
                        continue
                    if len(ids) + 1 <= rem_l:
                        arr = np.empty(len(ids) + 1, dtype=np.uint16)
                        arr[:-1] = np.asarray(ids, dtype=np.uint16)
                        arr[-1] = eos_id
                        window_docs_arrays.append(arr)
                        written_by_lang[lang] += len(ids) + 1
                        bytes_by_lang[lang] += len(raw_d.encode("utf-8"))
                        docs_by_lang[lang] += 1
                    else:
                        sub_ids = ids[:rem_l]
                        sub_txt = tok.decode(sub_ids, skip_special_tokens=True)
                        arr = np.asarray(sub_ids, dtype=np.uint16)
                        window_docs_arrays.append(arr)
                        written_by_lang[lang] += len(sub_ids)
                        bytes_by_lang[lang] += len(sub_txt.encode("utf-8"))
                        docs_by_lang[lang] += 1
                        break

            # Shuffle tokenized documents across JA, EN, and Code within this ~2.5M-token window before writing!
            if window_docs_arrays:
                perm = rng_shuf.permutation(len(window_docs_arrays))
                shuffled_cat = np.concatenate([window_docs_arrays[int(i)] for i in perm])
                out_fp.write(shuffled_cat.tobytes())

            tot_now = sum(written_by_lang.values())
            pct = int((100 * tot_now) // max(1, pretrain_tokens))
            if pct >= last_report_pct + 10 or tot_now == pretrain_tokens:
                last_report_pct = pct
                el = time.perf_counter() - t_start
                print(
                    f"  [Pretrain {pct:3d}%] {tot_now:,} / {pretrain_tokens:,} tokens "
                    f"(JA={written_by_lang['ja']:,}, EN={written_by_lang['en']:,}, Code={written_by_lang['code']:,}) "
                    f"in {el:.1f}s ({tot_now / max(1e-3, el) / 1e6:.2f}M tok/s)",
                    flush=True,
                )

    actual_bytes = pretrain_bin.stat().st_size
    assert actual_bytes == pretrain_tokens * 2, f"Expected {pretrain_tokens * 2} bytes, got {actual_bytes}"

    # 4. Build Assistant-Masked Japanese QA SFT Dataset (`sft_ja_qa.jsonl`)
    print(f"[Dataset] Building sft_ja_qa.jsonl (target={sft_pairs:,} pairs)...", flush=True)
    sft_meta = build_sft_ja_qa_jsonl(
        out_dir / "sft_ja_qa.jsonl",
        wiki_sft_shard,
        target_pairs=sft_pairs,
        smoke=smoke,
    )

    manifest = {
        "vocab_size": tok.get_vocab_size(),
        "eos_token_id": 2,
        "im_start_token_id": 3,
        "im_end_token_id": 4,
        "pad_token_id": 9,
        "tokenizer_stats": tok_stats,
        "pretrain": {
            "file": pretrain_bin.name,
            "total_tokens": sum(written_by_lang.values()),
            "file_bytes": actual_bytes,
            "tokens_by_lang": written_by_lang,
            "utf8_bytes_by_lang": bytes_by_lang,
            "documents_by_lang": docs_by_lang,
            "disjoint_from_holdouts": True,
        },
        "holdouts": {
            "ja": h_ja_meta,
            "en": h_en_meta,
            "code": h_code_meta,
        },
        "sft": sft_meta,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    shutil.rmtree(out_dir / "_tmp_shards", ignore_errors=True)
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    print(f"[Dataset] Completed all showcase files in {manifest['elapsed_seconds']}s!", flush=True)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare 1.0B Japanese Showcase Pretrain + Disjoint Holdouts + SFT Dataset.")
    p.add_argument("--out-dir", default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\data\ja_showcase_1b")
    p.add_argument("--vocab-size", type=int, default=65_536)
    p.add_argument("--pretrain-tokens", type=int, default=1_000_000_000)
    p.add_argument("--holdout-ja-tokens", type=int, default=10_000_000)
    p.add_argument("--holdout-en-tokens", type=int, default=5_000_000)
    p.add_argument("--holdout-code-tokens", type=int, default=5_000_000)
    p.add_argument("--sft-pairs", type=int, default=30_000)
    p.add_argument("--smoke", action="store_true", help="Fast ~200k-token end-to-end smoke dataset")
    args = p.parse_args()

    if args.smoke:
        manifest = prepare_production_or_smoke(
            Path(args.out_dir),
            pretrain_tokens=200_000,
            holdout_ja_tokens=16_384,
            holdout_en_tokens=8_192,
            holdout_code_tokens=8_192,
            sft_pairs=64,
            vocab_size=4096 if args.vocab_size == 65_536 else args.vocab_size,
            smoke=True,
        )
    else:
        manifest = prepare_production_or_smoke(
            Path(args.out_dir),
            pretrain_tokens=args.pretrain_tokens,
            holdout_ja_tokens=args.holdout_ja_tokens,
            holdout_en_tokens=args.holdout_en_tokens,
            holdout_code_tokens=args.holdout_code_tokens,
            sft_pairs=args.sft_pairs,
            vocab_size=args.vocab_size,
            smoke=False,
        )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
