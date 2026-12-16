from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
from pathlib import Path
import time
import unicodedata
from typing import Any, Iterable

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


SPECIAL_TOKENS: list[str] = [
    "<|unk|>",        # 0
    "<|bos|>",        # 1
    "<|endoftext|>",  # 2 (Hard document boundary -> FoX -80.0 reset & MTP boundary mask)
    "<|im_start|>",   # 3 (Chat turn start)
    "<|im_end|>",     # 4 (Chat turn end -> NO FoX reset so multi-turn history is preserved!)
    "<|thought_r1|>", # 5
    "<|thought_r2|>", # 6
    "<|thought_r3|>", # 7
    "<|abstain|>",    # 8
    "<|pad|>",        # 9
]

BYTE_TOKENS: list[str] = [f"<0x{b:02X}>" for b in range(256)]

# Japanese case/binding particles that must NEVER glue onto preceding nouns
JA_PARTICLES: set[str] = {"は", "が", "を", "に", "で", "と", "も", "へ", "の", "や", "か", "ね", "よ", "な", "ば"}

# Stage-1 strict script & digit isolation pattern (used for ~92% of seed merges):
#   - Indent runs `▁{2,}`
#   - Space-prefixed or standalone ASCII words `▁?[A-Za-z]+`
#   - Pure Kanji (`Han`)
#   - Pure Katakana
#   - Pure Hiragana (strictly separated from Han/Katakana -> zero noun+particle glues!)
#   - Single digits `[0-9０-９]` and isolated `\r|\n`
STAGE1_SPLIT_REGEX = (
    r"[0-9０-９]|\r|\n|▁{2,}|▁?[A-Za-z]+|"
    r"[\u4E00-\u9FFF\u3400-\u4DBF々〆ヵヶ]+|"
    r"[\u30A0-\u30FFー]+|"
    r"[\u3040-\u309F]+|"
    r"▁?[^\s\r\n0-9０-９A-Za-z\u4E00-\u9FFF\u3400-\u4DBF々〆ヵヶ\u30A0-\u30FFー\u3040-\u309F]"
)

# Stage-2 controlled technical compound pattern (~8% of seed merges):
# Permits Han+Katakana / Latin+Han / Latin+Katakana technical compounds ("自動運転", "LiDARセンサー", "カルマンフィルタ", "CANバス")
# while STILL strictly isolating ALL Hiragana (blocking "運転では", "自動運転が", "センサーを"), digits, and newlines!
STAGE2_COMPOUND_REGEX = (
    r"[0-9０-９]|\r|\n|▁{2,}|"
    r"▁?[A-Za-z\u4E00-\u9FFF\u3400-\u4DBF々〆ヵヶ\u30A0-\u30FFー]+|"
    r"[\u3040-\u309F]+|"
    r"▁?[^\s\r\n0-9０-９A-Za-z\u4E00-\u9FFF\u3400-\u4DBF々〆ヵヶ\u30A0-\u30FFー\u3040-\u309F]"
)


def _is_hiragana(ch: str) -> bool:
    cp = ord(ch)
    return 0x3040 <= cp <= 0x309F


def _is_han_or_kata_or_latin(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or ch in "々〆ヵヶー"
        or (0x30A0 <= cp <= 0x30FF)
        or ("A" <= ch <= "Z")
        or ("a" <= ch <= "z")
    )


def _is_digit_or_newline(ch: str) -> bool:
    return ch in "\r\n0123456789０１２３４５６７８９"


def is_valid_candidate_piece(piece: str) -> bool:
    """
    Enforces hard DH-MinGram structural invariants on multi-character subwords:
      1. Zero multi-char tokens containing digits or CR/LF (`[0-9]`, `\r`, `\n` are strictly 1-char atomic!).
      2. Zero Han/Katakana/Latin + Hiragana cross-script glues (eliminating noun+particle glues like "自動運転が", "運転では").
      3. Space metaspace `▁` allowed only as leading prefix `▁word` or pure indentation run `▁▁...` (no internal space glues).
      4. Max length <= 20 chars to keep Viterbi lattice compact and fast.
    """
    if not piece or len(piece) > 20:
        return False
    if len(piece) == 1:
        return True
    if any(_is_digit_or_newline(ch) for ch in piece):
        return False

    # Pure indentation token (`▁▁`, `▁▁▁▁`, `▁▁▁▁▁▁▁▁`, up to 16 spaces)
    if all(ch == "▁" for ch in piece):
        return len(piece) <= 16

    # Disallow internal or trailing `▁` in mixed tokens (leading `▁` is fine, e.g. `▁sensor`, `▁def`)
    if "▁" in piece[1:]:
        return False

    body = piece[1:] if piece[0] == "▁" else piece
    if not body:
        return False

    has_hira = any(_is_hiragana(ch) for ch in body)
    has_hkl = any(_is_han_or_kata_or_latin(ch) for ch in body)
    if has_hira and has_hkl:
        return False
    # Also block leading case particle glued onto multi-char Hiragana if longer than 6 chars
    if has_hira and len(body) > 6:
        return False
    return True


def _build_seed_candidates_rust_bpe(
    texts_stage1: list[str],
    texts_stage2_ja: list[str],
    target_vocab_size: int,
    overshoot_ratio: float = 2.4,
) -> set[str]:
    total_seed_target = max(target_vocab_size + 512, int(round(target_vocab_size * overshoot_ratio)))
    s1_target = int(round(total_seed_target * 0.92))
    s2_target = max(4096, int(round(total_seed_target * 0.35)))

    # Stage 1: Strict script & digit barrier BPE (~92% budget)
    t1 = Tokenizer(models.BPE())
    t1.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Replace(" ", "▁")])
    t1.pre_tokenizer = pre_tokenizers.Split(Regex(STAGE1_SPLIT_REGEX), behavior="isolated")
    tr1 = trainers.BpeTrainer(
        vocab_size=s1_target,
        min_frequency=2,
        show_progress=False,
    )
    t1.train_from_iterator(texts_stage1, trainer=tr1)
    cand_set: set[str] = {tok for tok in t1.get_vocab().keys() if is_valid_candidate_piece(tok)}

    # Stage 2: Controlled Han+Katakana / Technical Compound BPE (~8% extra compound merges)
    if texts_stage2_ja:
        t2 = Tokenizer(models.BPE())
        t2.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Replace(" ", "▁")])
        t2.pre_tokenizer = pre_tokenizers.Split(Regex(STAGE2_COMPOUND_REGEX), behavior="isolated")
        tr2 = trainers.BpeTrainer(
            vocab_size=s2_target,
            min_frequency=3,
            show_progress=False,
        )
        t2.train_from_iterator(texts_stage2_ja, trainer=tr2)
        for tok in t2.get_vocab().keys():
            if is_valid_candidate_piece(tok):
                cand_set.add(tok)

    # Always include explicit Python 2/4/8/12/16-space indentation tokens
    for n_sp in (2, 3, 4, 6, 8, 12, 16):
        cand_set.add("▁" * n_sp)

    return cand_set


def _extract_chunk_frequencies(texts: list[str]) -> tuple[Counter[str], Counter[str]]:
    """
    Normalizes corpus (`NFC` + `" " -> "▁"`) and splits with Stage-2 pre-tokenizer regex
    into unique word/clause chunks `(chunk, freq)` plus exact single-character counts,
    parallelized across 16 worker threads (Rust `pre_tokenize_str` releases the GIL).
    """
    splitter = pre_tokenizers.Split(Regex(STAGE2_COMPOUND_REGEX), behavior="isolated")

    def _proc_slice(sub_texts: list[str]) -> tuple[Counter[str], Counter[str]]:
        cc: Counter[str] = Counter()
        chc: Counter[str] = Counter()
        for raw in sub_texts:
            if not raw:
                continue
            norm = unicodedata.normalize("NFC", raw).replace(" ", "▁")
            chc.update(norm)
            for piece, _ in splitter.pre_tokenize_str(norm):
                if piece:
                    if len(piece) <= 48:
                        cc[piece] += 1
                    else:
                        for i in range(0, len(piece), 32):
                            cc[piece[i : i + 32]] += 1
        return cc, chc

    n_workers = min(16, max(1, len(texts) // 256))
    if n_workers <= 1:
        return _proc_slice(texts)

    step = (len(texts) + n_workers - 1) // n_workers
    slices = [texts[i : i + step] for i in range(0, len(texts), step)]
    chunk_counts: Counter[str] = Counter()
    char_counts: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for cc_part, chc_part in pool.map(_proc_slice, slices):
            chunk_counts.update(cc_part)
            char_counts.update(chc_part)
    return chunk_counts, char_counts


def _dp_segment_word(
    word: str,
    vocab_multi: set[str],
    tie_scores: dict[str, float],
    max_piece_len: int = 20,
    forbid_piece: str | None = None,
) -> list[str]:
    """
    Exact Minimum-Token Dynamic Programming segmentation of `word` (with log-frequency tie-breaker).
    Uses direct O(L_max) (`L <= 20`) hash-set substring lookup instead of linear prefix list scanning,
    running ~2,500x faster on large 150k+ candidate sets where ~60k tokens start with `"▁"`.
    """
    n = len(word)
    if n == 1:
        return [word]

    dp_cnt = [0] + [10**9] * n
    dp_tie = [0.0] + [-1e30] * n
    back_idx = [0] * (n + 1)

    for i in range(n):
        base_c = dp_cnt[i] + 1
        base_t = dp_tie[i]

        # 1. Multi-char matches starting at word[i] via O(1) hash-set lookups (<= 19 checks!)
        max_j = min(n, i + max_piece_len)
        for j in range(i + 2, max_j + 1):
            p = word[i:j]
            if p in vocab_multi and p != forbid_piece:
                sc = base_t + tie_scores.get(p, -12.0)
                if base_c < dp_cnt[j] or (base_c == dp_cnt[j] and sc > dp_tie[j]):
                    dp_cnt[j] = base_c
                    dp_tie[j] = sc
                    back_idx[j] = i

        # 2. Single-char step i -> i + 1
        ch = word[i]
        j1 = i + 1
        sc1 = base_t + tie_scores.get(ch, -16.0)
        if base_c < dp_cnt[j1] or (base_c == dp_cnt[j1] and sc1 > dp_tie[j1]):
            dp_cnt[j1] = base_c
            dp_tie[j1] = sc1
            back_idx[j1] = i

    out: list[str] = []
    cur = n
    while cur > 0:
        prev = back_idx[cur]
        out.append(word[prev:cur])
        cur = prev
    out.reverse()
    return out


def build_dh_mingram_tokenizer(
    texts_ja: list[str],
    texts_en: list[str],
    texts_code: list[str],
    *,
    vocab_size: int = 65_536,
    overshoot_ratio: float = 2.4,
    max_protected_kanji: int = 4_500,
) -> tuple[Tokenizer, dict[str, Any]]:
    """
    Full DH-MinGram Tokenizer Builder:
      1. Fixed Special (`0..9`) + 256 UTF-8 Byte-Fallback (`10..265`) header.
      2. Stage-1 Script/Digit-Guarded + Stage-2 Technical-Compound Bottom-Up BPE Seed (`~2.4x` overshoot).
      3. Exact Minimum-Token DP Exposure `E_DP(t)` + Multi-Wave Hierarchical Fallback Exposure Propagation Pruning.
      4. Standard Rust HuggingFace `models.Unigram(..., byte_fallback=True)` JSON export.
    """
    t0 = time.perf_counter()
    fixed_header_count = len(SPECIAL_TOKENS) + len(BYTE_TOKENS)  # 266
    if vocab_size <= fixed_header_count + 128:
        raise ValueError(f"vocab_size ({vocab_size}) must be > {fixed_header_count + 128}")

    all_texts = texts_ja + texts_en + texts_code
    print(f"[DH-MinGram] Training multi-core Rust BPE seed (~{overshoot_ratio}x overshoot -> ~{int(vocab_size * overshoot_ratio):,} candidates)...", flush=True)
    seed_cands = _build_seed_candidates_rust_bpe(
        all_texts,
        texts_ja,
        target_vocab_size=vocab_size,
        overshoot_ratio=overshoot_ratio,
    )
    print(f"[DH-MinGram] Seed candidates ready ({len(seed_cands):,} valid pieces in {time.perf_counter() - t0:.1f}s). Extracting 16-thread chunk frequencies...", flush=True)
    chunk_counts, char_counts = _extract_chunk_frequencies(all_texts)
    print(f"[DH-MinGram] Extracted {len(chunk_counts):,} unique pre-token chunks in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Construct protected atomic single-character floor:
    #   - Printable ASCII (0x21..0x7E), `\n`, `\r`, `\t`, `"▁"`, fullwidth digits `０..９`
    #   - Standard Hiragana & Katakana single chars
    #   - Top `max_protected_kanji` frequent single Kanji / CJK symbols from corpus
    protected_singles: set[str] = {"▁", "\n", "\r", "\t"}
    for cp in range(0x21, 0x7F):
        protected_singles.add(chr(cp))
    for ch in "０１２３４５６７８９":
        protected_singles.add(ch)
    for cp in range(0x3041, 0x3097):
        protected_singles.add(chr(cp))
    for cp in range(0x30A1, 0x30FB):
        protected_singles.add(chr(cp))
    protected_singles.add("ー")
    for ch in "、。「」『』（）［］【】・…―！？：；，．":
        protected_singles.add(ch)

    target_regular_slots = vocab_size - fixed_header_count
    kanji_cap = min(max_protected_kanji, max(64, target_regular_slots // 3 - len(protected_singles)))
    added_cjk = 0
    for ch, _cnt in char_counts.most_common():
        if ch in protected_singles or ch in SPECIAL_TOKENS or len(ch.encode("utf-8")) == 0:
            continue
        if ord(ch) < 0x20 and ch not in "\n\r\t":
            continue
        protected_singles.add(ch)
        added_cjk += 1
        if added_cjk >= kanji_cap:
            break

    #Also protect core Python indentation tokens
    protected_multis: set[str] = {"▁▁", "▁▁▁▁", "▁▁▁▁▁▁▁▁"}

    active_pieces: set[str] = set(protected_singles) | set(protected_multis)
    for p in seed_cands:
        if len(p) == 1:
            if p in protected_singles:
                active_pieces.add(p)
        elif is_valid_candidate_piece(p):
            active_pieces.add(p)

    # If tiny smoke corpus produced fewer candidates than `vocab_size`, pad cleanly with frequent corpus substrings / CJK chars
    if len(active_pieces) < target_regular_slots:
        for ch, _ in char_counts.most_common():
            if len(active_pieces) >= target_regular_slots:
                break
            if ord(ch) >= 0x20:
                active_pieces.add(ch)
        # Deterministic synthetic CJK codepoints if smoke corpus is tiny
        cp_fill = 0x4E00
        while len(active_pieces) < target_regular_slots and cp_fill <= 0x9FFF:
            ch = chr(cp_fill)
            if ch not in active_pieces:
                active_pieces.add(ch)
            cp_fill += 1

    initial_candidate_count = len(active_pieces)

    # Compute initial raw substring/chunk frequencies for tie-breaking via O(L_max) hash-set lookups
    raw_piece_freq: Counter[str] = Counter()
    for ch, c_val in char_counts.items():
        if ch in active_pieces:
            raw_piece_freq[ch] += c_val
    multi_init: set[str] = {p for p in active_pieces if len(p) >= 2}
    max_p_len = max((len(p) for p in multi_init), default=2)
    for word, w_freq in chunk_counts.items():
        n_w = len(word)
        if n_w < 2:
            continue
        for i in range(n_w - 1):
            max_j = min(n_w, i + max_p_len)
            for j in range(i + 2, max_j + 1):
                sub = word[i:j]
                if sub in multi_init:
                    raw_piece_freq[sub] += w_freq

    total_raw = float(max(1, sum(raw_piece_freq.values())))
    tie_scores: dict[str, float] = {
        p: math.log((raw_piece_freq.get(p, 1) + 0.5) / total_raw)
        for p in active_pieces
    }

    # Exact Minimum-Token DP Exposure pass over unique corpus chunks
    print(f"[DH-MinGram] Running Exact Minimum-Token DP Exposure over {len(chunk_counts):,} unique chunks ({len(active_pieces):,} candidates)...", flush=True)
    exposure: dict[str, float] = {p: 0.0 for p in active_pieces}
    for word, w_freq in chunk_counts.items():
        seg = _dp_segment_word(word, multi_init, tie_scores, max_piece_len=max_p_len)
        wf = float(w_freq)
        for tok_p in seg:
            if tok_p in exposure:
                exposure[tok_p] += wf
    print(f"[DH-MinGram] Initial DP Exposure complete in {time.perf_counter() - t0:.1f}s. Starting Hierarchical Fallback Pruning...", flush=True)

    # Hierarchical Fallback Exposure Propagation Pruning (`active_pieces -> target_regular_slots`)
    protected_all = protected_singles | protected_multis
    waves_run = 0
    while len(active_pieces) > target_regular_slots:
        waves_run += 1
        excess = len(active_pieces) - target_regular_slots
        # Prune in ~10-14 smooth hierarchical waves
        wave_quota = excess if excess <= 1024 else min(excess, max(1024, int(round(excess * 0.28))))

        multi_cur: set[str] = {p for p in active_pieces if len(p) >= 2}
        cur_max_len = max((len(p) for p in multi_cur), default=2)
        prunable_list: list[tuple[float, float, str, list[str]]] = []
        for p in active_pieces:
            if p in protected_all or len(p) <= 1:
                continue
            exp_p = exposure.get(p, 0.0)
            if exp_p <= 0.0:
                fb = [ch for ch in p]
                savings = 0.0
            else:
                fb = _dp_segment_word(p, multi_cur, tie_scores, max_piece_len=cur_max_len, forbid_piece=p)
                savings = exp_p * float(max(1, len(fb) - 1))
            prunable_list.append((savings, float(raw_piece_freq.get(p, 0)), p, fb))

        if not prunable_list:
            # If only single chars remain in excess, trim lowest-frequency non-ASCII singles
            removable_singles = [
                (exposure.get(p, 0.0), p)
                for p in active_pieces
                if len(p) == 1 and ord(p) > 0x7F and p not in {"▁"}
            ]
            removable_singles.sort()
            for _, p in removable_singles[:excess]:
                active_pieces.remove(p)
            break

        prunable_list.sort(key=lambda item: (item[0], item[1], -len(item[2]), item[2]))
        pruned_this_wave: set[str] = set()
        for _sav, _rf, p, fb in prunable_list:
            if len(pruned_this_wave) >= wave_quota:
                break
            # Hierarchy guard: if one of `p`'s fallback children was ALREADY pruned in this wave,
            # defer `p` to the next wave so fallback propagation stays 100% consistent!
            if any((c in pruned_this_wave) for c in fb if len(c) > 1):
                continue
            pruned_this_wave.add(p)
            exp_p = exposure.pop(p, 0.0)
            if exp_p > 0.0:
                for child in fb:
                    if child in exposure:
                        exposure[child] += exp_p

        if not pruned_this_wave:
            # Force-prune the single lowest-savings item if dependency cycle blocked all
            _, _, p0, fb0 = prunable_list[0]
            pruned_this_wave.add(p0)
            exp0 = exposure.pop(p0, 0.0)
            for child in fb0:
                if child in exposure:
                    exposure[child] += exp0

        active_pieces.difference_update(pruned_this_wave)
        print(f"  [DH-MinGram Wave {waves_run:2d}] Pruned {len(pruned_this_wave):,} -> {len(active_pieces):,} remaining ({time.perf_counter() - t0:.1f}s)", flush=True)

    assert len(active_pieces) == target_regular_slots, (
        f"Expected {target_regular_slots} regular pieces, got {len(active_pieces)}"
    )

    # Final Exact DP Exposure calibration pass over `active_pieces` for Unigram Viterbi log-scores
    print("[DH-MinGram] Calibrating final Unigram Viterbi log-scores...", flush=True)
    multi_final: set[str] = {p for p in active_pieces if len(p) >= 2}
    fin_max_len = max((len(p) for p in multi_final), default=2)
    final_exp: dict[str, float] = {p: 0.0 for p in active_pieces}
    for word, w_freq in chunk_counts.items():
        seg = _dp_segment_word(word, multi_final, tie_scores, max_piece_len=fin_max_len)
        wf = float(w_freq)
        for tok_p in seg:
            if tok_p in final_exp:
                final_exp[tok_p] += wf

    z_norm = sum(v + 0.5 for v in final_exp.values()) + 256.0 * 0.01
    ordered_regular = sorted(
        active_pieces,
        key=lambda p: (-final_exp.get(p, 0.0), len(p), p),
    )

    unigram_vocab: list[tuple[str, float]] = []
    for sp in SPECIAL_TOKENS:
        unigram_vocab.append((sp, 0.0))
    for bt in BYTE_TOKENS:
        unigram_vocab.append((bt, -18.5))
    for p in ordered_regular:
        log_p = math.log((final_exp.get(p, 0.0) + 0.5) / z_norm)
        unigram_vocab.append((p, float(max(-17.5, log_p))))

    assert len(unigram_vocab) == vocab_size, f"Vocab size mismatch: {len(unigram_vocab)} != {vocab_size}"

    tok = Tokenizer(models.Unigram(unigram_vocab, unk_id=0, byte_fallback=True))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=False),
            pre_tokenizers.Split(Regex(r"[0-9０-９]|\r|\n"), behavior="isolated"),
        ]
    )
    tok.decoder = decoders.Sequence(
        [
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Replace("▁", " "),
        ]
    )
    tok.add_special_tokens(SPECIAL_TOKENS)

    # Verify exact IDs and structural invariants!
    assert tok.get_vocab_size() == vocab_size
    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(sp) == idx, f"Special token {sp} got id {tok.token_to_id(sp)} != {idx}"

    bad_glues = [
        p
        for p in ordered_regular
        if len(p) >= 2 and any(_is_hiragana(c) for c in p) and any(_is_han_or_kata_or_latin(c) for c in p)
    ]
    assert len(bad_glues) == 0, f"Noun+particle cross-script glues leaked: {bad_glues[:5]}"

    bad_digits = [p for p in ordered_regular if len(p) >= 2 and any(_is_digit_or_newline(c) for c in p)]
    assert len(bad_digits) == 0, f"Multi-digit/newline tokens leaked: {bad_digits[:5]}"

    verify_tokenizer_roundtrip_and_stats(tok)
    fertility = compute_fertility_stats(tok, texts_ja[:500], texts_en[:500], texts_code[:300])

    build_stats = {
        "vocab_size": vocab_size,
        "special_tokens": {sp: idx for idx, sp in enumerate(SPECIAL_TOKENS)},
        "byte_fallback_tokens": 256,
        "initial_seed_candidates": initial_candidate_count,
        "unique_pretoken_chunks": len(chunk_counts),
        "pruning_waves": waves_run,
        "noun_particle_cross_script_glues": len(bad_glues),
        "multi_digit_tokens": len(bad_digits),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "fertility": fertility,
    }
    return tok, build_stats


def verify_tokenizer_roundtrip_and_stats(tok: Tokenizer) -> None:
    test_strings = [
        "自動運転システムでは、LiDARセンサーとカメラのセンサーフュージョンにより3次元点群データを高精度に統合します。",
        "カルマンフィルタの予測ステップ（x_{k|k-1} = F_k x_{k-1|k-1}）と更新ステップの違いを説明してください。",
        "CANバス通信のレイテンシは1.25ms以下（1000Hz制御周期）に抑える必要があります。\n次の行です。",
        "    def kalman_update(x, P, z, H, R):\n        y = z - H @ x\n        return x, P\n",
        "Leading space and  double   spaces\r\nWindows CRLF and emoji 🚗🛰️🧪 rare kanji 鬱薔薇𠮟!",
        "0123456789 2026年12月09日 99.95% -3.14159e-4",
    ]
    for s in test_strings:
        s_nfc = unicodedata.normalize("NFC", s)
        enc = tok.encode(s_nfc, add_special_tokens=False)
        assert 0 not in enc.ids, f"<|unk|> (id=0) emitted on {s_nfc!r}: {enc.tokens}"
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == s_nfc, f"Roundtrip mismatch!\n  Expected: {s_nfc!r}\n  Actual:   {dec!r}\n  Tokens:   {enc.tokens}"


def compute_fertility_stats(
    tok: Tokenizer,
    ja_samples: list[str],
    en_samples: list[str],
    code_samples: list[str],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label, samples in [("ja", ja_samples), ("en", en_samples), ("code", code_samples)]:
        clean = [unicodedata.normalize("NFC", s) for s in samples if s and s.strip()]
        if not clean:
            continue
        tot_bytes = sum(len(s.encode("utf-8")) for s in clean)
        tot_chars = sum(len(s) for s in clean)
        encs = tok.encode_batch(clean, add_special_tokens=False)
        tot_toks = max(1, sum(len(e.ids) for e in encs))
        unk_cnt = sum(e.ids.count(0) for e in encs)
        out[label] = {
            "utf8_bytes_per_token": round(tot_bytes / float(tot_toks), 4),
            "chars_per_token": round(tot_chars / float(tot_toks), 4),
            "tokens_per_1k_bytes": round(1000.0 * tot_toks / float(max(1, tot_bytes)), 2),
            "unk_rate": round(unk_cnt / float(tot_toks), 8),
        }
    return out


def stream_hf_sample_texts(target_mb: float = 180.0) -> tuple[list[str], list[str], list[str]]:
    """
    Streams a stratified ~180 MB training corpus (`75%` JA Wikipedia + FineWeb-2 JA, `18%` FineWeb-Edu EN,
    `7%` Python CodeParrot + structured JSON) directly via `HfFileSystem` Parquet Row-Groups / gzip stream.
    """
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    target_bytes = int(target_mb * 1024 * 1024)
    ja_quota = int(target_bytes * 0.75)
    en_quota = int(target_bytes * 0.18)
    code_quota = int(target_bytes * 0.07)

    ja_texts: list[str] = []
    en_texts: list[str] = []
    code_texts: list[str] = []

    print(f"[DH-MinGram] Streaming ~{target_mb:.0f} MB stratified corpus from HuggingFace Hub...", flush=True)

    # 1A. Japanese Wikipedia (~50% of JA quota)
    ja_bytes = 0
    wiki_quota = ja_quota // 2
    with fs.open("datasets/wikimedia/wikipedia/20231101.ja/train-00000-of-00015.parquet", "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            if ja_bytes >= wiki_quota:
                break
            col = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
            for txt in col:
                if isinstance(txt, str) and len(txt) >= 400:
                    ja_texts.append(txt)
                    ja_bytes += len(txt.encode("utf-8"))
                    if ja_bytes >= wiki_quota:
                        break

    # 1B. FineWeb-2 Japanese (~50% of JA quota)
    with fs.open("datasets/HuggingFaceFW/fineweb-2/data/jpn_Jpan/train/000_00000.parquet", "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            if ja_bytes >= ja_quota:
                break
            col = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
            for txt in col:
                if isinstance(txt, str) and len(txt) >= 250 and (txt.count("。") + txt.count("、")) >= 4:
                    ja_texts.append(txt)
                    ja_bytes += len(txt.encode("utf-8"))
                    if ja_bytes >= ja_quota:
                        break

    # 2. English FineWeb-Edu (`18%` quota)
    en_bytes = 0
    with fs.open("datasets/HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet", "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            if en_bytes >= en_quota:
                break
            col = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
            for txt in col:
                if isinstance(txt, str) and len(txt) >= 300:
                    en_texts.append(txt)
                    en_bytes += len(txt.encode("utf-8"))
                    if en_bytes >= en_quota:
                        break

    # 3. Clean Python Code (`7%` quota from codeparrot-clean)
    code_bytes = 0
    with fs.open("datasets/codeparrot/codeparrot-clean/file-000000000001.json.gz", "rb") as raw_f:
        with gzip.GzipFile(fileobj=raw_f) as gf:
            for raw_line in gf:
                if code_bytes >= code_quota:
                    break
                rec = json.loads(raw_line.decode("utf-8", errors="ignore"))
                if rec.get("autogenerated"):
                    continue
                content = rec.get("content", "")
                if isinstance(content, str) and 200 <= len(content) <= 40_000:
                    code_texts.append(content)
                    code_bytes += len(content.encode("utf-8"))

    print(
        f"[DH-MinGram] Collected JA={ja_bytes/1024**2:.1f} MB ({len(ja_texts)} docs), "
        f"EN={en_bytes/1024**2:.1f} MB ({len(en_texts)} docs), "
        f"Code={code_bytes/1024**2:.1f} MB ({len(code_texts)} files)",
        flush=True,
    )
    return ja_texts, en_texts, code_texts


def main() -> None:
    p = argparse.ArgumentParser(description="Build 65,536-vocab DH-MinGram Japanese+English+Code Unigram Tokenizer.")
    p.add_argument("--out-dir", default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\data\ja_showcase_1b")
    p.add_argument("--vocab-size", type=int, default=65_536)
    p.add_argument("--sample-mb", type=float, default=180.0)
    p.add_argument("--overshoot", type=float, default=2.4)
    p.add_argument("--local-corpus-json", default="", help="Optional local JSON {'ja':[...],'en':[...],'code':[...]} for offline smoke tests")
    p.add_argument("--smoke", action="store_true", help="Fast ~2 MB smoke mode (vocab_size=4096 unless overridden)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v_sz = 4096 if (args.smoke and args.vocab_size == 65_536) else args.vocab_size
    s_mb = 2.5 if (args.smoke and args.sample_mb == 180.0) else args.sample_mb

    if args.local_corpus_json:
        obj = json.loads(Path(args.local_corpus_json).read_text(encoding="utf-8"))
        ja_t, en_t, code_t = obj["ja"], obj["en"], obj["code"]
    else:
        ja_t, en_t, code_t = stream_hf_sample_texts(target_mb=s_mb)

    tok, stats = build_dh_mingram_tokenizer(
        ja_t,
        en_t,
        code_t,
        vocab_size=v_sz,
        overshoot_ratio=args.overshoot,
    )

    tok_path = out_dir / "tokenizer.json"
    stats_path = out_dir / "tokenizer_stats.json"
    tok.save(str(tok_path))
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    # Reload from disk and re-verify!
    reloaded = Tokenizer.from_file(str(tok_path))
    verify_tokenizer_roundtrip_and_stats(reloaded)
    print(f"[DH-MinGram] Saved & verified {tok_path} (vocab_size={reloaded.get_vocab_size()})", flush=True)
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
