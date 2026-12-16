from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import (  # noqa: E402
    DiffLoopConfig,
    DiffLoopLM,
    IncrementalDecodeSession,
    count_parameters,
    estimate_diff_loop_flops,
)
from diff_loop_llm.fox_triton import fox_prune_threshold  # noqa: E402
from eval_and_ablate import bootstrap_ci, load_checkpoint  # noqa: E402


HOLISTIC_SCHEMA_VERSION = 2


# ---------------------------------------------------------------------------
# Tokenizer Loading & Verification
# ---------------------------------------------------------------------------

def load_and_verify_llama_tokenizer(
    token_bin: Path,
    tokenizer_name: str = "hf-internal-testing/llama-tokenizer",
):
    from tokenizers import Tokenizer

    resolved_name = tokenizer_name
    meta_json = token_bin.with_name(token_bin.name.replace(".uint16.bin", ".json"))
    if meta_json.exists():
        try:
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
            if isinstance(meta.get("tokenizer"), str) and meta["tokenizer"]:
                resolved_name = meta["tokenizer"]
        except Exception:
            pass

    tok = Tokenizer.from_pretrained(resolved_name)
    if token_bin.exists():
        arr = np.memmap(token_bin, dtype=np.uint16, mode="r")
        sample_n = min(50, len(arr))
        decoded = tok.decode([int(x) for x in arr[:sample_n]])
        ascii_printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\r\t")
        if len(decoded) == 0 or (ascii_printable / max(1, len(decoded))) < 0.85:
            raise RuntimeError(
                f"Tokenizer {resolved_name} failed readability check on {token_bin}: {decoded!r}"
            )
    return tok, resolved_name


def _in_sentence_single_tok_id(tok, word: str) -> int | None:
    prefix_ids = tok.encode("x", add_special_tokens=False).ids
    full_ids = tok.encode(f"x {word}", add_special_tokens=False).ids
    rem = full_ids[len(prefix_ids) :]
    return int(rem[0]) if len(rem) == 1 else None


# ---------------------------------------------------------------------------
# Statistical Helpers (Pure NumPy Exact Mann-Whitney U AUROC & ECE)
# ---------------------------------------------------------------------------

def compute_auroc_numpy(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Exact tie-aware AUROC via Mann-Whitney U / Wilcoxon rank-sum in pure NumPy (zero sklearn dependency).
    `labels` in {0, 1} (1 = positive / prediction error).
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    n = s.shape[0]
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    ranks = np.empty(n, dtype=np.float64)
    diff_idx = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1], True])
    for i in range(len(diff_idx) - 1):
        start = int(diff_idx[i])
        end = int(diff_idx[i + 1])
        # 1-based average rank across tied interval [start, end)
        ranks[start:end] = 0.5 * ((start + 1) + end)

    rank_sum_pos = float(ranks[y_sorted == 1].sum())
    u_stat = rank_sum_pos - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (float(n_pos) * float(n_neg)))


def compute_ece_15bin(confs: np.ndarray, correct: np.ndarray, num_bins: int = 15) -> float:
    c = np.asarray(confs, dtype=np.float64).reshape(-1)
    acc = np.asarray(correct, dtype=np.float64).reshape(-1)
    n = max(1, c.shape[0])
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for b in range(num_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == num_bins - 1:
            mask = (c >= lo) & (c <= hi)
        else:
            mask = (c >= lo) & (c < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(acc[mask].mean()) - float(c[mask].mean()))
    return float(ece)


def _zscore(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (x64 - x64.mean()) / (x64.std() + 1e-8)


# ---------------------------------------------------------------------------
# Axis 1a & Axis 4 Dataset Builder: Disjoint Fresh Holdout + Unigram Ranks
# ---------------------------------------------------------------------------

def build_disjoint_fresh_holdout(
    val_tokens: np.ndarray | np.memmap,
    context_length: int = 512,
    num_windows: int = 256,
    selection_seed: int = 20260629,
    selection_batches: int = 64,
    selection_batch_size: int = 2,
    fresh_seed: int = 20260901,
) -> tuple[np.ndarray, dict[str, int]]:
    """
    Reconstructs the exact 64 x (2 x 513) spans used by `eval_and_ablate.py` (`seed=20260629`),
    marks them excluded, and extracts `num_windows` strictly non-overlapping `(context_length + 1)`
    spans with 0.0% token overlap against the selection set.
    """
    n_val = len(val_tokens)
    span = context_length + 1
    used_mask = np.zeros(n_val, dtype=bool)

    sel_max_start = n_val - context_length - 1
    if sel_max_start > 0:
        sel_rng = np.random.default_rng(selection_seed)
        for _ in range(selection_batches):
            starts = sel_rng.integers(0, sel_max_start, size=selection_batch_size)
            for s in starts:
                s_i = int(s)
                used_mask[s_i : min(n_val, s_i + span)] = True

    candidate_starts: list[int] = []
    pos = 0
    while pos + span <= n_val:
        if not used_mask[pos : pos + span].any():
            candidate_starts.append(pos)
            pos += span
        else:
            # Jump past the next occupied span
            rel_occ = np.flatnonzero(used_mask[pos : pos + span])
            pos += int(rel_occ[-1]) + 1

    if len(candidate_starts) < num_windows:
        raise ValueError(
            f"Only found {len(candidate_starts)} disjoint windows of len {span} in val_tokens ({n_val}), "
            f"requested {num_windows}"
        )

    rng = np.random.default_rng(fresh_seed)
    chosen_idx = np.sort(rng.choice(len(candidate_starts), size=num_windows, replace=False))
    chosen_starts = [candidate_starts[int(i)] for i in chosen_idx]

    # Verify strict 0-token overlap both with selection set and pairwise
    verify_mask = used_mask.copy()
    windows = np.empty((num_windows, span), dtype=np.int64)
    for w_i, s_i in enumerate(chosen_starts):
        if verify_mask[s_i : s_i + span].any():
            raise AssertionError("Overlap detected in disjoint fresh holdout construction!")
        verify_mask[s_i : s_i + span] = True
        windows[w_i] = np.asarray(val_tokens[s_i : s_i + span], dtype=np.int64)

    meta = {
        "val_pool_tokens": int(n_val),
        "selection_occupied_tokens": int(used_mask.sum()),
        "available_disjoint_windows": int(len(candidate_starts)),
        "selected_fresh_windows": int(num_windows),
        "fresh_scored_tokens": int(num_windows * context_length),
        "overlap_with_selection_tokens": 0,
    }
    return windows, meta


def build_unigram_frequency_tiers(
    train_tokens: np.ndarray | np.memmap,
    vocab_size: int = 32_000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Computes exact unigram counts over `train_tokens` in memory-safe 10M chunks and assigns each token ID
    to one of 4 frequency-rank tiers:
      0: Rank 1..100       (Stopwords / Punctuation)
      1: Rank 101..1,000   (Common Syntax)
      2: Rank 1,001..8,000 (Content Words)
      3: Rank 8,001..V     (Rare Entities / Terms)
    """
    counts = np.zeros(vocab_size, dtype=np.int64)
    n_train = len(train_tokens)
    chunk = 10_000_000
    for start in range(0, n_train, chunk):
        sl = np.asarray(train_tokens[start : min(n_train, start + chunk)], dtype=np.int64)
        if vocab_size < 32_000:
            sl = sl % vocab_size
        counts += np.bincount(sl, minlength=vocab_size)[:vocab_size]

    sorted_vocab = np.argsort(-counts, kind="stable")
    ranks = np.empty(vocab_size, dtype=np.int32)
    ranks[sorted_vocab] = np.arange(1, vocab_size + 1, dtype=np.int32)

    if vocab_size >= 32_000:
        c1, c2, c3 = 100, 1_000, 8_000
    else:
        c1 = max(1, (vocab_size * 100) // 32_000)
        c2 = max(c1 + 1, (vocab_size * 1_000) // 32_000)
        c3 = max(c2 + 1, (vocab_size * 8_000) // 32_000)

    tier_of_tok = np.zeros(vocab_size, dtype=np.int32)
    tier_of_tok[(ranks > c1) & (ranks <= c2)] = 1
    tier_of_tok[(ranks > c2) & (ranks <= c3)] = 2
    tier_of_tok[ranks > c3] = 3

    meta = {
        "train_tokens_counted": int(n_train),
        "tier_rank_cutoffs": [f"1..{c1}", f"{c1 + 1}..{c2}", f"{c2 + 1}..{c3}", f"{c3 + 1}..{vocab_size}"],
    }
    return tier_of_tok, meta


# ---------------------------------------------------------------------------
# Axis 1b OOD Corpora Builders (Python Stdlib, Symbolic Math/Logic, JSON/Tables)
# ---------------------------------------------------------------------------

def _pack_ood_windows(
    token_ids: list[int],
    tok,
    context_length: int,
    max_tokens: int,
    answer_mask: list[bool] | None = None,
    problem_ids: list[int] | None = None,
) -> dict[str, Any]:
    usable_n = min(len(token_ids) - 1, max_tokens)
    num_win = usable_n // context_length
    if num_win <= 0:
        raise ValueError(f"OOD corpus too short ({len(token_ids)} tokens) for context_length={context_length}")
    scored_n = num_win * context_length
    arr = np.asarray(token_ids[: scored_n + 1], dtype=np.int64)
    inps = np.stack([arr[w * context_length : (w + 1) * context_length] for w in range(num_win)])
    tgts = np.stack([arr[w * context_length + 1 : (w + 1) * context_length + 1] for w in range(num_win)])

    # Exact UTF-8 bytes corresponding to the scored target tokens (excluding <EOS> sentinel id=2)
    scored_tgt_flat = [int(t) for t in arr[1 : scored_n + 1] if int(t) != 2]
    decoded_text = tok.decode(scored_tgt_flat)
    utf8_bytes = max(1, len(decoded_text.encode("utf-8")))

    payload: dict[str, Any] = {
        "inps": inps,
        "tgts": tgts,
        "num_windows": num_win,
        "scored_tokens": scored_n,
        "scored_utf8_bytes": utf8_bytes,
    }
    if answer_mask is not None and problem_ids is not None:
        ans_arr = np.asarray(answer_mask[1 : scored_n + 1], dtype=bool).reshape(num_win, context_length)
        pid_arr = np.asarray(problem_ids[1 : scored_n + 1], dtype=np.int32).reshape(num_win, context_length)
        payload["answer_mask"] = ans_arr
        payload["problem_ids"] = pid_arr
    return payload


def build_ood_corpora(tok, context_length: int = 512, max_tokens: int = 49_152) -> dict[str, dict[str, Any]]:
    eos_id = 2
    stdlib_dir = Path(inspect.__file__).resolve().parent
    module_rel_paths = [
        "ast.py",
        "collections/__init__.py",
        "difflib.py",
        "decimal.py",
        "fractions.py",
        "heapq.py",
        "graphlib.py",
        "argparse.py",
        "inspect.py",
        "statistics.py",
        "functools.py",
    ]
    py_ids: list[int] = []
    for rel in module_rel_paths:
        p = stdlib_dir / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            py_ids.extend(tok.encode(txt, add_special_tokens=False).ids)
            py_ids.append(eos_id)
            if len(py_ids) >= max_tokens + context_length + 16:
                break

    # 2. Genuine Non-Copy Arithmetic & Deductive Logic (target answer NEVER appears verbatim in scratchpad!)
    rng_m = np.random.default_rng(20260902)
    math_ids: list[int] = []
    ans_mask: list[bool] = []
    prob_ids: list[int] = []
    categories = [
        ("mammal", "vertebrate", "animal"),
        ("sparrow", "bird", "warm-blooded creature"),
        ("prime above two", "odd integer", "whole number"),
        ("square", "rectangle", "polygon"),
        ("oak", "deciduous tree", "vascular plant"),
        ("copper wire", "metallic conductor", "charge carrier"),
    ]
    names = ["alder", "bexley", "corin", "doran", "elric", "fenn", "galen", "halcyon"]

    add_fewshot = "Arithmetic:\n19 + 23 = 42\n34 + 28 = 62\n46 + 37 = 83\n"
    add_forbidden = {19, 23, 42, 34, 28, 62, 46, 37, 83}
    sub_fewshot = "Arithmetic:\n82 - 27 = 55\n74 - 38 = 36\n91 - 45 = 46\n"
    sub_forbidden = {82, 27, 55, 74, 38, 36, 91, 45, 46}
    two_step_fewshot = (
        "Two-Step Arithmetic:\n"
        "Problem: (18 + 25) - 14\nStep 1: 18 + 25 = 43\nStep 2: 43 - 14 = 29\n"
        "Problem: (36 + 27) - 19\nStep 1: 36 + 27 = 63\nStep 2: 63 - 19 = 44\n"
    )
    two_step_forbidden = {18, 25, 14, 43, 29, 36, 27, 19, 63, 44}
    logic_fewshot = (
        "Deductive Logic:\n"
        "Premise 1: Every salmon is a fish.\nPremise 2: Every fish is an aquatic animal.\n"
        "Fact: kora is a salmon.\nQuestion: Must kora be an aquatic animal?\nAnswer: yes\n"
        "Premise 1: Every salmon is a fish.\nPremise 2: Every fish is an aquatic animal.\n"
        "Fact: venn is NOT an aquatic animal.\nQuestion: Can venn be a salmon?\nAnswer: no\n"
    )

    prob_counter = 0
    while len(math_ids) < max_tokens + context_length + 64:
        kind = prob_counter % 4
        prob_counter += 1
        if kind == 0:
            while True:
                a = int(rng_m.integers(12, 89))
                b = int(rng_m.integers(12, 89))
                ans_val = a + b
                if ans_val not in add_forbidden and ans_val not in (a, b):
                    q_line = f"{a} + {b} ="
                    if str(ans_val) not in q_line:
                        break
            prefix = add_fewshot + q_line
            ans_str = f" {ans_val}\n"
        elif kind == 1:
            while True:
                a = int(rng_m.integers(35, 99))
                b = int(rng_m.integers(11, a - 9))
                ans_val = a - b
                if ans_val not in sub_forbidden and ans_val not in (a, b):
                    q_line = f"{a} - {b} ="
                    if str(ans_val) not in q_line:
                        break
            prefix = sub_fewshot + q_line
            ans_str = f" {ans_val}\n"
        elif kind == 2:
            while True:
                a = int(rng_m.integers(15, 79))
                b = int(rng_m.integers(14, 79))
                ab = a + b
                c = int(rng_m.integers(11, ab - 10))
                ans_val = ab - c
                if ans_val not in two_step_forbidden and ans_val not in (a, b, c, ab):
                    q_block = f"Problem: ({a} + {b}) - {c}\nStep 1: {a} + {b} = {ab}\nStep 2: {ab} - {c} ="
                    if str(ans_val) not in q_block:
                        break
            prefix = two_step_fewshot + q_block
            ans_str = f" {ans_val}\n"
        else:
            cat_a, cat_b, cat_c = categories[int(rng_m.integers(0, len(categories)))]
            ent = names[int(rng_m.integers(0, len(names)))]
            is_valid = (prob_counter // 4) % 2 == 0
            if is_valid:
                prefix = (
                    logic_fewshot
                    + f"Premise 1: Every {cat_a} is a {cat_b}.\n"
                    f"Premise 2: Every {cat_b} is a {cat_c}.\n"
                    f"Fact: {ent} is a {cat_a}.\n"
                    f"Question: Must {ent} be a {cat_c}?\n"
                    f"Answer:"
                )
                ans_str = " yes\n"
            else:
                prefix = (
                    logic_fewshot
                    + f"Premise 1: Every {cat_a} is a {cat_b}.\n"
                    f"Premise 2: Every {cat_b} is a {cat_c}.\n"
                    f"Fact: {ent} is NOT a {cat_c}.\n"
                    f"Question: Can {ent} be a {cat_a}?\n"
                    f"Answer:"
                )
                ans_str = " no\n"

        p_ids = tok.encode(prefix, add_special_tokens=False).ids
        full_ids = tok.encode(prefix + ans_str, add_special_tokens=False).ids
        sfx_ids = full_ids[len(p_ids) :]

        math_ids.extend(p_ids)
        ans_mask.extend([False] * len(p_ids))
        prob_ids.extend([0] * len(p_ids))

        for t_id in sfx_ids:
            math_ids.append(int(t_id))
            # Exclude standalone SPIECE space (29871) and newline (13) so only semantic answer tokens are scored
            is_sem = int(t_id) not in (29871, 13)
            ans_mask.append(is_sem)
            prob_ids.append(prob_counter if is_sem else 0)

        math_ids.append(eos_id)
        ans_mask.append(False)
        prob_ids.append(0)

    # 3. Structured Nested JSON + Cross-Referenced Markdown Tables
    rng_j = np.random.default_rng(20260903)
    json_ids: list[int] = []
    regions = ["us-east", "eu-west", "ap-north", "sa-central"]
    statuses = ["healthy", "degraded", " throttled", "nominal"]
    rec_batch = 0
    while len(json_ids) < max_tokens + context_length + 64:
        rec_batch += 1
        rows = []
        for r_i in range(4):
            node_id = f"node-{100 + ((rec_batch * 7 + r_i * 13) % 899)}"
            reg = regions[int(rng_j.integers(0, len(regions)))]
            st = statuses[int(rng_j.integers(0, len(statuses)))].strip()
            lat = round(float(rng_j.uniform(1.5, 95.0)), 1)
            cnt = int(rng_j.integers(50, 9500))
            rows.append(
                {
                    "id": node_id,
                    "region": reg,
                    "telemetry": {"latency_ms": lat, "requests": cnt, "status": st},
                }
            )
        json_block = json.dumps({"cluster_batch": rec_batch, "nodes": rows}, indent=2)
        md_lines = [
            f"\nSummary Table for Batch {rec_batch}:",
            "| Node ID | Region | Status | Requests | Latency (ms) |",
            "|---|---|---|---:|---:|",
        ]
        for r in rows:
            t = r["telemetry"]
            md_lines.append(
                f"| {r['id']} | {r['region']} | {t['status']} | {t['requests']} | {t['latency_ms']:.1f} |"
            )
        doc_txt = json_block + "\n" + "\n".join(md_lines) + "\n"
        json_ids.extend(tok.encode(doc_txt, add_special_tokens=False).ids)
        json_ids.append(eos_id)

    return {
        "ood_python_code": _pack_ood_windows(py_ids, tok, context_length, max_tokens),
        "ood_symbolic_math": _pack_ood_windows(
            math_ids, tok, context_length, max_tokens, answer_mask=ans_mask, problem_ids=prob_ids
        ),
        "ood_structured_json": _pack_ood_windows(json_ids, tok, context_length, max_tokens),
    }


# ---------------------------------------------------------------------------
# Axis 2 In-Context Algorithmic & Compositional Reasoning Builders
# ---------------------------------------------------------------------------

def build_reasoning_probes(
    tok,
    val_tokens: np.ndarray | np.memmap,
    num_trials: int = 256,
    mqar_short_dist: int = 256,
    mqar_long_dist: int = 1024,
) -> dict[str, list[dict[str, Any]]]:
    rng = np.random.default_rng(20260904)

    # Verified single-token word pool for 2-token keys and 2-token values
    word_candidates = [
        "red", "blue", "green", "gold", "gray", "dark", "cold", "warm", "fast", "slow",
        "high", "deep", "wide", "soft", "hard", "pure", "wild", "iron", "wood", "salt",
        "bear", "fish", "bird", "tree", "rose", "seed", "leaf", "root", "lake", "hill",
        "rock", "sand", "snow", "rain", "wind", "star", "moon", "ship", "bell", "coin",
        "ring", "book", "king", "road", "wall", "gate", "fire", "wave", "cloud", "stone",
        "river", "water", "light", "sound", "north", "south", "east", "west", "glass", "steel",
    ]
    word_pool: list[tuple[str, int]] = []
    for w in word_candidates:
        tid = _in_sentence_single_tok_id(tok, w)
        if tid is not None:
            word_pool.append((w, tid))
    if len(word_pool) < 40:
        raise RuntimeError(f"Insufficient single-token words verified: {len(word_pool)}")

    letter_pool: list[tuple[str, int]] = []
    for i in range(26):
        ch = chr(ord("A") + i)
        tid = _in_sentence_single_tok_id(tok, ch)
        if tid is not None:
            letter_pool.append((ch, tid))
    if len(letter_pool) < 20:
        raise RuntimeError(f"Insufficient single-token letters verified: {len(letter_pool)}")

    colon_id = _in_sentence_single_tok_id(tok, ":")
    semi_id = _in_sentence_single_tok_id(tok, ";")
    eq_id = _in_sentence_single_tok_id(tok, "=")
    comma_id = tok.encode("x,", add_special_tokens=False).ids[-1]
    arrow_id = _in_sentence_single_tok_id(tok, "->")
    assert all(x is not None for x in (colon_id, semi_id, eq_id, arrow_id))

    def _build_mqar(dist_len: int, seed_offset: int) -> list[dict[str, Any]]:
        r_m = np.random.default_rng(20260910 + seed_offset)
        trials: list[dict[str, Any]] = []
        hdr_ids = tok.encode("Glossary:", add_special_tokens=False).ids
        mid_ids = tok.encode("Text:", add_special_tokens=False).ids
        qry_hdr_ids = tok.encode("Recall:", add_special_tokens=False).ids
        max_v_start = max(1, len(val_tokens) - dist_len - 8)

        for _ in range(num_trials):
            # Sample 16 distinct 2-token keys and 16 distinct 2-token values (disjoint 2-tuples)
            used_pairs: set[tuple[int, int]] = set()
            kv_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
            while len(kv_pairs) < 16:
                idx4 = r_m.choice(len(word_pool), size=4, replace=False)
                k_pair = (word_pool[int(idx4[0])][1], word_pool[int(idx4[1])][1])
                v_pair = (word_pool[int(idx4[2])][1], word_pool[int(idx4[3])][1])
                if k_pair not in used_pairs and v_pair not in used_pairs and k_pair != v_pair:
                    used_pairs.add(k_pair)
                    used_pairs.add(v_pair)
                    kv_pairs.append((k_pair, v_pair))

            seq_ids: list[int] = list(hdr_ids)
            for p_i, (kp, vp) in enumerate(kv_pairs):
                seq_ids.extend([kp[0], kp[1], int(colon_id), vp[0], vp[1]])  # type: ignore[arg-type]
                if p_i < 15:
                    seq_ids.append(int(semi_id))  # type: ignore[arg-type]

            seq_ids.append(13)
            seq_ids.extend(mid_ids)
            d_start = int(r_m.integers(0, max_v_start))
            dist_slice = np.asarray(val_tokens[d_start : d_start + dist_len], dtype=np.int64).copy()
            dist_slice[dist_slice == 2] = 29892  # scrub <EOS> so entire trial stays intra-document
            seq_ids.extend(int(x) for x in dist_slice)
            seq_ids.append(13)
            seq_ids.extend(qry_hdr_ids)

            q_indices = r_m.choice(16, size=4, replace=False)
            # Each query records a group of target positions [(logit_pos_0, target_id_0), (logit_pos_1, target_id_1)]
            target_groups: list[list[tuple[int, int]]] = []
            for q_pos, qi in enumerate(q_indices):
                kp, vp = kv_pairs[int(qi)]
                seq_ids.extend([kp[0], kp[1], int(colon_id)])  # type: ignore[arg-type]
                pos0 = len(seq_ids) - 1  # logit at ':' predicts vp[0]
                seq_ids.append(vp[0])
                pos1 = len(seq_ids) - 1  # logit at vp[0] predicts vp[1]
                seq_ids.append(vp[1])
                target_groups.append([(pos0, vp[0]), (pos1, vp[1])])
                if q_pos < 3:
                    seq_ids.append(int(semi_id))  # type: ignore[arg-type]

            trials.append({"ids": seq_ids, "target_groups": target_groups})
        return trials

    def _build_2hop(reverse_order: bool, seed_offset: int) -> list[dict[str, Any]]:
        r_p = np.random.default_rng(20260930 + seed_offset)
        trials: list[dict[str, Any]] = []
        lead_id = tok.encode("Rules:", add_special_tokens=False).ids

        for _ in range(num_trials):
            seq_ids: list[int] = list(lead_id)
            seq_ids.append(13)
            target_groups: list[list[tuple[int, int]]] = []

            for ex_idx in range(7):
                # 3 parallel 2-hop chains (9 distinct letters): (X_c -> Y_c -> Z_c), c in {0, 1, 2}
                chosen9 = r_p.choice(len(letter_pool), size=9, replace=False)
                chains = [
                    (
                        letter_pool[int(chosen9[3 * c])][1],
                        letter_pool[int(chosen9[3 * c + 1])][1],
                        letter_pool[int(chosen9[3 * c + 2])][1],
                    )
                    for c in range(3)
                ]
                perm1 = r_p.permutation(3)
                perm2 = r_p.permutation(3)
                hop1_edges = [(chains[int(i)][0], chains[int(i)][1]) for i in perm1]
                hop2_edges = [(chains[int(i)][1], chains[int(i)][2]) for i in perm2]
                ordered_edges = (hop2_edges + hop1_edges) if reverse_order else (hop1_edges + hop2_edges)

                for e_i, (lhs, rhs) in enumerate(ordered_edges):
                    seq_ids.extend([lhs, int(eq_id), rhs])  # type: ignore[arg-type]
                    if e_i < len(ordered_edges) - 1:
                        seq_ids.append(int(comma_id))

                q_chain = chains[int(r_p.integers(0, 3))]
                seq_ids.extend([int(arrow_id), q_chain[0], int(colon_id)])  # type: ignore[arg-type]
                if ex_idx == 6:
                    logit_pos = len(seq_ids) - 1
                    seq_ids.append(q_chain[2])
                    target_groups.append([(logit_pos, q_chain[2])])
                else:
                    seq_ids.append(q_chain[2])
                    seq_ids.append(13)

            trials.append({"ids": seq_ids, "target_groups": target_groups})
        return trials

    def _build_state_tracking() -> list[dict[str, Any]]:
        r_s = np.random.default_rng(20260960)
        trials: list[dict[str, Any]] = []
        op_choices = [("+1", 1), ("+2", 2), ("-1", -1)]

        for _ in range(num_trials):
            lines: list[str] = []
            final_ans = 0
            for ex_idx in range(7):
                s_val = int(r_s.integers(0, 5))
                start_val = s_val
                ops_str: list[str] = []
                for _ in range(14):
                    op_lbl, delta = op_choices[int(r_s.integers(0, len(op_choices)))]
                    s_val = (s_val + delta) % 5
                    ops_str.append(op_lbl)
                if ex_idx < 6:
                    lines.append(f"Mod5 start {start_val} : {' '.join(ops_str)} -> {s_val}")
                else:
                    lines.append(f"Mod5 start {start_val} : {' '.join(ops_str)} -> ")
                    final_ans = s_val

            prefix_txt = "\n".join(lines)
            p_ids = tok.encode(prefix_txt, add_special_tokens=False).ids
            full_ids = tok.encode(prefix_txt + str(final_ans), add_special_tokens=False).ids
            ans_tok = int(full_ids[-1])
            logit_pos = len(full_ids) - 2
            trials.append({"ids": [int(x) for x in full_ids], "target_groups": [[(logit_pos, ans_tok)]]})
        return trials

    del rng
    return {
        f"mqar_d{mqar_short_dist}": _build_mqar(mqar_short_dist, seed_offset=1),
        f"mqar_d{mqar_long_dist}": _build_mqar(mqar_long_dist, seed_offset=2),
        "pointer_2hop_forward": _build_2hop(reverse_order=False, seed_offset=3),
        "pointer_2hop_reverse": _build_2hop(reverse_order=True, seed_offset=4),
        "state_tracking_mod5": _build_state_tracking(),
    }


# ---------------------------------------------------------------------------
# Axis 3 & Axis 6 Sequence Builders
# ---------------------------------------------------------------------------

def build_long_needle_trials(
    tok,
    val_tokens: np.ndarray | np.memmap,
    num_trials: int = 64,
    needle_dist: int = 4200,
) -> tuple[list[dict[str, Any]], int]:
    """
    True Single-Document `<EOS>`-Free Long-Range Passkey/KV Needle Retrieval Probe (`>4k` tokens, >2x T_train=2048):
    Embeds 4 distinct 2-token key -> 2-token value passkeys near position 0, followed by `eff_dist`
    `<EOS>`-scrubbed natural holdout distractor tokens (`4,200` tokens in production), then queries 1 passkey!
    """
    word_candidates = [
        "red", "blue", "green", "gold", "gray", "dark", "cold", "warm", "fast", "slow",
        "high", "deep", "wide", "soft", "hard", "pure", "wild", "iron", "wood", "salt",
        "bear", "fish", "bird", "tree", "rose", "seed", "leaf", "root", "lake", "hill",
        "rock", "sand", "snow", "rain", "wind", "star", "moon", "ship", "bell", "coin",
    ]
    word_pool: list[tuple[str, int]] = []
    for w in word_candidates:
        tid = _in_sentence_single_tok_id(tok, w)
        if tid is not None:
            word_pool.append((w, tid))
    colon_id = _in_sentence_single_tok_id(tok, ":")
    semi_id = _in_sentence_single_tok_id(tok, ";")
    assert colon_id is not None and semi_id is not None and len(word_pool) >= 20

    eff_dist = min(int(needle_dist), max(64, len(val_tokens) // 4))
    max_v_start = max(1, len(val_tokens) - eff_dist - 16)
    r_n = np.random.default_rng(20261001)
    hdr_ids = tok.encode("Passkeys:", add_special_tokens=False).ids
    mid_ids = tok.encode("Article:", add_special_tokens=False).ids
    qry_ids = tok.encode("Passkey:", add_special_tokens=False).ids

    trials: list[dict[str, Any]] = []
    for _ in range(num_trials):
        used_p: set[tuple[int, int]] = set()
        kv4: list[tuple[tuple[int, int], tuple[int, int]]] = []
        while len(kv4) < 4:
            idx4 = r_n.choice(len(word_pool), size=4, replace=False)
            kp = (word_pool[int(idx4[0])][1], word_pool[int(idx4[1])][1])
            vp = (word_pool[int(idx4[2])][1], word_pool[int(idx4[3])][1])
            if kp not in used_p and vp not in used_p and kp != vp:
                used_p.add(kp)
                used_p.add(vp)
                kv4.append((kp, vp))

        seq_ids: list[int] = list(hdr_ids)
        for p_i, (kp, vp) in enumerate(kv4):
            seq_ids.extend([kp[0], kp[1], int(colon_id), vp[0], vp[1]])
            if p_i < 3:
                seq_ids.append(int(semi_id))
        seq_ids.append(13)
        seq_ids.extend(mid_ids)

        d_start = int(r_n.integers(0, max_v_start))
        dist_slice = np.asarray(val_tokens[d_start : d_start + eff_dist], dtype=np.int64).copy()
        dist_slice[dist_slice == 2] = 29892  # Scrub `<EOS>` -> true single-document 4,200-token stream!
        seq_ids.extend(int(x) for x in dist_slice)
        seq_ids.append(13)
        seq_ids.extend(qry_ids)

        qi = int(r_n.integers(0, 4))
        kp_q, vp_q = kv4[qi]
        seq_ids.extend([kp_q[0], kp_q[1], int(colon_id)])
        pos0 = len(seq_ids) - 1
        seq_ids.append(vp_q[0])
        pos1 = len(seq_ids) - 1
        seq_ids.append(vp_q[1])
        trials.append({"ids": seq_ids, "target_groups": [[(pos0, vp_q[0]), (pos1, vp_q[1])]]})

    return trials, eff_dist


def build_extrapolation_sequences(
    val_tokens: np.ndarray | np.memmap,
    seq_len: int = 6144,
    num_seqs: int = 16,
) -> np.ndarray:
    n_val = len(val_tokens)
    span = seq_len + 1
    if n_val < span:
        raise ValueError(f"val_tokens ({n_val}) shorter than extrap span ({span})")
    stride = max(1, (n_val - span) // max(1, num_seqs))
    seqs = np.stack([np.asarray(val_tokens[i * stride : i * stride + span], dtype=np.int64) for i in range(num_seqs)])
    return seqs


def build_generation_prompts(
    val_tokens: np.ndarray | np.memmap,
    num_prompts: int = 32,
    prompt_len: int = 64,
    eos_id: int = 2,
) -> np.ndarray:
    arr = np.asarray(val_tokens[: min(len(val_tokens), 500_000)], dtype=np.int64)
    eos_positions = np.flatnonzero(arr == eos_id)
    clean_prompts: list[np.ndarray] = []
    for p in eos_positions:
        start = int(p) + 1
        end = start + prompt_len
        if end < len(arr):
            cand = arr[start:end]
            if not (cand == eos_id).any():
                clean_prompts.append(cand)
                if len(clean_prompts) >= num_prompts * 4:
                    break

    if len(clean_prompts) >= num_prompts:
        step = max(1, len(clean_prompts) // num_prompts)
        selected = [clean_prompts[i * step] for i in range(num_prompts)]
        return np.stack(selected)

    rng = np.random.default_rng(20260906)
    starts = rng.integers(0, max(1, len(val_tokens) - prompt_len - 1), size=num_prompts)
    fallback = np.stack([np.asarray(val_tokens[int(s) : int(s) + prompt_len], dtype=np.int64) for s in starts])
    fallback[fallback == eos_id] = 29892
    return fallback


# ---------------------------------------------------------------------------
# Per-Model Evaluators for Axes 1 through 6
# ---------------------------------------------------------------------------

def _clamp_vocab(t: torch.Tensor, vocab_size: int) -> torch.Tensor:
    if vocab_size >= 32_000:
        return t
    return torch.remainder(t, vocab_size)


@torch.no_grad()
def _compute_fresh_window_losses_only(
    model: DiffLoopLM,
    fresh_windows: np.ndarray,
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
    batch_size: int = 4,
) -> np.ndarray:
    vocab_size = model.config.vocab_size
    num_win = fresh_windows.shape[0]
    win_losses = np.empty(num_win, dtype=np.float64)
    for start in range(0, num_win, batch_size):
        end = min(num_win, start + batch_size)
        batch_t = _clamp_vocab(torch.from_numpy(fresh_windows[start:end]).to(device=device), vocab_size)
        inp = batch_t[:, :-1]
        tgt = batch_t[:, 1:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(inp, active_loops=active_loops)
        tok_ce = F.cross_entropy(
            logits.float().reshape(-1, vocab_size),
            tgt.reshape(-1),
            reduction="none",
        ).view_as(tgt)
        win_losses[start:end] = tok_ce.mean(dim=-1).cpu().numpy()
    return win_losses


@torch.no_grad()
def eval_axis1a_and_axis4(
    model: DiffLoopLM,
    fresh_windows: np.ndarray,
    tier_of_tok: np.ndarray,
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
    batch_size: int = 4,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    vocab_size = model.config.vocab_size
    eos_id = int(getattr(model.config, "eos_token_id", 2))
    num_win = fresh_windows.shape[0]
    win_losses = np.empty(num_win, dtype=np.float64)

    doc0_sum, doc0_cnt = 0.0, 0
    pe_sum, pe_cnt = 0.0, 0

    tier_nll_sum = np.zeros(4, dtype=np.float64)
    tier_tok_cnt = np.zeros(4, dtype=np.int64)
    tier_top1_hits = np.zeros(4, dtype=np.int64)
    tier_map_dev = torch.from_numpy(tier_of_tok[:vocab_size]).to(device=device)

    for start in range(0, num_win, batch_size):
        end = min(num_win, start + batch_size)
        batch_np = fresh_windows[start:end]
        batch_t = _clamp_vocab(torch.from_numpy(batch_np).to(device=device), vocab_size)
        inp = batch_t[:, :-1]
        tgt = batch_t[:, 1:]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(inp, active_loops=active_loops)

        logits_f = logits.float()
        tok_ce = F.cross_entropy(
            logits_f.reshape(-1, vocab_size),
            tgt.reshape(-1),
            reduction="none",
        ).view_as(tgt)
        preds = logits.argmax(dim=-1)
        hits = (preds == tgt)

        win_losses[start:end] = tok_ce.mean(dim=-1).cpu().numpy()

        doc_idx = torch.cumsum((inp == (eos_id % vocab_size)).to(torch.int32), dim=-1)
        m_d0 = doc_idx == 0
        m_pe = doc_idx >= 1
        c0 = int(m_d0.sum().item())
        cp = int(m_pe.sum().item())
        if c0 > 0:
            doc0_sum += float(tok_ce[m_d0].sum().item())
            doc0_cnt += c0
        if cp > 0:
            pe_sum += float(tok_ce[m_pe].sum().item())
            pe_cnt += cp

        tgt_tiers = tier_map_dev[tgt]
        for t_idx in range(4):
            tm = tgt_tiers == t_idx
            tc = int(tm.sum().item())
            if tc > 0:
                tier_nll_sum[t_idx] += float(tok_ce[tm].sum().item())
                tier_tok_cnt[t_idx] += tc
                tier_top1_hits[t_idx] += int(hits[tm].sum().item())

    mean_loss = float(win_losses.mean())
    axis1a = {
        "fresh_loss": mean_loss,
        "fresh_ppl": float(math.exp(min(20.0, mean_loss))),
        "fresh_doc0_loss": float(doc0_sum / doc0_cnt) if doc0_cnt > 0 else mean_loss,
        "fresh_post_eos_loss": float(pe_sum / pe_cnt) if pe_cnt > 0 else mean_loss,
        "fresh_ci95": bootstrap_ci(win_losses),
    }

    tier_labels = [
        "tier1_rank_1_100_stopwords",
        "tier2_rank_101_1000_syntax",
        "tier3_rank_1001_8000_content",
        "tier4_rank_8001_32000_rare",
    ]
    axis4: dict[str, Any] = {}
    for t_idx, lbl in enumerate(tier_labels):
        cnt = int(tier_tok_cnt[t_idx])
        axis4[lbl] = {
            "nll": float(tier_nll_sum[t_idx] / max(1, cnt)),
            "top1_acc": float(tier_top1_hits[t_idx] / max(1, cnt)),
            "tokens": cnt,
        }
    return axis1a, win_losses, axis4


@torch.no_grad()
def eval_axis1b_ood(
    model: DiffLoopLM,
    ood_corpora: dict[str, dict[str, Any]],
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
    batch_size: int = 4,
) -> dict[str, dict[str, Any]]:
    vocab_size = model.config.vocab_size
    out: dict[str, dict[str, Any]] = {}

    for domain_name, pack in ood_corpora.items():
        inps_np: np.ndarray = pack["inps"]
        tgts_np: np.ndarray = pack["tgts"]
        ans_mask_np: np.ndarray | None = pack.get("answer_mask")
        prob_ids_np: np.ndarray | None = pack.get("problem_ids")

        num_win = inps_np.shape[0]
        total_nll = 0.0
        ans_nll_sum = 0.0
        ans_tok_cnt = 0
        ans_tok_hits = 0
        prob_all_correct: dict[int, bool] = {}

        for start in range(0, num_win, batch_size):
            end = min(num_win, start + batch_size)
            inp = _clamp_vocab(torch.from_numpy(inps_np[start:end]).to(device=device), vocab_size)
            tgt = _clamp_vocab(torch.from_numpy(tgts_np[start:end]).to(device=device), vocab_size)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(inp, active_loops=active_loops)

            tok_ce = F.cross_entropy(
                logits.float().reshape(-1, vocab_size),
                tgt.reshape(-1),
                reduction="none",
            ).view_as(tgt)
            total_nll += float(tok_ce.sum().item())

            if ans_mask_np is not None and prob_ids_np is not None:
                am_slice = ans_mask_np[start:end]
                if am_slice.any():
                    preds = logits.argmax(dim=-1).cpu().numpy()
                    tgt_cpu = tgt.cpu().numpy()
                    ce_cpu = tok_ce.cpu().numpy()
                    pid_slice = prob_ids_np[start:end]

                    ans_nll_sum += float(ce_cpu[am_slice].sum())
                    ans_tok_cnt += int(am_slice.sum())
                    corr_arr = preds == tgt_cpu
                    ans_tok_hits += int(corr_arr[am_slice].sum())

                    ys, xs = np.nonzero(am_slice)
                    for y_i, x_i in zip(ys, xs):
                        pid = int(pid_slice[y_i, x_i])
                        if pid > 0:
                            prob_all_correct[pid] = prob_all_correct.get(pid, True) and bool(corr_arr[y_i, x_i])

        scored_toks = int(pack["scored_tokens"])
        utf8_bytes = int(pack["scored_utf8_bytes"])
        mean_nll = total_nll / max(1, scored_toks)
        bpb = (total_nll / math.log(2.0)) / max(1, utf8_bytes)

        rec: dict[str, Any] = {
            "nll": round(mean_nll, 5),
            "ppl": round(float(math.exp(min(20.0, mean_nll))), 2),
            "bpb": round(float(bpb), 5),
            "scored_tokens": scored_toks,
            "scored_utf8_bytes": utf8_bytes,
        }
        if ans_mask_np is not None:
            rec["answer_token_nll"] = round(ans_nll_sum / max(1, ans_tok_cnt), 5)
            rec["answer_token_top1_acc"] = round(ans_tok_hits / max(1, ans_tok_cnt), 5)
            rec["answer_exact_match_acc"] = round(
                sum(1 for ok in prob_all_correct.values() if ok) / max(1, len(prob_all_correct)),
                5,
            )
            rec["answer_tokens"] = ans_tok_cnt
            rec["answer_problems"] = len(prob_all_correct)
        out[domain_name] = rec
    return out


@torch.no_grad()
def _score_reasoning_trial_list(
    model: DiffLoopLM,
    trials: list[dict[str, Any]],
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
    batch_size: int = 8,
) -> dict[str, float]:
    vocab_size = model.config.vocab_size
    pad_id = 13 % vocab_size
    nll_sum = 0.0
    tok_cnt = 0
    tok_hits = 0
    group_hits = 0
    group_cnt = 0

    for start in range(0, len(trials), batch_size):
        chunk = trials[start : min(len(trials), start + batch_size)]
        max_len = max(len(item["ids"]) for item in chunk)
        buf = np.full((len(chunk), max_len), pad_id, dtype=np.int64)
        for i, item in enumerate(chunk):
            ids = item["ids"]
            buf[i, : len(ids)] = ids

        inp = _clamp_vocab(torch.from_numpy(buf).to(device=device), vocab_size)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(inp, active_loops=active_loops)

        for i, item in enumerate(chunk):
            for grp in item["target_groups"]:
                grp_ok = True
                for logit_pos, raw_tgt in grp:
                    tgt_id = int(raw_tgt) % vocab_size
                    row_logit = logits[i, int(logit_pos)].float()
                    loss_val = float(
                        F.cross_entropy(
                            row_logit.unsqueeze(0),
                            torch.tensor([tgt_id], device=device, dtype=torch.long),
                        ).item()
                    )
                    pred_id = int(row_logit.argmax().item())
                    hit = pred_id == tgt_id
                    nll_sum += loss_val
                    tok_cnt += 1
                    tok_hits += int(hit)
                    grp_ok = grp_ok and hit
                group_cnt += 1
                group_hits += int(grp_ok)

    return {
        "target_nll": round(nll_sum / max(1, tok_cnt), 5),
        "token_top1_acc": round(tok_hits / max(1, tok_cnt), 5),
        "exact_top1_acc": round(group_hits / max(1, group_cnt), 5),
    }


@torch.no_grad()
def eval_axis2_reasoning(
    model: DiffLoopLM,
    probes: dict[str, list[dict[str, Any]]],
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for p_name, trials in probes.items():
        bsz = 4 if "1024" in p_name else 8
        res[p_name] = _score_reasoning_trial_list(
            model, trials, device, amp_enabled, active_loops=active_loops, batch_size=bsz
        )

    # When evaluating a multi-loop checkpoint without an explicit @loops override, also probe R=1..num_loops
    # on 2-hop pointer chaining & state tracking to measure monotonic recurrent depth composition!
    if active_loops is None and model.config.num_loops >= 2:
        loop_scaling: dict[str, dict[str, dict[str, float]]] = {}
        for p_name in ("pointer_2hop_forward", "pointer_2hop_reverse", "state_tracking_mod5"):
            if p_name in probes:
                per_r: dict[str, dict[str, float]] = {}
                for r_k in range(1, model.config.num_loops + 1):
                    if r_k == model.config.num_loops:
                        per_r[f"{r_k}L"] = res[p_name]
                    else:
                        per_r[f"{r_k}L"] = _score_reasoning_trial_list(
                            model, probes[p_name], device, amp_enabled, active_loops=r_k, batch_size=8
                        )
                loop_scaling[p_name] = per_r
        res["per_loop_compositional_scaling"] = loop_scaling
    return res


@torch.no_grad()
def eval_axis3_length_extrapolation(
    model: DiffLoopLM,
    extrap_seqs: np.ndarray,
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
    needle_trials: list[dict[str, Any]] | None = None,
    needle_dist: int = 4200,
) -> dict[str, Any]:
    vocab_size = model.config.vocab_size
    seq_len = extrap_seqs.shape[1] - 1
    b1 = seq_len // 6
    b2 = seq_len // 3
    b3 = seq_len // 2
    b4 = (2 * seq_len) // 3
    buckets = [(0, b1), (b1, b2), (b2, b3), (b3, b4), (b4, seq_len)]

    out: dict[str, Any] = {}
    for stream_mode in ("natural_stream", "single_doc_scrubbed"):
        b_sums = {f"{a}_{b}": 0.0 for a, b in buckets}
        in_dist_rms_max = 0.0
        extrap_rms_max = 0.0
        has_nan_inf = False
        num_seqs = extrap_seqs.shape[0]

        for i in range(num_seqs):
            row = extrap_seqs[i].copy()
            if stream_mode == "single_doc_scrubbed":
                row[row == 2] = 29892
            t_row = _clamp_vocab(torch.from_numpy(row).unsqueeze(0).to(device=device), vocab_size)
            inp = t_row[:, :-1]
            tgt = t_row[:, 1:]

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = model(inp, active_loops=active_loops)

            if bool(torch.isnan(logits).any().item() or torch.isinf(logits).any().item()):
                has_nan_inf = True

            # Process CE & logit RMS in 1024-token chunks so `[1, 6144, 32000]` FP32 is never allocated at once
            tok_losses = torch.empty((seq_len,), device=device, dtype=torch.float32)
            tok_rms = torch.empty((seq_len,), device=device, dtype=torch.float32)
            for c0 in range(0, seq_len, 1024):
                c1 = min(seq_len, c0 + 1024)
                lg_c = logits[0, c0:c1].float()
                tok_losses[c0:c1] = F.cross_entropy(lg_c, tgt[0, c0:c1], reduction="none")
                tok_rms[c0:c1] = lg_c.pow(2).mean(dim=-1).sqrt()

            for a, b in buckets:
                if b > a:
                    b_sums[f"{a}_{b}"] += float(tok_losses[a:b].mean().item())
            if b2 > 0:
                in_dist_rms_max = max(in_dist_rms_max, float(tok_rms[:b2].max().item()))
            if seq_len > b4:
                extrap_rms_max = max(extrap_rms_max, float(tok_rms[b4:].max().item()))

        bucket_means = {k: round(v / max(1, num_seqs), 5) for k, v in b_sums.items()}
        in_key = f"{b1}_{b2}"
        far_key = f"{b4}_{seq_len}"
        out[stream_mode] = {
            "buckets": bucket_means,
            "extrap_delta_far_minus_indist": round(bucket_means[far_key] - bucket_means[in_key], 5),
            "in_dist_max_logit_rms": round(in_dist_rms_max, 4),
            "extrap_max_logit_rms": round(extrap_rms_max, 4),
            "logit_rms_ratio": round(extrap_rms_max / max(1e-6, in_dist_rms_max), 4),
            "has_nan_or_inf": has_nan_inf,
        }

    # 3b. Single-Document `<EOS>`-Free Long-Range Passkey/KV Needle Retrieval (`4,200` tokens)
    if needle_trials:
        needle_bsz = 1 if needle_dist >= 2048 else 4
        needle_res = _score_reasoning_trial_list(
            model, needle_trials, device, amp_enabled, active_loops=active_loops, batch_size=needle_bsz
        )
        needle_res["distance_tokens"] = int(needle_dist)
        out["needle_4200_single_doc"] = needle_res

    # 3c. `FoX -24` Block-Pruning Parity Audit on `<EOS>`-Scrubbed `4,096`-Token Windows (`-24.0` vs `-1e9`)
    parity_len = min(4096, seq_len)
    n_parity_seqs = min(4, extrap_seqs.shape[0])
    if model.config.use_fox and n_parity_seqs > 0 and parity_len >= 32:
        max_abs_diff = 0.0
        sum_nll_pruned = 0.0
        sum_nll_exact = 0.0
        for p_i in range(n_parity_seqs):
            row_p = extrap_seqs[p_i, : parity_len + 1].copy()
            row_p[row_p == 2] = 29892
            t_p = _clamp_vocab(torch.from_numpy(row_p).unsqueeze(0).to(device=device), vocab_size)
            inp_p, tgt_p = t_p[:, :-1], t_p[:, 1:]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                lg_pruned = model(inp_p, active_loops=active_loops)
                with fox_prune_threshold(-1.0e9):
                    lg_exact = model(inp_p, active_loops=active_loops)

            diff_i = float((lg_pruned.float() - lg_exact.float()).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff_i)
            nll_p = 0.0
            nll_e = 0.0
            for c0 in range(0, parity_len, 1024):
                c1 = min(parity_len, c0 + 1024)
                nll_p += float(F.cross_entropy(lg_pruned[0, c0:c1].float(), tgt_p[0, c0:c1], reduction="sum").item())
                nll_e += float(F.cross_entropy(lg_exact[0, c0:c1].float(), tgt_p[0, c0:c1], reduction="sum").item())
            sum_nll_pruned += nll_p / parity_len
            sum_nll_exact += nll_e / parity_len

        mean_p = sum_nll_pruned / n_parity_seqs
        mean_e = sum_nll_exact / n_parity_seqs
        out["fox_pruning_parity_4096"] = {
            "has_fox": True,
            "seq_len": parity_len,
            "num_seqs": n_parity_seqs,
            "max_abs_logit_diff": round(max_abs_diff, 6),
            "pruned_nll": round(mean_p, 6),
            "unpruned_nll": round(mean_e, 6),
            "abs_nll_delta": round(abs(mean_p - mean_e), 7),
        }
    else:
        out["fox_pruning_parity_4096"] = {
            "has_fox": False,
            "seq_len": parity_len,
            "num_seqs": 0,
            "max_abs_logit_diff": 0.0,
            "pruned_nll": None,
            "unpruned_nll": None,
            "abs_nll_delta": 0.0,
        }

    return out


@torch.no_grad()
def eval_axis5_rlmf_calibration_and_metacognition(
    model: DiffLoopLM,
    fresh_windows: np.ndarray,
    num_batches: int,
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
) -> dict[str, Any]:
    vocab_size = model.config.vocab_size
    eff_loops = model.config.num_loops if active_loops is None else active_loops
    total_wins = min(len(fresh_windows), num_batches * 2)
    actual_batches = max(1, total_wins // 2)

    all_conf: list[np.ndarray] = []
    all_correct: list[np.ndarray] = []
    all_multiclass_brier: list[np.ndarray] = []
    all_entropy: list[np.ndarray] = []
    all_margin_unc: list[np.ndarray] = []
    all_dola_kl: list[np.ndarray] = []
    all_loop_kl: list[np.ndarray] = []
    all_loop_jsd: list[np.ndarray] = []

    # Optional Dynamic Adaptive Loop Routing buffers for 3-loop checkpoints (`r9d`)
    do_adaptive_r3 = model.config.num_loops >= 3 and eff_loops == 3
    r1_nll_list: list[np.ndarray] = []
    r2_nll_list: list[np.ndarray] = []
    r3_nll_list: list[np.ndarray] = []
    r1_hit_list: list[np.ndarray] = []
    r2_hit_list: list[np.ndarray] = []
    r3_hit_list: list[np.ndarray] = []
    r2_ent_list: list[np.ndarray] = []
    r2_kl21_list: list[np.ndarray] = []

    captured_mid: dict[str, torch.Tensor] = {}

    def _mid_hook(_mod, _inp, out):
        h_out = out[0] if isinstance(out, tuple) else out
        captured_mid["h_mid"] = h_out.detach()

    hook_handle = model.middle[-1].register_forward_hook(_mid_hook) if len(model.middle) > 0 else None
    try:
        for b_i in range(actual_batches):
            w_pair = fresh_windows[2 * b_i : 2 * b_i + 2]
            t_pair = _clamp_vocab(torch.from_numpy(w_pair).to(device=device), vocab_size)
            inp = t_pair[:, :-1]
            tgt = t_pair[:, 1:]
            flat_tgt = tgt.reshape(-1)

            captured_mid.clear()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits_main = model(inp, active_loops=eff_loops)
                logits_mid = (
                    model.lm_head(model.final_norm(captured_mid["h_mid"]))
                    if "h_mid" in captured_mid
                    else None
                )
                logits_prev = (
                    model(inp, active_loops=eff_loops - 1)
                    if eff_loops >= 2
                    else None
                )
                logits_r1 = (
                    model(inp, active_loops=1)
                    if do_adaptive_r3
                    else None
                )

            lg_f = logits_main.float().reshape(-1, vocab_size)
            log_p = F.log_softmax(lg_f, dim=-1)
            p = torch.exp(log_p)

            top2 = torch.topk(p, k=min(2, vocab_size), dim=-1)
            p_max = top2.values[:, 0]
            p_second = top2.values[:, 1] if vocab_size > 1 else torch.zeros_like(p_max)
            pred = top2.indices[:, 0]
            corr = (pred == flat_tgt).to(torch.float32)

            p_true = p.gather(1, flat_tgt.unsqueeze(1)).squeeze(1)
            mc_brier = p.pow(2).sum(dim=-1) - 2.0 * p_true + 1.0
            ent = -(p * log_p).sum(dim=-1)

            all_conf.append(p_max.cpu().numpy())
            all_correct.append(corr.cpu().numpy())
            all_multiclass_brier.append(mc_brier.cpu().numpy())
            all_entropy.append(ent.cpu().numpy())
            all_margin_unc.append((1.0 - (p_max - p_second)).cpu().numpy())

            if logits_mid is not None:
                log_p_mid = F.log_softmax(logits_mid.float().reshape(-1, vocab_size), dim=-1)
                dola_kl = (p * (log_p - log_p_mid)).sum(dim=-1).clamp_min(0.0)
                all_dola_kl.append(dola_kl.cpu().numpy())

            if logits_prev is not None:
                lg_prev_f = logits_prev.float().reshape(-1, vocab_size)
                log_p_prev = F.log_softmax(lg_prev_f, dim=-1)
                p_prev = torch.exp(log_p_prev)
                l_kl = (p * (log_p - log_p_prev)).sum(dim=-1).clamp_min(0.0)

                m_prob = 0.5 * (p + p_prev)
                log_m = torch.log(m_prob.clamp_min(1e-20))
                jsd = 0.5 * ((p * (log_p - log_m)).sum(dim=-1) + (p_prev * (log_p_prev - log_m)).sum(dim=-1)).clamp_min(0.0)
                all_loop_kl.append(l_kl.cpu().numpy())
                all_loop_jsd.append(jsd.cpu().numpy())

                if do_adaptive_r3 and logits_r1 is not None:
                    lg_r1_f = logits_r1.float().reshape(-1, vocab_size)
                    log_p_r1 = F.log_softmax(lg_r1_f, dim=-1)
                    r3_nll_list.append((-p_true.clamp_min(1e-20).log()).cpu().numpy())
                    r2_nll_list.append(F.nll_loss(log_p_prev, flat_tgt, reduction="none").cpu().numpy())
                    r1_nll_list.append(F.nll_loss(log_p_r1, flat_tgt, reduction="none").cpu().numpy())
                    r3_hit_list.append(corr.cpu().numpy())
                    r2_hit_list.append((lg_prev_f.argmax(dim=-1) == flat_tgt).float().cpu().numpy())
                    r1_hit_list.append((lg_r1_f.argmax(dim=-1) == flat_tgt).float().cpu().numpy())

                    ent_p2 = -(p_prev * log_p_prev).sum(dim=-1)
                    kl_21 = (p_prev * (log_p_prev - log_p_r1)).sum(dim=-1).clamp_min(0.0)
                    r2_ent_list.append(ent_p2.cpu().numpy())
                    r2_kl21_list.append(kl_21.cpu().numpy())
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    confs = np.concatenate(all_conf)
    correct = np.concatenate(all_correct)
    is_wrong = 1.0 - correct
    entropies = np.concatenate(all_entropy)
    margin_unc = np.concatenate(all_margin_unc)
    mc_briers = np.concatenate(all_multiclass_brier)

    res: dict[str, Any] = {
        "evaluated_tokens": int(confs.shape[0]),
        "top1_acc": round(float(correct.mean()), 5),
        "ece_15bin": round(compute_ece_15bin(confs, correct, num_bins=15), 5),
        "top1_brier": round(float(np.mean((confs - correct) ** 2)), 5),
        "multiclass_brier": round(float(mc_briers.mean()), 5),
        "auroc_entropy": round(compute_auroc_numpy(entropies, is_wrong), 5),
        "auroc_1_minus_maxp": round(compute_auroc_numpy(1.0 - confs, is_wrong), 5),
        "auroc_margin": round(compute_auroc_numpy(margin_unc, is_wrong), 5),
    }

    if all_dola_kl:
        dola_kls = np.concatenate(all_dola_kl)
        combo_dola = _zscore(entropies) + 0.5 * _zscore(np.log(dola_kls + 1e-6))
        res["auroc_dola_kl"] = round(compute_auroc_numpy(dola_kls, is_wrong), 5)
        res["auroc_entropy_plus_dola_kl"] = round(compute_auroc_numpy(combo_dola, is_wrong), 5)
    else:
        res["auroc_dola_kl"] = None
        res["auroc_entropy_plus_dola_kl"] = None

    if all_loop_kl:
        loop_kls = np.concatenate(all_loop_kl)
        loop_jsds = np.concatenate(all_loop_jsd)
        combo_loop = _zscore(entropies) + 0.5 * _zscore(np.log(loop_kls + 1e-6))
        res["auroc_loop_kl"] = round(compute_auroc_numpy(loop_kls, is_wrong), 5)
        res["auroc_loop_jsd"] = round(compute_auroc_numpy(loop_jsds, is_wrong), 5)
        res["auroc_entropy_plus_loop_kl"] = round(compute_auroc_numpy(combo_loop, is_wrong), 5)
    else:
        res["auroc_loop_kl"] = None
        res["auroc_loop_jsd"] = None
        res["auroc_entropy_plus_loop_kl"] = None

    if do_adaptive_r3 and r2_nll_list:
        nll1 = np.concatenate(r1_nll_list)
        nll2 = np.concatenate(r2_nll_list)
        nll3 = np.concatenate(r3_nll_list)
        hit1 = np.concatenate(r1_hit_list)
        hit2 = np.concatenate(r2_hit_list)
        hit3 = np.concatenate(r3_hit_list)
        ent2 = np.concatenate(r2_ent_list)
        kl21 = np.concatenate(r2_kl21_list)
        combo2 = _zscore(ent2) + 0.5 * _zscore(np.log(kl21 + 1e-6))

        rng_ad = np.random.default_rng(20260905)
        rand_scores = rng_ad.uniform(0.0, 1.0, size=nll2.shape[0])

        full_gain = float(nll2.mean() - nll3.mean())
        routing_policies: dict[str, Any] = {
            "fixed_1.00_loops": {"loss": round(float(nll1.mean()), 5), "top1_acc": round(float(hit1.mean()), 5)},
            "fixed_2.00_loops": {"loss": round(float(nll2.mean()), 5), "top1_acc": round(float(hit2.mean()), 5)},
            "fixed_3.00_loops": {"loss": round(float(nll3.mean()), 5), "top1_acc": round(float(hit3.mean()), 5)},
        }
        for frac, tag in [(0.25, "escalate_25pct_2.25loops"), (0.50, "escalate_50pct_2.50loops")]:
            k_esc = max(1, int(round(frac * nll2.shape[0])))
            sub: dict[str, Any] = {}
            for pol_name, sc in [
                ("by_entropy_p2", ent2),
                ("by_kl_p2_p1", kl21),
                ("by_entropy_plus_kl", combo2),
                ("random_control", rand_scores),
            ]:
                esc_idx = np.argpartition(sc, -k_esc)[-k_esc:]
                mask_e = np.zeros(nll2.shape[0], dtype=bool)
                mask_e[esc_idx] = True
                mix_nll = float(np.where(mask_e, nll3, nll2).mean())
                mix_acc = float(np.where(mask_e, hit3, hit2).mean())
                gain_captured = ((float(nll2.mean()) - mix_nll) / full_gain) if abs(full_gain) > 1e-7 else 0.0
                sub[pol_name] = {
                    "loss": round(mix_nll, 5),
                    "top1_acc": round(mix_acc, 5),
                    "r2_to_r3_gain_captured_frac": round(float(gain_captured), 4),
                }
            routing_policies[tag] = sub
        res["dynamic_adaptive_loop_routing"] = routing_policies

    return res


# ---------------------------------------------------------------------------
# Axis 6: Free-Running Generation Health
# ---------------------------------------------------------------------------

def _can_use_incremental_decode(cfg: DiffLoopConfig) -> tuple[bool, bool]:
    can_inc = (
        (not cfg.is_sublayer_delta_residual)
        and (cfg.residual_mode != "rd_cum_diff_mhar")
        and (not cfg.use_engram)
        and (not cfg.use_canon_conv)
        and (not cfg.use_ssmax)
        and (cfg.loop_mixer_mode == "full_attn")
        and (cfg.attn_mode in {"gqa", "asym_diff", "sym_diff_v2"})
        and (not (cfg.kv_mode == "tala_mla" and cfg.tala_base_dim > 256))
    )
    can_graph = can_inc and (cfg.middle_ffn_mode == "dense")
    return can_inc, can_graph


def _sample_nucleus_step(
    logits_2d: torch.Tensor,
    temperature: float,
    top_p: float,
    cpu_gen: torch.Generator,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits_2d.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits_2d.float() / temperature, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = (cum_probs - sorted_probs) >= top_p
    remove_mask[:, 0] = False
    filtered = sorted_probs.masked_fill(remove_mask, 0.0)
    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    rank = torch.multinomial(filtered.cpu(), num_samples=1, generator=cpu_gen).to(device=logits_2d.device)
    return torch.gather(sorted_idx, dim=-1, index=rank)


def _compute_continuation_ngram_metrics(continuations: np.ndarray) -> dict[str, float]:
    # continuations: (B, L_gen) int64
    rep4_rates: list[float] = []
    dist2_rates: list[float] = []
    dist3_rates: list[float] = []

    for row in continuations:
        toks = [int(x) for x in row]
        # Truncate after first <EOS> (2) if at least 12 tokens were generated before <EOS>
        if 2 in toks:
            first_eos = toks.index(2)
            if first_eos >= 12:
                toks = toks[:first_eos]
        n = len(toks)
        if n >= 4:
            ng4 = [tuple(toks[i : i + 4]) for i in range(n - 3)]
            rep4_rates.append(1.0 - (len(set(ng4)) / float(len(ng4))))
        else:
            rep4_rates.append(0.0)

        if n >= 2:
            ng2 = [tuple(toks[i : i + 2]) for i in range(n - 1)]
            dist2_rates.append(len(set(ng2)) / float(len(ng2)))
        else:
            dist2_rates.append(1.0)

        if n >= 3:
            ng3 = [tuple(toks[i : i + 3]) for i in range(n - 2)]
            dist3_rates.append(len(set(ng3)) / float(len(ng3)))
        else:
            dist3_rates.append(1.0)

    return {
        "rep4_rate": round(float(np.mean(rep4_rates)), 5),
        "distinct_2": round(float(np.mean(dist2_rates)), 5),
        "distinct_3": round(float(np.mean(dist3_rates)), 5),
    }


@torch.no_grad()
def eval_warmed_decode_benchmark(
    model: DiffLoopLM,
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
    prompt_len: int = 64,
    warmup_steps: int = 32,
    timed_steps: int = 64,
) -> dict[str, Any]:
    """
    Fable-Repaired Warmed-Up Autoregressive Decode Timer:
      - Runs full prefill + `8` warmup `decode_step` calls (capturing CUDA Graph + warm replays)
        + `torch.cuda.synchronize()` BEFORE `t0 = time.perf_counter()`.
      - Measures BOTH `B=1` single-stream latency (`ms/tok`, `tok/s`) AND `B=32` throughput (`tok/s`),
        plus exact per-token KV & FoX cache bytes!
    """
    can_inc, can_graph = _can_use_incremental_decode(model.config)
    is_cuda = device.startswith("cuda")
    use_bf16 = amp_enabled and is_cuda
    dec_dtype = torch.bfloat16 if use_bf16 else torch.float32
    orig_dtype = next(model.parameters()).dtype
    v_sz = model.config.vocab_size
    eff_warmup = warmup_steps if is_cuda else min(2, warmup_steps)
    eff_timed = timed_steps if is_cuda else min(4, timed_steps)
    max_seq = prompt_len + eff_warmup + eff_timed + 8

    if not can_inc:
        return {
            "supported": False,
            "b1_latency_ms_per_tok": None,
            "b1_toks_per_sec": None,
            "b32_toks_per_sec": None,
            "kv_bytes_per_token": None,
            "total_bytes_per_token": None,
        }

    metrics: dict[str, Any] = {"supported": True}
    batch_list = (1, 32) if is_cuda else (1, 2)
    try:
        if dec_dtype != orig_dtype:
            model.to(dtype=dec_dtype)
        for bsz in batch_list:
            if is_cuda:
                torch.cuda.empty_cache()
            sess = IncrementalDecodeSession(
                model,
                batch_size=bsz,
                max_seq_len=max_seq,
                active_loops=active_loops,
                dtype=dec_dtype,
                device=device,
                use_cuda_graph=(can_graph and is_cuda and dec_dtype == torch.bfloat16),
            )
            if bsz == 1:
                cb = sess.cache_bytes()
                metrics["kv_bytes_per_token"] = int(cb["kv_bytes_per_token"])
                metrics["total_bytes_per_token"] = int(cb["total_bytes_per_token"])

            p_ids = torch.randint(3, max(4, v_sz), (bsz, prompt_len), device=device, dtype=torch.long)
            pre_lg = sess.prefill(p_ids)
            nxt = pre_lg[:, -1:, :].argmax(dim=-1)
            for _ in range(eff_warmup):
                nxt = sess.decode_step(nxt)[:, -1:, :].argmax(dim=-1)

            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(eff_timed):
                nxt = sess.decode_step(nxt)[:, -1:, :].argmax(dim=-1)
            if is_cuda:
                torch.cuda.synchronize()
            dt = max(1e-6, time.perf_counter() - t0)
            ms_per_step = (dt * 1000.0) / float(eff_timed)
            tps = (bsz * eff_timed) / dt
            if bsz == 1:
                metrics["b1_latency_ms_per_tok"] = round(ms_per_step, 3)
                metrics["b1_toks_per_sec"] = round(tps, 1)
            else:
                metrics["b32_toks_per_sec"] = round(tps, 1)
                metrics["b32_batch_size"] = bsz
            del sess
    finally:
        if next(model.parameters()).dtype != orig_dtype:
            model.to(dtype=orig_dtype)
    return metrics


@torch.no_grad()
def eval_axis6_generation_health(
    model: DiffLoopLM,
    prompts_np: np.ndarray,
    new_tokens: int,
    tok,
    device: str,
    amp_enabled: bool,
    active_loops: int | None = None,
) -> dict[str, Any]:
    vocab_size = model.config.vocab_size
    total_prompts, prompt_len = prompts_np.shape
    max_seq_len = prompt_len + new_tokens + 4
    prompts_all_t = _clamp_vocab(torch.from_numpy(prompts_np).to(device=device), vocab_size)
    chunk_bsz = min(total_prompts, 32)

    can_inc, can_graph = _can_use_incremental_decode(model.config)
    use_bf16_session = amp_enabled and device.startswith("cuda")
    dec_dtype = torch.bfloat16 if use_bf16_session else torch.float32
    orig_param_dtype = next(model.parameters()).dtype

    def _generate_all(temperature: float, top_p: float) -> tuple[np.ndarray, float, str]:
        cpu_gen = torch.Generator(device="cpu").manual_seed(20260906)
        all_rows: list[np.ndarray] = []
        tot_dt = 0.0
        mode_tag = "full_forward_exact"

        for s_idx in range(0, total_prompts, chunk_bsz):
            prompts_t = prompts_all_t[s_idx : min(total_prompts, s_idx + chunk_bsz)]
            bsz = int(prompts_t.shape[0])
            if can_inc:
                if dec_dtype != next(model.parameters()).dtype:
                    model.to(dtype=dec_dtype)
                mode_tag = (
                    "incremental_cuda_graph"
                    if (can_graph and device.startswith("cuda") and dec_dtype == torch.bfloat16)
                    else "incremental_eager"
                )
                sess = IncrementalDecodeSession(
                    model,
                    batch_size=bsz,
                    max_seq_len=max_seq_len,
                    active_loops=active_loops,
                    dtype=dec_dtype,
                    device=device,
                    use_cuda_graph=(mode_tag == "incremental_cuda_graph"),
                )
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pre_logits = sess.prefill(prompts_t)
                next_tok = _sample_nucleus_step(pre_logits[:, -1, :], temperature, top_p, cpu_gen)
                gen_cols = [next_tok]
                for _ in range(new_tokens - 1):
                    step_logits = sess.decode_step(next_tok)
                    next_tok = _sample_nucleus_step(step_logits[:, -1, :], temperature, top_p, cpu_gen)
                    gen_cols.append(next_tok)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                tot_dt += max(1e-6, time.perf_counter() - t0)
                all_rows.append(torch.cat(gen_cols, dim=1).cpu().numpy())
                del sess
            else:
                if orig_param_dtype != next(model.parameters()).dtype:
                    model.to(dtype=orig_param_dtype)
                cur = prompts_t.clone()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(new_tokens):
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        lg = model(cur, active_loops=active_loops)[:, -1, :]
                    nxt = _sample_nucleus_step(lg, temperature, top_p, cpu_gen)
                    cur = torch.cat([cur, nxt], dim=1)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                tot_dt += max(1e-6, time.perf_counter() - t0)
                all_rows.append(cur[:, prompt_len:].cpu().numpy())

        return np.concatenate(all_rows, axis=0), (total_prompts * new_tokens) / max(1e-6, tot_dt), mode_tag

    try:
        greedy_cont, greedy_tps, dec_mode = _generate_all(temperature=0.0, top_p=1.0)
        nucleus_cont, _, _ = _generate_all(temperature=0.8, top_p=0.95)
        warm_bench = eval_warmed_decode_benchmark(
            model,
            device=device,
            amp_enabled=amp_enabled,
            active_loops=active_loops,
            prompt_len=min(64, prompt_len),
        )
    finally:
        if next(model.parameters()).dtype != orig_param_dtype:
            model.to(dtype=orig_param_dtype)

    g_stats = _compute_continuation_ngram_metrics(greedy_cont)
    n_stats = _compute_continuation_ngram_metrics(nucleus_cont)

    samples: list[dict[str, str]] = []
    if vocab_size >= 32_000:
        for s_idx in range(min(2, total_prompts)):
            p_txt = tok.decode([int(x) for x in prompts_np[s_idx] if int(x) != 2])
            g_ids = [int(x) for x in greedy_cont[s_idx]]
            if 2 in g_ids and g_ids.index(2) >= 8:
                g_ids = g_ids[: g_ids.index(2)]
            n_ids = [int(x) for x in nucleus_cont[s_idx]]
            if 2 in n_ids and n_ids.index(2) >= 8:
                n_ids = n_ids[: n_ids.index(2)]
            samples.append(
                {
                    "prompt": " ".join(p_txt.split())[:220],
                    "greedy": " ".join(tok.decode(g_ids).split())[:300],
                    "nucleus": " ".join(tok.decode(n_ids).split())[:300],
                }
            )
    else:
        for s_idx in range(min(2, total_prompts)):
            samples.append(
                {
                    "prompt": f"synthetic_ids={prompts_np[s_idx, :8].tolist()}...",
                    "greedy": f"gen_ids={greedy_cont[s_idx, :12].tolist()}...",
                    "nucleus": f"gen_ids={nucleus_cont[s_idx, :12].tolist()}...",
                }
            )

    return {
        "decode_engine": dec_mode,
        "num_prompts": int(total_prompts),
        "greedy_decode_toks_per_sec": round(float(greedy_tps), 1),
        "warmed_decode": warm_bench,
        "greedy_rep4_rate": g_stats["rep4_rate"],
        "greedy_distinct_2": g_stats["distinct_2"],
        "greedy_distinct_3": g_stats["distinct_3"],
        "nucleus_rep4_rate": n_stats["rep4_rate"],
        "nucleus_distinct_2": n_stats["distinct_2"],
        "nucleus_distinct_3": n_stats["distinct_3"],
        "samples": samples,
    }


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------

def render_markdown_report(payload: dict[str, Any]) -> str:
    models: list[dict[str, Any]] = payload["models"]
    meta = payload["dataset_metadata"]
    mqar_keys = [k for k in models[0]["axis2_reasoning"] if k.startswith("mqar_")]

    lines = [
        "# 6-Axis Holistic Architectural & RLMF Audit Report (`DiffLoopLM`)",
        "",
        f"- **Tokenizer**: `{meta['tokenizer']}` (`vocab_size=32000`, verified English round-trip)",
        f"- **Disjoint Fresh Holdout**: `{meta['fresh_holdout']['selected_fresh_windows']} x {meta['context_length']} = {meta['fresh_holdout']['fresh_scored_tokens']:,}` tokens (`0` overlap with `seed=20260629` selection set)",
        "",
        "## Axis 1: Goodhart Selection-Bias Audit & Out-of-Domain (`OOD`) Generalization",
        "",
        "| Model | Active Params | Fwd FLOPs | Fresh Holdout Loss | Fresh Post-`<EOS>` | Delta vs Ref (95% CI) | Python Code NLL (`BPB`) | Symbolic Math NLL (`Ans Acc`) | JSON/Table NLL (`BPB`) |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for m in models:
        a1 = m["axis1a_fresh_holdout"]
        ood = m["axis1b_ood"]
        act_m = m["parameters"]["active_unique_params"] / 1e6
        fl_m = m["flops"]["forward_flops_per_token_total"] / 1e6
        d_ref = a1.get("delta_vs_first_ref")
        ci_str = (
            f"`{d_ref['mean']:+.5f}` `[{d_ref['ci95_low']:+.5f}, {d_ref['ci95_high']:+.5f}]`"
            if d_ref is not None
            else "`ref (0.00000)`"
        )
        py_r = ood["ood_python_code"]
        ma_r = ood["ood_symbolic_math"]
        js_r = ood["ood_structured_json"]
        ma_acc_val = ma_r.get("answer_exact_match_acc", ma_r["answer_token_top1_acc"])
        lines.append(
            f"| **`{m['name']}`** | {act_m:.2f}M | {fl_m:.1f}M | **{a1['fresh_loss']:.5f}** | {a1['fresh_post_eos_loss']:.5f} | "
            f"{ci_str} | {py_r['nll']:.4f} (`{py_r['bpb']:.3f}`) | "
            f"{ma_r['nll']:.4f} (**{100.0 * ma_acc_val:.1f}%** exact) | "
            f"{js_r['nll']:.4f} (`{js_r['bpb']:.3f}`) |"
        )

    k_mq_s = mqar_keys[0] if len(mqar_keys) >= 1 else "mqar_d256"
    k_mq_l = mqar_keys[1] if len(mqar_keys) >= 2 else k_mq_s
    lines.extend([
        "",
        "## Axis 2: In-Context Algorithmic & Compositional Reasoning Probes (Target NLL / Exact Top-1 Acc)",
        "",
        f"| Model | `{k_mq_s}` (NLL / Exact) | `{k_mq_l}` (NLL / Exact) | 2-Hop Forward (NLL / Acc) | 2-Hop Reverse (NLL / Acc) | Mod-5 State Track (NLL / Acc) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for m in models:
        a2 = m["axis2_reasoning"]
        ms = a2[k_mq_s]
        ml = a2[k_mq_l]
        pf = a2["pointer_2hop_forward"]
        pr = a2["pointer_2hop_reverse"]
        st = a2["state_tracking_mod5"]
        lines.append(
            f"| **`{m['name']}`** | {ms['target_nll']:.3f} / **{100.0 * ms['exact_top1_acc']:.1f}%** | "
            f"{ml['target_nll']:.3f} / **{100.0 * ml['exact_top1_acc']:.1f}%** | "
            f"{pf['target_nll']:.3f} / **{100.0 * pf['exact_top1_acc']:.1f}%** | "
            f"{pr['target_nll']:.3f} / **{100.0 * pr['exact_top1_acc']:.1f}%** | "
            f"{st['target_nll']:.3f} / **{100.0 * st['exact_top1_acc']:.1f}%** |"
        )

    # Sub-table for per-loop compositional scaling if any model recorded it
    scaling_models = [m for m in models if "per_loop_compositional_scaling" in m["axis2_reasoning"]]
    if scaling_models:
        lines.extend([
            "",
            "### Axis 2b: Per-Loop Compositional Depth Scaling (`1L -> 2L [-> 3L]`)",
            "",
            "| Model | 2-Hop Forward (`1L -> ...`) | 2-Hop Reverse (`1L -> ...`) | Mod-5 State (`1L -> ...`) |",
            "|---|---|---|---|",
        ])
        for m in scaling_models:
            sc = m["axis2_reasoning"]["per_loop_compositional_scaling"]
            row_parts = []
            for p_key in ("pointer_2hop_forward", "pointer_2hop_reverse", "state_tracking_mod5"):
                p_map = sc.get(p_key, {})
                s_txt = " -> ".join(
                    f"{rk}:{100.0 * rv['exact_top1_acc']:.1f}%({rv['target_nll']:.2f})"
                    for rk, rv in p_map.items()
                )
                row_parts.append(s_txt)
            lines.append(f"| `{m['name']}` | {row_parts[0]} | {row_parts[1]} | {row_parts[2]} |")

    # Axis 3
    first_b = list(models[0]["axis3_length_extrapolation"]["single_doc_scrubbed"]["buckets"].keys())
    has_v2_a3 = "needle_4200_single_doc" in models[0]["axis3_length_extrapolation"]
    lines.extend([
        "",
        "## Axis 3: Zero-Shot Length Extrapolation (`T_eval = 6144`), `<EOS>`-Free `4,200`-Tok Needle & `FoX -24` Pruning Parity",
        "",
        f"| Model | Scrubbed `{first_b[0]}` | Scrubbed `{first_b[1]}` | Scrubbed `{first_b[2]}` | Scrubbed `{first_b[3]}` | Scrubbed `{first_b[4]}` | Natural `{first_b[4]}` | Logit RMS Ratio | NaN/Inf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for m in models:
        sc_d = m["axis3_length_extrapolation"]["single_doc_scrubbed"]
        na_d = m["axis3_length_extrapolation"]["natural_stream"]
        sb = sc_d["buckets"]
        nb = na_d["buckets"]
        lines.append(
            f"| **`{m['name']}`** | {sb[first_b[0]]:.4f} | {sb[first_b[1]]:.4f} | {sb[first_b[2]]:.4f} | "
            f"{sb[first_b[3]]:.4f} | **{sb[first_b[4]]:.4f}** | {nb[first_b[4]]:.4f} | "
            f"`{sc_d['logit_rms_ratio']:.3f}x` | `{'YES' if sc_d['has_nan_or_inf'] else 'None'}` |"
        )

    if has_v2_a3:
        lines.extend([
            "",
            "### Axis 3b: `<EOS>`-Scrubbed `4,200`-Token Passkey Needle Retrieval & `FoX -24` vs Unpruned (`-1e9`) Parity (`T=4096`)",
            "",
            "| Model | `4,200`-Tok Needle NLL | `4,200`-Tok Needle Tok Acc | `4,200`-Tok Needle Exact Acc | `FoX -24` Max `|ΔLogit|` (`T=4096`) | `FoX -24` `|ΔNLL|` (`T=4096`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for m in models:
            a3 = m["axis3_length_extrapolation"]
            nd = a3.get("needle_4200_single_doc", {})
            fp = a3.get("fox_pruning_parity_4096", {})
            fp_lg = f"`{fp['max_abs_logit_diff']:.5f}`" if fp.get("has_fox") else "—"
            fp_nll = f"`{fp['abs_nll_delta']:.7f}`" if fp.get("has_fox") else "—"
            lines.append(
                f"| **`{m['name']}`** | {nd.get('target_nll', 0.0):.4f} | {100.0 * nd.get('token_top1_acc', 0.0):.1f}% | "
                f"**{100.0 * nd.get('exact_top1_acc', 0.0):.1f}%** | {fp_lg} | {fp_nll} |"
            )

    # Axis 4
    lines.extend([
        "",
        "## Axis 4: Token-Frequency Stratified Unseen Holdout NLL (Unigram Ranks from 98M Train Pool)",
        "",
        "| Model | Tier 1 (`Rank 1..100` Stopwords) | Tier 2 (`Rank 101..1k` Syntax) | Tier 3 (`Rank 1k..8k` Content) | Tier 4 (`Rank 8k..32k` Rare Entities) |",
        "|---|---:|---:|---:|---:|",
    ])
    for m in models:
        a4 = m["axis4_frequency_anatomy"]
        t1 = a4["tier1_rank_1_100_stopwords"]
        t2 = a4["tier2_rank_101_1000_syntax"]
        t3 = a4["tier3_rank_1001_8000_content"]
        t4 = a4["tier4_rank_8001_32000_rare"]
        lines.append(
            f"| **`{m['name']}`** | {t1['nll']:.4f} (`{100.0 * t1['top1_acc']:.1f}%`) | "
            f"{t2['nll']:.4f} (`{100.0 * t2['top1_acc']:.1f}%`) | "
            f"{t3['nll']:.4f} (`{100.0 * t3['top1_acc']:.1f}%`) | "
            f"**{t4['nll']:.4f}** (`{100.0 * t4['top1_acc']:.1f}%`) |"
        )

    # Axis 5
    lines.extend([
        "",
        "## Axis 5: RLMF Calibration (`ECE`, `Brier`) & Metacognitive Error-Prediction `AUROC`",
        "",
        "| Model | Top-1 Acc | 15-Bin ECE | Top-1 Brier | `AUROC` Entropy | `AUROC` `1-maxP` | `AUROC` DoLa-KL | `AUROC` Loop-KL | `AUROC` `H + Loop-KL` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for m in models:
        a5 = m["axis5_rlmf_calibration"]
        d_kl = f"{a5['auroc_dola_kl']:.4f}" if a5["auroc_dola_kl"] is not None else "—"
        l_kl = f"**{a5['auroc_loop_kl']:.4f}**" if a5["auroc_loop_kl"] is not None else "—"
        hl_kl = f"**{a5['auroc_entropy_plus_loop_kl']:.4f}**" if a5["auroc_entropy_plus_loop_kl"] is not None else (
            f"{a5['auroc_entropy_plus_dola_kl']:.4f}" if a5["auroc_entropy_plus_dola_kl"] is not None else "—"
        )
        lines.append(
            f"| **`{m['name']}`** | {100.0 * a5['top1_acc']:.2f}% | **{a5['ece_15bin']:.4f}** | {a5['top1_brier']:.4f} | "
            f"{a5['auroc_entropy']:.4f} | {a5['auroc_1_minus_maxp']:.4f} | {d_kl} | {l_kl} | {hl_kl} |"
        )

    adaptive_models = [m for m in models if "dynamic_adaptive_loop_routing" in m["axis5_rlmf_calibration"]]
    if adaptive_models:
        lines.extend([
            "",
            "### Axis 5b: Dynamic Adaptive Loop Routing (`R=2` Escalating Uncertain Tokens to `R=3`)",
            "",
            "| Model | Fixed `R=1` | Fixed `R=2` | Fixed `R=3` | `2.25L` (`H(p2)`) | `2.25L` (`KL(p2||p1)`) | `2.25L` (Random) | `2.50L` (`H+KL`) | `2.50L` (Random) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m in adaptive_models:
            dr = m["axis5_rlmf_calibration"]["dynamic_adaptive_loop_routing"]
            e25 = dr["escalate_25pct_2.25loops"]
            e50 = dr["escalate_50pct_2.50loops"]
            lines.append(
                f"| **`{m['name']}`** | {dr['fixed_1.00_loops']['loss']:.5f} | {dr['fixed_2.00_loops']['loss']:.5f} | "
                f"**{dr['fixed_3.00_loops']['loss']:.5f}** | "
                f"**{e25['by_entropy_p2']['loss']:.5f}** (`{100.0 * e25['by_entropy_p2']['r2_to_r3_gain_captured_frac']:.0f}%`) | "
                f"{e25['by_kl_p2_p1']['loss']:.5f} (`{100.0 * e25['by_kl_p2_p1']['r2_to_r3_gain_captured_frac']:.0f}%`) | "
                f"{e25['random_control']['loss']:.5f} (`{100.0 * e25['random_control']['r2_to_r3_gain_captured_frac']:.0f}%`) | "
                f"**{e50['by_entropy_plus_kl']['loss']:.5f}** (`{100.0 * e50['by_entropy_plus_kl']['r2_to_r3_gain_captured_frac']:.0f}%`) | "
                f"{e50['random_control']['loss']:.5f} (`{100.0 * e50['random_control']['r2_to_r3_gain_captured_frac']:.0f}%`) |"
            )

    # Axis 6
    has_warm_dec = "warmed_decode" in models[0]["axis6_generation_health"]
    if has_warm_dec:
        n_pr = models[0]["axis6_generation_health"].get("num_prompts", 128)
        lines.extend([
            "",
            f"## Axis 6: Warmed-Up Autoregressive Decode Timing (`B=1` & `B=32`) & `{n_pr}`-Prompt Generation Health",
            "",
            "| Model | Latent (`Total`) KV B/tok | Warmed `B=1` (`ms/tok` / `tok/s`) | Warmed `B=32` (`tok/s`) | Greedy `rep4_rate` | Nucleus `rep4_rate` | Nucleus `distinct_2` / `distinct_3` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m in models:
            a6 = m["axis6_generation_health"]
            wd = a6.get("warmed_decode", {})
            kv_str = (
                f"**{wd['kv_bytes_per_token']:,}** (`{wd['total_bytes_per_token']:,}`)"
                if wd.get("kv_bytes_per_token") is not None
                else "—"
            )
            b1_str = (
                f"**{wd['b1_latency_ms_per_tok']:.2f} ms** (`{wd['b1_toks_per_sec']:,.0f}`)"
                if wd.get("b1_latency_ms_per_tok") is not None
                else "—"
            )
            b32_str = (
                f"**{wd['b32_toks_per_sec']:,.1f}**"
                if wd.get("b32_toks_per_sec") is not None
                else f"{a6['greedy_decode_toks_per_sec']:,.1f}"
            )
            lines.append(
                f"| **`{m['name']}`** | {kv_str} | {b1_str} | {b32_str} | "
                f"**{100.0 * a6['greedy_rep4_rate']:.2f}%** | **{100.0 * a6['nucleus_rep4_rate']:.2f}%** | "
                f"{100.0 * a6['nucleus_distinct_2']:.2f}% / {100.0 * a6['nucleus_distinct_3']:.2f}% |"
            )
    else:
        lines.extend([
            "",
            "## Axis 6: Free-Running Autoregressive Generation Health (`Greedy` & `Nucleus p=0.95, T=0.8`)",
            "",
            "| Model | Decode Engine | Greedy Speed | Greedy `rep4_rate` | Nucleus `rep4_rate` | Nucleus `distinct_2` | Nucleus `distinct_3` |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for m in models:
            a6 = m["axis6_generation_health"]
            lines.append(
                f"| **`{m['name']}`** | `{a6['decode_engine']}` | {a6['greedy_decode_toks_per_sec']:,.1f} tok/s | "
                f"**{100.0 * a6['greedy_rep4_rate']:.2f}%** | **{100.0 * a6['nucleus_rep4_rate']:.2f}%** | "
                f"{100.0 * a6['nucleus_distinct_2']:.2f}% | {100.0 * a6['nucleus_distinct_3']:.2f}% |"
            )

    lines.extend(["", "### Sample Free-Running Continuations", ""])
    def _clean_md(s: str) -> str:
        return s.replace("`", "'").replace("<", "&lt;").replace(">", "&gt;")

    for m in models:
        lines.append(f"#### `{m['name']}`")
        for s_i, smp in enumerate(m["axis6_generation_health"]["samples"], start=1):
            lines.append(f"- **Sample {s_i} Prompt**: {_clean_md(smp['prompt'])}")
            lines.append(f"  - *Greedy*: {_clean_md(smp['greedy'])}")
            lines.append(f"  - *Nucleus (`T=0.8, p=0.95`)*: {_clean_md(smp['nucleus'])}")
        lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="6-Axis Holistic Architectural, Algorithmic, Length-Extrapolation, & RLMF Audit Suite for DiffLoopLM."
    )
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument("--val-holdout-tokens", type=int, default=2_000_000)
    p.add_argument("--checkpoint", action="append", required=True, help="name=/path/to/ckpt.pt[@loops]")
    p.add_argument("--out-json", default="")
    p.add_argument("--out-md", default="")
    p.add_argument("--cache-json", default="", help="Optional existing holistic_eval.json to reuse cached entries from (defaults to --out-json)")
    p.add_argument("--no-incremental-cache", action="store_true", help="Force full re-evaluation even if --out-json / --cache-json exists")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--tokenizer", default="hf-internal-testing/llama-tokenizer")

    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--fresh-windows", type=int, default=256)
    p.add_argument("--ood-max-tokens", type=int, default=49_152)
    p.add_argument("--reasoning-trials", type=int, default=256)
    p.add_argument("--mqar-short-dist", type=int, default=256)
    p.add_argument("--mqar-long-dist", type=int, default=1024)
    p.add_argument("--extrap-seqs", type=int, default=16)
    p.add_argument("--extrap-length", type=int, default=6144)
    p.add_argument("--needle-trials", type=int, default=64)
    p.add_argument("--needle-dist", type=int, default=4200)
    p.add_argument("--calib-batches", type=int, default=32)
    p.add_argument("--gen-prompts", type=int, default=128)
    p.add_argument("--gen-prompt-len", type=int, default=64)
    p.add_argument("--gen-new-tokens", type=int, default=128)
    args = p.parse_args()

    amp_enabled = args.dtype == "bf16" and args.device.startswith("cuda")
    token_bin_path = Path(args.token_bin)
    tok, resolved_tok_name = load_and_verify_llama_tokenizer(token_bin_path, args.tokenizer)

    full_tokens = np.memmap(token_bin_path, dtype=np.uint16, mode="r")
    if args.val_holdout_tokens > 0 and len(full_tokens) > args.val_holdout_tokens:
        train_tokens = full_tokens[: -args.val_holdout_tokens]
        val_tokens = full_tokens[-args.val_holdout_tokens :]
    else:
        train_tokens = full_tokens
        val_tokens = full_tokens

    fresh_windows, fresh_meta = build_disjoint_fresh_holdout(
        val_tokens,
        context_length=args.context_length,
        num_windows=args.fresh_windows,
    )

    # Parse requested checkpoint specs and check incremental cache
    parsed_specs: list[tuple[str, Path, int | None]] = []
    for spec in args.checkpoint:
        name, path_raw = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        active_loops: int | None = None
        if "@" in path_raw:
            path_str, loops_str = path_raw.rsplit("@", 1)
            active_loops = int(loops_str)
        else:
            path_str = path_raw
        parsed_specs.append((name, Path(path_str), active_loops))

    cache_source_str = args.cache_json if args.cache_json else args.out_json
    cache_source_path = Path(cache_source_str) if cache_source_str else None
    cached_by_name_path: dict[tuple[str, str], dict[str, Any]] = {}
    cached_by_path_loops: dict[tuple[str, int], dict[str, Any]] = {}
    cached_meta_map: dict[str, dict[str, Any]] = {}
    cached_win_map: dict[str, list[float]] = {}
    cached_tier_meta: dict[str, Any] | None = None
    cache_json_mtime_ns = 0

    if (not args.no_incremental_cache) and cache_source_path is not None and cache_source_path.exists():
        try:
            existing_payload = json.loads(cache_source_path.read_text(encoding="utf-8"))
            cache_json_mtime_ns = cache_source_path.stat().st_mtime_ns
            ex_ds = existing_payload.get("dataset_metadata", {})
            ex_fh = ex_ds.get("fresh_holdout", {})
            if (
                existing_payload.get("schema_version") == HOLISTIC_SCHEMA_VERSION
                and ex_ds.get("context_length") == args.context_length
                and ex_fh.get("selected_fresh_windows") == args.fresh_windows
            ):
                cached_meta_map = dict(existing_payload.get("_cached_checkpoint_meta", {}))
                cached_win_map = dict(existing_payload.get("_cached_window_losses", {}))
                cached_tier_meta = ex_ds.get("unigram_tiers")
                for m_entry in existing_payload.get("models", []):
                    p_res = str(Path(m_entry["checkpoint"]).resolve())
                    a_l = int(m_entry["active_loops"])
                    cached_by_name_path[(str(m_entry["name"]), p_res)] = m_entry
                    cached_by_path_loops[(p_res, a_l)] = m_entry
        except Exception as exc:
            print(f"[Holistic Suite] Incremental cache load skipped ({exc}); running full evaluation.", flush=True)

    def _lookup_valid_cache(
        name: str, ckpt_path: Path, active_loops: int | None
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        if not ckpt_path.exists():
            return None, None
        p_res = str(ckpt_path.resolve())
        cand = cached_by_name_path.get((name, p_res))
        if cand is not None and active_loops is not None and int(cand["active_loops"]) != active_loops:
            cand = None
        if cand is None and active_loops is not None:
            cand = cached_by_path_loops.get((p_res, active_loops))
        if cand is None:
            return None, None

        st = ckpt_path.stat()
        c_key = f"{p_res}@{int(cand['active_loops'])}"
        meta_rec = cached_meta_map.get(c_key) or cached_meta_map.get(str(cand["name"]))
        if meta_rec is not None:
            if int(meta_rec.get("mtime_ns", -1)) != st.st_mtime_ns or int(meta_rec.get("size", -1)) != st.st_size:
                return None, None
        else:
            if st.st_mtime_ns > cache_json_mtime_ns:
                return None, None

        win_raw = cached_win_map.get(c_key) or cached_win_map.get(str(cand["name"]))
        win_arr = (
            np.asarray(win_raw, dtype=np.float64)
            if (win_raw is not None and len(win_raw) == args.fresh_windows)
            else None
        )
        return cand, win_arr

    spec_cache_hits = [_lookup_valid_cache(n, cp, al) for (n, cp, al) in parsed_specs]
    need_any_full_eval = any(hit[0] is None for hit in spec_cache_hits)

    if need_any_full_eval or cached_tier_meta is None:
        print(f"[Holistic Suite] Building shared 6-axis datasets on CPU (tokenizer={resolved_tok_name})...", flush=True)
        tier_of_tok, tier_meta = build_unigram_frequency_tiers(train_tokens, vocab_size=32_000)
        ood_corpora = build_ood_corpora(tok, context_length=args.context_length, max_tokens=args.ood_max_tokens)
        reasoning_probes = build_reasoning_probes(
            tok,
            val_tokens,
            num_trials=args.reasoning_trials,
            mqar_short_dist=args.mqar_short_dist,
            mqar_long_dist=args.mqar_long_dist,
        )
        extrap_seqs = build_extrapolation_sequences(
            val_tokens, seq_len=args.extrap_length, num_seqs=args.extrap_seqs
        )
        needle_trials, eff_needle_dist = build_long_needle_trials(
            tok, val_tokens, num_trials=args.needle_trials, needle_dist=args.needle_dist
        )
        gen_prompts = build_generation_prompts(
            val_tokens, num_prompts=args.gen_prompts, prompt_len=args.gen_prompt_len
        )
    else:
        tier_of_tok = np.zeros(32_000, dtype=np.int32)
        tier_meta = cached_tier_meta
        ood_corpora = {}
        reasoning_probes = {}
        extrap_seqs = np.empty((0, 0), dtype=np.int64)
        needle_trials = []
        eff_needle_dist = args.needle_dist
        gen_prompts = np.empty((0, 0), dtype=np.int64)

    model_results: list[dict[str, Any]] = []
    win_losses_by_name: dict[str, np.ndarray] = {}
    new_cached_meta: dict[str, dict[str, Any]] = dict(cached_meta_map)
    new_cached_wins: dict[str, list[float]] = dict(cached_win_map)
    cached_ckpt_path: Path | None = None
    cached_model: DiffLoopLM | None = None

    try:
        for (name, ckpt_path, active_loops), (cached_entry, cached_win_arr) in zip(parsed_specs, spec_cache_hits):
            p_res = str(ckpt_path.resolve())
            st = ckpt_path.stat()

            if cached_entry is not None:
                eff_l = int(cached_entry["active_loops"])
                c_key = f"{p_res}@{eff_l}"
                if cached_win_arr is None:
                    if cached_ckpt_path != ckpt_path:
                        if cached_model is not None:
                            del cached_model
                            cached_model = None
                            if args.device.startswith("cuda"):
                                torch.cuda.empty_cache()
                        cached_model = load_checkpoint(ckpt_path, args.device)
                        cached_ckpt_path = ckpt_path
                    assert cached_model is not None
                    print(f"[Holistic Suite] Reusing cached 6-axis metrics for `{name}` (backfilling 256 fresh-window losses)...", flush=True)
                    cached_win_arr = _compute_fresh_window_losses_only(
                        cached_model,
                        fresh_windows,
                        args.device,
                        amp_enabled,
                        active_loops=eff_l,
                    )
                else:
                    print(f"[Holistic Suite] Reusing 100% cached 6-axis metrics for `{name}` (`0.0s`)...", flush=True)

                m_copy = copy.deepcopy(cached_entry)
                m_copy["name"] = name
                m_copy["checkpoint"] = str(ckpt_path)
                m_copy["cached"] = True
                model_results.append(m_copy)
                win_losses_by_name[name] = cached_win_arr
                new_cached_meta[c_key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size}
                new_cached_wins[c_key] = [round(float(x), 7) for x in cached_win_arr]
                continue

            if cached_ckpt_path != ckpt_path:
                if cached_model is not None:
                    del cached_model
                    cached_model = None
                    if args.device.startswith("cuda"):
                        torch.cuda.empty_cache()
                cached_model = load_checkpoint(ckpt_path, args.device)
                cached_ckpt_path = ckpt_path
            assert cached_model is not None
            model = cached_model

            t_m0 = time.perf_counter()
            print(f"[Holistic Suite] Evaluating `{name}` (active_loops={active_loops})...", flush=True)

            eff_cfg = model.config
            if active_loops is not None and active_loops != model.config.num_loops:
                eff_cfg = replace(model.config, num_loops=max(1, active_loops))

            model_tier_map = (
                tier_of_tok
                if model.config.vocab_size == 32_000
                else build_unigram_frequency_tiers(train_tokens, vocab_size=model.config.vocab_size)[0]
            )

            axis1a, win_losses, axis4 = eval_axis1a_and_axis4(
                model,
                fresh_windows,
                model_tier_map,
                args.device,
                amp_enabled,
                active_loops=active_loops,
            )
            win_losses_by_name[name] = win_losses

            axis1b = eval_axis1b_ood(
                model,
                ood_corpora,
                args.device,
                amp_enabled,
                active_loops=active_loops,
            )
            axis2 = eval_axis2_reasoning(
                model,
                reasoning_probes,
                args.device,
                amp_enabled,
                active_loops=active_loops,
            )
            axis3 = eval_axis3_length_extrapolation(
                model,
                extrap_seqs,
                args.device,
                amp_enabled,
                active_loops=active_loops,
                needle_trials=needle_trials,
                needle_dist=eff_needle_dist,
            )
            axis5 = eval_axis5_rlmf_calibration_and_metacognition(
                model,
                fresh_windows,
                num_batches=args.calib_batches,
                device=args.device,
                amp_enabled=amp_enabled,
                active_loops=active_loops,
            )
            axis6 = eval_axis6_generation_health(
                model,
                gen_prompts,
                new_tokens=args.gen_new_tokens,
                tok=tok,
                device=args.device,
                amp_enabled=amp_enabled,
                active_loops=active_loops,
            )

            elapsed_s = round(time.perf_counter() - t_m0, 2)
            eff_l_val = model.config.num_loops if active_loops is None else active_loops
            c_key = f"{p_res}@{eff_l_val}"
            new_cached_meta[c_key] = {"mtime_ns": st.st_mtime_ns, "size": st.st_size}
            new_cached_wins[c_key] = [round(float(x), 7) for x in win_losses]

            model_results.append(
                {
                    "name": name,
                    "checkpoint": str(ckpt_path),
                    "active_loops": eff_l_val,
                    "eval_seconds": elapsed_s,
                    "cached": False,
                    "parameters": count_parameters(model),
                    "flops": estimate_diff_loop_flops(eff_cfg),
                    "axis1a_fresh_holdout": axis1a,
                    "axis1b_ood": axis1b,
                    "axis2_reasoning": axis2,
                    "axis3_length_extrapolation": axis3,
                    "axis4_frequency_anatomy": axis4,
                    "axis5_rlmf_calibration": axis5,
                    "axis6_generation_health": axis6,
                }
            )
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
    finally:
        if cached_model is not None:
            del cached_model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Compute Paired Bootstrap 95% CIs on Strictly Disjoint Fresh Holdout
    ref_name = model_results[0]["name"]
    ref_arr = win_losses_by_name[ref_name]
    pairwise_fresh: list[dict[str, Any]] = []
    for i, left_m in enumerate(model_results):
        l_name = left_m["name"]
        l_arr = win_losses_by_name[l_name]
        if i == 0:
            left_m["axis1a_fresh_holdout"]["delta_vs_first_ref"] = None
        else:
            left_m["axis1a_fresh_holdout"]["delta_vs_first_ref"] = bootstrap_ci(l_arr - ref_arr)
        for right_m in model_results[i + 1 :]:
            r_name = right_m["name"]
            r_arr = win_losses_by_name[r_name]
            pairwise_fresh.append(
                {
                    "left": l_name,
                    "right": r_name,
                    "diff_left_minus_right": bootstrap_ci(l_arr - r_arr),
                }
            )

    payload = {
        "schema_version": HOLISTIC_SCHEMA_VERSION,
        "dataset_metadata": {
            "tokenizer": resolved_tok_name,
            "token_bin": str(token_bin_path),
            "context_length": args.context_length,
            "fresh_holdout": fresh_meta,
            "unigram_tiers": tier_meta,
        },
        "models": model_results,
        "fresh_holdout_pairwise_bootstrap": pairwise_fresh,
        "_cached_checkpoint_meta": new_cached_meta,
        "_cached_window_losses": new_cached_wins,
    }

    json_text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json_text, encoding="utf-8")

    md_text = render_markdown_report(payload)
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
