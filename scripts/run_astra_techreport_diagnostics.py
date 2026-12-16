from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import gc
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Iterator

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_ad_showcase import (  # noqa: E402
    _get_external_gpu_pids,
    evaluate_ja_ad_mqar,
)
from diff_loop_llm import (  # noqa: E402
    DiffLoopLM,
    IncrementalDecodeSession,
)
from diff_loop_llm.residuals import DepthResidualRouter  # noqa: E402
from eval_and_ablate import bootstrap_ci, load_checkpoint  # noqa: E402
from eval_fox_retrieval import eval_long_context_and_copy_retrieval  # noqa: E402
from eval_holistic_suite import (  # noqa: E402
    build_disjoint_fresh_holdout,
    load_and_verify_llama_tokenizer,
)
from run_2b_production_posttrain import (  # noqa: E402
    _load_2b_checkpoint,
    _verify_h100_base_integrity,
)
from run_general_eval_probe import evaluate_ja_general_mqar  # noqa: E402


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def _free_gpu(model: Any | None = None) -> None:
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _bootstrap_ratio_mean(
    sums_per_window: np.ndarray,
    counts_per_window: np.ndarray,
    *,
    samples: int = 10_000,
    seed: int = 20260702,
) -> dict[str, float]:
    """
    Window-level paired bootstrap CI for a ratio estimator sum(sums[w]) / sum(counts[w])
    when token counts per stratum vary across evaluation windows.
    """
    n_win = int(sums_per_window.shape[0])
    tot_cnt = int(counts_per_window.sum())
    if n_win == 0 or tot_cnt == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "std_error": 0.0}
    point_mean = float(sums_per_window.sum() / tot_cnt)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_win, size=(samples, n_win))
    boot_sum = sums_per_window[draws].sum(axis=1)
    boot_cnt = counts_per_window[draws].sum(axis=1)
    valid = boot_cnt > 0
    boot_means = np.where(valid, boot_sum / np.maximum(1, boot_cnt), point_mean)
    return {
        "mean": point_mean,
        "ci95_low": float(np.quantile(boot_means, 0.025)),
        "ci95_high": float(np.quantile(boot_means, 0.975)),
        "std_error": float(boot_means.std(ddof=1)) if n_win > 1 else 0.0,
    }


def _sample_fixed_windows(
    bin_path: Path,
    *,
    context_length: int,
    num_windows: int,
    mode: str = "bench_ad_seed",
    seed: int = 20261210,
) -> np.ndarray:
    """
    Returns `(num_windows, context_length + 1)` int64 token windows.
      - mode == 'bench_ad_seed': matches `bench_ad_showcase.py` (`seed=20261210`, `48 x 4 = 192` windows).
      - mode == 'uniform_disjoint': strictly non-overlapping evenly-spaced windows across the file.
    """
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    span = context_length + 1
    max_start = len(mm) - span
    if max_start <= 0:
        raise ValueError(f"{bin_path} ({len(mm)} toks) too short for span={span}")

    if mode == "bench_ad_seed":
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, len(mm) - context_length - 1, size=num_windows)
    elif mode == "uniform_disjoint":
        if len(mm) < num_windows * span:
            raise ValueError(f"{bin_path} ({len(mm)} toks) too short for {num_windows} disjoint windows of {span}")
        stride = (len(mm) - span) // max(1, num_windows - 1) if num_windows > 1 else 0
        stride = max(span, min(stride, (len(mm) - span) // max(1, num_windows - 1) if num_windows > 1 else span))
        starts = np.asarray([i * stride for i in range(num_windows)], dtype=np.int64)
        for i in range(len(starts) - 1):
            assert starts[i] + span <= starts[i + 1], "Disjoint window invariant violated"
    else:
        raise ValueError(f"Unknown sampling mode: {mode}")

    return np.stack([np.asarray(mm[int(s) : int(s) + span], dtype=np.int64) for s in starts], axis=0)


# ---------------------------------------------------------------------------
# Diagnostic 1: 1B Engram x Bridge 2x2 Leave-One-Out + N-gram Tiers + MQAR
# ---------------------------------------------------------------------------

@contextmanager
def _patch_1b_intervention(
    model: DiffLoopLM,
    *,
    disable_engram: bool,
    disable_bridge: bool,
) -> Iterator[None]:
    saved_engrams: list[tuple[Any, Any]] = []
    saved_bridge: tuple[Any, Any] | None = None
    try:
        if disable_engram:
            for blk in (*model.begin, *model.middle, *model.end):
                if blk.engram is not None:
                    eng = blk.engram
                    saved_engrams.append((eng, eng.__dict__.get("forward")))
                    def _zero_engram_fwd(
                        self_eng: Any,
                        x: torch.Tensor,
                        input_ids: torch.Tensor,
                        *args: Any,
                        **kwargs: Any,
                    ) -> tuple[torch.Tensor, dict[str, float]]:
                        return x, {}
                    eng.forward = types.MethodType(_zero_engram_fwd, eng)
        if disable_bridge and model.xtoken_bridge is not None:
            xb = model.xtoken_bridge
            saved_bridge = (xb, xb.__dict__.get("apply_transition"))
            def _zero_bridge_apply(
                self_xb: Any,
                x_in: torch.Tensor,
                *args: Any,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, dict[str, float]]:
                return x_in, {}
            xb.apply_transition = types.MethodType(_zero_bridge_apply, xb)
        yield
    finally:
        for eng, prev in saved_engrams:
            if prev is None:
                eng.__dict__.pop("forward", None)
            else:
                eng.__dict__["forward"] = prev
        if saved_bridge is not None:
            xb, prev = saved_bridge
            if prev is None:
                xb.__dict__.pop("apply_transition", None)
            else:
                xb.__dict__["apply_transition"] = prev


@torch.no_grad()
def _eval_windows_per_token_nll(
    model: DiffLoopLM,
    windows: np.ndarray,
    *,
    device: str,
    active_loops: int | None,
    batch_size: int = 4,
    logit_chunk_tokens: int = 256,
    return_per_token: bool = False,
) -> dict[str, Any]:
    """
    Evaluates `(W, T+1)` windows in BF16 autocast with FP32 chunked logits.
    Returns per-window NLL `(W,)` and optionally per-token NLL `(W, T)`.
    """
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    n_win, span = windows.shape
    seq_len = span - 1
    win_losses = np.empty(n_win, dtype=np.float64)
    tok_losses = np.empty((n_win, seq_len), dtype=np.float32) if return_per_token else None
    lm_w = model.lm_head.weight

    for b0 in range(0, n_win, batch_size):
        b1 = min(n_win, b0 + batch_size)
        batch_t = torch.from_numpy(windows[b0:b1]).to(device=device)
        inp, tgt = batch_t[:, :-1], batch_t[:, 1:]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            feat = model.forward_features(inp, active_loops=active_loops)

        flat_f = feat.reshape(-1, feat.shape[-1])
        flat_t = tgt.reshape(-1)
        flat_ce = torch.empty(flat_t.shape[0], device=device, dtype=torch.float32)
        for c0 in range(0, flat_t.shape[0], logit_chunk_tokens):
            c1 = min(flat_t.shape[0], c0 + logit_chunk_tokens)
            fc = flat_f[c0:c1]
            if fc.dtype != lm_w.dtype:
                fc = fc.to(dtype=lm_w.dtype)
            lg = F.linear(fc, lm_w).float()
            flat_ce[c0:c1] = F.cross_entropy(lg, flat_t[c0:c1], reduction="none")

        ce_2d = flat_ce.view(b1 - b0, seq_len)
        win_losses[b0:b1] = ce_2d.mean(dim=-1).cpu().numpy()
        if tok_losses is not None:
            tok_losses[b0:b1] = ce_2d.cpu().numpy()

    out: dict[str, Any] = {"win_losses": win_losses}
    if tok_losses is not None:
        out["tok_losses"] = tok_losses
    return out


def _compute_utf8_bytes_for_windows(windows: np.ndarray, tok: Tokenizer) -> int:
    total = 0
    for r in range(windows.shape[0]):
        tgt_ids = [int(t) for t in windows[r, 1:] if int(t) != 2]
        total += len(tok.decode(tgt_ids, skip_special_tokens=True).encode("utf-8"))
    return max(1, total)


def _count_1b_unigram_and_bigram_stats(
    pretrain_bin: Path,
    ja_windows: np.ndarray,
    *,
    slice_tokens: int = 50_000_000,
    vocab_size: int = 65_536,
) -> dict[str, Any]:
    """
    Counts unigram frequencies across `slice_tokens` of `pretrain_1b.uint16.bin` AND exact
    `(a, b)` 2-gram frequencies for all `(t-1, t)` target pairs AND `(t-2, t-1)` Engram-lookup pairs
    present in `ja_windows`.
    """
    mm = np.memmap(pretrain_bin, dtype=np.uint16, mode="r")
    n_slice = min(int(slice_tokens), len(mm))
    print(f"[Diag1] Counting unigrams & 2-grams over {n_slice:,} tokens of {pretrain_bin.name}...", flush=True)

    # 1. Exact unigram counts & frequency rank tiers (1..100, 101..1000, 1001..8000, 8001..65536)
    uni_counts = np.zeros(vocab_size, dtype=np.int64)
    chunk_sz = 10_000_000
    for st in range(0, n_slice, chunk_sz):
        sl = np.asarray(mm[st : min(n_slice, st + chunk_sz)], dtype=np.int64)
        uni_counts += np.bincount(sl, minlength=vocab_size)[:vocab_size]

    sorted_vocab = np.argsort(-uni_counts, kind="stable")
    ranks = np.empty(vocab_size, dtype=np.int32)
    ranks[sorted_vocab] = np.arange(1, vocab_size + 1, dtype=np.int32)

    uni_tier_of_tok = np.zeros(vocab_size, dtype=np.int32)
    uni_tier_of_tok[(ranks > 100) & (ranks <= 1000)] = 1
    uni_tier_of_tok[(ranks > 1000) & (ranks <= 8000)] = 2
    uni_tier_of_tok[ranks > 8000] = 3

    # 2. Exact 2-gram counts for all unique pairs needed by `ja_windows`
    inp_ja = ja_windows[:, :-1].astype(np.uint32)
    tgt_ja = ja_windows[:, 1:].astype(np.uint32)
    # Prediction bigram: (w_{t-1}, w_t) = (inp[pos], tgt[pos])
    pred_pairs = (inp_ja << 16) | tgt_ja
    # Engram-lookup bigram at step pos>=1: (w_{t-2}, w_{t-1}) = (inp[pos-1], inp[pos])
    lookup_pairs = (inp_ja[:, :-1] << 16) | inp_ja[:, 1:]

    q_sorted = np.unique(np.concatenate([pred_pairs.reshape(-1), lookup_pairs.reshape(-1)]))
    q_counts = np.zeros(len(q_sorted), dtype=np.int64)

    for st in range(0, n_slice - 1, chunk_sz):
        ed = min(n_slice, st + chunk_sz + 1)  # +1 overlap across chunk boundary for seamless pairs
        sl = np.asarray(mm[st:ed], dtype=np.uint32)
        p_chunk = (sl[:-1] << 16) | sl[1:]
        idx = np.searchsorted(q_sorted, p_chunk)
        in_b = idx < len(q_sorted)
        if in_b.any():
            idx_v = idx[in_b]
            hit = q_sorted[idx_v] == p_chunk[in_b]
            if hit.any():
                q_counts += np.bincount(idx_v[hit], minlength=len(q_sorted))

    def _lookup_pair_counts(pairs_arr: np.ndarray) -> np.ndarray:
        flat = pairs_arr.reshape(-1)
        idx = np.searchsorted(q_sorted, flat)
        assert np.all(q_sorted[idx] == flat)
        return q_counts[idx].reshape(pairs_arr.shape)

    pred_pair_counts = _lookup_pair_counts(pred_pairs)
    lookup_pair_counts = _lookup_pair_counts(lookup_pairs)

    def _bucket_2gram(c_arr: np.ndarray) -> np.ndarray:
        b = np.zeros(c_arr.shape, dtype=np.int32)  # 0: unseen (0)
        b[(c_arr >= 1) & (c_arr <= 10)] = 1        # 1: rare (1-10)
        b[(c_arr >= 11) & (c_arr <= 1000)] = 2     # 2: medium (11-1000)
        b[c_arr > 1000] = 3                        # 3: frequent (>1000)
        return b

    return {
        "slice_tokens": n_slice,
        "uni_tier_names": ["1-100", "101-1000", "1001-8000", "8001-65536"],
        "uni_tier_map": uni_tier_of_tok[tgt_ja],
        "bigram_bucket_names": ["unseen_0", "rare_1_10", "medium_11_1000", "frequent_gt_1000"],
        "pred_bigram_buckets": _bucket_2gram(pred_pair_counts),
        "lookup_bigram_buckets": _bucket_2gram(lookup_pair_counts),
        "unique_eval_pairs": int(len(q_sorted)),
    }


def _decompose_delta_by_buckets(
    tok_loss_full: np.ndarray,
    tok_loss_no_e: np.ndarray,
    bucket_ids: np.ndarray,
    bucket_names: list[str],
    *,
    col_slice: slice | None = None,
) -> dict[str, Any]:
    """
    Computes per-bucket mean Delta_E = L_{-E} - L_{full}, window-level paired 95% bootstrap CI,
    and exact weighted contribution (n_k / N) * Delta_L_k summing to overall Delta_E.
    """
    lf = tok_loss_full[:, col_slice] if col_slice is not None else tok_loss_full
    le = tok_loss_no_e[:, col_slice] if col_slice is not None else tok_loss_no_e
    diff = (le - lf).astype(np.float64)
    n_tot = int(diff.size)
    overall_delta = float(diff.mean())
    tiers: list[dict[str, Any]] = []
    sum_weighted = 0.0
    for k, name in enumerate(bucket_names):
        mask = bucket_ids == k
        n_k = int(mask.sum())
        frac_k = float(n_k / max(1, n_tot))
        if n_k == 0:
            tiers.append({
                "tier": name,
                "tokens": 0,
                "token_share_pct": 0.0,
                "nll_full": None,
                "nll_no_engram": None,
                "delta_E_mean": 0.0,
                "delta_E_ci95": {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "std_error": 0.0},
                "weighted_contrib": 0.0,
                "share_of_total_delta_pct": 0.0,
            })
            continue
        lf_k = float(lf[mask].mean())
        le_k = float(le[mask].mean())
        d_k = float(diff[mask].mean())
        win_sums = (diff * mask).sum(axis=1)
        win_cnts = mask.sum(axis=1)
        ci_k = _bootstrap_ratio_mean(win_sums, win_cnts)
        w_contrib = frac_k * d_k
        sum_weighted += w_contrib
        share_pct = (100.0 * w_contrib / overall_delta) if abs(overall_delta) > 1e-12 else 0.0
        tiers.append({
            "tier": name,
            "tokens": n_k,
            "token_share_pct": round(100.0 * frac_k, 3),
            "nll_full": round(lf_k, 5),
            "nll_no_engram": round(le_k, 5),
            "delta_E_mean": round(d_k, 6),
            "delta_E_ci95": ci_k,
            "weighted_contrib": round(w_contrib, 6),
            "share_of_total_delta_pct": round(share_pct, 2),
        })
    return {
        "total_tokens": n_tot,
        "overall_delta_E": round(overall_delta, 6),
        "sum_weighted_contribs": round(sum_weighted, 6),
        "tiers": tiers,
    }


def run_diagnostic_1(device: str) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("DIAGNOSTIC 1: 1B Engram x Bridge 2x2 Intervention + Frequency Tiers + MQAR", flush=True)
    print("=" * 80, flush=True)

    data_dir = ROOT / "data" / "ja_showcase_1b"
    runs_dir = ROOT / "runs" / "colab_ja_showcase_1b" / "runs"
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))

    ckpt_v2 = runs_dir / "diffloop_v2_engram_ja" / "model-final-step-00015259.pt"
    ckpt_v1 = runs_dir / "diffloop_r123_ja" / "model-final-step-00015259.pt"
    ckpt_base = runs_dir / "baseline_modern12l_gqa_adamw" / "model-final-step-00015259.pt"

    domain_files = OrderedDict([
        ("ja", data_dir / "holdout_ja.uint16.bin"),
        ("en", data_dir / "holdout_en.uint16.bin"),
        ("code", data_dir / "holdout_code.uint16.bin"),
    ])
    windows_by_dom: dict[str, np.ndarray] = {}
    utf8_bytes_by_dom: dict[str, int] = {}
    for dom, bp in domain_files.items():
        w = _sample_fixed_windows(bp, context_length=1024, num_windows=192, mode="bench_ad_seed", seed=20261210)
        windows_by_dom[dom] = w
        utf8_bytes_by_dom[dom] = _compute_utf8_bytes_for_windows(w, tok)

    freq_meta = _count_1b_unigram_and_bigram_stats(
        data_dir / "pretrain_1b.uint16.bin",
        windows_by_dom["ja"],
        slice_tokens=50_000_000,
        vocab_size=65_536,
    )

    holdout_metrics: dict[str, dict[str, Any]] = {dom: {} for dom in domain_files}
    ja_tok_losses: dict[str, np.ndarray] = {}
    ja_win_losses: dict[str, dict[str, np.ndarray]] = {dom: {} for dom in domain_files}
    mqar_general: dict[str, dict[str, Any]] = {"d256": {}, "d1024": {}}
    mqar_ad: dict[str, dict[str, Any]] = {"d256": {}, "d1024": {}}

    def _record_eval(
        label: str,
        model: DiffLoopLM,
        active_loops: int | None,
        *,
        save_ja_tokens: bool = False,
    ) -> None:
        print(f"  [Diag1] Evaluating `{label}`...", flush=True)
        for dom, wins in windows_by_dom.items():
            res = _eval_windows_per_token_nll(
                model,
                wins,
                device=device,
                active_loops=active_loops,
                batch_size=4,
                return_per_token=(save_ja_tokens and dom == "ja"),
            )
            wl = res["win_losses"]
            ja_win_losses[dom][label] = wl
            mean_nll = float(wl.mean())
            tot_nll = mean_nll * float(wins.shape[0] * (wins.shape[1] - 1))
            bpb = (tot_nll / math.log(2.0)) / float(utf8_bytes_by_dom[dom])
            holdout_metrics[dom][label] = {
                "nll": round(mean_nll, 5),
                "ppl": round(float(math.exp(min(20.0, mean_nll))), 3),
                "bpb": round(bpb, 5),
                "scored_tokens": int(wins.shape[0] * (wins.shape[1] - 1)),
                "scored_windows": int(wins.shape[0]),
                "ci95": bootstrap_ci(wl),
            }
            if save_ja_tokens and dom == "ja":
                ja_tok_losses[label] = res["tok_losses"]

        g_res = evaluate_ja_general_mqar(
            {label: (model, active_loops)},
            domain_files["ja"],
            tok,
            device,
            distances=(256, 1024),
            num_trials=48,
            batch_size=4,
        )
        ad_res = evaluate_ja_ad_mqar(
            {label: (model, active_loops)},
            domain_files["ja"],
            tok,
            device,
            distances=(256, 1024),
            num_trials=48,
            batch_size=4,
        )
        for dk in ("d256", "d1024"):
            mqar_general[dk][label] = g_res[dk][label]
            mqar_ad[dk][label] = ad_res[dk][label]

    # 1. Primary checkpoint: DiffLoop v2 + Engram (R=1 Full/-E, R=2 2x2, R=3 2x2)
    m_v2 = load_checkpoint(ckpt_v2, device)
    try:
        _record_eval("v2_r1_full", m_v2, 1, save_ja_tokens=True)
        with _patch_1b_intervention(m_v2, disable_engram=True, disable_bridge=False):
            _record_eval("v2_r1_noE", m_v2, 1, save_ja_tokens=True)

        for r_val in (2, 3):
            _record_eval(f"v2_r{r_val}_full", m_v2, r_val, save_ja_tokens=True)
            with _patch_1b_intervention(m_v2, disable_engram=True, disable_bridge=False):
                _record_eval(f"v2_r{r_val}_noE", m_v2, r_val, save_ja_tokens=True)
            with _patch_1b_intervention(m_v2, disable_engram=False, disable_bridge=True):
                _record_eval(f"v2_r{r_val}_noB", m_v2, r_val, save_ja_tokens=False)
            with _patch_1b_intervention(m_v2, disable_engram=True, disable_bridge=True):
                _record_eval(f"v2_r{r_val}_noEB", m_v2, r_val, save_ja_tokens=False)
    finally:
        _free_gpu(m_v2)

    # 2. Control 1: DiffLoop v1 (no Engram, no Bridge)
    m_v1 = load_checkpoint(ckpt_v1, device)
    try:
        for r_val in (1, 2, 3):
            _record_eval(f"v1_r{r_val}", m_v1, r_val, save_ja_tokens=False)
    finally:
        _free_gpu(m_v1)

    # 3. Control 2: Modern 12L
    m_base = load_checkpoint(ckpt_base, device)
    try:
        _record_eval("modern12l", m_base, None, save_ja_tokens=False)
    finally:
        _free_gpu(m_base)

    # Compute 2x2 attribution & interactions (Delta_E, Delta_B, I_EB) with paired bootstrap CIs
    attribution_2x2: dict[str, Any] = {}
    for dom in domain_files:
        attribution_2x2[dom] = {}
        wl = ja_win_losses[dom]
        for r_val in (2, 3):
            lf = wl[f"v2_r{r_val}_full"]
            le = wl[f"v2_r{r_val}_noE"]
            lb = wl[f"v2_r{r_val}_noB"]
            leb = wl[f"v2_r{r_val}_noEB"]
            delta_e = le - lf
            delta_b = lb - lf
            delta_eb = leb - lf
            inter_eb = leb - le - lb + lf
            attribution_2x2[dom][f"R{r_val}"] = {
                "delta_E": bootstrap_ci(delta_e),
                "delta_B": bootstrap_ci(delta_b),
                "delta_EB": bootstrap_ci(delta_eb),
                "interaction_I_EB": bootstrap_ci(inter_eb),
                "v2_full_minus_v1": bootstrap_ci(lf - wl[f"v1_r{r_val}"]),
                "v2_noEB_minus_v1": bootstrap_ci(leb - wl[f"v1_r{r_val}"]),
                "v2_full_minus_modern12l": bootstrap_ci(lf - wl["modern12l"]),
            }

    # Frequency-Tier & 2-Gram Decomposition of Delta_E on holdout_ja
    freq_decomp: dict[str, Any] = {}
    for r_val in (1, 2, 3):
        lf_tok = ja_tok_losses[f"v2_r{r_val}_full"]
        le_tok = ja_tok_losses[f"v2_r{r_val}_noE"]
        freq_decomp[f"R{r_val}"] = {
            "by_unigram_rank_target": _decompose_delta_by_buckets(
                lf_tok,
                le_tok,
                freq_meta["uni_tier_map"],
                freq_meta["uni_tier_names"],
            ),
            "by_pred_bigram_t_minus_1_to_t": _decompose_delta_by_buckets(
                lf_tok,
                le_tok,
                freq_meta["pred_bigram_buckets"],
                freq_meta["bigram_bucket_names"],
            ),
            "by_engram_lookup_bigram_t_minus_2_to_t_minus_1": _decompose_delta_by_buckets(
                lf_tok,
                le_tok,
                freq_meta["lookup_bigram_buckets"],
                freq_meta["bigram_bucket_names"],
                col_slice=slice(1, None),
            ),
        }

    return {
        "checkpoints": {
            "primary_v2_engram": str(ckpt_v2),
            "control_v1": str(ckpt_v1),
            "control_modern12l": str(ckpt_base),
        },
        "eval_protocol": {
            "context_length": 1024,
            "num_windows_per_domain": 192,
            "scored_tokens_per_domain": 196_608,
            "seed": 20261210,
            "pretrain_freq_slice_tokens": freq_meta["slice_tokens"],
            "unique_eval_2grams": freq_meta["unique_eval_pairs"],
        },
        "holdout_metrics": holdout_metrics,
        "attribution_2x2": attribution_2x2,
        "engram_frequency_decomposition_ja": freq_decomp,
        "ja_general_mqar": mqar_general,
        "ja_ad_mqar": mqar_ad,
    }


# ---------------------------------------------------------------------------
# Diagnostic 2: 2B R=2 -> R=3 Token-Level Entropy-Decile Utility & Router Overlap
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_2b_loop_decomposition(
    model: DiffLoopLM,
    windows: np.ndarray,
    *,
    device: str,
    batch_size: int,
    logit_chunk_tokens: int = 256,
) -> dict[str, Any]:
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    n_win, span = windows.shape
    seq_len = span - 1
    n_tot = n_win * seq_len
    num_mid = len(model.middle)

    for blk in model.middle:
        if hasattr(blk.ffn, "router") and hasattr(blk.ffn.router, "_routers_cloned"):
            assert blk.ffn.router._routers_cloned, "Expected cloned per-loop MoE routers in 2B checkpoint"

    # Parity check on first sequence: forward_multi_exit_features vs forward_features
    test_inp = torch.from_numpy(windows[:1, :-1]).to(device=device)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        me_test = model.forward_multi_exit_features(test_inp, exits=(1, 2, 3))
        for r_chk in (1, 2, 3):
            f_chk = model.forward_features(test_inp, active_loops=r_chk)
            diff_chk = float((me_test[r_chk].float() - f_chk.float()).abs().max().item())
            if diff_chk > 1e-2:
                raise AssertionError(f"Multi-exit vs single-exit parity mismatch at R={r_chk}: {diff_chk}")
    del test_inp, me_test, f_chk

    # Hooks for MoE router Top-2 per middle layer and post-middle states h_mid_out^{(r)}
    router_captures: list[list[torch.Tensor]] = [[] for _ in range(num_mid)]
    mid_out_captures: list[torch.Tensor] = []
    handles: list[Any] = []

    for m_idx, blk in enumerate(model.middle):
        def _make_r_hook(idx_m: int):
            def _hook(_mod: Any, _args: Any, output: Any) -> None:
                router_captures[idx_m].append(output[0].detach())  # topk_idx: (B*T, 2)
            return _hook
        handles.append(blk.ffn.router.register_forward_hook(_make_r_hook(m_idx)))

    def _mid_last_hook(_mod: Any, _args: Any, output: Any) -> None:
        mid_out_captures.append(output[0].detach())  # (B, T, D)

    handles.append(model.middle[-1].register_forward_hook(_mid_last_hook))

    # Pre-allocate compact CPU collectors
    logp1_all = np.empty((n_win, seq_len), dtype=np.float32)
    logp2_all = np.empty((n_win, seq_len), dtype=np.float32)
    logp3_all = np.empty((n_win, seq_len), dtype=np.float32)
    h2_all = np.empty((n_win, seq_len), dtype=np.float32)
    kl32_all = np.empty((n_win, seq_len), dtype=np.float32)
    acc2_all = np.empty((n_win, seq_len), dtype=bool)
    acc3_all = np.empty((n_win, seq_len), dtype=bool)

    ov01_layers = np.empty((num_mid, n_win, seq_len), dtype=np.float32)
    ov12_layers = np.empty((num_mid, n_win, seq_len), dtype=np.float32)
    rel_step_12 = np.empty((n_win, seq_len), dtype=np.float32)
    rel_step_23 = np.empty((n_win, seq_len), dtype=np.float32)
    cos_mid_12 = np.empty((n_win, seq_len), dtype=np.float32)
    cos_mid_23 = np.empty((n_win, seq_len), dtype=np.float32)

    lm_w = model.lm_head.weight

    try:
        for b0 in range(0, n_win, batch_size):
            b1 = min(n_win, b0 + batch_size)
            cur_b = b1 - b0
            for lst in router_captures:
                lst.clear()
            mid_out_captures.clear()

            batch_t = torch.from_numpy(windows[b0:b1]).to(device=device)
            inp, tgt = batch_t[:, :-1], batch_t[:, 1:]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                feats = model.forward_multi_exit_features(inp, exits=(1, 2, 3))

            # Router Top-2 overlap across loop pairs (0-1 and 1-2)
            for m_idx in range(num_mid):
                caps = router_captures[m_idx]
                assert len(caps) == 3, f"Expected 3 loop calls for middle layer {m_idx}, got {len(caps)}"
                t0, t1, t2 = caps[0], caps[1], caps[2]  # (B*T, 2)
                o01 = (t0[:, :, None] == t1[:, None, :]).any(dim=-1).float().sum(dim=-1) * 0.5
                o12 = (t1[:, :, None] == t2[:, None, :]).any(dim=-1).float().sum(dim=-1) * 0.5
                ov01_layers[m_idx, b0:b1] = o01.view(cur_b, seq_len).cpu().numpy()
                ov12_layers[m_idx, b0:b1] = o12.view(cur_b, seq_len).cpu().numpy()

            # Hidden-state relative step norm ||h^{(r+1)} - h^{(r)}||_2 / ||h^{(r)}||_2
            assert len(mid_out_captures) == 3, f"Expected 3 loop captures on middle[-1], got {len(mid_out_captures)}"
            hm1, hm2, hm3 = (x.float() for x in mid_out_captures)
            n1 = torch.linalg.vector_norm(hm1, dim=-1).clamp_min(1e-8)
            n2 = torch.linalg.vector_norm(hm2, dim=-1).clamp_min(1e-8)
            rs12 = torch.linalg.vector_norm(hm2 - hm1, dim=-1) / n1
            rs23 = torch.linalg.vector_norm(hm3 - hm2, dim=-1) / n2
            c12 = F.cosine_similarity(hm1, hm2, dim=-1, eps=1e-8)
            c23 = F.cosine_similarity(hm2, hm3, dim=-1, eps=1e-8)
            rel_step_12[b0:b1] = rs12.cpu().numpy()
            rel_step_23[b0:b1] = rs23.cpu().numpy()
            cos_mid_12[b0:b1] = c12.cpu().numpy()
            cos_mid_23[b0:b1] = c23.cpu().numpy()

            # Chunked FP32 logit computation across R=1, 2, 3
            f1 = feats[1].reshape(-1, feats[1].shape[-1])
            f2 = feats[2].reshape(-1, feats[2].shape[-1])
            f3 = feats[3].reshape(-1, feats[3].shape[-1])
            ft = tgt.reshape(-1)
            n_bt = ft.shape[0]

            lp1_b = torch.empty(n_bt, device=device, dtype=torch.float32)
            lp2_b = torch.empty(n_bt, device=device, dtype=torch.float32)
            lp3_b = torch.empty(n_bt, device=device, dtype=torch.float32)
            h2_b = torch.empty(n_bt, device=device, dtype=torch.float32)
            kl_b = torch.empty(n_bt, device=device, dtype=torch.float32)
            a2_b = torch.empty(n_bt, device=device, dtype=torch.bool)
            a3_b = torch.empty(n_bt, device=device, dtype=torch.bool)

            for c0 in range(0, n_bt, logit_chunk_tokens):
                c1 = min(n_bt, c0 + logit_chunk_tokens)
                f1c = f1[c0:c1].to(dtype=lm_w.dtype)
                f2c = f2[c0:c1].to(dtype=lm_w.dtype)
                f3c = f3[c0:c1].to(dtype=lm_w.dtype)
                tc = ft[c0:c1, None]

                lg1 = F.linear(f1c, lm_w).float()
                lg2 = F.linear(f2c, lm_w).float()
                lg3 = F.linear(f3c, lm_w).float()

                lsm1 = F.log_softmax(lg1, dim=-1)
                lsm2 = F.log_softmax(lg2, dim=-1)
                lsm3 = F.log_softmax(lg3, dim=-1)

                lp1_b[c0:c1] = lsm1.gather(1, tc).squeeze(1)
                lp2_b[c0:c1] = lsm2.gather(1, tc).squeeze(1)
                lp3_b[c0:c1] = lsm3.gather(1, tc).squeeze(1)

                p2 = lsm2.exp()
                p3 = lsm3.exp()
                h2_b[c0:c1] = -(p2 * lsm2).sum(dim=-1)
                kl_b[c0:c1] = (p3 * (lsm3 - lsm2)).sum(dim=-1).clamp_min(0.0)
                a2_b[c0:c1] = lg2.argmax(dim=-1) == ft[c0:c1]
                a3_b[c0:c1] = lg3.argmax(dim=-1) == ft[c0:c1]

            logp1_all[b0:b1] = lp1_b.view(cur_b, seq_len).cpu().numpy()
            logp2_all[b0:b1] = lp2_b.view(cur_b, seq_len).cpu().numpy()
            logp3_all[b0:b1] = lp3_b.view(cur_b, seq_len).cpu().numpy()
            h2_all[b0:b1] = h2_b.view(cur_b, seq_len).cpu().numpy()
            kl32_all[b0:b1] = kl_b.view(cur_b, seq_len).cpu().numpy()
            acc2_all[b0:b1] = a2_b.view(cur_b, seq_len).cpu().numpy()
            acc3_all[b0:b1] = a3_b.view(cur_b, seq_len).cpu().numpy()
    finally:
        for h in handles:
            h.remove()

    delta_12 = (logp2_all - logp1_all).astype(np.float64)  # positive = R2 improved over R1
    delta_23 = (logp3_all - logp2_all).astype(np.float64)  # positive = R3 improved over R2
    ov01_mean_tok = ov01_layers.mean(axis=0)  # (W, T)
    ov12_mean_tok = ov12_layers.mean(axis=0)  # (W, T)

    # Overall summary + per-layer router overlap + hidden step norms
    overall = {
        "scored_windows": int(n_win),
        "seq_len": int(seq_len),
        "scored_tokens": int(n_tot),
        "nll_r1": round(float((-logp1_all).mean()), 5),
        "nll_r2": round(float((-logp2_all).mean()), 5),
        "nll_r3": round(float((-logp3_all).mean()), 5),
        "delta_logp_1_to_2": bootstrap_ci(delta_12.mean(axis=1)),
        "delta_logp_2_to_3": bootstrap_ci(delta_23.mean(axis=1)),
        "top1_acc_r2_pct": round(100.0 * float(acc2_all.mean()), 3),
        "top1_acc_r3_pct": round(100.0 * float(acc3_all.mean()), 3),
        "frac_improved_2_to_3": round(float((delta_23 > 0.0).mean()), 5),
        "frac_worsened_2_to_3": round(float((delta_23 < 0.0).mean()), 5),
        "flip_r2_wrong_to_r3_right": int((~acc2_all & acc3_all).sum()),
        "flip_r2_right_to_r3_wrong": int((acc2_all & ~acc3_all).sum()),
        "mean_entropy_r2_nats": round(float(h2_all.mean()), 5),
        "mean_kl_r3_to_r2": round(float(kl32_all.mean()), 6),
        "router_overlap_0_1_mean": round(float(ov01_mean_tok.mean()), 5),
        "router_overlap_1_2_mean": round(float(ov12_mean_tok.mean()), 5),
        "router_overlap_per_layer": {
            f"middle_{m_idx}": {
                "overlap_0_1": round(float(ov01_layers[m_idx].mean()), 5),
                "overlap_1_2": round(float(ov12_layers[m_idx].mean()), 5),
            }
            for m_idx in range(num_mid)
        },
        "hidden_rel_step_norm_1_to_2": round(float(rel_step_12.mean()), 5),
        "hidden_rel_step_norm_2_to_3": round(float(rel_step_23.mean()), 5),
        "hidden_cos_1_2": round(float(cos_mid_12.mean()), 5),
        "hidden_cos_2_3": round(float(cos_mid_23.mean()), 5),
    }

    # Bin all tokens into 10 equal-count deciles of H_t^{(2)}
    h2_flat = h2_all.reshape(-1)
    order = np.argsort(h2_flat, kind="mergesort")
    decile_slices = np.array_split(order, 10)
    decile_id_flat = np.empty(n_tot, dtype=np.int32)
    for d_idx, idxs in enumerate(decile_slices):
        decile_id_flat[idxs] = d_idx
    decile_id_2d = decile_id_flat.reshape(n_win, seq_len)

    deciles: list[dict[str, Any]] = []
    for d_idx in range(10):
        mask = decile_id_2d == d_idx
        n_d = int(mask.sum())
        d23_vals = delta_23[mask]
        h2_vals = h2_all[mask]
        kl_vals = kl32_all[mask]
        ov12_vals = ov12_mean_tok[mask]
        ov01_vals = ov01_mean_tok[mask]
        a2_d = acc2_all[mask]
        a3_d = acc3_all[mask]

        w2r = int((~a2_d & a3_d).sum())
        r2w = int((a2_d & ~a3_d).sum())
        win_sums = (delta_23 * mask).sum(axis=1)
        win_cnts = mask.sum(axis=1)
        ci_d = _bootstrap_ratio_mean(win_sums, win_cnts)

        win_flip_sums = (((~acc2_all & acc3_all).astype(np.float64) - (acc2_all & ~acc3_all).astype(np.float64)) * mask).sum(axis=1)
        ci_flip = _bootstrap_ratio_mean(win_flip_sums, win_cnts)

        deciles.append({
            "decile": d_idx + 1,
            "tokens": n_d,
            "h2_min": round(float(h2_vals.min()), 4),
            "h2_max": round(float(h2_vals.max()), 4),
            "h2_mean": round(float(h2_vals.mean()), 4),
            "delta_2_to_3_mean": round(float(d23_vals.mean()), 6),
            "delta_2_to_3_ci95": ci_d,
            "frac_improved": round(float((d23_vals > 0.0).mean()), 5),
            "frac_worsened": round(float((d23_vals < 0.0).mean()), 5),
            "r2_wrong_to_r3_right": w2r,
            "r2_right_to_r3_wrong": r2w,
            "net_flip_pp": round(100.0 * float(w2r - r2w) / max(1, n_d), 3),
            "net_flip_rate_ci95": ci_flip,
            "mean_kl_p3_p2": round(float(kl_vals.mean()), 6),
            "router_overlap_0_1": round(float(ov01_vals.mean()), 5),
            "router_overlap_1_2": round(float(ov12_vals.mean()), 5),
            "rel_step_norm_2_to_3": round(float(rel_step_23[mask].mean()), 5),
        })

    # Correlation between per-layer / mean router overlap (1-2) and |Delta_23| / Delta_23
    corr_ov12_delta23 = float(np.corrcoef(ov12_mean_tok.reshape(-1), delta_23.reshape(-1))[0, 1])
    corr_ov12_kl32 = float(np.corrcoef(ov12_mean_tok.reshape(-1), kl32_all.reshape(-1))[0, 1])
    corr_h2_delta23 = float(np.corrcoef(h2_all.reshape(-1), delta_23.reshape(-1))[0, 1])

    # Bin by Router 1-2 overlap buckets (<0.5 vs 0.5 vs >0.5 across layers)
    ov_buckets = []
    for lbl, lo, hi in [("low_lt_0.5", -0.01, 0.4999), ("mid_0.5_to_0.75", 0.5, 0.7501), ("high_gt_0.75", 0.7501, 1.01)]:
        m_ov = (ov12_mean_tok >= lo) & (ov12_mean_tok <= hi)
        cnt = int(m_ov.sum())
        ov_buckets.append({
            "bucket": lbl,
            "tokens": cnt,
            "share_pct": round(100.0 * cnt / max(1, n_tot), 2),
            "mean_delta_2_to_3": round(float(delta_23[m_ov].mean()), 6) if cnt > 0 else 0.0,
            "mean_kl_p3_p2": round(float(kl32_all[m_ov].mean()), 6) if cnt > 0 else 0.0,
            "mean_h2": round(float(h2_all[m_ov].mean()), 4) if cnt > 0 else 0.0,
        })

    return {
        "overall": overall,
        "entropy_deciles": deciles,
        "correlations": {
            "corr_router_ov12_vs_delta23": round(corr_ov12_delta23, 5),
            "corr_router_ov12_vs_kl32": round(corr_ov12_kl32, 5),
            "corr_h2_vs_delta23": round(corr_h2_delta23, 5),
        },
        "router_overlap_buckets": ov_buckets,
    }


def run_diagnostic_2(device: str) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("DIAGNOSTIC 2: 2B R=2 -> R=3 Token-Level Entropy-Decile & Router Overlap", flush=True)
    print("=" * 80, flush=True)

    stage2_ckpt = ROOT / "runs" / "diffloop_2b_h100" / "ckpt_stage2_32k" / "model-final-step-00002140-mixed_bf16.pt"
    v5_ckpt = ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ckpt_post4_consolidated_final.pt"
    ja_bin = ROOT / "data" / "ja_showcase_1b" / "holdout_ja.uint16.bin"
    code_bin = ROOT / "runs" / "diffloop_2b_h100" / "ckpt_stage2_32k" / "val_code_tool.uint16.bin"

    ja_windows = _sample_fixed_windows(ja_bin, context_length=1024, num_windows=32, mode="uniform_disjoint")
    code_windows = _sample_fixed_windows(code_bin, context_length=2048, num_windows=16, mode="uniform_disjoint")

    results: dict[str, Any] = {
        "checkpoints": {
            "stage2_32k_base": str(stage2_ckpt),
            "v5_final": str(v5_ckpt),
        },
        "eval_protocol": {
            "holdout_ja": {"windows": 32, "context_length": 1024, "scored_tokens": 32_768, "sampling": "uniform_disjoint"},
            "val_code_tool": {"windows": 16, "context_length": 2048, "scored_tokens": 32_768, "sampling": "uniform_disjoint"},
        },
        "models": {},
    }

    for label, ckpt_p in [("stage2_32k_base", stage2_ckpt), ("v5_final", v5_ckpt)]:
        print(f"  [Diag2] Loading `{label}`...", flush=True)
        model = _load_2b_checkpoint(
            ckpt_p,
            device=device,
            mixed_bf16=True,
            offload_engram=True,
            trainable=False,
            checkpoint_loops=False,
        )
        model.eval()
        try:
            print(f"  [Diag2] Running `{label}` on `holdout_ja` (32 x 1024)...", flush=True)
            ja_res = _eval_2b_loop_decomposition(model, ja_windows, device=device, batch_size=2)
            print(f"  [Diag2] Running `{label}` on `val_code_tool` (16 x 2048)...", flush=True)
            code_res = _eval_2b_loop_decomposition(model, code_windows, device=device, batch_size=1)
            results["models"][label] = {
                "holdout_ja": ja_res,
                "val_code_tool": code_res,
            }
        finally:
            _free_gpu(model)

    return results


# ---------------------------------------------------------------------------
# Diagnostic 3: 100M 1G Diff-AttnRes Signed-Weight Clipping & Momentum Probe
# ---------------------------------------------------------------------------

class _DiffAttnResTelemetry:
    def __init__(self, num_sites: int) -> None:
        self.num_sites = num_sites
        self.tok_counts = np.zeros(num_sites, dtype=np.int64)
        self.lam_vals = np.zeros(num_sites, dtype=np.float64)
        self.neg_mass_sums = np.zeros(num_sites, dtype=np.float64)
        self.has_neg_sums = np.zeros(num_sites, dtype=np.float64)
        self.cos_step_sums = np.zeros(num_sites, dtype=np.float64)
        self.cos_stem_sums = np.zeros(num_sites, dtype=np.float64)
        self.src_neg_mass = [np.zeros(s + 1, dtype=np.float64) for s in range(num_sites)]
        self.src_signed_w = [np.zeros(s + 1, dtype=np.float64) for s in range(num_sites)]
        self.src_alpha_pos = [np.zeros(s + 1, dtype=np.float64) for s in range(num_sites)]
        self.src_alpha_neg = [np.zeros(s + 1, dtype=np.float64) for s in range(num_sites)]

    def record(
        self,
        site_idx: int,
        lam_scalar: float,
        w_full: torch.Tensor,
        alpha_pos: torch.Tensor,
        alpha_neg: torch.Tensor,
        bank: list[torch.Tensor],
    ) -> None:
        s_len, bsz, seq_len = w_full.shape
        n_tok = bsz * seq_len
        self.tok_counts[site_idx] += n_tok
        self.lam_vals[site_idx] = lam_scalar

        neg_part = (-w_full).clamp(min=0.0)
        self.neg_mass_sums[site_idx] += float(neg_part.sum(dim=0).sum().item())
        self.has_neg_sums[site_idx] += float((w_full.min(dim=0).values < 0.0).float().sum().item())
        self.src_neg_mass[site_idx][:s_len] += neg_part.sum(dim=(1, 2)).cpu().numpy()
        self.src_signed_w[site_idx][:s_len] += w_full.sum(dim=(1, 2)).cpu().numpy()
        self.src_alpha_pos[site_idx][:s_len] += alpha_pos.sum(dim=(1, 2)).cpu().numpy()
        self.src_alpha_neg[site_idx][:s_len] += alpha_neg.sum(dim=(1, 2)).cpu().numpy()

        if s_len >= 2:
            v_stack = torch.stack([h.float() for h in bank], dim=0)  # (S, B, T, C)
            h_pos = torch.einsum("sbt,sbtc->btc", alpha_pos, v_stack)
            h_neg = torch.einsum("sbt,sbtc->btc", alpha_neg, v_stack)
            diff_corr = h_pos - h_neg
            step_vec = v_stack[-1] - v_stack[-2]
            stem_vec = v_stack[-1] - v_stack[0]
            cos_step = F.cosine_similarity(diff_corr, step_vec, dim=-1, eps=1e-8)
            cos_stem = F.cosine_similarity(diff_corr, stem_vec, dim=-1, eps=1e-8)
            self.cos_step_sums[site_idx] += float(cos_step.sum().item())
            self.cos_stem_sums[site_idx] += float(cos_stem.sum().item())

    def summarize(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for s in range(self.num_sites):
            cnt = int(self.tok_counts[s])
            if cnt == 0:
                continue
            neg_by_src = (self.src_neg_mass[s] / cnt).tolist()
            w_by_src = (self.src_signed_w[s] / cnt).tolist()
            ap_by_src = (self.src_alpha_pos[s] / cnt).tolist()
            an_by_src = (self.src_alpha_neg[s] / cnt).tolist()
            max_neg_src = int(np.argmax(neg_by_src))
            rows.append({
                "site_idx": s,
                "num_states": s + 1,
                "tokens": cnt,
                "lambda_s": round(float(self.lam_vals[s]), 5),
                "mean_neg_mass": round(float(self.neg_mass_sums[s] / cnt), 5),
                "frac_tokens_with_neg": round(float(self.has_neg_sums[s] / cnt), 5),
                "most_neg_source_idx": max_neg_src,
                "most_neg_source_mass": round(float(neg_by_src[max_neg_src]), 5),
                "cos_diff_vs_last_step_A_s": round(float(self.cos_step_sums[s] / cnt), 5),
                "cos_diff_vs_stem_erasure": round(float(self.cos_stem_sums[s] / cnt), 5),
                "per_source_neg_mass": [round(float(x), 5) for x in neg_by_src],
                "per_source_mean_w": [round(float(x), 5) for x in w_by_src],
                "per_source_alpha_pos": [round(float(x), 5) for x in ap_by_src],
                "per_source_alpha_neg": [round(float(x), 5) for x in an_by_src],
            })
        return rows


@contextmanager
def _patch_diff_attn_res_readout(
    model: DiffLoopLM,
    *,
    readout_mode: str,  # "full" | "clip_nonneg" | "pos_branch_only"
    telemetry: _DiffAttnResTelemetry | None = None,
) -> Iterator[None]:
    assert isinstance(model.residuals, DepthResidualRouter)
    router = model.residuals
    if router.mode != "diff_attn_res":
        yield
        return

    saved_read = router.__dict__.get("read")

    def _custom_read(
        self_r: DepthResidualRouter,
        bank: list[torch.Tensor],
        normed_keys: list[torch.Tensor],
        site_idx: int,
        collect_stats: bool = True,
        workspace: Any = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self_r.mode == "standard" or len(bank) == 1:
            return bank[-1], {}
        num_states = len(bank)
        v_stack = torch.stack(bank, dim=0)
        k_stack = torch.stack(normed_keys, dim=0)
        inv_sqrt_d = 1.0 / math.sqrt(self_r.dim)

        assert self_r.q_pos is not None and self_r.pos_lag_bias is not None
        assert self_r.q_neg is not None and self_r.neg_lag_bias is not None and self_r.lambda_logit is not None

        q_p = self_r.q_pos[site_idx].to(dtype=k_stack.dtype)
        logits_pos = torch.einsum("sbtc,c->sbt", k_stack, q_p).float() * inv_sqrt_d
        logits_pos = logits_pos + self_r.pos_lag_bias[site_idx, :num_states].float().view(num_states, 1, 1)
        alpha_pos = F.softmax(logits_pos, dim=0)

        q_n = self_r.q_neg[site_idx].to(dtype=k_stack.dtype)
        logits_neg = torch.einsum("sbtc,c->sbt", k_stack, q_n).float() * inv_sqrt_d
        logits_neg = logits_neg + self_r.neg_lag_bias[site_idx, :num_states].float().view(num_states, 1, 1)
        alpha_neg = F.softmax(logits_neg, dim=0)

        lam = self_r.lambda_max * torch.sigmoid(self_r.lambda_logit[site_idx].float())
        w_full = (alpha_pos - lam * alpha_neg) / (1.0 - lam)

        if telemetry is not None:
            telemetry.record(site_idx, float(lam.detach().item()), w_full.detach(), alpha_pos.detach(), alpha_neg.detach(), bank)

        if readout_mode == "full":
            weights = w_full
        elif readout_mode == "clip_nonneg":
            w_nn = w_full.clamp(min=0.0)
            weights = w_nn / w_nn.sum(dim=0, keepdim=True).clamp_min(1e-12)
        elif readout_mode == "pos_branch_only":
            weights = alpha_pos
        else:
            raise ValueError(f"Unknown readout_mode: {readout_mode}")

        out = torch.einsum("sbt,sbtc->btc", weights.to(dtype=v_stack.dtype), v_stack)
        return out, {}

    try:
        router.read = types.MethodType(_custom_read, router)  # type: ignore[method-assign]
        yield
    finally:
        if saved_read is None:
            router.__dict__.pop("read", None)
        else:
            router.__dict__["read"] = saved_read


def _eval_100m_fresh_and_copy(
    model: DiffLoopLM,
    fresh_windows: np.ndarray,
    val_tokens: np.ndarray,
    *,
    device: str,
    label: str,
) -> dict[str, Any]:
    win_res = _eval_windows_per_token_nll(
        model,
        fresh_windows,
        device=device,
        active_loops=None,
        batch_size=4,
        logit_chunk_tokens=512,
        return_per_token=False,
    )
    wl = win_res["win_losses"]
    copy_res = eval_long_context_and_copy_retrieval(
        {label: (model, None)},
        val_tokens,
        device,
        num_batches=24,
        batch_size=2,
    )
    return {
        "fresh_win_losses": wl,
        "fresh_nll": round(float(wl.mean()), 5),
        "fresh_ppl": round(float(math.exp(min(20.0, float(wl.mean())))), 3),
        "fresh_ci95": bootstrap_ci(wl),
        "copy_1400tok": copy_res["long_range_copy_retrieval_1400tok"][label],
        "ctx2048_buckets": copy_res["ctx2048_position_buckets"][label],
    }


def run_diagnostic_3(device: str) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("DIAGNOSTIC 3: 100M 1G Diff-AttnRes Signed-Weight Clipping & Momentum Alignment", flush=True)
    print("=" * 80, flush=True)

    token_bin = Path(r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin")
    _, tok_name = load_and_verify_llama_tokenizer(token_bin)
    full_tokens = np.memmap(token_bin, dtype=np.uint16, mode="r")
    val_tokens = full_tokens[-2_000_000:]
    fresh_windows, fresh_meta = build_disjoint_fresh_holdout(
        val_tokens,
        context_length=512,
        num_windows=256,
        selection_seed=20260629,
        selection_batches=64,
        selection_batch_size=2,
        fresh_seed=20260901,
    )

    ckpts = OrderedDict([
        ("fox_tala", ROOT / "runs" / "round3a_100m" / "fox_tala" / "model-final-step-00012208.pt"),
        ("pos_attn_res_fox_tala", ROOT / "runs" / "round4b_100m" / "pos_attn_res_fox_tala" / "model-final-step-00012208.pt"),
        ("r9a_fused_turbo_base", ROOT / "runs" / "round9_100m" / "r9a_fused_turbo_base" / "model-final-step-00012208.pt"),
    ])

    model_results: dict[str, Any] = {}
    win_losses_map: dict[str, np.ndarray] = {}

    for m_name, ckpt_p in ckpts.items():
        print(f"  [Diag3] Loading `{m_name}`...", flush=True)
        model = load_checkpoint(ckpt_p, device)
        try:
            assert isinstance(model.residuals, DepthResidualRouter)
            if model.residuals.mode == "attn_res":
                res = _eval_100m_fresh_and_copy(model, fresh_windows, val_tokens, device=device, label=m_name)
                wl = res.pop("fresh_win_losses")
                win_losses_map[m_name] = wl
                model_results[m_name] = {
                    "checkpoint": str(ckpt_p),
                    "residual_mode": "attn_res",
                    "modes": {"full": res},
                }
            else:
                # Parity check: native Triton read vs Python `full` wrapper on first 2 windows
                native_chk = _eval_windows_per_token_nll(
                    model, fresh_windows[:2], device=device, active_loops=None, batch_size=2
                )["win_losses"]
                with _patch_diff_attn_res_readout(model, readout_mode="full"):
                    wrap_chk = _eval_windows_per_token_nll(
                        model, fresh_windows[:2], device=device, active_loops=None, batch_size=2
                    )["win_losses"]
                parity_diff = float(np.abs(native_chk - wrap_chk).max())
                print(f"  [Diag3] `{m_name}` Triton-vs-PyTorch wrapper parity max |ΔNLL| = {parity_diff:.6f}", flush=True)

                modes_out: dict[str, Any] = {}
                tel_fresh = _DiffAttnResTelemetry(model.num_read_sites)
                for mode_k in ("full", "clip_nonneg", "pos_branch_only"):
                    print(f"    Evaluating `{m_name}` mode=`{mode_k}`...", flush=True)
                    tel = tel_fresh if mode_k == "full" else None
                    with _patch_diff_attn_res_readout(model, readout_mode=mode_k, telemetry=tel):
                        # When collecting telemetry on fresh_windows, run fresh eval first, then copy separately so fresh telemetry stays pure!
                        win_res = _eval_windows_per_token_nll(
                            model,
                            fresh_windows,
                            device=device,
                            active_loops=None,
                            batch_size=4,
                            logit_chunk_tokens=512,
                            return_per_token=False,
                        )
                    wl = win_res["win_losses"]
                    key_full = f"{m_name}:{mode_k}"
                    win_losses_map[key_full] = wl

                    # Collect copy / ctx2048 retrieval cleanly without mixing telemetry into fresh_holdout stats
                    with _patch_diff_attn_res_readout(model, readout_mode=mode_k, telemetry=None):
                        copy_res = eval_long_context_and_copy_retrieval(
                            {key_full: (model, None)},
                            val_tokens,
                            device,
                            num_batches=24,
                            batch_size=2,
                        )
                    modes_out[mode_k] = {
                        "fresh_nll": round(float(wl.mean()), 5),
                        "fresh_ppl": round(float(math.exp(min(20.0, float(wl.mean())))), 3),
                        "fresh_ci95": bootstrap_ci(wl),
                        "copy_1400tok": copy_res["long_range_copy_retrieval_1400tok"][key_full],
                        "ctx2048_buckets": copy_res["ctx2048_position_buckets"][key_full],
                    }

                model_results[m_name] = {
                    "checkpoint": str(ckpt_p),
                    "residual_mode": model.residuals.mode,
                    "triton_vs_wrapper_max_delta_nll": round(parity_diff, 7),
                    "modes": modes_out,
                    "telemetry_fresh_holdout": tel_fresh.summarize(),
                }
        finally:
            _free_gpu(model)

    # Paired bootstrap comparisons across 256 fresh windows
    paired: dict[str, Any] = {}
    for m_name in ("fox_tala", "r9a_fused_turbo_base"):
        w_full = win_losses_map[f"{m_name}:full"]
        w_clip = win_losses_map[f"{m_name}:clip_nonneg"]
        w_pos = win_losses_map[f"{m_name}:pos_branch_only"]
        paired[m_name] = {
            "clip_nonneg_minus_full": bootstrap_ci(w_clip - w_full),
            "pos_branch_only_minus_full": bootstrap_ci(w_pos - w_full),
            "pos_branch_only_minus_clip_nonneg": bootstrap_ci(w_pos - w_clip),
        }
    paired["pos_attn_res_trained_minus_fox_tala_full"] = bootstrap_ci(
        win_losses_map["pos_attn_res_fox_tala"] - win_losses_map["fox_tala:full"]
    )
    paired["pos_attn_res_trained_minus_fox_tala_pos_branch"] = bootstrap_ci(
        win_losses_map["pos_attn_res_fox_tala"] - win_losses_map["fox_tala:pos_branch_only"]
    )

    return {
        "tokenizer": tok_name,
        "fresh_holdout_meta": fresh_meta,
        "models": model_results,
        "paired_fresh_bootstrap": paired,
    }


# ---------------------------------------------------------------------------
# Diagnostic 4: Same-GPU RTX 4090 2B Decode Throughput & Memory Calibration
# ---------------------------------------------------------------------------

def _prime_gpu_p0(device: str) -> None:
    if not device.startswith("cuda"):
        return
    a = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
    b = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
    for _ in range(64):
        c = a @ b
    torch.cuda.synchronize()
    del a, b, c
    torch.cuda.empty_cache()


@torch.no_grad()
def _benchmark_2b_checkpoint_on_4090(
    ckpt_path: Path,
    val_ja_bin: Path,
    *,
    device: str,
    loops_to_test: tuple[int, ...],
    offload_modes: tuple[bool, ...],
    warmup_decode_steps: int = 16,
    decode_steps: int = 128,
    decode_repeats: int = 5,
) -> dict[str, Any]:
    mm_ja = np.memmap(val_ja_bin, dtype=np.uint16, mode="r")
    p2048 = torch.from_numpy(np.asarray(mm_ja[:2048], dtype=np.int64)).unsqueeze(0).to(device=device)
    p512 = torch.from_numpy(np.asarray(mm_ja[:512], dtype=np.int64)).unsqueeze(0).to(device=device)

    out: dict[str, Any] = {}
    for offload_flag in offload_modes:
        mode_key = "cpu_pinned_offload_engram" if offload_flag else "gpu_resident_engram"
        print(f"    [Diag4] Loading {ckpt_path.name} ({mode_key})...", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = _load_2b_checkpoint(
            ckpt_path,
            device=device,
            mixed_bf16=False,
            offload_engram=offload_flag,
            trainable=False,
            checkpoint_loops=False,
        )
        model.eval()
        model_vram_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3)
        by_loop: dict[str, Any] = {}

        try:
            for r_val in loops_to_test:
                _prime_gpu_p0(device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                sess = IncrementalDecodeSession(
                    model,
                    batch_size=1,
                    max_seq_len=3072,
                    active_loops=r_val,
                    dtype=torch.bfloat16,
                    device=device,
                    offload_engram_to_cpu=offload_flag,
                    use_cuda_graph=True,
                )
                # Warm prefill + CUDA Graph capture + warm decode steps
                _ = sess.prefill(p2048, last_token_only=True)
                lg_w = sess.prefill(p512, last_token_only=True)
                nxt_w = lg_w[:, -1:].argmax(dim=-1)
                for _ in range(warmup_decode_steps):
                    lg_w = sess.decode_step(nxt_w)
                    nxt_w = lg_w[:, -1:].argmax(dim=-1)
                torch.cuda.synchronize()
                steady_alloc_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3)

                # Prefill 2048 speed
                pf_times: list[float] = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    _ = sess.prefill(p2048, last_token_only=True)
                    torch.cuda.synchronize()
                    pf_times.append(time.perf_counter() - t0)
                med_pf = float(np.median(pf_times))

                # Decode 128 greedy steps after 512-token prefill (exact protocol of public_benchmark_results)
                torch.cuda.reset_peak_memory_stats()
                dec_times: list[float] = []
                for _ in range(decode_repeats):
                    lg_d = sess.prefill(p512, last_token_only=True)
                    nxt = lg_d[:, -1:].argmax(dim=-1)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(decode_steps):
                        lg_d = sess.decode_step(nxt)
                        nxt = lg_d[:, -1:].argmax(dim=-1)
                    torch.cuda.synchronize()
                    dec_times.append(time.perf_counter() - t0)

                tps_trials = [decode_steps / max(1e-6, dt) for dt in dec_times]
                med_dt = float(np.median(dec_times))
                med_tps = decode_steps / max(1e-6, med_dt)
                peak_dec_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                graph_captured = bool(sess._cuda_graph is not None)
                del sess
                torch.cuda.empty_cache()

                # 32k KV + FoX cache allocation & memory check
                torch.cuda.reset_peak_memory_stats()
                sess32 = IncrementalDecodeSession(
                    model,
                    batch_size=1,
                    max_seq_len=32768,
                    active_loops=r_val,
                    dtype=torch.bfloat16,
                    device=device,
                    offload_engram_to_cpu=offload_flag,
                    use_cuda_graph=False,
                )
                cb32 = sess32.cache_bytes()
                lg32 = sess32.prefill(p512, last_token_only=True)
                _ = sess32.decode_step(lg32[:, -1:].argmax(dim=-1))
                torch.cuda.synchronize()
                alloc_32k_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3)
                peak_32k_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                del sess32, lg32
                torch.cuda.empty_cache()

                by_loop[f"R{r_val}"] = {
                    "loops": r_val,
                    "cuda_graph_captured": graph_captured,
                    "prefill_2048_tok_per_sec": round(2048.0 / max(1e-6, med_pf), 1),
                    "decode_128_tok_per_sec_median": round(med_tps, 2),
                    "decode_128_ms_per_tok_median": round(1000.0 * med_dt / decode_steps, 3),
                    "decode_128_tok_per_sec_trials": [round(x, 2) for x in tps_trials],
                    "steady_allocated_vram_gib": steady_alloc_gib,
                    "peak_decode_vram_gib": peak_dec_gib,
                    "cache_32k": {
                        "pure_kv_mib": round(cb32["kv_cache_bytes_total"] / (1024 ** 2), 2),
                        "fox_decay_mib": round(cb32["fox_decay_bytes_total"] / (1024 ** 2), 2),
                        "total_cache_mib": round(cb32["total_cache_bytes"] / (1024 ** 2), 2),
                        "total_bytes_per_token": int(cb32["total_bytes_per_token"]),
                        "allocated_vram_with_32k_cache_gib": alloc_32k_gib,
                        "peak_vram_with_32k_cache_gib": peak_32k_gib,
                    },
                }
                print(
                    f"      R={r_val} ({mode_key}): {med_tps:.2f} tok/s ({1000.0*med_dt/decode_steps:.2f} ms/tok) | "
                    f"alloc={steady_alloc_gib:.3f} GiB | 32k_cache={by_loop[f'R{r_val}']['cache_32k']['total_cache_mib']:.1f} MiB",
                    flush=True,
                )

            out[mode_key] = {
                "offload_engram_to_cpu": offload_flag,
                "model_vram_gib": model_vram_gib,
                "by_loop": by_loop,
            }
        finally:
            _free_gpu(model)

    return out


def run_diagnostic_4(device: str) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print("DIAGNOSTIC 4: Same-GPU (RTX 4090) 2B CUDA-Graph Decode & Memory Calibration", flush=True)
    print("=" * 80, flush=True)

    if not device.startswith("cuda"):
        return {"skipped": True}

    v5_ckpt = ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ckpt_post4_consolidated_final.pt"
    stage2_ckpt = ROOT / "runs" / "diffloop_2b_h100" / "ckpt_stage2_32k" / "model-final-step-00002140-mixed_bf16.pt"
    val_ja_bin = ROOT / "runs" / "diffloop_2b_h100" / "ckpt_stage2_32k" / "val_ja.uint16.bin"

    gpu_name = torch.cuda.get_device_name(0)
    print(f"  [Diag4] GPU: {gpu_name}", flush=True)

    v5_res = _benchmark_2b_checkpoint_on_4090(
        v5_ckpt,
        val_ja_bin,
        device=device,
        loops_to_test=(1, 2, 3),
        offload_modes=(False, True),
    )
    s2_res = _benchmark_2b_checkpoint_on_4090(
        stage2_ckpt,
        val_ja_bin,
        device=device,
        loops_to_test=(2,),
        offload_modes=(False, True),
    )

    return {
        "gpu_name": gpu_name,
        "protocol": "prefill=512, greedy_decode=128, batch_size=1, dtype=bfloat16, use_cuda_graph=True, repeats=5",
        "v5_final": v5_res,
        "stage2_32k_base_calibration": s2_res,
    }


# ---------------------------------------------------------------------------
# Markdown Report Renderer
# ---------------------------------------------------------------------------

def render_diagnostics_report(payload: dict[str, Any]) -> str:
    lines: list[str] = [
        "# DiffLoopLM Technical Report — High-Leverage Saved-Checkpoint Diagnostics",
        "",
        f"- **GPU**: `{payload['gpu_name']}` | **External CUDA PIDs**: `before={payload['gpu_contention']['before']}, after={payload['gpu_contention']['after']}`",
        f"- **H100 Read-Only Base Integrity (`4/4` SHA256 + ReadOnly)**: `pre={payload['h100_base_integrity_pre_ok']}, post={payload['h100_base_integrity_post_ok']}`",
        f"- **Total Wall-Clock**: `{payload['total_wall_sec']:.1f}s`",
        "",
    ]

    if "diagnostic_1" in payload:
        d1 = payload["diagnostic_1"]
        lines.extend([
            "## Diagnostic 1: `1B` `Engram × Bridge` `2×2` Leave-One-Out + Frequency Decomposition + MQAR",
            "",
            "### 1A. Holdout NLL / BPB & MQAR across All Conditions",
            "",
            "| Model / Condition | `holdout_ja` NLL (`BPB`) | `holdout_en` NLL (`BPB`) | `holdout_code` NLL (`BPB`) | `JA-MQAR` `d256 / d1024` Exact | `JA-AD-MQAR` `d256 / d1024` Exact |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        ordered_labels = [
            "modern12l",
            "v1_r1", "v1_r2", "v1_r3",
            "v2_r1_full", "v2_r1_noE",
            "v2_r2_full", "v2_r2_noE", "v2_r2_noB", "v2_r2_noEB",
            "v2_r3_full", "v2_r3_noE", "v2_r3_noB", "v2_r3_noEB",
        ]
        ho = d1["holdout_metrics"]
        mg = d1["ja_general_mqar"]
        mad = d1["ja_ad_mqar"]
        for lbl in ordered_labels:
            if lbl not in ho["ja"]:
                continue
            ja_s = ho["ja"][lbl]
            en_s = ho["en"][lbl]
            cd_s = ho["code"][lbl]
            g256 = 100.0 * mg["d256"][lbl]["exact_acc"]
            g1024 = 100.0 * mg["d1024"][lbl]["exact_acc"]
            a256 = 100.0 * mad["d256"][lbl]["exact_acc"]
            a1024 = 100.0 * mad["d1024"][lbl]["exact_acc"]
            lines.append(
                f"| `{lbl}` | {ja_s['nll']:.5f} (`{ja_s['bpb']:.5f}`) | "
                f"{en_s['nll']:.5f} (`{en_s['bpb']:.5f}`) | "
                f"{cd_s['nll']:.5f} (`{cd_s['bpb']:.5f}`) | "
                f"{g256:.1f}% / {g1024:.1f}% | {a256:.1f}% / {a1024:.1f}% |"
            )
        lines.extend(["", "### 1B. `2×2` Leave-One-Out Causal Effects (`Δ = L_ablated - L_full`, 95% Paired Bootstrap CI)", ""])
        lines.append("| Domain | Loop | `Δ_E = L_{-E} - L_full` | `Δ_B = L_{-B} - L_full` | `Δ_{EB} = L_{-E-B} - L_full` | `I_{EB} = L_{-E-B} - L_{-E} - L_{-B} + L_full` |")
        lines.append("|---|---|---|---|---|---|")
        for dom in ("ja", "en", "code"):
            for r_k in ("R2", "R3"):
                a = d1["attribution_2x2"][dom][r_k]
                def _fmt_ci(c: dict[str, float]) -> str:
                    return f"`{c['mean']:+.5f}` `[{c['ci95_low']:+.5f}, {c['ci95_high']:+.5f}]`"
                lines.append(
                    f"| `{dom}` | `{r_k}` | {_fmt_ci(a['delta_E'])} | {_fmt_ci(a['delta_B'])} | {_fmt_ci(a['delta_EB'])} | {_fmt_ci(a['interaction_I_EB'])} |"
                )

        lines.extend(["", "### 1C. `holdout_ja` `Δ_E` Unigram Rank & `(t-1, t)` / `(t-2, t-1)` 2-Gram Frequency Decomposition (`R=2`)", ""])
        fd_r2 = d1["engram_frequency_decomposition_ja"]["R2"]
        for title, key in [
            ("Unigram Rank Tiers (Target `y_t`)", "by_unigram_rank_target"),
            ("Prediction 2-Gram `(t-1, t)` Frequency", "by_pred_bigram_t_minus_1_to_t"),
            ("Engram-Lookup 2-Gram `(t-2, t-1)` Frequency", "by_engram_lookup_bigram_t_minus_2_to_t_minus_1"),
        ]:
            blk = fd_r2[key]
            lines.append(f"**{title}** (Total `Δ_E = {blk['overall_delta_E']:+.5f}`, Sum weighted = `{blk['sum_weighted_contribs']:+.5f}`):")
            lines.append("")
            lines.append("| Tier / Bucket | Tokens (`%`) | `L_full` | `L_{-E}` | `Δ_E` Tier Mean (95% CI) | Weighted Contrib | Share of `Δ_E` |")
            lines.append("|---|---:|---:|---:|---|---:|---:|")
            for row in blk["tiers"]:
                ci = row["delta_E_ci95"]
                lines.append(
                    f"| `{row['tier']}` | {row['tokens']:,} (`{row['token_share_pct']:.1f}%`) | "
                    f"{row['nll_full']:.4f} | {row['nll_no_engram']:.4f} | "
                    f"`{ci['mean']:+.5f}` `[{ci['ci95_low']:+.5f}, {ci['ci95_high']:+.5f}]` | "
                    f"`{row['weighted_contrib']:+.5f}` | `{row['share_of_total_delta_pct']:.1f}%` |"
                )
            lines.append("")

    if "diagnostic_2" in payload:
        d2 = payload["diagnostic_2"]
        lines.extend([
            "## Diagnostic 2: `2B` `R=2 -> R=3` Token-Level Entropy-Decile Marginal Utility & Router Overlap",
            "",
        ])
        for m_lbl, m_data in d2["models"].items():
            for ds_lbl in ("holdout_ja", "val_code_tool"):
                ov = m_data[ds_lbl]["overall"]
                lines.extend([
                    f"### `{m_lbl}` on `{ds_lbl}` (`N={ov['scored_tokens']:,}` tokens)",
                    f"- NLL `R1/R2/R3`: `{ov['nll_r1']:.5f} / {ov['nll_r2']:.5f} / {ov['nll_r3']:.5f}` | "
                    f"`Δ^{{1->2}} = {ov['delta_logp_1_to_2']['mean']:+.5f}` | `Δ^{{2->3}} = {ov['delta_logp_2_to_3']['mean']:+.5f}` "
                    f"`[{ov['delta_logp_2_to_3']['ci95_low']:+.5f}, {ov['delta_logp_2_to_3']['ci95_high']:+.5f}]`",
                    f"- Improved / Worsened (`Δ^{{2->3}}`): `{100*ov['frac_improved_2_to_3']:.2f}%` / `{100*ov['frac_worsened_2_to_3']:.2f}%` | "
                    f"Top-1 Flips (`R2W->R3R` / `R2R->R3W`): `{ov['flip_r2_wrong_to_r3_right']}` / `{ov['flip_r2_right_to_r3_wrong']}` | "
                    f"Mean `D_KL(p3||p2)={ov['mean_kl_r3_to_r2']:.5f}`",
                    f"- Hidden Rel Step Norm (`1->2` vs `2->3`): `{ov['hidden_rel_step_norm_1_to_2']:.4f}` vs `{ov['hidden_rel_step_norm_2_to_3']:.4f}` | "
                    f"Router Overlap (`0-1` vs `1-2`): `{ov['router_overlap_0_1_mean']:.4f}` vs `{ov['router_overlap_1_2_mean']:.4f}`",
                    "",
                    "| Decile | `H^(2)` Mean `[min, max]` | `Δ^{2->3}` (95% Paired CI) | Improved `%` | Net Top-1 Flip (`pp`) | `D_KL(p3||p2)` | Router `1-2` Overlap |",
                    "|---:|---:|---|---:|---:|---:|---:|",
                ])
                for dec in m_data[ds_lbl]["entropy_deciles"]:
                    ci = dec["delta_2_to_3_ci95"]
                    lines.append(
                        f"| D{dec['decile']} | {dec['h2_mean']:.3f} `[{dec['h2_min']:.2f}, {dec['h2_max']:.2f}]` | "
                        f"`{ci['mean']:+.5f}` `[{ci['ci95_low']:+.5f}, {ci['ci95_high']:+.5f}]` | "
                        f"{100*dec['frac_improved']:.1f}% | {dec['net_flip_pp']:+.2f} | "
                        f"{dec['mean_kl_p3_p2']:.5f} | {dec['router_overlap_1_2']:.4f} |"
                    )
                lines.append("")

    if "diagnostic_3" in payload:
        d3 = payload["diagnostic_3"]
        lines.extend([
            "## Diagnostic 3: `100M` `1G Diff-AttnRes` Signed-Weight Clipping & Momentum Alignment Probe",
            "",
            "| Model | Mode | Fresh Holdout NLL (95% CI) | `1,400`-tok Intra-Doc Copy Acc (`NLL`) | `1,400`-tok Cross-EOS Acc |",
            "|---|---|---|---:|---:|",
        ])
        for m_name, m_info in d3["models"].items():
            for mode_k, mr in m_info["modes"].items():
                ci = mr["fresh_ci95"]
                cp = mr["copy_1400tok"]
                lines.append(
                    f"| `{m_name}` | `{mode_k}` | {mr['fresh_nll']:.5f} `[{ci['ci95_low']:.5f}, {ci['ci95_high']:.5f}]` | "
                    f"**{100*cp['intra_doc_1400tok_top1_acc']:.2f}%** (`{cp['intra_doc_1400tok_nll']:.4f}`) | "
                    f"{100*cp['cross_eos_1400tok_top1_acc']:.2f}% |"
                )
        lines.append("")
        lines.append("### 3B. Paired Bootstrap Comparisons (`256 × 512` Disjoint Fresh Holdout)")
        lines.append("")
        for k_p, c_p in d3["paired_fresh_bootstrap"].items():
            if "mean" in c_p:
                lines.append(f"- `{k_p}`: `{c_p['mean']:+.5f}` `[{c_p['ci95_low']:+.5f}, {c_p['ci95_high']:+.5f}]`")
            else:
                for sub_k, sub_c in c_p.items():
                    lines.append(f"- `{k_p} / {sub_k}`: `{sub_c['mean']:+.5f}` `[{sub_c['ci95_low']:+.5f}, {sub_c['ci95_high']:+.5f}]`")
        lines.append("")

        for m_name in ("fox_tala", "r9a_fused_turbo_base"):
            tel_rows = d3["models"][m_name]["telemetry_fresh_holdout"]
            lines.extend([
                f"### 3C. Per-Site Internal Telemetry (`{m_name}`, Fresh Holdout `N=131,072` tokens)",
                "",
                "| Site `s` | States | `λ_s` | Mean Neg Mass `m_-` | `P(min w < 0)` | Most-Neg Src `i` (`m_{-,i}`) | `A_s = cos(h_+ - h_-, h_s - h_{s-1})` | `cos(h_+ - h_-, h_s - h_0)` |",
                "|---:|---:|---:|---:|---:|---|---:|---:|",
            ])
            for r in tel_rows:
                lines.append(
                    f"| s={r['site_idx']} | {r['num_states']} | {r['lambda_s']:.4f} | {r['mean_neg_mass']:.4f} | "
                    f"{100*r['frac_tokens_with_neg']:.1f}% | `i={r['most_neg_source_idx']}` (`{r['most_neg_source_mass']:.4f}`) | "
                    f"**{r['cos_diff_vs_last_step_A_s']:+.4f}** | **{r['cos_diff_vs_stem_erasure']:+.4f}** |"
                )
            lines.append("")

    if "diagnostic_4" in payload and not payload["diagnostic_4"].get("skipped"):
        d4 = payload["diagnostic_4"]
        lines.extend([
            f"## Diagnostic 4: Same-GPU (`{d4['gpu_name']}`) `2B` CUDA-Graph Decode & Memory Calibration",
            "",
            "| Checkpoint | Engram Placement | Loop `R` | Median Decode (`tok/s`) | Latency (`ms/tok`) | Steady VRAM (`GiB`) | Peak Decode (`GiB`) | `32k` KV+FoX Cache (`MiB`) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for m_lbl, m_key in [("V5 Final", "v5_final"), ("Stage-2 (32k) Base", "stage2_32k_base_calibration")]:
            m_d = d4[m_key]
            for mode_k, mode_d in m_d.items():
                for r_k, r_d in mode_d["by_loop"].items():
                    c32 = r_d["cache_32k"]
                    lines.append(
                        f"| **{m_lbl}** | `{mode_k}` | `{r_k}` | **{r_d['decode_128_tok_per_sec_median']:.2f}** | "
                        f"{r_d['decode_128_ms_per_tok_median']:.2f} | {r_d['steady_allocated_vram_gib']:.3f} | "
                        f"{r_d['peak_decode_vram_gib']:.3f} | {c32['total_cache_mib']:.1f} (`KV={c32['pure_kv_mib']:.1f}+FoX={c32['fox_decay_mib']:.1f}`) |"
                    )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Run GPT-6.3-Astra Tech Report High-Leverage Saved-Checkpoint Diagnostics.")
    p.add_argument("--out-dir", default=str(ROOT / "runs" / "tech_report_diagnostics_v1"))
    p.add_argument("--diags", default="1,2,3,4", help="Comma-separated diagnostic IDs to run (1,2,3,4).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h100_dir = ROOT / "runs" / "diffloop_2b_h100"

    ext_before = _get_external_gpu_pids() if args.device.startswith("cuda") else []
    print("[Init] Verifying H100 Read-Only Base Integrity (4/4 SHA256 + ReadOnly)...", flush=True)
    integrity_pre = _verify_h100_base_integrity(h100_dir, check_hashes=True, stage2_mixed_only=False)
    pre_ok = (len(integrity_pre) == 4) and all(v["is_readonly"] and v["verified"] for v in integrity_pre.values())
    assert pre_ok, f"H100 base integrity check failed before run: {integrity_pre}"

    diag_set = {x.strip() for x in args.diags.split(",") if x.strip()}
    payload: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0) if (args.device.startswith("cuda") and torch.cuda.is_available()) else "CPU",
        "h100_base_integrity_pre": integrity_pre,
        "h100_base_integrity_pre_ok": pre_ok,
    }

    if "1" in diag_set:
        payload["diagnostic_1"] = run_diagnostic_1(args.device)
        _free_gpu()
    if "2" in diag_set:
        payload["diagnostic_2"] = run_diagnostic_2(args.device)
        _free_gpu()
    if "3" in diag_set:
        payload["diagnostic_3"] = run_diagnostic_3(args.device)
        _free_gpu()
    if "4" in diag_set:
        payload["diagnostic_4"] = run_diagnostic_4(args.device)
        _free_gpu()

    print("\n[Final] Verifying H100 Read-Only Base Integrity (4/4 SHA256 + ReadOnly)...", flush=True)
    integrity_post = _verify_h100_base_integrity(h100_dir, check_hashes=True, stage2_mixed_only=False)
    post_ok = (len(integrity_post) == 4) and all(v["is_readonly"] and v["verified"] for v in integrity_post.values())
    assert post_ok, f"H100 base integrity check failed after run: {integrity_post}"

    ext_after = _get_external_gpu_pids() if args.device.startswith("cuda") else []
    payload["h100_base_integrity_post"] = integrity_post
    payload["h100_base_integrity_post_ok"] = post_ok
    payload["gpu_contention"] = {"before": ext_before, "after": ext_after}
    payload["total_wall_sec"] = round(time.time() - t0, 2)

    json_path = out_dir / "diagnostics_results.json"
    md_path = out_dir / "diagnostics_report.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_diagnostics_report(payload), encoding="utf-8")
    print(f"\n[COMPLETE] Saved {json_path} & {md_path} in {payload['total_wall_sec']:.1f}s (4/4 H100 base files verified intact).", flush=True)


if __name__ == "__main__":
    main()
