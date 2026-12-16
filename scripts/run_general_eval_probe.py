from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bench_ad_showcase import (  # noqa: E402
    _compute_token_uncertainty_trace,
    _generate_chat_reply,
    _get_external_gpu_pids,
)
from eval_and_ablate import load_checkpoint  # noqa: E402


GENERAL_JA_PROMPTS: list[dict[str, str]] = [
    {
        "id": "seasons_ja",
        "category": "自然・気候",
        "title": "日本の四季の気候と自然の特徴",
        "prompt": "日本の四季（春・夏・秋・冬）それぞれの気候や自然の特徴を簡潔に説明してください。",
    },
    {
        "id": "encryption_tls",
        "category": "情報通信",
        "title": "インターネット通信で暗号化が使われる理由",
        "prompt": "インターネット通信において暗号化技術が使われる主な理由を簡潔に説明してください。",
    },
    {
        "id": "solar_power",
        "category": "エネルギー",
        "title": "太陽光発電の基本的な仕組みと特徴",
        "prompt": "太陽光発電が太陽の光から電気を作る基本的な仕組みと特徴を説明してください。",
    },
    {
        "id": "memory_efficiency",
        "category": "計算機科学",
        "title": "省メモリなプログラムを書く利点",
        "prompt": "コンピュータにおいてメモリ使用量の少ないプログラムを書くことの利点を挙げてください。",
    },
    {
        "id": "library_vs_bookstore",
        "category": "社会・文化",
        "title": "図書館と書店の役割の違い",
        "prompt": "図書館と書店の役割の違いについて簡潔に説明してください。",
    },
    {
        "id": "urban_green_summary",
        "category": "文章要約",
        "title": "都市部の緑地・公園整備の効果（短文要約）",
        "prompt": (
            "次の文章を読んで、都市部に緑地や公園を増やすことの効果を簡潔にまとめてください。\n\n"
            "近年、都市部では緑地や公園を増やす取り組みが進められている。樹木や芝生は夏場の路面温度の上昇を抑える"
            "ヒートアイランド対策になるだけでなく、大雨の際に雨水を地面へ浸透させて都市型水害を防ぐ役割も果たしている。"
        ),
    },
    {
        "id": "fermentation_food",
        "category": "生物・食品",
        "title": "発酵食品における微生物の役割",
        "prompt": "味噌やヨーグルトなどの発酵食品において、微生物が果たしている役割を簡潔に説明してください。",
    },
    {
        "id": "database_index",
        "category": "ソフトウェア",
        "title": "データベースにおけるインデックスの目的",
        "prompt": "データベースにおいてインデックス（索引）を作成する目的と注意点を簡潔に説明してください。",
    },
]


JA_GENERAL_MQAR_KEYS: list[tuple[str, str]] = [
    ("A01", "【項目A01】="),
    ("B02", "【項目B02】="),
    ("C03", "【項目C03】="),
    ("D04", "【項目D04】="),
    ("E05", "【項目E05】="),
    ("F06", "【項目F06】="),
    ("G07", "【項目G07】="),
    ("H08", "【項目H08】="),
    ("J09", "【項目J09】="),
    ("K10", "【項目K10】="),
    ("M11", "【項目M11】="),
    ("N12", "【項目N12】="),
]


def _build_ja_general_mqar_trials(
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
    rng = np.random.default_rng(seed + distractor_tokens)
    scrub_ids = tok.encode("、", add_special_tokens=False).ids
    scrub_tok = int(scrub_ids[0]) if scrub_ids else 15

    hdr_open = [t % v_sz for t in tok.encode("[項目一覧記録]\n", add_special_tokens=False).ids if t != eos_id]
    sep_ids = [t % v_sz for t in tok.encode(" / ", add_special_tokens=False).ids if t != eos_id]
    log_open = [t % v_sz for t in tok.encode("\n[参照本文]\n", add_special_tokens=False).ids if t != eos_id]
    qry_open = [t % v_sz for t in tok.encode("\n[項目値照会]\n", add_special_tokens=False).ids if t != eos_id]
    nl_ids = [t % v_sz for t in tok.encode("\n", add_special_tokens=False).ids if t != eos_id]

    eff_dist = min(distractor_tokens, max(32, len(val_tokens) // 4))
    all_vals = np.arange(11, 99, dtype=np.int64)
    trials: list[tuple[np.ndarray, list[tuple[int, int]]]] = []

    for _ in range(num_trials):
        perm_keys = rng.permutation(len(JA_GENERAL_MQAR_KEYS))
        chosen_vals = rng.choice(all_vals, size=len(JA_GENERAL_MQAR_KEYS), replace=False)

        seq_ids: list[int] = list(hdr_open)
        kv_pairs: list[tuple[str, list[int], list[int]]] = []
        for idx_i, k_idx in enumerate(perm_keys):
            k_code, k_prefix = JA_GENERAL_MQAR_KEYS[int(k_idx)]
            v_str = f"{int(chosen_vals[idx_i]):02d}"
            p_ids = [t % v_sz for t in tok.encode(k_prefix, add_special_tokens=False).ids if t != eos_id]
            v_ids = [t % v_sz for t in tok.encode(v_str, add_special_tokens=False).ids if t != eos_id]
            if idx_i > 0:
                seq_ids.extend(sep_ids)
            seq_ids.extend(p_ids)
            seq_ids.extend(v_ids)
            kv_pairs.append((k_code, p_ids, v_ids))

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
def evaluate_ja_general_mqar(
    models_map: dict[str, tuple[Any, int | None]],
    ja_holdout_bin: Path,
    tok: Tokenizer,
    device: str,
    *,
    distances: tuple[int, ...] = (256, 1024),
    num_trials: int = 48,
    batch_size: int = 4,
) -> dict[str, dict[str, dict[str, float]]]:
    val_tokens = np.memmap(ja_holdout_bin, dtype=np.uint16, mode="r")
    amp_enabled = device.startswith("cuda") and torch.cuda.is_available()
    first_m = next(iter(models_map.values()))[0]
    v_sz = first_m.config.vocab_size
    eos_id = int(first_m.config.eos_token_id)

    trials_by_d = {
        d: _build_ja_general_mqar_trials(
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
            exact_hits = 0
            total_queries = 0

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
                        h_span = feat[b_i, v_start - 1 : v_end - 1, :]
                        lg_span = model.lm_head(h_span).float()
                        tgt_span = seq_t[b_i, v_start:v_end]
                        loss_sum = F.cross_entropy(lg_span, tgt_span, reduction="sum")
                        preds = lg_span.argmax(dim=-1)
                        n_v = int(tgt_span.numel())
                        total_nll += float(loss_sum.item())
                        total_val_tokens += n_v
                        correct_val_tokens += int((preds == tgt_span).sum().item())
                        if bool((preds == tgt_span).all().item()):
                            exact_hits += 1
                        total_queries += 1

            results[d_key][label] = {
                "exact_acc": round(exact_hits / float(max(1, total_queries)), 5),
                "token_acc": round(correct_val_tokens / float(max(1, total_val_tokens)), 5),
                "nll": round(total_nll / float(max(1, total_val_tokens)), 5),
            }
    return results


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    showcase_root = repo_root / "runs" / "colab_ja_showcase_1b"
    p = argparse.ArgumentParser(description="Run General-Domain Japanese Probe (JA-MQAR + 8 General Prompts).")
    p.add_argument("--data-dir", default=str(repo_root / "data" / "ja_showcase_1b"))
    p.add_argument(
        "--baseline-ckpt",
        default=str(showcase_root / "runs" / "baseline_modern12l_gqa_adamw" / "model-final-step-00015259.pt"),
    )
    p.add_argument(
        "--diffloop-ckpt",
        default=str(showcase_root / "runs" / "diffloop_v2_engram_ja" / "model-final-step-00015259.pt"),
    )
    p.add_argument(
        "--baseline-sft-ckpt",
        default=str(showcase_root / "runs" / "baseline_modern12l_sft_v2" / "model-sft-final.pt"),
    )
    p.add_argument(
        "--diffloop-sft-ckpt",
        default=str(showcase_root / "runs" / "diffloop_v2_engram_sft" / "model-sft-final.pt"),
    )
    p.add_argument(
        "--out-json",
        default=str(showcase_root / "figures" / "general_eval_probe.json"),
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--require-idle-gpu", action="store_true")
    args = p.parse_args()

    ext_pids_before = _get_external_gpu_pids() if args.device.startswith("cuda") else []
    if ext_pids_before:
        msg = f"[General Probe] WARNING: External CUDA compute PIDs active: {ext_pids_before}"
        print(msg, flush=True)
        if args.require_idle_gpu:
            raise RuntimeError(msg)

    data_dir = Path(args.data_dir)
    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))

    print("[General Probe] Loading pretrain models for JA-General-MQAR (d=256, d=1024)...", flush=True)
    base_m = load_checkpoint(Path(args.baseline_ckpt), args.device)
    dl_m = load_checkpoint(Path(args.diffloop_ckpt), args.device)
    models_map: dict[str, tuple[Any, int | None]] = {"baseline_modern12l": (base_m, None)}
    for r_k in range(1, dl_m.config.num_loops + 1):
        models_map[f"diffloop_r{r_k}"] = (dl_m, r_k)

    ja_general_mqar = evaluate_ja_general_mqar(
        models_map,
        data_dir / "holdout_ja.uint16.bin",
        tok,
        args.device,
        distances=(256, 1024),
        num_trials=48,
        batch_size=4,
    )
    del base_m, dl_m
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[General Probe] Loading SFT v2 models for 8 general Japanese prompts...", flush=True)
    b_chat = load_checkpoint(Path(args.baseline_sft_ckpt), args.device)
    d_chat = load_checkpoint(Path(args.diffloop_sft_ckpt), args.device)

    im_start, im_end = 3, 4
    user_hdr = [im_start] + tok.encode("user\n", add_special_tokens=False).ids
    asst_hdr = (
        [im_end]
        + tok.encode("\n", add_special_tokens=False).ids
        + [im_start]
        + tok.encode("assistant\n", add_special_tokens=False).ids
    )

    prompts_out: list[dict[str, Any]] = []
    for item in GENERAL_JA_PROMPTS:
        p_ids = user_hdr + tok.encode(f"{item['prompt']}\n", add_special_tokens=False).ids + asst_hdr
        base_ids, _, base_stopped = _generate_chat_reply(
            b_chat,
            p_ids,
            args.device,
            active_loops=None,
            max_new_tokens=192,
            freq_penalty=0.40,
            presence_penalty=0.25,
            penalty_window=128,
            no_repeat_ngram_size=4,
            temperature=0.20,
            top_p=0.85,
            seed=20261210,
        )
        base_txt = tok.decode(base_ids, skip_special_tokens=True).strip()

        dl_modes: dict[str, Any] = {}
        gen_r_ids: dict[int, tuple[list[int], bool]] = {}
        for r_k in range(1, d_chat.config.num_loops + 1):
            r_ids, _, r_stopped = _generate_chat_reply(
                d_chat,
                p_ids,
                args.device,
                active_loops=r_k,
                max_new_tokens=192,
                freq_penalty=0.40,
                presence_penalty=0.25,
                penalty_window=128,
                no_repeat_ngram_size=4,
                temperature=0.20,
                top_p=0.85,
                seed=20261210,
            )
            gen_r_ids[r_k] = (r_ids, r_stopped)

        d_chat.to(args.device)
        for r_k, (r_ids, r_stopped) in gen_r_ids.items():
            r_txt = tok.decode(r_ids, skip_special_tokens=True).strip()
            r_trace = _compute_token_uncertainty_trace(
                d_chat, p_ids, r_ids, tok, args.device, active_loops=r_k
            )
            mean_kl = float(np.mean([t["loop_kl"] for t in r_trace])) if r_trace else 0.0
            max_kl = float(np.max([t["loop_kl"] for t in r_trace])) if r_trace else 0.0
            dl_modes[f"R{r_k}"] = {
                "text": r_txt,
                "tokens": len(r_ids),
                "stopped": r_stopped,
                "mean_loop_kl": round(mean_kl, 5),
                "max_loop_kl": round(max_kl, 5),
                "trace": r_trace,
            }

        prompts_out.append(
            {
                "id": item["id"],
                "category": item["category"],
                "title": item["title"],
                "prompt": item["prompt"],
                "baseline_modern12l": {
                    "text": base_txt,
                    "tokens": len(base_ids),
                    "stopped": base_stopped,
                },
                "diffloop": dl_modes,
            }
        )

    del b_chat, d_chat
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    ext_pids_after = _get_external_gpu_pids() if args.device.startswith("cuda") else []
    if ext_pids_after and args.require_idle_gpu:
        raise RuntimeError(f"[General Probe] External CUDA compute PIDs active after run: {ext_pids_after}")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ja_general_mqar": ja_general_mqar,
        "prompts": prompts_out,
    }
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[General Probe] Saved general probe results to {out_p}", flush=True)


if __name__ == "__main__":
    main()
