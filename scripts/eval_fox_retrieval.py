from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_and_ablate import load_checkpoint  # noqa: E402


@torch.no_grad()
def inspect_fox_head_spectrum(model, val_tokens: np.ndarray, device: str, eos_id: int = 2) -> dict:
    rng = np.random.default_rng(20260707)
    starts = rng.integers(0, len(val_tokens) - 2050, size=8)
    batch = np.stack([np.asarray(val_tokens[s : s + 2048], dtype=np.int64) for s in starts])
    inp = torch.from_numpy(batch).to(device=device)
    is_eos = inp == eos_id

    # Capture per-layer, per-head retention f_t = sigmoid(forget_proj(x_in) + bias)
    records: list[dict] = []

    hooks = []
    all_blocks = [("begin", i, b, 0) for i, b in enumerate(model.begin)]
    for loop_id in range(model.config.num_loops):
        for i, b in enumerate(model.middle):
            all_blocks.append((f"mid_L{loop_id}", i, b, loop_id))
    for i, b in enumerate(model.end):
        all_blocks.append(("end", i, b, 0))

    captured: dict[str, list[torch.Tensor]] = {}

    def make_hook(attn_mod, label: str):
        def _hook(module, args, output):
            x_in = args[0]
            if attn_mod.forget_proj is None:
                return
            # Record for each slot bias; actual forward uses slot_id in kwargs/args
            captured.setdefault(label, []).append(x_in.detach())
        return _hook

    for stage, idx, blk, _ in all_blocks:
        key = f"{stage}_b{idx}"
        if key not in [h[0] for h in hooks] and blk.attn.forget_proj is not None:
            hooks.append((key, blk.attn, blk.attn.register_forward_hook(make_hook(blk.attn, key))))

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        _ = model(inp)

    for _, _, h in hooks:
        h.remove()

    # Evaluate each block/slot
    def summarize_attn(label: str, attn_mod, x_in: torch.Tensor, slot: int):
        z = attn_mod.forget_proj(x_in.float()).float() + attn_mod.forget_slot_bias[slot].float().view(1, 1, -1)
        f = torch.sigmoid(z)  # (B, T, H_q)
        non_eos_f = f[~is_eos]  # (N_non, H_q)
        eos_f = f[is_eos] if is_eos.any() else non_eos_f[:1]
        head_means_non_eos = non_eos_f.mean(dim=0)
        head_means_eos = eos_f.mean(dim=0)
        max_f = float(head_means_non_eos.max().item())
        min_f = float(head_means_non_eos.min().item())
        med_f = float(head_means_non_eos.median().item())
        max_hl = math.log(2.0) / max(1e-7, -math.log(min(max_f, 0.999999)))
        records.append(
            {
                "layer": label,
                "non_eos_min_head": round(min_f, 5),
                "non_eos_median_head": round(med_f, 5),
                "non_eos_max_head": round(max_f, 5),
                "max_head_halflife_toks": round(max_hl, 1),
                "eos_mean_retain": round(float(head_means_eos.mean().item()), 5),
                "eos_min_head": round(float(head_means_eos.min().item()), 5),
            }
        )

    for i, blk in enumerate(model.begin):
        key = f"begin_b{i}"
        if key in captured:
            summarize_attn(key, blk.attn, captured[key][0], 0)
    # Middle blocks were hooked once under mid_L0_b{i} and called `num_loops` times
    for i, blk in enumerate(model.middle):
        key = f"mid_L0_b{i}"
        if key in captured:
            for slot_idx, x_call in enumerate(captured[key]):
                summarize_attn(f"middle_b{i}_loop{slot_idx}", blk.attn, x_call, slot_idx)
    for i, blk in enumerate(model.end):
        key = f"end_b{i}"
        if key in captured:
            summarize_attn(key, blk.attn, captured[key][0], 0)

    return {"per_layer_fox_spectrum": records}


@torch.no_grad()
def eval_long_context_and_copy_retrieval(
    models: dict[str, torch.nn.Module],
    val_tokens: np.ndarray,
    device: str,
    num_batches: int = 24,
    batch_size: int = 2,
    eos_id: int = 2,
) -> dict:
    rng = np.random.default_rng(20260801)
    seq_len = 2048

    # 1. Natural holdout ctx=2048 position-bucketed NLL
    nat_batches = []
    for _ in range(num_batches):
        starts = rng.integers(0, len(val_tokens) - seq_len - 2, size=batch_size)
        arr = np.stack([np.asarray(val_tokens[s : s + seq_len + 1], dtype=np.int64) for s in starts])
        nat_batches.append(torch.from_numpy(arr).to(device=device))

    buckets = [(0, 256), (256, 512), (512, 1024), (1024, 1536), (1536, 2048)]
    pos_results: dict[str, dict[str, float]] = {}

    for name, (model, act_loops) in models.items():
        b_sums = {f"{a}_{b}": 0.0 for a, b in buckets}
        for batch in nat_batches:
            inp, tgt = batch[:, :-1], batch[:, 1:]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logits = model(inp, active_loops=act_loops)
            tok_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                reduction="none",
            ).view(batch_size, seq_len)
            for a, b in buckets:
                b_sums[f"{a}_{b}"] += float(tok_loss[:, a:b].mean().item())
        res = {k: round(v / num_batches, 5) for k, v in b_sums.items()}
        res["long_ctx_gain_1536_minus_0_256"] = round(res["1536_2048"] - res["0_256"], 5)
        pos_results[name] = res

    # 2. Intra-Document 1,400-token Exact Copy / Needle Retrieval Probe (no <EOS> between needle and query!)
    copy_trials = 16
    needle_len = 24
    prompt_prefix = 8  # feed first 8 tokens of needle 1,400 tokens later; test exact recall of remaining 16 tokens!
    needle_pos = 128
    query_pos = 1528  # distance = 1,400 tokens!

    first_model = next(iter(models.values()))[0]
    v_sz = int(first_model.config.vocab_size)
    scrub_id = 29892 if v_sz == 32_000 else min(max(10, eos_id + 8), v_sz - 1)
    needle_lo = min(1000, max(10, v_sz // 8))
    needle_hi = min(max(needle_lo + 16, v_sz - 1), 15_000 if v_sz == 32_000 else (v_sz // 2))

    intra_doc_batches = []
    cross_eos_batches = []
    for _ in range(copy_trials):
        starts = rng.integers(0, len(val_tokens) - seq_len - 2, size=batch_size)
        arr = np.stack([np.asarray(val_tokens[s : s + seq_len], dtype=np.int64) for s in starts])
        if v_sz < 65_536:
            arr = arr % v_sz
        # Replace any <EOS> inside [needle_pos, query_pos + needle_len] with a non-EOS filler token for pure intra-doc test
        arr_intra = arr.copy()
        span = arr_intra[:, needle_pos : query_pos + needle_len]
        span[span == eos_id] = scrub_id

        needle = rng.integers(needle_lo, needle_hi, size=(batch_size, needle_len), dtype=np.int64)
        arr_intra[:, needle_pos : needle_pos + needle_len] = needle
        arr_intra[:, query_pos : query_pos + needle_len] = needle

        arr_eos = arr_intra.copy()
        arr_eos[:, 820] = eos_id  # explicit <EOS> document boundary halfway between needle and query

        intra_doc_batches.append(torch.from_numpy(arr_intra).to(device=device))
        cross_eos_batches.append(torch.from_numpy(arr_eos).to(device=device))

    copy_results: dict[str, dict[str, float]] = {}
    eval_start = query_pos + prompt_prefix - 1  # logit index predicting needle[prompt_prefix]
    eval_end = query_pos + needle_len - 1       # logit index predicting needle[needle_len - 1]

    for name, (model, act_loops) in models.items():
        for mode_label, batch_list in [("intra_doc_1400tok", intra_doc_batches), ("cross_eos_1400tok", cross_eos_batches)]:
            nll_list = []
            acc_list = []
            for seq in batch_list:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                    logits = model(seq, active_loops=act_loops)
                pred_logits = logits[:, eval_start:eval_end, :].float()
                targets = seq[:, eval_start + 1 : eval_end + 1]
                nll = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), targets.reshape(-1))
                acc = (pred_logits.argmax(dim=-1) == targets).float().mean()
                nll_list.append(float(nll.item()))
                acc_list.append(float(acc.item()))
            copy_results.setdefault(name, {})[f"{mode_label}_nll"] = round(float(np.mean(nll_list)), 4)
            copy_results[name][f"{mode_label}_top1_acc"] = round(float(np.mean(acc_list)), 4)

    return {"ctx2048_position_buckets": pos_results, "long_range_copy_retrieval_1400tok": copy_results}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--token-bin", default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin")
    p.add_argument("--val-holdout-tokens", type=int, default=2_000_000)
    p.add_argument("--checkpoint", action="append", default=[], help="Optional name=/path/to/ckpt.pt overrides")
    p.add_argument("--out", default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\round3a_100m\fox_retrieval_probe.json")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    full_tokens = np.memmap(args.token_bin, dtype=np.uint16, mode="r")
    val_tokens = full_tokens[-args.val_holdout_tokens :]

    root = Path(r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs")
    if args.checkpoint:
        models = {}
        loaded_cache = {}
        for spec in args.checkpoint:
            name, path_raw = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
            act_loops = None
            if "@" in path_raw:
                path_str, l_str = path_raw.rsplit("@", 1)
                act_loops = int(l_str)
            else:
                path_str = path_raw
            if path_str not in loaded_cache:
                loaded_cache[path_str] = load_checkpoint(Path(path_str), device)
            models[name] = (loaded_cache[path_str], act_loops)
    else:
        models = {
            "tala_muon": (load_checkpoint(root / "round2_100m" / "tala_muon" / "model-final-step-00012208.pt", device), None),
            "interleaved_diff_lgmu_tala": (
                load_checkpoint(root / "round3a_100m" / "interleaved_diff_lgmu_tala" / "model-final-step-00012208.pt", device),
                None,
            ),
            "fox_tala": (load_checkpoint(root / "round3a_100m" / "fox_tala" / "model-final-step-00012208.pt", device), None),
        }

    fox_ref = (models.get("fox_tala") or next(iter(models.values())))[0]
    spectrum = inspect_fox_head_spectrum(fox_ref, val_tokens, device)
    retrieval = eval_long_context_and_copy_retrieval(models, val_tokens, device)
    payload = {**spectrum, **retrieval}

    out_path = Path(args.out)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
