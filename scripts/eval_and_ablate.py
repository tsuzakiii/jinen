from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import DiffLoopConfig, DiffLoopLM, count_parameters, estimate_diff_loop_flops  # noqa: E402


def sample_batch(
    tokens: np.ndarray | np.memmap,
    context_length: int,
    batch_size: int,
    rng: np.random.Generator,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(tokens) - context_length - 1
    starts = rng.integers(0, max_start, size=batch_size)
    rows = np.stack([np.asarray(tokens[s : s + context_length + 1], dtype=np.int64) for s in starts])
    batch = torch.from_numpy(rows).to(device=device, non_blocking=True)
    return batch[:, :-1], batch[:, 1:]


def bootstrap_ci(values: np.ndarray, samples: int = 10_000, seed: int = 20260702) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    draws = rng.integers(0, n, size=(samples, n))
    means = values[draws].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "std_error": float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
    }


def load_checkpoint(path: Path, device: str) -> DiffLoopLM:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    valid_fields = DiffLoopConfig.__dataclass_fields__
    cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_fields}
    if "engram_orders" in cfg_dict and isinstance(cfg_dict["engram_orders"], list):
        cfg_dict["engram_orders"] = tuple(cfg_dict["engram_orders"])
    cfg = DiffLoopConfig(**cfg_dict)
    model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    non_compat_missing = [k for k in missing if not k.endswith("_out_scale")]
    if non_compat_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={non_compat_missing}, unexpected={unexpected}")
    model.eval()
    return model


@torch.no_grad()
def evaluate_checkpoint(
    model: DiffLoopLM,
    tokens: np.ndarray | np.memmap,
    context_length: int,
    batch_size: int,
    eval_batches: int,
    seed: int,
    device: str,
    use_bf16_amp: bool = True,
    run_loop_truncation: bool = True,
    active_loops: int | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    shared_batches = [sample_batch(tokens, context_length, batch_size, rng, device) for _ in range(eval_batches)]
    amp_enabled = use_bf16_amp and device.startswith("cuda")

    eos_id = int(getattr(model.config, "eos_token_id", 2))
    batch_losses: list[float] = []
    doc0_loss_sum = 0.0
    doc0_tok_count = 0
    post_eos_loss_sum = 0.0
    post_eos_tok_count = 0

    for inp, tgt in shared_batches:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(inp, active_loops=active_loops)
        tok_ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            tgt.reshape(-1),
            reduction="none",
        ).view_as(tgt)
        batch_losses.append(float(tok_ce.mean().item()))

        doc_idx = torch.cumsum((inp == eos_id).to(torch.int32), dim=-1)
        doc0_mask = doc_idx == 0
        post_eos_mask = doc_idx >= 1
        d0_cnt = int(doc0_mask.sum().item())
        pe_cnt = int(post_eos_mask.sum().item())
        if d0_cnt > 0:
            doc0_loss_sum += float(tok_ce[doc0_mask].sum().item())
            doc0_tok_count += d0_cnt
        if pe_cnt > 0:
            post_eos_loss_sum += float(tok_ce[post_eos_mask].sum().item())
            post_eos_tok_count += pe_cnt

    truncation: dict[str, float] = {}
    if run_loop_truncation:
        for k in range(0, model.config.num_loops + 1):
            k_losses = []
            for inp, tgt in shared_batches[: min(16, len(shared_batches))]:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits_k = model(inp, active_loops=k)
                loss_k = F.cross_entropy(logits_k.float().reshape(-1, logits_k.shape[-1]), tgt.reshape(-1))
                k_losses.append(float(loss_k.item()))
            truncation[f"keep_{k}_loops_loss"] = float(np.mean(k_losses))

    arr = np.asarray(batch_losses, dtype=np.float64)
    mean_loss = float(arr.mean())
    doc0_loss = float(doc0_loss_sum / doc0_tok_count) if doc0_tok_count > 0 else mean_loss
    post_eos_loss = float(post_eos_loss_sum / post_eos_tok_count) if post_eos_tok_count > 0 else mean_loss
    return {
        "loss": mean_loss,
        "doc0_loss": doc0_loss,
        "post_eos_loss": post_eos_loss,
        "doc0_tokens": doc0_tok_count,
        "post_eos_tokens": post_eos_tok_count,
        "ppl": float(math.exp(min(20.0, mean_loss))),
        "ci95": bootstrap_ci(arr),
        "batch_losses": batch_losses,
        "loop_truncation": truncation,
        "diagnostics": model.diagnostics(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Shared-batch paired bootstrap evaluation and loop ablation.")
    p.add_argument("--token-bin", required=True)
    p.add_argument("--val-holdout-tokens", type=int, default=2_000_000)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260629)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--checkpoint", action="append", required=True, help="name=/path/to/checkpoint.pt")
    p.add_argument("--out", default="")
    args = p.parse_args()

    use_bf16_amp = args.dtype == "bf16" and args.device.startswith("cuda")
    full_tokens = np.memmap(args.token_bin, dtype=np.uint16, mode="r")
    tokens = full_tokens[-args.val_holdout_tokens :] if args.val_holdout_tokens > 0 else full_tokens

    results: list[dict[str, Any]] = []
    for spec in args.checkpoint:
        name, path_raw = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
        active_loops: int | None = None
        if "@" in path_raw:
            path_str, loops_str = path_raw.rsplit("@", 1)
            active_loops = int(loops_str)
        else:
            path_str = path_raw
        model = load_checkpoint(Path(path_str), args.device)
        res = evaluate_checkpoint(
            model,
            tokens,
            args.context_length,
            args.batch_size,
            args.eval_batches,
            args.seed,
            args.device,
            use_bf16_amp=use_bf16_amp,
            active_loops=active_loops,
        )
        res["name"] = name
        res["parameters"] = count_parameters(model)
        eff_cfg = model.config
        if active_loops is not None and active_loops != model.config.num_loops:
            from dataclasses import replace

            eff_cfg = replace(model.config, num_loops=max(1, active_loops))
        res["flops"] = estimate_diff_loop_flops(eff_cfg)
        results.append(res)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    pairwise = []
    for i, left in enumerate(results):
        l_arr = np.asarray(left["batch_losses"], dtype=np.float64)
        for right in results[i + 1 :]:
            r_arr = np.asarray(right["batch_losses"], dtype=np.float64)
            pairwise.append(
                {
                    "left": left["name"],
                    "right": right["name"],
                    "diff_left_minus_right": bootstrap_ci(l_arr - r_arr),
                }
            )

    for r in results:
        r.pop("batch_losses", None)

    payload = {"results": results, "pairwise_bootstrap": pairwise}
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
