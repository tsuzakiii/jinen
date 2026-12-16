from __future__ import annotations

import argparse
import numpy as np
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_and_ablate import load_checkpoint, sample_batch  # type: ignore  # noqa: E402


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Zero-cost LoopCD (Contrastive / Extrapolated Decoding across Loops).")
    p.add_argument(
        "--token-bin",
        default=r"C:\ClaudeCode\hyperloop_ssm\data\fineweb_edu_100m_llama.uint16.bin",
    )
    p.add_argument(
        "--checkpoint",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\vs_hyperloop_100m_v2\arch_muon\model-final-step-00012208.pt",
    )
    p.add_argument("--val-holdout-tokens", type=int, default=2_000_000)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260629)
    args = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(Path(args.checkpoint), device)
    full_tokens = np.memmap(args.token_bin, dtype=np.uint16, mode="r")
    tokens = full_tokens[-args.val_holdout_tokens :]

    rng = np.random.default_rng(args.seed)
    batches = [sample_batch(tokens, 512, 2, rng, device) for _ in range(args.eval_batches)]

    betas = [-0.1, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    losses_by_beta: dict[float, list[float]] = {b: [] for b in betas}

    for inp, tgt in batches:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits_k1 = model(inp, active_loops=1).float()
            logits_k2 = model(inp, active_loops=2).float()
        logp_k1 = F.log_softmax(logits_k1, dim=-1)
        logp_k2 = F.log_softmax(logits_k2, dim=-1)
        for b in betas:
            # LoopCD log-prob contrastive combination: renormalize ((1 + b) * logp_k2 - b * logp_k1)
            combined = F.log_softmax((1.0 + b) * logp_k2 - b * logp_k1, dim=-1)
            loss = F.nll_loss(combined.reshape(-1, combined.shape[-1]), tgt.reshape(-1))
            losses_by_beta[b].append(float(loss.item()))

    print("| LoopCD beta | Holdout NLL Loss | Delta vs Standard (beta=0) |")
    print("|---:|---:|---:|")
    base = float(np.mean(losses_by_beta[0.0]))
    for b in betas:
        m = float(np.mean(losses_by_beta[b]))
        print(f"| `{b:+.2f}` | `{m:.5f}` | `{m - base:+.5f}` |")


if __name__ == "__main__":
    main()
