from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np


def main() -> None:
    """
    Streams FineWeb-Edu directly onto Colab's fast local NVMe SSD (/content/data)
    to avoid Google Drive I/O bottlenecks that waste Compute Units.
    Matches the exact tokenizer & uint16 format of hyperloop_ssm.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description="Build uint16 Llama token cache on local SSD.")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--tokenizer", default="hf-internal-testing/llama-tokenizer")
    p.add_argument("--output-prefix", default="/content/data/fineweb_edu_100m_llama")
    p.add_argument("--max-tokens", type=int, default=102_000_000, help="100M train + 2M strict val holdout")
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--flush-tokens", type=int, default=2_000_000)
    args = p.parse_args()

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_path = prefix.with_suffix(".uint16.bin")
    meta_path = prefix.with_suffix(".json")

    if bin_path.exists() and bin_path.stat().st_size >= args.max_tokens * 2:
        print(json.dumps({"event": "cache_exists", "path": str(bin_path)}), flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    ds = load_dataset(args.dataset, args.dataset_config, split="train", streaming=True)
    if args.shuffle_buffer > 0:
        ds = ds.shuffle(buffer_size=args.shuffle_buffer, seed=args.seed)

    total_tokens = 0
    total_docs = 0
    buf: list[int] = []
    t0 = time.time()

    with bin_path.open("wb") as fp:
        for row in ds:
            text = row.get("text")
            if not isinstance(text, str) or not text:
                continue
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if not ids:
                continue
            ids.append(tokenizer.eos_token_id)

            rem = args.max_tokens - total_tokens
            if len(ids) > rem:
                ids = ids[:rem]
            buf.extend(ids)
            total_tokens += len(ids)
            total_docs += 1

            if len(buf) >= args.flush_tokens:
                np.asarray(buf, dtype=np.uint16).tofile(fp)
                buf.clear()
                dt = max(1e-6, time.time() - t0)
                print(json.dumps({"docs": total_docs, "tokens": total_tokens, "tok_per_s": total_tokens / dt}), flush=True)

            if total_tokens >= args.max_tokens:
                break

        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fp)

    meta = {
        "bin_path": str(bin_path),
        "vocab_size": len(tokenizer),
        "tokens": total_tokens,
        "docs": total_docs,
        "elapsed_sec": time.time() - t0,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
