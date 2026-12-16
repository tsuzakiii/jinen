from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diff_loop_llm.mcp_env import encode_chat_prompt  # noqa: E402
from run_2b_production_posttrain import _load_2b_checkpoint  # noqa: E402
from run_public_release_benchmarks import _diffloop_generate_batch  # noqa: E402

CORE_5_PROMPTS = [
    ("tech", "データベースにインデックスを貼ると検索が速くなる仕組みと、貼りすぎたときのデメリットを分かりやすく説明してください。"),
    ("daily", "梅雨の時期に部屋干しした洗濯物の生乾き臭を防ぐための実用的なコツを3つ教えてください。"),
    ("mail", "取引先の佐藤様宛てに、来週火曜14時の打ち合わせを木曜または金曜の午後に変更していただけないかお願いする、丁寧で簡潔なビジネスメールを書いてください。"),
    ("nuance", "「妥協」と「折衷」という言葉のニュアンスの違いを、短い具体例を交えて説明してください。"),
    ("creative", "深夜2時、誰もいないコインランドリーで乾燥機が回っている情景を、小説の書き出し風に3〜4文で描写してください。"),
]

EXTRA_3_PROMPTS = [
    (
        "summarize",
        "次の文章の要点を、箇条書きを使わずに2文で簡潔に要約してください。\n\n"
        "近年、都市部の物流倉庫では人手不足が深刻化しており、自動搬送ロボット（AMR）とAIによるピッキング最適化システムの導入が急速に進んでいる。"
        "初期導入コストは高額になる傾向があるものの、作業動線の短縮と誤出荷率の大幅な低下により、中規模施設でもおおむね2年以内に投資回収できる事例が増えている。"
        "一方で、既存WMS（倉庫管理システム）とのデータ連携や保守要員の育成が現場の新たな課題として挙げられている。",
    ),
    (
        "json_constraint",
        "次の仕様をJSONオブジェクトのみで出力してください。前置きや解説、Markdownのコードブロックは一切書かないでください。"
        "キーは `service`（文字列）、`port`（整数）、`tls`（真偽値）とし、値は順に `\"gateway\"`、`8443`、`true` にしてください。",
    ),
    (
        "py_explain",
        "次のPython関数が何をしているか、入力例を1つ挙げて日本語で分かりやすく説明してください。\n\n"
        "```python\ndef moving_avg(xs: list[float], k: int) -> list[float]:\n    return [sum(xs[i:i+k]) / k for i in range(len(xs) - k + 1)]\n```",
    ),
]

ALL_PROMPTS = CORE_5_PROMPTS + EXTRA_3_PROMPTS


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 5-Genre + 3-Practical Japanese Naturalness Probe for DiffLoopLM V5")
    ap.add_argument("--v5-ckpt", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ckpt_post4_consolidated_final.pt"))
    ap.add_argument("--v5-sft-ckpt", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ckpt_v5_sft.pt"))
    ap.add_argument("--v4-ckpt", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v4_agentic" / "ckpt_post4_consolidated_final.pt"))
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "ja_naturalness_probe_v5.json"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok_dl = Tokenizer.from_file(str(ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"))
    p_ids = [encode_chat_prompt(tok_dl, "あなたは自然で正確な日本語で応答するアシスタントです。", q) for _, q in ALL_PROMPTS]

    out: dict[str, dict[str, str]] = {}

    # V5 at R=2 and R=3 with rep_pen=1.0 and 1.06
    m5 = _load_2b_checkpoint(Path(args.v5_ckpt), args.device, mixed_bf16=False, offload_engram=False, trainable=False, checkpoint_loops=False)
    m5.eval()
    try:
        for loops in (2, 3):
            for rep in (1.0, 1.06):
                lbl = f"V5_R{loops}_rep{rep}"
                gens = _diffloop_generate_batch(
                    m5,
                    p_ids,
                    active_loops=loops,
                    max_new_tokens=240,
                    batch_size=8,
                    forbid_gear_tokens=True,
                    repetition_penalty=rep,
                    device=args.device,
                )
                out[lbl] = {ALL_PROMPTS[i][0]: tok_dl.decode(gens[i], skip_special_tokens=False).strip() for i in range(len(ALL_PROMPTS))}
                out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[JA Probe V5] Finished {lbl}", flush=True)
    finally:
        del m5
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    if args.v5_sft_ckpt and Path(args.v5_sft_ckpt).exists():
        ms = _load_2b_checkpoint(Path(args.v5_sft_ckpt), args.device, mixed_bf16=False, offload_engram=False, trainable=False, checkpoint_loops=False)
        ms.eval()
        try:
            for rep in (1.0, 1.06):
                lbl = f"V5_SFT_R2_rep{rep}"
                gens = _diffloop_generate_batch(
                    ms, p_ids, active_loops=2, max_new_tokens=240, batch_size=8, forbid_gear_tokens=True, repetition_penalty=rep, device=args.device
                )
                out[lbl] = {ALL_PROMPTS[i][0]: tok_dl.decode(gens[i], skip_special_tokens=False).strip() for i in range(len(ALL_PROMPTS))}
                out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[JA Probe V5] Finished {lbl}", flush=True)
        finally:
            del ms
            gc.collect()
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

    if not args.skip_baselines:
        if Path(args.v4_ckpt).exists():
            m4 = _load_2b_checkpoint(Path(args.v4_ckpt), args.device, mixed_bf16=False, offload_engram=False, trainable=False, checkpoint_loops=False)
            m4.eval()
            try:
                gens4 = _diffloop_generate_batch(
                    m4, p_ids, active_loops=3, max_new_tokens=240, batch_size=8, forbid_gear_tokens=True, repetition_penalty=1.06, device=args.device
                )
                out["V4_R3_rep1.06"] = {ALL_PROMPTS[i][0]: tok_dl.decode(gens4[i], skip_special_tokens=False).strip() for i in range(len(ALL_PROMPTS))}
            finally:
                del m4
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

        for label, hf_id in [
            ("Sarashina2.2-1B", "sbintuitions/sarashina2.2-1b-instruct-v0.1"),
            ("LFM2.5-1.2B", "LiquidAI/LFM2.5-1.2B-Instruct"),
        ]:
            htok = AutoTokenizer.from_pretrained(hf_id, local_files_only=args.local_files_only)
            if htok.pad_token_id is None:
                htok.pad_token = htok.eos_token
            htok.padding_side = "left"
            hm = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, local_files_only=args.local_files_only).to(args.device)
            hm.eval()
            try:
                texts_in = [htok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True) for _, q in ALL_PROMPTS]
                enc = htok(texts_in, return_tensors="pt", padding=True).to(args.device)
                with torch.no_grad():
                    g = hm.generate(**enc, max_new_tokens=240, do_sample=False, pad_token_id=htok.pad_token_id)
                in_len = enc["input_ids"].shape[1]
                out[label] = {ALL_PROMPTS[i][0]: htok.decode(g[i, in_len:], skip_special_tokens=True).strip() for i in range(len(ALL_PROMPTS))}
            finally:
                del hm, htok
                gc.collect()
                if args.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[JA Probe V5] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
