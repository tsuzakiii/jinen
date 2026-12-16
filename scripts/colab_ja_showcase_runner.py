from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch


def _auto_batch_and_accum(context_length: int = 2048, target_tokens_per_step: int = 65_536) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return 2, max(1, target_tokens_per_step // (2 * context_length))
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb >= 68.0:
        bsz = 16
    elif vram_gb >= 36.0:
        bsz = 8
    else:
        bsz = 4
    accum = max(1, target_tokens_per_step // (bsz * context_length))
    return bsz, accum


def _stage_data_to_local_nvme(src_data_dir: Path, local_cache_dir: Path) -> Path:
    if src_data_dir.resolve() == local_cache_dir.resolve():
        return src_data_dir
    local_cache_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "tokenizer.json",
        "tokenizer_stats.json",
        "dataset_manifest.json",
        "pretrain_1b.uint16.bin",
        "pretrain_smoke.uint16.bin",
        "holdout_ja.uint16.bin",
        "holdout_en.uint16.bin",
        "holdout_code.uint16.bin",
        "sft_ja_qa.jsonl",
        "sft_ja_concise_clean.jsonl",
    ):
        sp = src_data_dir / fname
        dp = local_cache_dir / fname
        if sp.exists() and (not dp.exists() or dp.stat().st_size != sp.stat().st_size):
            print(f"[Colab Runner] Staging {fname} ({sp.stat().st_size / 1024**2:.1f} MB) to fast local disk...", flush=True)
            shutil.copy2(sp, dp)
    return local_cache_dir


def _run_train_with_oom_fallback(
    repo_dir: Path,
    out_dir: Path,
    base_cmd_prefix: list[str],
    model_flags: list[str],
    initial_bsz: int,
    initial_accum: int,
    steps: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"model-final-step-{steps:08d}.pt"
    if final_ckpt.exists():
        print(f"[Colab Runner] Found completed checkpoint {final_ckpt}, skipping pretrain.", flush=True)
        return final_ckpt

    bsz, accum = initial_bsz, initial_accum
    while bsz >= 1:
        cmd = [
            *base_cmd_prefix,
            "--output-dir", str(out_dir),
            "--batch-size", str(bsz),
            "--grad-accum-steps", str(accum),
            "--max-steps", str(steps),
            "--resume-auto",
            *model_flags,
        ]
        print(f"[Colab Runner] Launching pretrain (B={bsz}, accum={accum}, steps={steps}):\n  {' '.join(cmd)}", flush=True)
        with (out_dir / "train_stdout.log").open("a", encoding="utf-8") as out_fp, (
            out_dir / "train_stderr.log"
        ).open("a", encoding="utf-8") as err_fp:
            proc = subprocess.run(cmd, stdout=out_fp, stderr=err_fp)
        if proc.returncode == 0 and final_ckpt.exists():
            return final_ckpt

        err_tail = (out_dir / "train_stderr.log").read_text(encoding="utf-8", errors="ignore")[-4000:]
        if "out of memory" in err_tail.lower() and bsz > 1:
            bsz //= 2
            accum *= 2
            print(f"[Colab Runner] Caught CUDA OOM; halving microbatch to B={bsz}, accum={accum} and resuming...", flush=True)
            continue
        raise RuntimeError(f"Pretraining failed in {out_dir} (exit={proc.returncode}):\n{err_tail}")
    raise RuntimeError(f"Unable to complete training in {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Turnkey Google Colab / Local Runner: Modern 12L GQA+QKNorm (AdamW) vs DiffLoopLM R={1,2,3} Japanese 1B Showcase."
    )
    p.add_argument("--drive-dir", default="/content/drive/MyDrive/diffloop_ja_showcase")
    p.add_argument("--data-dir", default="", help="Defaults to <drive-dir>/data or repo data/ja_showcase_1b")
    p.add_argument("--local-nvme-dir", default="", help="Optional fast local SSD staging dir (e.g. /content/local_ja_data in Colab)")
    p.add_argument("--steps", type=int, default=15_259, help="15,259 steps x 65,536 tok/step = 1.000B tokens")
    p.add_argument("--sft-steps", type=int, default=300)
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto-scale by GPU VRAM")
    p.add_argument("--grad-accum-steps", type=int, default=0, help="0 = auto-scale to 65,536 tok/step")
    p.add_argument("--run-same-opt-nonloop", action="store_true", help="Optional 3rd run: Modern 12L trained with Turbo-Muon")
    p.add_argument(
        "--only-diffloop-v2",
        action="store_true",
        help="Train ONLY diffloop_v2_engram_ja (1.0B Arena B: Engram v2 + XToken Bridge + Glide-WSD + Warm-Clone R=3 @ 300) + matched 450-step unpacked SFT v2, reusing existing Modern 12L baseline",
    )
    p.add_argument("--auto-disconnect", action="store_true", help="Call google.colab.runtime.unassign() in finally block")
    p.add_argument("--smoke", action="store_true", help="Fast 6-step pretrain + 4-step SFT + bench + HTML smoke verification")
    args = p.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    work_root = Path(args.drive_dir)
    work_root.mkdir(parents=True, exist_ok=True)

    try:
        raw_data_dir = (
            Path(args.data_dir)
            if args.data_dir
            else (work_root / "data" if (work_root / "data" / "tokenizer.json").exists() else repo_dir / "data" / "ja_showcase_1b")
        )
        if args.local_nvme_dir:
            data_dir = _stage_data_to_local_nvme(raw_data_dir, Path(args.local_nvme_dir))
        else:
            data_dir = raw_data_dir

        manifest_p = data_dir / "dataset_manifest.json"
        manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
        vocab_size = int(manifest.get("vocab_size", 65_536))
        ja_bpt = float(manifest.get("holdouts", {}).get("ja", {}).get("utf8_bytes_per_token", 4.1))

        pretrain_file = "pretrain_smoke.uint16.bin" if (args.smoke and (data_dir / "pretrain_smoke.uint16.bin").exists()) else "pretrain_1b.uint16.bin"
        token_bin = data_dir / pretrain_file
        val_ja_bin = data_dir / "holdout_ja.uint16.bin"
        sft_jsonl = data_dir / "sft_ja_qa.jsonl"
        sft_concise_candidates = [
            data_dir / "sft_ja_concise_clean.jsonl",
            raw_data_dir / "sft_ja_concise_clean.jsonl",
            repo_dir / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl",
        ]
        sft_v2_jsonl = next((cand for cand in sft_concise_candidates if cand.exists()), sft_jsonl)
        tok_json = data_dir / "tokenizer.json"

        if args.smoke:
            ctx_len = 256
            steps = 6
            sft_steps = 4
            bsz, accum = 2, 1
            warmup = 2
            log_ev, eval_ev, save_ev = 2, 3, 3
            eval_batches = 2
        else:
            ctx_len = args.context_length
            steps = args.steps
            sft_steps = args.sft_steps
            auto_b, auto_a = _auto_batch_and_accum(ctx_len, target_tokens_per_step=65_536)
            bsz = args.batch_size if args.batch_size > 0 else auto_b
            accum = args.grad_accum_steps if args.grad_accum_steps > 0 else auto_a
            warmup = 300
            log_ev, eval_ev, save_ev = 100, 500, 500
            eval_batches = 32

        common_prefix = [
            sys.executable,
            str(repo_dir / "scripts" / "train.py"),
            "--token-bin", str(token_bin),
            "--val-token-bin", str(val_ja_bin),
            "--val-bytes-per-token", f"{ja_bpt:.5f}",
            "--val-holdout-tokens", "0",
            "--vocab-size", str(vocab_size),
            "--context-length", str(ctx_len),
            "--eval-context-length", str(min(1024, ctx_len)),
            "--eval-batch-size", "2" if args.smoke else "4",
            "--eval-batches", str(eval_batches),
            "--log-every", str(log_ev),
            "--eval-every", str(eval_ev),
            "--save-every", str(save_ev),
            "--seed", "123",
            "--eval-seed", "20260629",
            "--compile-model",
        ]

        # 1. Baseline: Modern 12L Transformer (GQA 8Q/2KV + RoPE 100k + SwiGLU + QK-Norm + Pre-RMSNorm, Fused AdamW lr=6e-4)
        baseline_flags = [
            "--dim", "960" if not args.smoke else "256",
            "--n-heads", "8" if not args.smoke else "4",
            "--n-kv-heads", "2",
            "--head-dim", "128" if not args.smoke else "64",
            "--begin-layers", "2" if not args.smoke else "1",
            "--middle-layers", "8" if not args.smoke else "2",
            "--num-loops", "1",
            "--end-layers", "2" if not args.smoke else "1",
            "--attn-mode", "gqa",
            "--rope-theta", "100000.0",
            "--kv-mode", "standard",
            "--residual-mode", "standard",
            "--mlp-activation", "swiglu",
            "--middle-ffn-mode", "dense",
            "--mtp-mode", "none",
            "--use-chunked-ce",
            "--optimizer", "adamw",
            "--adamw-lr", "6e-4",
            "--weight-decay", "0.1",
            "--schedule", "cosine",
            "--warmup-steps", str(warmup),
            "--min-lr-ratio", "0.05",
        ]

        # 2. Ours: DiffLoopLM Anytime R={1,2,3} (Wide-128 Gated TALA-MLA + FoX [-80 EOS] + 1G Diff-AttnRes + Soft-MTP + Batched Turbo-Muon + WSD + 80/20 Hybrid)
        diffloop_flags = [
            "--dim", "960" if not args.smoke else "256",
            "--n-heads", "8" if not args.smoke else "4",
            "--n-kv-heads", "2",
            "--head-dim", "128" if not args.smoke else "64",
            "--begin-layers", "2" if not args.smoke else "1",
            "--middle-layers", "4" if not args.smoke else "2",
            "--num-loops", "3",
            "--end-layers", "2" if not args.smoke else "1",
            "--attn-mode", "asym_diff",
            "--rope-theta", "100000.0",
            "--use-fox",
            "--attn-subnorm-eps", "1e-4",
            "--attn-output-gate", "elem_sigmoid",
            "--kv-mode", "tala_mla",
            "--tala-base-dim", "256" if not args.smoke else "64",
            "--tala-stage-dim", "64" if not args.smoke else "32",
            "--tala-rope-dim", "32" if not args.smoke else "16",
            "--tala-mla-weight-norm",
            "--multi-exit-residuals",
            "--residual-mode", "diff_attn_res",
            "--mlp-activation", "swiglu",
            "--mlp-hidden-dim", "2080" if not args.smoke else "512",
            "--middle-ffn-mode", "dense",
            "--mtp-mode", "soft",
            "--loop-mtp-weight", "0.15",
            "--use-eos-doc-reset",
            "--use-chunked-ce",
            "--optimizer", "muon",
            "--turbo-muon",
            "--cautious-wd",
            "--muon-wd", "0.018",
            "--muon-split-concat",
            "--muon-lr", "0.01",
            "--adamw-lr", "3e-4",
            "--weight-decay", "0.1",
            "--schedule", "wsd",
            "--warmup-steps", str(warmup),
            "--wsd-decay-frac", "0.18",
            "--min-lr-ratio", "0.05",
            "--varloop-hybrid-prob", "0.20",
        ]

        runs_dir = work_root / "runs"
        base_out = runs_dir / "baseline_modern12l_gqa_adamw"

        if args.only_diffloop_v2:
            v2_sft_steps = 4 if args.smoke else 450
            diffloop_v2_flags = [
                "--dim", "960" if not args.smoke else "256",
                "--n-heads", "8" if not args.smoke else "4",
                "--n-kv-heads", "2",
                "--head-dim", "128" if not args.smoke else "64",
                "--begin-layers", "2",
                "--middle-layers", "4" if not args.smoke else "2",
                "--num-loops", "3",
                "--end-layers", "2" if not args.smoke else "1",
                "--attn-mode", "asym_diff",
                "--rope-theta", "100000.0",
                "--use-fox",
                "--attn-subnorm-eps", "1e-4",
                "--attn-output-gate", "elem_sigmoid",
                "--kv-mode", "tala_mla",
                "--tala-base-dim", "256" if not args.smoke else "64",
                "--tala-stage-dim", "64" if not args.smoke else "32",
                "--tala-rope-dim", "32" if not args.smoke else "16",
                "--tala-mla-weight-norm",
                "--multi-exit-residuals",
                "--residual-mode", "diff_attn_res",
                "--mlp-activation", "swiglu",
                "--mlp-hidden-dim", "2080" if not args.smoke else "512",
                "--middle-ffn-mode", "dense",
                "--use-xtoken-bridge",
                "--xtoken-bridge-rank", "256" if not args.smoke else "64",
                "--use-engram",
                "--engram-v2-init",
                "--engram-scope", "second_stem",
                "--engram-table-size", "524288" if not args.smoke else "4096",
                "--engram-dim", "256" if not args.smoke else "64",
                "--engram-num-hashes", "4",
                "--engram-orders", "2,3",
                "--engram-lr-mult", "10.0",
                "--mtp-mode", "soft",
                "--loop-mtp-weight", "0.15",
                "--use-eos-doc-reset",
                "--eos-token-id", "2",
                "--use-chunked-ce",
                "--ce-chunk-tokens", "1024",
                "--varloop-detached-r1",
                "--varloop-detached-r3-prob", "0.35",
                "--varloop-warm-clone-r3-step", str(warmup),
                "--optimizer", "muon",
                "--turbo-muon",
                "--cautious-wd",
                "--muon-wd", "0.018",
                "--muon-split-concat",
                "--muon-lr", "0.01",
                "--adamw-lr", "3e-4",
                "--weight-decay", "0.1",
                "--schedule", "glide_wsd",
                "--glide-min-mult", "0.35",
                "--warmup-steps", str(warmup),
                "--wsd-decay-frac", "0.18",
                "--min-lr-ratio", "0.03",
            ]

            dl_out = runs_dir / "diffloop_v2_engram_ja"
            dl_ckpt = _run_train_with_oom_fallback(repo_dir, dl_out, common_prefix, diffloop_v2_flags, bsz, accum, steps)

            dl_sft_dir = runs_dir / "diffloop_v2_engram_sft"
            dl_sft_ckpt = dl_sft_dir / "model-sft-final.pt"
            if not dl_sft_ckpt.exists():
                print(
                    f"[Colab Runner] Running matched 450-step unpacked pos=0 SFT v2 for DiffLoopLM v2 Engram ({sft_v2_jsonl})...",
                    flush=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(repo_dir / "scripts" / "sft_chat.py"),
                        "--init-checkpoint", str(dl_ckpt),
                        "--sft-jsonl", str(sft_v2_jsonl),
                        "--tokenizer", str(tok_json),
                        "--output-dir", str(dl_sft_dir),
                        "--context-length", "256" if args.smoke else "512",
                        "--batch-size", "2" if args.smoke else "8",
                        "--grad-accum-steps", "1" if args.smoke else "2",
                        "--max-steps", str(v2_sft_steps),
                        "--optimizer", "muon",
                        "--lr", "5e-5",
                        "--muon-lr", "0.0008",
                        "--engram-lr-mult", "2.0",
                        "--no-pack",
                        "--warmup-steps", "1" if args.smoke else "35",
                        "--log-every", "2" if args.smoke else "50",
                        "--eval-every", "2" if args.smoke else "150",
                        "--seed", "20261209",
                    ],
                    check=True,
                )

            # Reuse existing Baseline Modern 12L checkpoints if present on Drive (or local repo when not --smoke)
            local_ref_runs = repo_dir / "runs" / "colab_ja_showcase_1b" / "runs"
            base_ckpt_candidates = [
                base_out / f"model-final-step-{steps:08d}.pt",
                *(
                    [
                        base_out / "model-final-step-00015259.pt",
                        local_ref_runs / "baseline_modern12l_gqa_adamw" / "model-final-step-00015259.pt",
                    ]
                    if not args.smoke
                    else []
                ),
            ]
            base_metrics_candidates = [
                base_out / "metrics.jsonl",
                *([local_ref_runs / "baseline_modern12l_gqa_adamw" / "metrics.jsonl"] if not args.smoke else []),
            ]
            base_sft_candidates = [
                runs_dir / "baseline_modern12l_sft_v2" / "model-sft-final.pt",
                *(
                    [
                        local_ref_runs / "baseline_modern12l_sft_v2" / "model-sft-final.pt",
                        runs_dir / "baseline_modern12l_sft" / "model-sft-final.pt",
                    ]
                    if not args.smoke
                    else []
                ),
            ]

            resolved_base_ckpt = next((c for c in base_ckpt_candidates if c.exists()), None)
            resolved_base_metrics = next((c for c in base_metrics_candidates if c.exists()), base_out / "metrics.jsonl")
            resolved_base_sft = next((c for c in base_sft_candidates if c.exists()), None)

            if args.smoke and (resolved_base_ckpt is None or resolved_base_sft is None):
                resolved_base_ckpt = _run_train_with_oom_fallback(
                    repo_dir, base_out, common_prefix, baseline_flags, bsz, accum, steps
                )
                resolved_base_metrics = base_out / "metrics.jsonl"
                smoke_base_sft_dir = runs_dir / "baseline_modern12l_sft_v2"
                resolved_base_sft = smoke_base_sft_dir / "model-sft-final.pt"
                if not resolved_base_sft.exists():
                    subprocess.run(
                        [
                            sys.executable,
                            str(repo_dir / "scripts" / "sft_chat.py"),
                            "--init-checkpoint", str(resolved_base_ckpt),
                            "--sft-jsonl", str(sft_v2_jsonl),
                            "--tokenizer", str(tok_json),
                            "--output-dir", str(smoke_base_sft_dir),
                            "--context-length", "256",
                            "--batch-size", "2",
                            "--grad-accum-steps", "1",
                            "--max-steps", str(v2_sft_steps),
                            "--optimizer", "adamw",
                            "--lr", "5e-5",
                            "--no-pack",
                            "--warmup-steps", "1",
                            "--log-every", "2",
                            "--eval-every", "2",
                            "--seed", "20261209",
                        ],
                        check=True,
                    )
            elif resolved_base_ckpt is not None and resolved_base_sft is None:
                # Baseline pretrain is on Drive, SFT v2 not yet on Drive -> run 2-minute matched SFT v2 once
                drive_base_sft_v2 = runs_dir / "baseline_modern12l_sft_v2"
                resolved_base_sft = drive_base_sft_v2 / "model-sft-final.pt"
                print("[Colab Runner] Running matched 450-step unpacked SFT v2 for existing Baseline Modern 12L...", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(repo_dir / "scripts" / "sft_chat.py"),
                        "--init-checkpoint", str(resolved_base_ckpt),
                        "--sft-jsonl", str(sft_v2_jsonl),
                        "--tokenizer", str(tok_json),
                        "--output-dir", str(drive_base_sft_v2),
                        "--context-length", "512",
                        "--batch-size", "8",
                        "--grad-accum-steps", "2",
                        "--max-steps", str(v2_sft_steps),
                        "--optimizer", "adamw",
                        "--lr", "5e-5",
                        "--no-pack",
                        "--warmup-steps", "35",
                        "--log-every", "50",
                        "--eval-every", "150",
                        "--seed", "20261209",
                    ],
                    check=True,
                )

            if resolved_base_ckpt is not None and resolved_base_sft is not None:
                reports_dir = work_root / "reports_v2"
                reports_dir.mkdir(parents=True, exist_ok=True)
                bench_json = reports_dir / "ad_showcase_v2_results.json"
                bench_md = reports_dir / "ad_showcase_v2_report.md"
                html_out = reports_dir / "ad_internal_showcase_v2.html"
                subprocess.run(
                    [
                        sys.executable,
                        str(repo_dir / "scripts" / "bench_ad_showcase.py"),
                        "--data-dir", str(data_dir),
                        "--baseline-ckpt", str(resolved_base_ckpt),
                        "--diffloop-ckpt", str(dl_ckpt),
                        "--baseline-sft-ckpt", str(resolved_base_sft),
                        "--diffloop-sft-ckpt", str(dl_sft_ckpt),
                        "--baseline-metrics", str(resolved_base_metrics),
                        "--diffloop-metrics", str(dl_out / "metrics.jsonl"),
                        "--out-json", str(bench_json),
                        "--out-md", str(bench_md),
                        *(["--smoke"] if args.smoke else []),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        sys.executable,
                        str(repo_dir / "scripts" / "generate_ad_showcase_html.py"),
                        "--bench-json", str(bench_json),
                        "--out-html", str(html_out),
                    ],
                    check=True,
                )
                print(
                    f"[Colab Runner] ALL DONE (--only-diffloop-v2)! Checkpoints: {dl_ckpt}, {dl_sft_ckpt} | Report: {bench_json}",
                    flush=True,
                )
            else:
                print(
                    f"[Colab Runner] DiffLoopLM v2 pretrain & SFT v2 COMPLETE! Checkpoints saved to:\n"
                    f"  Pretrain: {dl_ckpt}\n"
                    f"  SFT v2:   {dl_sft_ckpt}\n"
                    f"  Metrics:  {dl_out / 'metrics.jsonl'}\n"
                    f"(Baseline Modern 12L checkpoints are stored locally; run final evaluation locally after downloading.)",
                    flush=True,
                )
            return

        dl_out = runs_dir / "diffloop_r123_ja"

        base_ckpt = _run_train_with_oom_fallback(repo_dir, base_out, common_prefix, baseline_flags, bsz, accum, steps)
        dl_ckpt = _run_train_with_oom_fallback(repo_dir, dl_out, common_prefix, diffloop_flags, bsz, accum, steps)

        if args.run_same_opt_nonloop:
            nonloop_muon_flags = [
                *baseline_flags[:-12],
                "--optimizer", "muon",
                "--turbo-muon",
                "--cautious-wd",
                "--muon-wd", "0.018",
                "--muon-split-concat",
                "--muon-lr", "0.01",
                "--adamw-lr", "3e-4",
                "--weight-decay", "0.1",
                "--schedule", "wsd",
                "--warmup-steps", str(warmup),
                "--wsd-decay-frac", "0.18",
                "--min-lr-ratio", "0.05",
            ]
            _run_train_with_oom_fallback(
                repo_dir, runs_dir / "ablation_modern12l_turbo_muon", common_prefix, nonloop_muon_flags, bsz, accum, steps
            )

        # 3. Identical 5-Minute Assistant-Masked Japanese Q&A SFT on Both Checkpoints
        base_sft_dir = runs_dir / "baseline_modern12l_sft"
        dl_sft_dir = runs_dir / "diffloop_r123_sft"
        base_sft_ckpt = base_sft_dir / "model-sft-final.pt"
        dl_sft_ckpt = dl_sft_dir / "model-sft-final.pt"

        for s_label, init_pt, s_dir, s_pt, s_opt in [
            ("Baseline Modern 12L SFT", base_ckpt, base_sft_dir, base_sft_ckpt, "adamw"),
            ("DiffLoopLM R={1,2,3} SFT", dl_ckpt, dl_sft_dir, dl_sft_ckpt, "muon"),
        ]:
            if not s_pt.exists():
                print(f"[Colab Runner] Running Assistant-Masked Japanese Q&A SFT for {s_label}...", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(repo_dir / "scripts" / "sft_chat.py"),
                        "--init-checkpoint", str(init_pt),
                        "--sft-jsonl", str(sft_jsonl),
                        "--tokenizer", str(tok_json),
                        "--output-dir", str(s_dir),
                        "--context-length", "256" if args.smoke else "1024",
                        "--batch-size", "2" if args.smoke else str(min(8, bsz)),
                        "--grad-accum-steps", "1" if args.smoke else "2",
                        "--max-steps", str(sft_steps),
                        "--optimizer", s_opt,
                        "--warmup-steps", "1" if args.smoke else "25",
                        "--log-every", "2" if args.smoke else "25",
                        "--eval-every", "2" if args.smoke else "100",
                    ],
                    check=True,
                )

        # 4. Warmed-Up AD Showcase Benchmark & Interactive HTML Dashboard Generation
        reports_dir = work_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        bench_json = reports_dir / "ad_showcase_results.json"
        bench_md = reports_dir / "ad_showcase_report.md"
        html_out = reports_dir / "ad_internal_showcase.html"

        bench_cmd = [
            sys.executable,
            str(repo_dir / "scripts" / "bench_ad_showcase.py"),
            "--data-dir", str(data_dir),
            "--baseline-ckpt", str(base_ckpt),
            "--diffloop-ckpt", str(dl_ckpt),
            "--baseline-sft-ckpt", str(base_sft_ckpt),
            "--diffloop-sft-ckpt", str(dl_sft_ckpt),
            "--baseline-metrics", str(base_out / "metrics.jsonl"),
            "--diffloop-metrics", str(dl_out / "metrics.jsonl"),
            "--out-json", str(bench_json),
            "--out-md", str(bench_md),
            *(["--smoke"] if args.smoke else []),
        ]
        subprocess.run(bench_cmd, check=True)

        subprocess.run(
            [
                sys.executable,
                str(repo_dir / "scripts" / "generate_ad_showcase_html.py"),
                "--bench-json", str(bench_json),
                "--out-html", str(html_out),
            ],
            check=True,
        )
        print(f"[Colab Runner] ALL DONE! Interactive HTML Dashboard saved to: {html_out}", flush=True)
    finally:
        if args.auto_disconnect:
            print("[Colab Runner] --auto-disconnect enabled; flushing buffers and releasing Colab GPU runtime...", flush=True)
            time.sleep(3)
            try:
                from google.colab import runtime  # type: ignore[import-not-found]

                runtime.unassign()
            except Exception as exc:
                print(f"[Colab Runner] google.colab.runtime.unassign() not active outside Colab ({exc}).", flush=True)


if __name__ == "__main__":
    main()
