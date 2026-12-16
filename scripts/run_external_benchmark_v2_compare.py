from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_external_slms_tool_suite as bench  # noqa: E402
from diff_loop_llm import IncrementalDecodeSession  # noqa: E402
from run_2b_production_posttrain import _load_2b_checkpoint  # noqa: E402


def evaluate_diffloop_on_frozen_benchmark(
    ckpt_path: Path,
    *,
    loops_list: tuple[int, ...] = (2, 3),
    display_prefix: str = "DiffLoopLM v2-MoE (V4 Agentic",
    model_id_prefix: str = "diffloop_v4",
    repetition_penalty: float = 1.0,
    needle_trials: int = 6,
    device: str = "cuda",
    sanity_only: bool = False,
) -> dict[str, Any]:
    """
    Evaluates a DiffLoopLM checkpoint (`use_gear_tokens=False`) on the 100% frozen
    64-task benchmark (`bench_external_slms_tool_suite.py`, `do_sample=False`).
    """
    vfs = bench.build_virtual_workspace()
    corpus = bench.build_web_corpus()
    all_tasks = bench.build_benchmark_64_tasks()
    tasks_to_run = [all_tasks[16], all_tasks[8], all_tasks[28]] if sanity_only else all_tasks

    h100_tok_path = ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"
    val_ja_bin = ROOT / "runs" / "diffloop_2b_h100" / "ckpt_stage2_32k" / "val_ja.uint16.bin"
    dl_tok = Tokenizer.from_file(str(h100_tok_path))

    out_models: dict[str, Any] = {}
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    m = _load_2b_checkpoint(
        ckpt_path,
        device,
        mixed_bf16=False,
        offload_engram=False,
        trainable=False,
        checkpoint_loops=False,
    )
    m.eval()
    param_counts = bench._count_diffloop_params(m)
    try:
        for r_l in loops_list:
            m_t0 = time.time()
            disp = f"{display_prefix} @ R={r_l})"
            mid = f"{model_id_prefix}_r{r_l}"
            print(f"\n[Bench V2] === Evaluating {disp} on frozen 64-task suite ===", flush=True)
            sys_prof = (
                {"model_vram_gib": round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3), "kv_cache": {}, "passkey_retrieval": {}}
                if sanity_only
                else bench._profile_diffloop_systems(
                    m, dl_tok, val_ja_bin, active_loops=int(r_l), device=device, needle_trials=needle_trials
                )
            )
            sess_eval = IncrementalDecodeSession(
                m,
                batch_size=1,
                max_seq_len=2560,
                active_loops=int(r_l),
                dtype=torch.bfloat16,
                device=device,
                offload_engram_to_cpu=False,
                use_cuda_graph=True,
            )
            closed_recs: list[dict[str, Any]] = []
            tool_recs: list[dict[str, Any]] = []
            try:
                for t in tasks_to_run:
                    if t.allow_closed_book and not sanity_only:
                        closed_recs.append(
                            bench._run_diffloop_episode(
                                sess_eval,
                                dl_tok,
                                t,
                                vfs,
                                corpus,
                                active_loops=int(r_l),
                                use_gear_tokens=False,
                                forbid_gear_tokens=True,
                                tool_augmented=False,
                                repetition_penalty=repetition_penalty,
                            )
                        )
                    tool_recs.append(
                        bench._run_diffloop_episode(
                            sess_eval,
                            dl_tok,
                            t,
                            vfs,
                            corpus,
                            active_loops=int(r_l),
                            use_gear_tokens=False,
                            forbid_gear_tokens=True,
                            tool_augmented=True,
                            repetition_penalty=repetition_penalty,
                        )
                    )
            finally:
                del sess_eval
                gc.collect()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()

            summary = bench._summarize_model_results(closed_recs, tool_recs)
            out_models[mid] = {
                "display_name": disp,
                "pretrain_tokens": "11.76B (0.012T)",
                "param_counts": param_counts,
                "systems_profile": sys_prof,
                "summary": summary,
                "closed_records": closed_recs,
                "tool_records": tool_recs,
                "elapsed_sec": round(time.time() - m_t0, 2),
            }
            print(
                f"[Bench V2] Finished {disp} in {time.time() - m_t0:.1f}s | Tools={summary['tools_overall_64_pct']:.1f}% | "
                f"bash={summary['tools_B_bash_pct']:.1f}% | Know={summary['tools_A_knowledge_pct']:.1f}% | "
                f"Quant={summary['tools_C_quant_pct']:.1f}% | Comp={summary['tools_D_composite_pct']:.1f}% | "
                f"Rest={summary['tools_D_restraint_pass_pct']:.1f}% | Valid={summary['tool_call_syntax_validity_pct']:.1f}%",
                flush=True,
            )
    finally:
        del m
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out_models


def merge_and_write_v2_benchmark(
    v4_models: dict[str, Any],
    *,
    v1_json_path: Path,
    out_dir: Path,
    repetition_penalty: float = 1.0,
    device: str = "cuda",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_data = json.loads(v1_json_path.read_text(encoding="utf-8"))
    v1_models = v1_data.get("models", {})

    ordered: dict[str, Any] = {}
    if "diffloop_v3_1_r3" in v1_models:
        ordered["diffloop_v3_1_r3"] = v1_models["diffloop_v3_1_r3"]
    for k, v in v4_models.items():
        ordered[k] = v
    for k in ("lfm25_1b2_instruct", "sarashina22_1b_instruct", "sarashina22_3b_instruct"):
        if k in v1_models:
            ordered[k] = v1_models[k]

    tot_wall = round(sum(float(m.get("elapsed_sec", 0.0)) for m in ordered.values()), 2)
    merged: dict[str, Any] = {
        "device": device,
        "sanity_only": False,
        "repetition_penalty": float(repetition_penalty),
        "frozen_suite_source": "scripts/bench_external_slms_tool_suite.py",
        "v1_baselines_source": str(v1_json_path),
        "total_wall_sec": tot_wall,
        "models": ordered,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    bench._write_benchmark_report_md(merged, out_dir / "benchmark_report.md")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate DiffLoopLM V4 on the frozen 64-task External Benchmark and compare with V3.1, LFM2.5-1.2B, Sarashina2.2-1B/3B")
    ap.add_argument("--v4-ckpt", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v4_agentic" / "ckpt_post4_consolidated_final.pt"))
    ap.add_argument("--v1-json", default=str(ROOT / "runs" / "external_slm_benchmark_v1" / "benchmark_results.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "external_slm_benchmark_v2"))
    ap.add_argument("--loops", default="2,3", help="Comma-separated active_loops values to evaluate (default '2,3').")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--needle-trials", type=int, default=6)
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    loops = tuple(int(x.strip()) for x in args.loops.split(",") if x.strip())
    v4_models = evaluate_diffloop_on_frozen_benchmark(
        Path(args.v4_ckpt),
        loops_list=loops,
        repetition_penalty=args.repetition_penalty,
        needle_trials=args.needle_trials,
        device=args.device,
        sanity_only=args.sanity_only,
    )
    if args.sanity_only:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "sanity_v4.json").write_text(json.dumps(v4_models, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Bench V2 Sanity] Saved -> {out_dir / 'sanity_v4.json'}", flush=True)
        return

    merged = merge_and_write_v2_benchmark(
        v4_models,
        v1_json_path=Path(args.v1_json),
        out_dir=Path(args.out_dir),
        repetition_penalty=args.repetition_penalty,
        device=args.device,
    )
    print(f"[Bench V2] Comparison report written -> {Path(args.out_dir) / 'benchmark_report.md'} (models={list(merged['models'].keys())})", flush=True)


if __name__ == "__main__":
    main()
