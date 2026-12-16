from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diff_loop_llm.config import DiffLoopConfig
from diff_loop_llm.inference import IncrementalDecodeSession
from diff_loop_llm.model import DiffLoopLM
from diff_loop_llm.optim import HybridMuonAdamW


def _make_v2_config() -> DiffLoopConfig:
    return DiffLoopConfig(
        vocab_size=65536,
        dim=960,
        n_heads=8,
        n_kv_heads=2,
        head_dim=128,
        context_length=2048,
        begin_layers=2,
        middle_layers=4,
        num_loops=3,
        end_layers=2,
        attn_mode="asym_diff",
        attn_output_gate="elem_sigmoid",
        attn_subnorm_eps=1e-4,
        rope_theta=100000.0,
        use_fox=True,
        use_eos_doc_reset=True,
        eos_token_id=2,
        kv_mode="tala_mla",
        tala_base_dim=256,
        tala_stage_dim=64,
        tala_rope_dim=32,
        tala_mla_weight_norm=True,
        residual_mode="diff_attn_res",
        multi_exit_residuals=True,
        mlp_hidden_dim_override=2080,
        mlp_activation="swiglu",
        middle_ffn_mode="dense",
        use_xtoken_bridge=True,
        xtoken_bridge_rank=256,
        use_engram=True,
        engram_v2_init=True,
        engram_scope="second_stem",
        engram_table_size=524288,
        engram_dim=256,
        engram_num_hashes=4,
        engram_orders=(2, 3),
        mtp_mode="soft",
        loop_mtp_weight=0.15,
        use_chunked_ce=True,
        ce_chunk_tokens=1024,
    )


def benchmark_training(cfg: DiffLoopConfig, device: str = "cuda") -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(123)
    model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
    model.compile_blocks()
    opt = HybridMuonAdamW(
        model,
        muon_lr=0.01,
        adamw_lr=3e-4,
        adamw_weight_decay=0.1,
        muon_weight_decay=0.018,
        hyperball=False,
        turbo_muon=True,
        cautious_wd=True,
        muon_split_concat=True,
        engram_lr_mult=10.0,
    )

    bsz = 4
    accum = 2  # 2 microbatches of 4 x 2048 = 16,384 tok/iter for fast deterministic timing
    seq_len = 2048
    step_toks = bsz * accum * seq_len
    inp = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device=device, dtype=torch.long)
    inp[:, 512] = 2
    inp[:, 1536] = 2
    tgt = torch.randint(3, cfg.vocab_size, (bsz, seq_len), device=device, dtype=torch.long)

    out: dict[str, Any] = {}
    for run_r3, label in ((False, "R2_detached_R1_step"), (True, "R3_aligned_KL_step")):
        # Warmup (compiles Inductor + Triton autotune/JIT)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    main_l, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=run_r3)
                ((main_l + cfg.loop_mtp_weight * mtp_l) / accum).backward()
            opt.step()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        n_timed = 5
        t0 = time.perf_counter()
        for _ in range(n_timed):
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    main_l, mtp_l, _ = model.forward_detached_r1_varloop_losses(inp, tgt, run_r3=run_r3)
                ((main_l + cfg.loop_mtp_weight * mtp_l) / accum).backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tok_s = (n_timed * step_toks) / dt
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
        out[label] = {
            "tokens_per_sec": round(tok_s, 1),
            "ms_per_microbatch": round((dt / (n_timed * accum)) * 1000.0, 2),
            "peak_vram_mib": round(peak_mib, 1),
        }

    # Weighted 65% R=2 + 35% R=3 effective throughput (`varloop_detached_r3_prob=0.35`)
    # and 80% R=2 + 20% R=3 effective throughput (`varloop_detached_r3_prob=0.20`)
    t_r2 = 1.0 / out["R2_detached_R1_step"]["tokens_per_sec"]
    t_r3 = 1.0 / out["R3_aligned_KL_step"]["tokens_per_sec"]
    out["effective_tok_s_p20"] = round(1.0 / (0.80 * t_r2 + 0.20 * t_r3), 1)
    out["effective_tok_s_p35"] = round(1.0 / (0.65 * t_r2 + 0.35 * t_r3), 1)

    del model, opt, inp, tgt
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def benchmark_decode(cfg: DiffLoopConfig, device: str = "cuda") -> dict[str, Any]:
    points = [
        ("B1_ctx256_R1", 1, 256, 1),
        ("B1_ctx256_R2", 1, 256, 2),
        ("B1_ctx256_R3", 1, 256, 3),
        ("B1_ctx512_R2", 1, 512, 2),
        ("B32_ctx256_R2", 32, 256, 2),
        ("B32_ctx4096_R2", 32, 4096, 2),
    ]
    res: dict[str, Any] = {}
    for offload_mode, mode_key in ((False, "gpu_resident"), (True, "cpu_pinned_0mb")):
        res[mode_key] = {}
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(123)
        model = DiffLoopLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        for tag, bsz, ctx_len, r_loops in points:
            warmup = 96 if bsz == 1 else 32
            timed = 128 if bsz == 1 else 64
            sess = IncrementalDecodeSession(
                model,
                batch_size=bsz,
                max_seq_len=ctx_len + warmup + timed + 8,
                active_loops=r_loops,
                dtype=torch.bfloat16,
                device=device,
                use_cuda_graph=True,
                offload_engram_to_cpu=offload_mode,
            )
            p_ids = torch.randint(10, cfg.vocab_size, (bsz, ctx_len), device=device, dtype=torch.long)
            lg = sess.prefill(p_ids, last_token_only=True)
            cur = lg.argmax(dim=-1)
            del p_ids, lg
            for _ in range(warmup):
                cur = sess.decode_step(cur).argmax(dim=-1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(timed):
                cur = sess.decode_step(cur).argmax(dim=-1)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            res[mode_key][tag] = {
                "ms_per_step": round((dt / timed) * 1000.0, 3),
                "tokens_per_sec": round((bsz * timed) / dt, 1),
                "steady_vram_mib": round(torch.cuda.memory_allocated() / (1024.0**2), 1),
            }
            del sess
            gc.collect()
            torch.cuda.empty_cache()
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["before", "after"])
    ap.add_argument("--out-json", default=str(ROOT / "runs" / "round11_ja_precheck" / "kernel_fusion_bench.json"))
    args = ap.parse_args()

    cfg = _make_v2_config()
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    payload[args.phase] = {
        "training": benchmark_training(cfg),
        "decode": benchmark_decode(cfg),
    }
    out_p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({args.phase: payload[args.phase]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
