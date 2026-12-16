from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import DiffLoopConfig, DiffLoopLM, IncrementalDecodeSession, count_parameters


@torch.no_grad()
def bench_config(
    label: str,
    cfg: DiffLoopConfig,
    batch_sizes: list[int],
    ctx_len: int = 4096,
    decode_steps: int = 32,
    inject_mid_eos_reset: bool = False,
) -> dict:
    torch.cuda.empty_cache()
    model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    # If testing realistic multi-doc / decayed context, give forget_slot_bias a strong reset on token_id == 2
    if inject_mid_eos_reset and cfg.use_fox:
        emb_eos = model.token_embedding.weight[2].detach().float()
        emb_eos_unit = emb_eos / emb_eos.norm().clamp_min(1e-6)
        for group in (model.begin, model.middle, model.end):
            for blk in group:
                if blk.attn.forget_proj is not None:
                    # Negative projection along token_id=2 direction -> f_eos ~ sigmoid(-30) -> hard reset!
                    blk.attn.forget_proj.weight.copy_(
                        (-35.0 * emb_eos_unit).unsqueeze(0).expand_as(blk.attn.forget_proj.weight).to(torch.bfloat16)
                    )

    params = count_parameters(model)
    per_batch_results = []
    cache_info = {}

    for bsz in batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            sess = IncrementalDecodeSession(
                model,
                batch_size=bsz,
                max_seq_len=ctx_len + decode_steps + 4,
                dtype=torch.bfloat16,
                device="cuda",
                enable_fox_pruning=True,
            )
            if not cache_info:
                cache_info = sess.cache_bytes()

            # Fast synthetic prefill populate up to `ctx_len` so we benchmark pure steady-state decode at `ctx_len`
            sess.pos = ctx_len
            if sess.c_base_cache is not None:
                sess.c_base_cache[:, :ctx_len, :].normal_(0.0, 0.5)
            for t in (*sess.s_stage_caches, *sess.k_pe_caches, *sess.k_caches, *sess.v_caches):
                t[:, :ctx_len].normal_(0.0, 0.5)
            if sess.has_fox:
                for eff_i in range(sess.num_eff_layers):
                    # Smooth decay -0.002/tok; if inject_mid_eos_reset, step drop of -30.0 at ctx_len // 2
                    t_idx = torch.arange(ctx_len, device="cuda", dtype=torch.float32)
                    c_line = -0.002 * t_idx
                    if inject_mid_eos_reset:
                        c_line = torch.where(t_idx >= (ctx_len // 2), c_line - 30.0, c_line)
                    sess.cum_c_caches[eff_i][:, :, :ctx_len].copy_(
                        c_line.view(1, 1, ctx_len).expand(bsz, sess.total_q_heads, ctx_len)
                    )
                    sess.running_c[eff_i].copy_(sess.cum_c_caches[eff_i][:, :, ctx_len - 1])

            tok = torch.randint(3, cfg.vocab_size, (bsz, 1), device="cuda")
            # Warmup
            for _ in range(4):
                _ = sess.decode_step(tok)
            sess.pos = ctx_len
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(decode_steps):
                _ = sess.decode_step(tok)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tok_s = (bsz * decode_steps) / dt
            ms_per_step = (dt * 1000.0) / decode_steps
            alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
            per_batch_results.append(
                {
                    "batch_size": bsz,
                    "decode_tok_per_sec": round(tok_s, 1),
                    "step_latency_ms": round(ms_per_step, 2),
                    "peak_alloc_gb": round(alloc_gb, 2),
                }
            )
            del sess
        except torch.cuda.OutOfMemoryError:
            per_batch_results.append({"batch_size": bsz, "status": "OOM"})
            torch.cuda.empty_cache()
            break

    # Find max rollout batch size at ctx_len=4096 that fits under 21.5 GB allocated VRAM
    model_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024**3)
    bytes_per_seq = cache_info.get("total_bytes_per_token", 1) * (ctx_len + decode_steps)
    est_max_batch_22gb = int(((21.5 - model_gb) * (1024**3)) // max(1, int(bytes_per_seq * 1.12)))

    del model
    torch.cuda.empty_cache()
    return {
        "label": label,
        "unique_params_m": round(params["total_unique_params"] / 1e6, 2),
        "kv_bytes_per_tok": cache_info.get("kv_bytes_per_token", 0),
        "total_cache_bytes_per_tok_incl_fox": cache_info.get("total_bytes_per_token", 0),
        "est_max_rollout_batch_ctx4k_24gb": est_max_batch_22gb,
        "benchmarks": per_batch_results,
    }


def main() -> None:
    # Hard-cap physical 24 GB RTX 4090 VRAM at 92% (~22.1 GB) so Windows WDDM never pages into slow PCIe system RAM
    torch.cuda.set_per_process_memory_fraction(0.92)
    common = dict(
        dim=960,
        n_heads=15,
        n_kv_heads=3,
        head_dim=64,
        context_length=4096,
        attn_mode="asym_diff",
        use_fox=True,
        use_attn_subnorm=False,
        residual_mode="diff_attn_res",
    )

    configs = [
        (
            "1. Non-Looped 12L Standard GQA+FoX (148.4M, Dense 4k)",
            DiffLoopConfig(**common, begin_layers=4, middle_layers=4, num_loops=1, end_layers=4, kv_mode="standard"),
            False,
        ),
        (
            "2. Looped 2-4x2-2 Standard GQA+FoX (109.2M, Dense 4k)",
            DiffLoopConfig(**common, begin_layers=2, middle_layers=4, num_loops=2, end_layers=2, kv_mode="standard"),
            False,
        ),
        (
            "3. Looped 2-4x2-2 Standard GQA+FoX (109.2M, Packed 4k w/ mid-<EOS> pruning)",
            DiffLoopConfig(**common, begin_layers=2, middle_layers=4, num_loops=2, end_layers=2, kv_mode="standard"),
            True,
        ),
        (
            "4. Looped 2-4x2-2 Absorbed TALA-MLA+FoX (108.1M, Dense 4k)",
            DiffLoopConfig(
                **common,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                kv_mode="tala_mla",
                tala_base_dim=192,
                tala_stage_dim=64,
                tala_rope_dim=16,
            ),
            False,
        ),
        (
            "5. Looped 2-4x2-2 Absorbed TALA-MLA+FoX (108.1M, Packed 4k w/ mid-<EOS> pruning)",
            DiffLoopConfig(
                **common,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                kv_mode="tala_mla",
                tala_base_dim=192,
                tala_stage_dim=64,
                tala_rope_dim=16,
            ),
            True,
        ),
    ]

    results = []
    batch_sizes = [1, 16, 64, 192, 512, 1280]
    for label, cfg, mid_eos in configs:
        res = bench_config(label, cfg, batch_sizes=batch_sizes, ctx_len=4096, decode_steps=64, inject_mid_eos_reset=mid_eos)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    out_path = Path(__file__).resolve().parents[1] / "runs" / "decode_benchmark_rtx4090.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
