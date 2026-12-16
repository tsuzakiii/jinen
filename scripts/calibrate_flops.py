from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import DiffLoopConfig, DiffLoopLM, count_parameters, estimate_diff_loop_flops  # noqa: E402


def fmt_m(val: float) -> str:
    return f"{val / 1e6:.1f}M"


def main() -> None:
    """
    Prints an iso-FLOPs calibration table comparing our 4 progressive ablation configs
    directly against the historical `hyperloop_ssm` 100M benchmarks:
      - Hyperloop K=2 dim896 (2-4x2-2): 340.9M forward FLOPs/tok, 120.9M params -> 3.6144 loss
      - Mamba-3 SISO L35:               358.3M forward FLOPs/tok, 158.4M params -> 3.6418 loss
    """
    candidates: list[tuple[str, DiffLoopConfig]] = [
        (
            "run0_gqa_stdres",
            DiffLoopConfig(
                dim=768,
                n_heads=12,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="gqa",
                residual_mode="standard",
                middle_ffn_mode="dense",
                use_engram=False,
            ),
        ),
        (
            "run1_asym_diff_stdres",
            DiffLoopConfig(
                dim=768,
                n_heads=12,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                residual_mode="standard",
                middle_ffn_mode="dense",
                use_engram=False,
            ),
        ),
        (
            "run2_asym_diff_attnres",
            DiffLoopConfig(
                dim=768,
                n_heads=12,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                residual_mode="diff_attn_res",
                middle_ffn_mode="dense",
                use_engram=False,
            ),
        ),
        (
            "run3_full_moe8x2_engram",
            DiffLoopConfig(
                dim=768,
                n_heads=12,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                residual_mode="diff_attn_res",
                middle_ffn_mode="moe",
                moe_num_experts=8,
                moe_top_k=2,
                use_engram=True,
                engram_table_size=131_072,
                engram_dim=256,
            ),
        ),
        (
            "ref_sym_diff_v2_stdres",
            DiffLoopConfig(
                dim=768,
                n_heads=12,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="sym_diff_v2",
                residual_mode="standard",
                middle_ffn_mode="dense",
                use_engram=False,
            ),
        ),
        (
            "iso_dim896_asym_diff_attnres",
            DiffLoopConfig(
                dim=896,
                n_heads=14,
                n_kv_heads=2,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                residual_mode="diff_attn_res",
                middle_ffn_mode="dense",
                use_engram=False,
            ),
        ),
        (
            "iso_dim960_asym_diff_attnres",
            DiffLoopConfig(
                dim=960,
                n_heads=15,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                residual_mode="diff_attn_res",
                middle_ffn_mode="dense",
                use_engram=False,
            ),
        ),
        (
            "iso340m_full_dim960_moe8x2_engram",
            DiffLoopConfig(
                dim=960,
                n_heads=15,
                n_kv_heads=3,
                head_dim=64,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                residual_mode="diff_attn_res",
                middle_ffn_mode="moe",
                moe_num_experts=8,
                moe_top_k=2,
                use_engram=True,
                engram_table_size=131_072,
                engram_dim=256,
            ),
        ),
    ]

    print("| Variant | Active Params | Total Params | No-Head FLOPs/tok | Total FLOPs/tok (ctx=2048) |")
    print("|---|---:|---:|---:|---:|")
    print("| *[Ref] Hyperloop K2 dim896* | *120.9M* | *120.9M* | *283.6M* | *340.9M* |")
    print("| *[Ref] Mamba-3 SISO L35* | *158.4M* | *158.4M* | *309.1M* | *358.3M* |")

    for name, cfg in candidates:
        model = DiffLoopLM(cfg)
        p = count_parameters(model)
        f = estimate_diff_loop_flops(cfg, seq_len=2048)
        print(
            f"| `{name}` | {fmt_m(p['active_unique_params'])} | {fmt_m(p['total_unique_params'])} | "
            f"{fmt_m(f['forward_flops_per_token_no_lm_head'])} | {fmt_m(f['forward_flops_per_token_total'])} |"
        )


if __name__ == "__main__":
    main()
