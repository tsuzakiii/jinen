from __future__ import annotations

from typing import Any

from .config import DiffLoopConfig
from .model import DiffLoopLM


def linear_flops(in_dim: int, out_dim: int, *, fma: int = 2) -> int:
    return fma * in_dim * out_dim


def rmsnorm_flops(dim: int) -> int:
    return 5 * dim


def attention_block_flops(
    cfg: DiffLoopConfig,
    seq_len: int | None = None,
    is_gmu_encode: bool = False,
    has_canon: bool | None = None,
) -> dict[str, int]:
    t = cfg.context_length if seq_len is None else seq_len
    c = cfg.dim
    d = cfg.head_dim
    h_sig = cfg.n_heads
    h_kv = cfg.n_kv_heads
    kv_dim = h_kv * d

    if cfg.attn_mode in {"gqa", "screening"}:
        h_q = h_sig
    elif cfg.attn_mode in {"asym_diff", "diff_screening"}:
        h_q = h_sig + h_kv
    elif cfg.attn_mode == "sym_diff_v2":
        h_q = 2 * h_sig
    else:
        raise ValueError(cfg.attn_mode)

    if cfg.kv_mode == "standard":
        kv_proj_flops = 2 * linear_flops(c, kv_dim)
    elif cfg.kv_mode == "tala":
        kv_proj_flops = (
            linear_flops(c, cfg.tala_stage_dim)
            + linear_flops(cfg.tala_base_dim, 2 * kv_dim)
            + linear_flops(cfg.tala_stage_dim, 2 * kv_dim)
        )
    elif cfg.kv_mode == "tala_mla":
        pe_dim = cfg.tala_rope_dim
        nope_dim = d - pe_dim
        mla_kv_out = h_kv * (nope_dim + d)
        kv_proj_flops = (
            linear_flops(c, cfg.tala_stage_dim)
            + rmsnorm_flops(cfg.tala_stage_dim)
            + linear_flops(cfg.tala_base_dim, mla_kv_out)
            + linear_flops(cfg.tala_stage_dim, mla_kv_out)
            + (linear_flops(c, pe_dim) + rmsnorm_flops(pe_dim) if pe_dim > 0 else 0)
        )
    elif cfg.kv_mode == "memory_attn":
        # Only K projection; V is lookup + RMSNorm + add
        kv_proj_flops = linear_flops(c, kv_dim) + rmsnorm_flops(kv_dim) + kv_dim
    else:
        raise ValueError(cfg.kv_mode)

    if cfg.kv_mode == "tala_mla":
        pe_dim = cfg.tala_rope_dim
        qk_norm_rope = (
            (rmsnorm_flops(h_q * d) if cfg.use_qk_norm else 0)
            + (6 * (h_q + 1) * pe_dim if pe_dim > 0 else 0)
        )
    else:
        qk_norm_rope = (
            ((rmsnorm_flops(h_q * d) + rmsnorm_flops(kv_dim)) if cfg.use_qk_norm else 0)
            + 6 * (h_q + h_kv) * d
        )

    out: dict[str, int] = {
        "attn_q_proj": linear_flops(c, h_q * d),
        "attn_kv_proj": kv_proj_flops,
        "attn_o_proj": linear_flops(h_sig * d, c),
        "attn_qk_norm_rope": qk_norm_rope,
        "attn_causal_sdpa": int(round(h_q * 4 * d * ((t + 1) / 2.0))),
    }
    if cfg.attn_output_gate == "elem_sigmoid":
        out["attn_output_gate"] = linear_flops(c, h_sig * d) + 5 * h_sig * d
    elif cfg.attn_output_gate == "headwise_sigmoid":
        out["attn_output_gate"] = linear_flops(c, h_sig) + 4 * h_sig + h_sig * d
    use_canon = cfg.use_canon_conv if has_canon is None else has_canon
    if use_canon:
        out["attn_canon_conv"] = linear_flops(cfg.canon_kernel_size, c)
    if cfg.use_canon_qk:
        extra_qk_stage = (
            linear_flops(c, cfg.tala_stage_dim) + rmsnorm_flops(cfg.tala_stage_dim)
            if cfg.kv_mode == "tala_mla"
            else (linear_flops(c, cfg.tala_stage_dim) if cfg.kv_mode == "tala" else 0)
        )
        out["attn_canon_qk"] = linear_flops(cfg.canon_qk_kernel_size, c) + 2 * c + extra_qk_stage
    if cfg.use_fox and cfg.attn_mode not in {"screening", "diff_screening"}:
        out["attn_fox_forget_gate"] = linear_flops(c, h_q) + 4 * h_q
    if cfg.attn_mode in {"asym_diff", "sym_diff_v2", "diff_screening"}:
        sub_cost = rmsnorm_flops(h_sig * d) if (cfg.use_attn_subnorm and cfg.attn_mode != "diff_screening") else 0
        out["attn_diff_lambda_subnorm"] = linear_flops(c, h_sig) + 2 * h_sig * d + sub_cost
    if is_gmu_encode:
        out["gmu_mem_encode"] = linear_flops(h_sig * d, cfg.latent_gmu_dim) + rmsnorm_flops(cfg.latent_gmu_dim)
    return out


def latent_gmu_reuse_flops(cfg: DiffLoopConfig, is_diff_lgmu: bool = False, has_canon: bool = False) -> int:
    c = cfg.dim
    g = cfg.latent_gmu_dim
    canon = linear_flops(cfg.canon_kernel_size, c) if has_canon else 0
    if is_diff_lgmu:
        latent_canon = linear_flops(cfg.canon_kernel_size, g)
        dual_gate = linear_flops(c, 2 * g) + 10 * g + rmsnorm_flops(g)
        return canon + latent_canon + dual_gate + linear_flops(g, c)
    return canon + linear_flops(c, g) + 4 * g + linear_flops(g, c)


def ffn_flops(cfg: DiffLoopConfig, is_moe: bool) -> dict[str, int]:
    c = cfg.dim
    act_name = cfg.resolved_moe_activation if is_moe else cfg.mlp_activation
    in_mult = 2 if act_name == "swiglu" else 1
    act_cost = 6 if act_name == "swiglu" else 2

    if not is_moe:
        h = cfg.mlp_hidden_dim
        subnorm_dense = rmsnorm_flops(h) if cfg.ffn_use_subnorm else 0
        return {
            "ffn_in_proj": linear_flops(c, in_mult * h),
            "ffn_act": act_cost * h + subnorm_dense,
            "ffn_out_proj": linear_flops(h, c),
        }

    h_e = cfg.resolved_moe_expert_hidden_dim
    k = cfg.moe_top_k
    exp_dim = cfg.moe_latent_dim if cfg.moe_latent_dim > 0 else c
    subnorm_cost = k * rmsnorm_flops(h_e) if cfg.moe_use_subnorm else 0
    parts = {
        "moe_router": linear_flops(c, cfg.moe_num_experts),
        "moe_experts_in": k * linear_flops(exp_dim, in_mult * h_e),
        "moe_experts_act": k * act_cost * h_e + subnorm_cost,
        "moe_experts_out": k * linear_flops(h_e, exp_dim),
    }
    if cfg.moe_latent_dim > 0:
        parts["moe_latent_proj"] = (
            linear_flops(c, cfg.moe_latent_dim)
            + rmsnorm_flops(cfg.moe_latent_dim)
            + linear_flops(cfg.moe_latent_dim, c)
        )
    if cfg.resolved_moe_shared_ffn_dim > 0:
        h_s = cfg.resolved_moe_shared_ffn_dim
        s_mult = 2 if cfg.mlp_activation == "swiglu" else 1
        s_act = 6 if cfg.mlp_activation == "swiglu" else 2
        parts["moe_shared_ffn"] = linear_flops(c, s_mult * h_s) + s_act * h_s + linear_flops(h_s, c)
    return parts


def engram_flops(cfg: DiffLoopConfig) -> int:
    if not cfg.use_engram:
        return 0
    e = cfg.engram_dim
    c = cfg.dim
    if cfg.engram_v2_init:
        return rmsnorm_flops(c) + linear_flops(c, e) + 5 * e + linear_flops(e, c)
    return rmsnorm_flops(c) + rmsnorm_flops(e) + linear_flops(c + e, e) + 4 * e + linear_flops(e, c)


def residual_router_flops(cfg: DiffLoopConfig) -> int:
    if cfg.residual_mode == "standard":
        return 0
    if not cfg.is_sublayer_delta_residual:
        s = cfg.effective_depth + 1
        avg_bank = (s + 1) / 2.0
        if cfg.residual_mode == "rd_cum_diff_mhar":
            per_site = int(round((2 * 2 + 2) * avg_bank * cfg.dim))
            key_norms = s * rmsnorm_flops(cfg.dim)
            # (s - 1) active main sites + (cfg.effective_depth - 1) active KV sites
            active_reads = (s - 1) + max(0, cfg.effective_depth - 1)
            return key_norms + active_reads * per_site
        queries = 2 if cfg.residual_mode == "diff_attn_res" else 1
        per_site = rmsnorm_flops(cfg.dim) + int(round((queries * 2 + 2) * avg_bank * cfg.dim))
        return s * per_site

    g = cfg.mhar_groups
    d_g = cfg.dim // g
    is_diff = cfg.residual_mode in {"diff_mhar_v2", "rd_dyn_diff_mhar"}
    is_rd_dyn = cfg.residual_mode == "rd_dyn_diff_mhar"
    key_dim = (d_g // cfg.lr_key_div) if is_rd_dyn else d_g
    flat_key = g * key_dim
    queries = 2 if is_diff else 1

    num_deltas = 2 * cfg.effective_depth + 1
    key_norm_total = num_deltas * rmsnorm_flops(flat_key)

    num_active_main = 2 * cfg.effective_depth
    avg_main_bank = cfg.effective_depth + 1.5  # average of 2 .. (2 * L_eff + 1)
    dyn_mlp = (
        linear_flops(flat_key, cfg.dyn_query_rank)
        + 4 * cfg.dyn_query_rank
        + linear_flops(cfg.dyn_query_rank, 2 * flat_key)
        if is_rd_dyn
        else 0
    )
    main_per_site = int(round(avg_main_bank * (queries * 2 * flat_key + 2 * cfg.dim))) + dyn_mlp
    total = key_norm_total + num_active_main * main_per_site

    if is_rd_dyn and cfg.effective_depth > 1:
        num_active_kv = cfg.effective_depth - 1
        avg_kv_bank = cfg.effective_depth + 1.0  # average of 3, 5, ..., 2 * L_eff - 1
        kv_per_site = int(round(avg_kv_bank * (queries * 2 * flat_key + 2 * cfg.dim))) + dyn_mlp
        total += num_active_kv * kv_per_site

    return total


def estimate_diff_loop_flops(cfg: DiffLoopConfig, seq_len: int | None = None) -> dict[str, Any]:
    stem_canon = cfg.use_canon_conv
    non_stem_canon = cfg.use_canon_conv and (cfg.canon_scope == "all")

    attn_parts = attention_block_flops(cfg, seq_len=seq_len, is_gmu_encode=False, has_canon=non_stem_canon)
    stem_attn_total = sum(attention_block_flops(cfg, seq_len=seq_len, is_gmu_encode=False, has_canon=stem_canon).values())
    attn_total = sum(attn_parts.values())
    dense_ffn_total = sum(ffn_flops(cfg, is_moe=False).values())
    middle_ffn_total = sum(ffn_flops(cfg, is_moe=cfg.uses_middle_moe).values())
    norms_and_adds = 2 * rmsnorm_flops(cfg.dim) + 4 * cfg.dim

    tala_shared = (
        linear_flops(cfg.dim, cfg.tala_base_dim) + rmsnorm_flops(cfg.tala_base_dim)
        if cfg.kv_mode in {"tala", "tala_mla"}
        else 0
    )

    begin_base_block = stem_attn_total + dense_ffn_total + norms_and_adds
    engram_blocks = (
        (1 if cfg.engram_scope in {"first_stem", "second_stem"} else cfg.begin_layers)
        if (cfg.use_engram and cfg.begin_layers > 0)
        else 0
    )
    begin_total = cfg.begin_layers * begin_base_block + engram_blocks * engram_flops(cfg)
    end_per_block = attn_total + dense_ffn_total + norms_and_adds

    if cfg.loop_mixer_mode == "latent_gmu" and cfg.num_loops > 1:
        loop0_attn = sum(attention_block_flops(cfg, seq_len=seq_len, is_gmu_encode=True, has_canon=non_stem_canon).values())
        loop0_block = loop0_attn + middle_ffn_total + norms_and_adds
        reuse_block = latent_gmu_reuse_flops(cfg, is_diff_lgmu=False, has_canon=non_stem_canon) + middle_ffn_total + norms_and_adds
        middle_total = cfg.middle_layers * (loop0_block + (cfg.num_loops - 1) * reuse_block)
    elif cfg.loop_mixer_mode == "interleaved_diff_lgmu" and cfg.num_loops > 1:
        gmu_layers = (cfg.middle_layers + 1) // 2
        attn_layers = cfg.middle_layers - gmu_layers
        loop0_gmu_attn = sum(attention_block_flops(cfg, seq_len=seq_len, is_gmu_encode=True, has_canon=non_stem_canon).values())
        gmu_col = (loop0_gmu_attn + middle_ffn_total + norms_and_adds) + (cfg.num_loops - 1) * (
            latent_gmu_reuse_flops(cfg, is_diff_lgmu=True, has_canon=non_stem_canon) + middle_ffn_total + norms_and_adds
        )
        attn_col = cfg.num_loops * (attn_total + middle_ffn_total + norms_and_adds)
        middle_total = gmu_layers * gmu_col + attn_layers * attn_col
    else:
        middle_per_block = attn_total + middle_ffn_total + norms_and_adds
        middle_total = (cfg.middle_layers * cfg.num_loops) * middle_per_block
        if cfg.use_loop_shared_mla and cfg.kv_mode == "tala_mla" and cfg.num_loops > 1:
            pe_dim = cfg.tala_rope_dim
            h_q = (
                cfg.n_heads
                if cfg.attn_mode in {"gqa", "screening"}
                else (cfg.n_heads + cfg.n_kv_heads if cfg.attn_mode in {"asym_diff", "diff_screening"} else 2 * cfg.n_heads)
            )
            saved_per_reuse = (
                linear_flops(cfg.dim, cfg.tala_stage_dim)
                + rmsnorm_flops(cfg.tala_stage_dim)
                + ((linear_flops(cfg.dim, pe_dim) + rmsnorm_flops(pe_dim) + 6 * pe_dim) if pe_dim > 0 else 0)
                + ((linear_flops(cfg.dim, h_q) + 4 * h_q) if cfg.use_fox else 0)
            )
            middle_total -= cfg.middle_layers * (cfg.num_loops - 1) * saved_per_reuse
        if cfg.use_row_fox_temp and cfg.use_fox and cfg.num_loops > 1:
            h_q_rf = (
                cfg.n_heads
                if cfg.attn_mode in {"gqa", "screening"}
                else (cfg.n_heads + cfg.n_kv_heads if cfg.attn_mode in {"asym_diff", "diff_screening"} else 2 * cfg.n_heads)
            )
            middle_total += cfg.middle_layers * (cfg.num_loops - 1) * (4 * cfg.dim + 6 * h_q_rf)

    recurloop_flops = (
        max(0, cfg.num_loops - 1) * (3 * linear_flops(cfg.dim, cfg.dim) + 4 * rmsnorm_flops(cfg.dim) + 8 * cfg.dim)
        if (cfg.use_recurloop_bridge and cfg.num_loops > 1)
        else 0
    )
    xtoken_bridge_flops = (
        max(0, cfg.num_loops - 1)
        * (
            3 * linear_flops(cfg.dim, cfg.xtoken_bridge_rank)
            + 2 * rmsnorm_flops(cfg.dim)
            + rmsnorm_flops(cfg.xtoken_bridge_rank)
            + 5 * cfg.xtoken_bridge_rank
            + 2 * cfg.dim
        )
        if (cfg.use_xtoken_bridge and cfg.num_loops > 1)
        else 0
    )

    body = (
        tala_shared
        + begin_total
        + middle_total
        + cfg.end_layers * end_per_block
        + residual_router_flops(cfg)
        + recurloop_flops
        + xtoken_bridge_flops
    )
    final_norm = rmsnorm_flops(cfg.dim)
    lm_head = linear_flops(cfg.dim, cfg.vocab_size)
    no_head = body + final_norm
    total = no_head + lm_head

    return {
        "effective_depth": cfg.effective_depth,
        "attn_parts_per_block": attn_parts,
        "forward_flops_per_token_no_lm_head": no_head,
        "forward_flops_per_token_lm_head": lm_head,
        "forward_flops_per_token_total": total,
        "train_approx_flops_per_token": 3 * total,
    }


def count_parameters(model: DiffLoopLM) -> dict[str, int]:
    total_unique = sum(p.numel() for p in model.parameters())
    engram_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if ".engram.memory_table." in name or ".token_v_mem." in name
    )
    moe_expert_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if (
            ".ffn.expert_" in name
            or ".ffn.w_gate_up" in name
            or ".ffn.w_down" in name
            or bool(getattr(p, "_is_batched_muon_expert", False))
        )
    )
    mtp_aux_params = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("mtp_")
    )
    cfg = model.config
    if cfg.uses_middle_moe and cfg.moe_num_experts > 0:
        inactive_moe = int(round(moe_expert_params * (1.0 - cfg.moe_top_k / cfg.moe_num_experts)))
    else:
        inactive_moe = 0
    gpu_resident_unique = total_unique - engram_params
    active_unique = total_unique - engram_params - inactive_moe - mtp_aux_params
    return {
        "total_unique_params": total_unique,
        "gpu_resident_unique_params": gpu_resident_unique,
        "active_unique_params": active_unique,
        "sparse_memory_params": engram_params,
        "moe_expert_params": moe_expert_params,
        "mtp_aux_params": mtp_aux_params,
    }
