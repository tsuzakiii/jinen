from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass
class DiffLoopConfig:
    # Core vocabulary & sequence dimensions (defaults matched to hyperloop_ssm Llama cache)
    vocab_size: int = 32_000
    dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 3
    head_dim: int = 64
    context_length: int = 2048
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    init_std: float = 0.02

    # Stem - Looped Core - Tail topology (2 - 4x2 - 2 default)
    begin_layers: int = 2
    middle_layers: int = 4
    num_loops: int = 2
    end_layers: int = 2
    checkpoint_loops: bool = False

    # Attention configuration: "gqa" | "asym_diff" | "sym_diff_v2" | "screening" | "diff_screening"
    attn_mode: str = "asym_diff"
    use_qk_norm: bool = True
    rope_theta: float = 10_000.0
    use_ssmax: bool = False
    ssmax_init: float = 0.2
    use_fox: bool = False
    use_attn_subnorm: bool = True  # False -> Diff V2 style; or pair True with attn_subnorm_eps=1e-4..1e-2 to cap long-ctx gain
    attn_subnorm_eps: float = 0.0  # 0.0 -> uses norm_eps (1e-5); e.g. 1e-4 -> caps max amplification at 100x without damping diff
    attn_output_gate: str = "none"  # "none" | "headwise_sigmoid" | "elem_sigmoid" (Qwen NeurIPS'25 / Kimi Gated-MLA SDPA gate)
    diff_lambda_base: float = 0.8
    screening_slope_init: float = 2.0
    use_canon_conv: bool = False
    canon_kernel_size: int = 4
    canon_scope: str = "all"  # "all" | "stem_only"
    canon_impl: str = "conv1d"  # "conv1d" | "shift_add"

    # KV & Loop-Mixer architectures (Round 2, 3 & 6)
    kv_mode: str = "standard"  # "standard" | "tala" | "tala_mla" | "memory_attn"
    tala_base_dim: int = 256
    tala_stage_dim: int = 64
    tala_rope_dim: int = 16  # For "tala_mla": decoupled shared RoPE key dim (0 = pure FoX-NoPE, 16 = MLA-style k_pe)
    tala_mla_weight_norm: bool = False  # True -> joint row-L2 normalization on (W_base_kv, W_stage_kv) preventing Muon scale explosion while staying 100% linear/absorbable
    multi_exit_residuals: bool = False  # True -> per-loop-count calibrated Diff-AttnRes tail/readout sites
    loop_mixer_mode: str = "full_attn"  # "full_attn" | "latent_gmu" | "interleaved_diff_lgmu"
    latent_gmu_dim: int = 320
    diff_lgmu_lambda_init: float = 0.3

    # Residual routing across depth/loops:
    #   "standard" | "attn_res" | "diff_attn_res" (block-level cumulative bank)
    #   "kimi_mhar" | "diff_mhar_v2" | "rd_dyn_diff_mhar" (sublayer raw-delta bank, multi-group MHAR v2)
    residual_mode: str = "diff_attn_res"
    diff_res_lambda_max: float = 0.5
    diff_res_lambda_init: float = 0.15
    diff_res_recency_bias: float = 2.0
    mhar_groups: int = 6
    lr_key_div: int = 4
    dyn_query_rank: int = 64

    # FFN & Looped MoE configuration
    mlp_ratio: float = 8.0 / 3.0
    mlp_hidden_dim_override: int = 0  # >0 -> exact FFN intermediate hidden dim (multiple of 16) for strict iso-FLOP matching
    mlp_activation: str = "swiglu"  # "swiglu" | "relu2"
    ffn_use_subnorm: bool = False
    middle_ffn_mode: str = "dense"  # "dense" | "moe"
    moe_activation: str = ""  # "" -> inherits mlp_activation; or "swiglu" | "relu2"
    moe_use_subnorm: bool = False
    moe_num_experts: int = 8
    moe_top_k: int = 2
    moe_latent_dim: int = 0  # 0 -> full-width experts; >0 -> Looped LatentMoE bottleneck dim (e.g. dim // 2)
    moe_expert_hidden_dim: int = 0  # 0 -> auto-computed to match dense active FFN FLOPs
    moe_use_shared_expert: bool = False
    moe_shared_hidden_dim: int = 0
    moe_router_bias_update_rate: float = 1e-3  # DeepSeek-style aux-loss-free load balancing
    moe_aux_loss_weight: float = 0.0
    # MiMiMo Full-Width Expert-Tied Middle-Only MoE (Step 2 / 2.0B scale)
    moe_middle_only: bool = False
    moe_shared_ffn_dim: int = 0
    moe_expert_ffn_dim: int = 0
    moe_router_z_loss: float = 1e-4
    moe_bias_update_rate: float = -1.0  # <0 inherits moe_router_bias_update_rate
    moe_share_slot0_during_warmup: bool = False
    fox_long_horizon_heads: int = 0

    # Stem Engram (O(1) conditional N-gram lookup memory)
    use_engram: bool = False
    engram_scope: str = "all_stem"  # "first_stem" | "second_stem" | "all_stem"
    engram_table_size: int = 131_072
    engram_dim: int = 256
    engram_num_hashes: int = 2
    engram_orders: tuple[int, ...] = (2, 3)
    engram_v2_init: bool = False

    # Round 7, 8 & 9: Cross-Token Loop Bridges, Hard/Soft LoopMTP, EOS Isolation, & Systems Fusions
    use_recurloop_bridge: bool = False
    recurloop_decay_init: float = 0.90
    recurloop_fb_scale_init: float = 0.05
    use_xtoken_bridge: bool = False
    xtoken_bridge_rank: int = 256
    use_loop_mtp: bool = False
    mtp_mode: str = "none"  # "none" | "hard" | "soft" (Soft-MTP KL recovery, arXiv:2610.38331)
    loop_mtp_weight: float = 0.15
    use_hard_doc_mask: bool = False
    use_eos_doc_reset: bool = False
    eos_token_id: int = 2
    pad_token_id: int = 9
    use_chunked_ce: bool = False
    ce_chunk_tokens: int = 1024
    cce_filter_eps: float = 0.0
    decouple_out_scale: bool = False

    # Round 10: Address-Scoped Canon-QK, Loop-Shared Delta-MLA KV, & Query-Row Temperature FoX
    use_canon_qk: bool = False
    canon_qk_kernel_size: int = 3
    use_loop_shared_mla: bool = False
    use_row_fox_temp: bool = False

    def __post_init__(self) -> None:
        if self.dim <= 0 or self.vocab_size <= 0:
            raise ValueError("dim and vocab_size must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("n_heads, n_kv_heads, and head_dim must be positive")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.begin_layers < 0 or self.middle_layers <= 0 or self.end_layers < 0 or self.num_loops <= 0:
            raise ValueError("invalid layer/loop counts")
        if self.attn_mode not in {"gqa", "asym_diff", "sym_diff_v2", "screening", "diff_screening"}:
            raise ValueError(f"unsupported attn_mode: {self.attn_mode}")
        if self.attn_output_gate not in {"none", "headwise_sigmoid", "elem_sigmoid"}:
            raise ValueError(f"unsupported attn_output_gate: {self.attn_output_gate}")
        if self.mlp_hidden_dim_override < 0 or (self.mlp_hidden_dim_override > 0 and self.mlp_hidden_dim_override % 16 != 0):
            raise ValueError("mlp_hidden_dim_override must be 0 or a positive multiple of 16")
        if not (0.0 < self.recurloop_decay_init < 1.0):
            raise ValueError("recurloop_decay_init must be in (0, 1)")
        if self.use_recurloop_bridge and self.is_sublayer_delta_residual:
            raise ValueError("use_recurloop_bridge targets cumulative block-level residual modes")
        if self.use_xtoken_bridge and self.use_recurloop_bridge:
            raise ValueError("use_xtoken_bridge and use_recurloop_bridge are mutually exclusive")
        if self.use_xtoken_bridge and self.is_sublayer_delta_residual:
            raise ValueError("use_xtoken_bridge targets cumulative block-level residual modes")
        if self.xtoken_bridge_rank <= 0:
            raise ValueError("xtoken_bridge_rank must be positive")
        if self.mtp_mode not in {"none", "hard", "soft"}:
            raise ValueError(f"unsupported mtp_mode: {self.mtp_mode}")
        if self.loop_mtp_weight < 0.0:
            raise ValueError("loop_mtp_weight must be non-negative")
        if self.eos_token_id < 0:
            raise ValueError("eos_token_id must be non-negative")
        if self.pad_token_id < -1:
            raise ValueError("pad_token_id must be >= -1")
        if self.use_eos_doc_reset and self.use_hard_doc_mask:
            raise ValueError("use_eos_doc_reset and use_hard_doc_mask are mutually exclusive")
        if self.ce_chunk_tokens <= 0:
            raise ValueError("ce_chunk_tokens must be positive")
        if self.cce_filter_eps < 0.0:
            raise ValueError("cce_filter_eps must be non-negative")
        if self.canon_qk_kernel_size != 3:
            raise ValueError("canon_qk_kernel_size must be 3 for 2-token rolling DecodeCache parity")
        if self.use_canon_qk and self.use_canon_conv:
            raise ValueError("use_canon_qk and full-stream use_canon_conv are mutually exclusive")
        if self.use_loop_shared_mla and self.kv_mode != "tala_mla":
            raise ValueError("use_loop_shared_mla requires kv_mode='tala_mla'")
        if self.use_row_fox_temp and not self.use_fox:
            raise ValueError("use_row_fox_temp requires use_fox=True")
        if self.engram_scope not in {"first_stem", "second_stem", "all_stem"}:
            raise ValueError(f"unsupported engram_scope: {self.engram_scope}")
        if self.kv_mode not in {"standard", "tala", "tala_mla", "memory_attn"}:
            raise ValueError(f"unsupported kv_mode: {self.kv_mode}")
        if self.kv_mode == "tala_mla":
            if self.tala_rope_dim < 0 or self.tala_rope_dim >= self.head_dim or (self.tala_rope_dim % 2 != 0):
                raise ValueError(
                    f"tala_rope_dim ({self.tala_rope_dim}) must be even and in [0, head_dim ({self.head_dim}))"
                )
        if self.loop_mixer_mode not in {"full_attn", "latent_gmu", "interleaved_diff_lgmu"}:
            raise ValueError(f"unsupported loop_mixer_mode: {self.loop_mixer_mode}")
        if self.canon_scope not in {"all", "stem_only"}:
            raise ValueError(f"unsupported canon_scope: {self.canon_scope}")
        if self.canon_impl not in {"conv1d", "shift_add"}:
            raise ValueError(f"unsupported canon_impl: {self.canon_impl}")
        if self.tala_base_dim <= 0 or self.tala_stage_dim <= 0 or self.latent_gmu_dim <= 0:
            raise ValueError("latent dimensions must be positive")
        if self.residual_mode not in {
            "standard",
            "attn_res",
            "diff_attn_res",
            "rd_cum_diff_mhar",
            "kimi_mhar",
            "diff_mhar_v2",
            "rd_dyn_diff_mhar",
        }:
            raise ValueError(f"unsupported residual_mode: {self.residual_mode}")
        if self.is_sublayer_delta_residual or self.residual_mode == "rd_cum_diff_mhar":
            if self.mhar_groups <= 0 or self.dim % self.mhar_groups != 0:
                raise ValueError(f"dim ({self.dim}) must be divisible by mhar_groups ({self.mhar_groups})")
            group_dim = self.dim // self.mhar_groups
            if self.residual_mode == "rd_dyn_diff_mhar":
                if self.lr_key_div <= 0 or group_dim % self.lr_key_div != 0:
                    raise ValueError(f"group_dim ({group_dim}) must be divisible by lr_key_div ({self.lr_key_div})")
        if not (0.0 < self.diff_res_lambda_max < 1.0):
            raise ValueError("diff_res_lambda_max must be in (0, 1) to preserve affine stability")
        if not (0.0 < self.diff_res_lambda_init < self.diff_res_lambda_max):
            raise ValueError("diff_res_lambda_init must be in (0, diff_res_lambda_max)")
        if self.mlp_activation not in {"swiglu", "relu2"}:
            raise ValueError(f"unsupported mlp_activation: {self.mlp_activation}")
        if self.moe_activation not in {"", "swiglu", "relu2"}:
            raise ValueError(f"unsupported moe_activation: {self.moe_activation}")
        if self.middle_ffn_mode not in {"dense", "moe"}:
            raise ValueError(f"unsupported middle_ffn_mode: {self.middle_ffn_mode}")
        if self.fox_long_horizon_heads < 0:
            raise ValueError(f"fox_long_horizon_heads must be >= 0, got {self.fox_long_horizon_heads}")
        if self.moe_router_z_loss < 0.0:
            raise ValueError(f"moe_router_z_loss must be >= 0, got {self.moe_router_z_loss}")
        if self.uses_middle_moe:
            if self.moe_num_experts <= 0 or self.moe_top_k <= 0 or self.moe_top_k > self.moe_num_experts:
                raise ValueError("moe_top_k must satisfy 1 <= moe_top_k <= moe_num_experts when MoE is active")
            if self.moe_latent_dim < 0 or self.moe_latent_dim > self.dim:
                raise ValueError(f"moe_latent_dim ({self.moe_latent_dim}) must be in [0, dim ({self.dim})]")
        if isinstance(self.engram_orders, list):
            self.engram_orders = tuple(self.engram_orders)
        if any(order < 2 for order in self.engram_orders):
            raise ValueError("engram_orders must be >= 2 (e.g., bigrams=2, trigrams=3)")

    @property
    def resolved_mtp_mode(self) -> str:
        if self.mtp_mode != "none":
            return self.mtp_mode
        return "hard" if self.use_loop_mtp else "none"

    @property
    def is_sublayer_delta_residual(self) -> bool:
        return self.residual_mode in {"kimi_mhar", "diff_mhar_v2", "rd_dyn_diff_mhar"}

    @property
    def kv_group_size(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def effective_depth(self) -> int:
        return self.begin_layers + self.middle_layers * self.num_loops + self.end_layers

    @property
    def mlp_hidden_dim(self) -> int:
        if self.mlp_hidden_dim_override > 0:
            return self.mlp_hidden_dim_override
        raw = int(round(self.dim * self.mlp_ratio))
        return max(64, ((raw + 63) // 64) * 64)

    @property
    def uses_shared_expert_tied_moe(self) -> bool:
        return bool(self.moe_middle_only and self.moe_num_experts > 0)

    @property
    def uses_middle_moe(self) -> bool:
        return bool(self.uses_shared_expert_tied_moe or self.middle_ffn_mode == "moe")

    @property
    def resolved_moe_shared_ffn_dim(self) -> int:
        if self.moe_shared_ffn_dim > 0:
            return self.moe_shared_ffn_dim
        if self.moe_use_shared_expert and self.moe_shared_hidden_dim > 0:
            return self.moe_shared_hidden_dim
        return 0

    @property
    def resolved_moe_bias_update_rate(self) -> float:
        return self.moe_bias_update_rate if self.moe_bias_update_rate >= 0.0 else self.moe_router_bias_update_rate

    @property
    def resolved_moe_activation(self) -> str:
        return self.moe_activation if self.moe_activation else self.mlp_activation

    @property
    def resolved_moe_expert_hidden_dim(self) -> int:
        if self.moe_expert_ffn_dim > 0:
            return self.moe_expert_ffn_dim
        if self.moe_expert_hidden_dim > 0:
            return self.moe_expert_hidden_dim
        dense_mats = 3.0 if self.mlp_activation == "swiglu" else 2.0
        moe_mats = 3.0 if self.resolved_moe_activation == "swiglu" else 2.0
        target_macs = dense_mats * self.dim * self.mlp_hidden_dim
        s_dim = self.resolved_moe_shared_ffn_dim
        shared_macs = dense_mats * self.dim * s_dim if s_dim > 0 else 0.0
        latent_macs = (2.0 * self.dim * self.moe_latent_dim) if self.moe_latent_dim > 0 else 0.0
        exp_dim = self.moe_latent_dim if self.moe_latent_dim > 0 else self.dim
        rem_macs = max(64.0 * moe_mats * self.moe_top_k * exp_dim, target_macs - shared_macs - latent_macs)
        per_expert = max(64, int(round(rem_macs / (moe_mats * self.moe_top_k * exp_dim))))
        return ((per_expert + 15) // 16) * 16

    @classmethod
    def diffloop_v2_moe_2b(cls, **overrides: Any) -> DiffLoopConfig:
        """
        Canonical `~1.971B` DiffLoopLM v2-MoE (`PRESET_MIMIMO_2B_24EXP`):
          - `1.271B` GPU-resident Core + 24-expert Full-Width Expert-Tied Middle MoE (`Top-2`)
          - `0.699B` Host-offloadable CausalEngram v2 (`all_stem` x `1,365,333` x `256d`)
          - `~0.51B` average active parameters across `R in {2, 3}` with `Wide-128 Gated TALA-MLA` + `FoX` + `Soft-MTP`
        """
        defaults: dict[str, Any] = dict(
            vocab_size=65_536,
            dim=1280,
            n_heads=10,
            n_kv_heads=2,
            head_dim=128,
            context_length=4096,
            begin_layers=2,
            middle_layers=4,
            num_loops=3,
            end_layers=2,
            attn_mode="asym_diff",
            use_qk_norm=True,
            rope_theta=100_000.0,
            use_fox=True,
            fox_long_horizon_heads=1,
            use_attn_subnorm=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=320,
            tala_stage_dim=96,
            tala_rope_dim=64,
            tala_mla_weight_norm=True,
            multi_exit_residuals=True,
            residual_mode="diff_attn_res",
            mlp_hidden_dim_override=3456,
            mlp_activation="swiglu",
            middle_ffn_mode="dense",
            moe_middle_only=True,
            moe_num_experts=24,
            moe_top_k=2,
            moe_shared_ffn_dim=2688,
            moe_expert_ffn_dim=2816,
            moe_shared_hidden_dim=2688,
            moe_expert_hidden_dim=2816,
            moe_use_shared_expert=True,
            moe_router_z_loss=1e-4,
            moe_bias_update_rate=1e-3,
            moe_share_slot0_during_warmup=True,
            use_engram=True,
            engram_scope="all_stem",
            engram_table_size=1_365_333,
            engram_dim=256,
            engram_num_hashes=4,
            engram_orders=(2, 3),
            engram_v2_init=True,
            use_xtoken_bridge=True,
            xtoken_bridge_rank=256,
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_eos_doc_reset=True,
            eos_token_id=2,
            pad_token_id=9,
            use_chunked_ce=True,
            ce_chunk_tokens=1024,
            cce_filter_eps=0.0,
        )
        defaults.update(overrides)
        return cls(**defaults)
