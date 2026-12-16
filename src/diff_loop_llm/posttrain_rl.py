from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import numpy as np
from tokenizers import Tokenizer
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import RotaryEmbedding
from .config import DiffLoopConfig
from .engram_edit import (
    find_engram_modules,
    has_offloaded_engram,
    is_large_posttrain_model,
    sync_moe_router_states,
)
from .inference import IncrementalDecodeSession
from .mcp_env import (
    ABSTAIN_ID,
    EOS_TOKEN_ID,
    GEAR_STRINGS,
    GEAR_TOKEN_IDS,
    IM_END_ID,
    IM_START_ID,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    TOKEN_ID_TO_GEAR,
    MCPTask,
    MathCoTTask,
    PROVEEnv,
    ParsedAssistantTurn,
    RewardBreakdown,
    append_tool_observation_tokens,
    build_train_tasks,
    encode_chat_prompt,
    is_prompt_echo_answer,
    parse_assistant_turn,
    score_episode,
    score_math_cot_response,
    strip_forbidden_eos,
    validate_episode_fox_boundaries,
)
from .model import DiffLoopLM, _ChunkedLinearKLCEFn, chunked_linear_ce
from .optim import HybridMuonAdamW


def safe_active_loops(model: DiffLoopLM, active_loops: int | None) -> int | None:
    if model.config.num_loops <= 1 or active_loops is None:
        return None if model.config.num_loops <= 1 else active_loops
    return max(1, min(int(active_loops), model.config.num_loops))


def ensure_rope_fp32_on_device(model: DiffLoopLM, device: str | torch.device, min_len: int = 128) -> bool:
    dev_obj = torch.device(device)
    if dev_obj.type == "cuda" and dev_obj.index is None and torch.cuda.is_available():
        dev_obj = torch.device("cuda", torch.cuda.current_device())
    rebuilt = False
    for mod in model.modules():
        if isinstance(mod, RotaryEmbedding):
            if mod.inv_freq.dtype != torch.float32 or mod.inv_freq.device != dev_obj:
                inv_f = 1.0 / (
                    mod.theta ** (torch.arange(0, mod.head_dim, 2, device=dev_obj, dtype=torch.float32) / mod.head_dim)
                )
                mod.register_buffer("inv_freq", inv_f, persistent=False)
                rebuilt = True
            if (
                mod._cos_cached is None
                or mod._cos_cached.device != dev_obj
                or mod._cos_cached.dtype != torch.float32
                or mod._sin_cached is None
                or mod._sin_cached.dtype != torch.float32
                or mod._seq_len_cached < min_len
            ):
                mod._build_cache(max(mod._seq_len_cached, min_len), dev_obj)
                rebuilt = True
    return rebuilt


def freeze_moe_bias_updates(model: DiffLoopLM) -> list[tuple[Any, float]]:
    """Freezes `PerLoopMoERouter.bias_update_rate = 0.0` during narrow post-training (`[HIGH #13]`)."""
    saved: list[tuple[Any, float]] = []
    for mod in model.modules():
        if hasattr(mod, "bias_update_rate"):
            saved.append((mod, float(getattr(mod, "bias_update_rate"))))
            mod.bias_update_rate = 0.0  # type: ignore[attr-defined]
    return saved


def restore_moe_bias_updates(saved: Sequence[tuple[Any, float]]) -> None:
    for mod, rate in saved:
        mod.bias_update_rate = float(rate)


def apply_mixed_bf16_and_offload_engram(
    model: DiffLoopLM,
    device: str | torch.device,
    *,
    mixed_bf16: bool = True,
    offload_engram: bool = True,
    pin_engram: bool = True,
    checkpoint_loops: bool | None = None,
) -> None:
    """
    Configures `model` cleanly for `24 GiB`-safe large-model post-training (e.g. `1.970B` MoE):
      - Keeps 2D/3D large matrices, `token_embedding`, `lm_head`, and `_is_engram_table` in `bfloat16`
        when `mixed_bf16=True` on CUDA while keeping norms, routers, gates, biases, and RoPE in `float32`.
      - Moves core weights onto `device` while keeping frozen `CausalEngram.memory_table.weight` on
        CPU pinned Host RAM (`0.00 GiB` GPU VRAM for `0.70B` table!).
    """
    dev_obj = torch.device(device)
    is_cuda = dev_obj.type == "cuda" and torch.cuda.is_available()
    if checkpoint_loops is not None:
        model.config.checkpoint_loops = bool(checkpoint_loops)

    keep_fp32_markers = (
        "norm",
        "router",
        "lambda",
        "forget",
        "bias",
        "scale",
        "xtoken",
        "recurloop",
        "loop_embedding",
        "engram.gate_proj",
        "canon",
    )
    engram_table_ids = {id(e.memory_table.weight) for e in find_engram_modules(model)}
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        is_eng_tbl = bool(getattr(param, "_is_engram_table", False) or (id(param) in engram_table_ids))
        if is_cuda and mixed_bf16:
            want_bf16 = (
                is_eng_tbl
                or ("token_embedding" in name)
                or ("lm_head" in name)
                or (param.ndim >= 2 and param.numel() >= 1_000_000 and not any(m in name for m in keep_fp32_markers))
            )
            target_dt = torch.bfloat16 if want_bf16 else torch.float32
        elif is_cuda and not mixed_bf16:
            target_dt = torch.bfloat16
        else:
            target_dt = torch.float32

        if offload_engram and is_eng_tbl:
            cpu_t = param.data.detach().to(device="cpu", dtype=target_dt)
            if is_cuda and pin_engram:
                cpu_t = cpu_t.pin_memory()
            param.data = cpu_t
        else:
            param.data = param.data.detach().to(device=dev_obj, dtype=target_dt)

    rope_bufs = {
        f"{m_name}.{b_name}"
        for m_name, mod in model.named_modules()
        if isinstance(mod, RotaryEmbedding)
        for b_name in ("inv_freq", "_cos_cached", "_sin_cached")
    }
    for b_name, buf in model.named_buffers():
        if b_name in rope_bufs:
            continue
        if b_name.endswith("router_bias"):
            buf.data = buf.data.detach().to(device=dev_obj, dtype=torch.float32)
        else:
            buf.data = buf.data.detach().to(device=dev_obj)

    ensure_rope_fp32_on_device(model, dev_obj)
    for mod in model.modules():
        if hasattr(mod, "_routers_cloned") and hasattr(mod, "_routers_cloned_buf"):
            is_cloned = bool(mod._routers_cloned_buf.item())
            mod._routers_cloned = is_cloned
            if is_cloned:
                mod.share_slot0_during_warmup = False


def build_model_shell_for_posttrain(
    cfg: DiffLoopConfig,
    device: str | torch.device,
    *,
    mixed_bf16: bool = True,
    offload_engram: bool = True,
    pin_engram: bool = False,
    trainable: bool = False,
) -> DiffLoopLM:
    """
    Fast uninitialized-weight shell construction (`~3s` instead of `34s` on `1.970B`!) whose parameters
    are immediately populated via `load_state_dict_cpu` or `sync_weights`.
    Set `trainable=True` when building a policy model (keeps non-Engram parameters trainable while
    freezing CPU-offloaded `_is_engram_table` parameters when `offload_engram=True`).
    """
    dev_obj = torch.device(device)
    is_cuda = dev_obj.type == "cuda" and torch.cuda.is_available()
    orig_normal = torch.nn.init.normal_
    prev_dt = torch.get_default_dtype()
    try:
        torch.nn.init.normal_ = lambda t, mean=0.0, std=1.0: t  # type: ignore[assignment]
        if is_cuda:
            torch.set_default_dtype(torch.bfloat16)
        shell = DiffLoopLM(cfg)
    finally:
        torch.nn.init.normal_ = orig_normal
        torch.set_default_dtype(prev_dt)

    if trainable:
        shell.train()
    else:
        shell.eval()
    apply_mixed_bf16_and_offload_engram(
        shell,
        dev_obj,
        mixed_bf16=mixed_bf16,
        offload_engram=offload_engram,
        pin_engram=pin_engram,
    )
    engram_table_ids = {id(e.memory_table.weight) for e in find_engram_modules(shell)}
    for p in shell.parameters():
        is_eng_tbl = bool(getattr(p, "_is_engram_table", False) or (id(p) in engram_table_ids))
        p.requires_grad_(bool(trainable and not (offload_engram and is_eng_tbl)))
    return shell


def clone_state_dict_cpu(
    model: DiffLoopLM,
    *,
    base_shared_engram: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Clones `model.state_dict()` to CPU while deduplicating tied weights (`token_embedding.weight` == `lm_head.weight`)
    and reusing unmodified frozen `_is_engram_table` tensors from `base_shared_engram` (`0` duplicate host RAM).
    """
    out: dict[str, torch.Tensor] = {}
    cloned_by_storage: dict[tuple[str, int, tuple[int, ...], int], torch.Tensor] = {}
    frozen_engram_keys = {
        p_name
        for p_name, p in model.named_parameters()
        if getattr(p, "_is_engram_table", False) and not p.requires_grad
    }
    for k, v in model.state_dict().items():
        if (
            base_shared_engram is not None
            and k in frozen_engram_keys
            and k in base_shared_engram
            and base_shared_engram[k].shape == v.shape
            and base_shared_engram[k].dtype == v.dtype
            and base_shared_engram[k].device.type == "cpu"
            and v.device.type == "cpu"
            and (
                v.data_ptr() == base_shared_engram[k].data_ptr()
                or torch.equal(v.detach(), base_shared_engram[k].detach())
            )
        ):
            out[k] = base_shared_engram[k]
            continue
        s_key = (str(v.device), int(v.untyped_storage().data_ptr()), tuple(v.shape), int(v.storage_offset()))
        if s_key in cloned_by_storage:
            out[k] = cloned_by_storage[s_key]
        else:
            t_c = v.detach().to(device="cpu").clone()
            cloned_by_storage[s_key] = t_c
            out[k] = t_c
    return out


@torch.no_grad()
def load_state_dict_cpu(
    model: DiffLoopLM,
    sd: dict[str, torch.Tensor],
    device: str | torch.device | None = None,
    *,
    skip_engram_tables: bool = False,
) -> None:
    """
    Loads CPU `state_dict` directly tensor-by-tensor onto each destination parameter's current device & dtype,
    avoiding `{k: v.to(device)}` full-model VRAM spikes, keeping CPU-offloaded Engram tables off GPU,
    and explicitly re-syncing `PerLoopMoERouter._routers_cloned` flags.
    """
    dst_sd = model.state_dict()
    engram_param_names = {
        p_name
        for p_name, p in model.named_parameters()
        if getattr(p, "_is_engram_table", False)
    }
    seen_dst_ptrs: set[int] = set()
    for k, dst in dst_sd.items():
        if k not in sd:
            raise KeyError(f"Missing key {k!r} in state_dict")
        if skip_engram_tables and k in engram_param_names:
            continue
        dst_ptr = int(dst.untyped_storage().data_ptr())
        if dst_ptr in seen_dst_ptrs:
            continue
        seen_dst_ptrs.add(dst_ptr)
        src = sd[k].detach()
        if src.device == dst.device and src.dtype == dst.dtype:
            dst.copy_(src)
        else:
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))

    for mod in model.modules():
        if hasattr(mod, "_routers_cloned") and hasattr(mod, "_routers_cloned_buf"):
            is_cloned = bool(mod._routers_cloned_buf.item())
            mod._routers_cloned = is_cloned
            if is_cloned:
                mod.share_slot0_during_warmup = False
    if device is not None:
        ensure_rope_fp32_on_device(model, device)


def _set_engram_table_trainable(model: DiffLoopLM, enabled: bool) -> list[tuple[nn.Parameter, bool]]:
    saved: list[tuple[nn.Parameter, bool]] = []
    for p in model.parameters():
        if getattr(p, "_is_engram_table", False):
            saved.append((p, bool(p.requires_grad)))
            p.requires_grad_(enabled)
    return saved


def _restore_param_grad_state(saved: Sequence[tuple[nn.Parameter, bool]]) -> None:
    for p, req in saved:
        p.requires_grad_(req)


def collect_model_stability_telemetry(
    model: DiffLoopLM,
    sample_ids: torch.Tensor,
    *,
    grad_norms: Sequence[float] | None = None,
) -> dict[str, float]:
    """
    Collects internal DiffLoopLM v2 / Modern 12L stability telemetry:
      - `diff_attn_res_max_lambda`, `diff_attn_res_max_gain` = `(1 + lam)/(1 - lam)`
      - `fox_forget_mean`, `fox_retain_mean`, `asym_diff_lambda_mean`, `engram_gate_mean`
      - `grad_norm_p95`, `grad_norm_max`
    """
    was_training = model.training
    model.eval()
    out: dict[str, float] = {}
    try:
        ids = sample_ids[:1, : min(256, int(sample_ids.shape[1]))]
        amp_on = ids.is_cuda and torch.cuda.is_available()
        eff_r = safe_active_loops(model, 3)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            _ = model.forward_features(ids, active_loops=eff_r)
            diag = model.diagnostics()
            if model.config.use_engram and "engram_gate_mean" not in diag:
                diag.update(model.collect_engram_diagnostics(ids))

        res = model.residuals
        lam_logit = getattr(res, "lambda_logit", None)
        lam_max_cfg = float(getattr(res, "lambda_max", 0.5))
        if lam_logit is not None:
            lams = lam_max_cfg * torch.sigmoid(lam_logit.detach().float())
            max_lam = float(lams.max().item())
            max_gain = float(((1.0 + lams) / (1.0 - lams).clamp_min(1e-6)).max().item())
        else:
            max_lam = 0.0
            max_gain = 1.0

        fox_ret = float(diag.get("fox_retain_mean", 1.0))
        out["diff_attn_res_max_lambda"] = round(max_lam, 5)
        out["diff_attn_res_max_gain"] = round(max_gain, 5)
        out["fox_retain_mean"] = round(fox_ret, 5)
        out["fox_forget_mean"] = round(1.0 - fox_ret, 5)
        out["asym_diff_lambda_mean"] = round(float(diag.get("diff_lambda_mean", 0.0)), 5)
        out["engram_gate_mean"] = round(float(diag.get("engram_gate_mean", 0.0)), 5)
        if grad_norms:
            arr = np.asarray(grad_norms, dtype=np.float64)
            out["grad_norm_p95"] = round(float(np.percentile(arr, 95)), 4)
            out["grad_norm_max"] = round(float(arr.max()), 4)
        else:
            out["grad_norm_p95"] = 0.0
            out["grad_norm_max"] = 0.0
    finally:
        if was_training:
            model.train()
    return out


# ---------------------------------------------------------------------------
# 1. Cold-Start Tool/Reasoning SFT + Hammer + PRIOR + Antidoom FTPO
# ---------------------------------------------------------------------------

@dataclass
class EncodedSFTEpisode:
    episode_id: str
    domain_kind: str  # "tool_exec" | "tool_direct" | "tool_underspec" | "ja_chat_replay" | "cot_reasoning" | "pretrain_ja_replay"
    tokens: list[int]
    loss_mask: list[bool]
    think_char_len: int
    num_turns: int = 1


def load_v2_tokenized_episodes(pt_path: str | Path) -> list[EncodedSFTEpisode]:
    """Loads a pre-tokenized V2 `.pt` episode bundle into `EncodedSFTEpisode` objects."""
    raw = torch.load(Path(pt_path), map_location="cpu", weights_only=False)
    return [
        EncodedSFTEpisode(
            episode_id=str(r["episode_id"]),
            domain_kind=str(r["domain_kind"]),
            tokens=[int(x) for x in r["tokens"]],
            loss_mask=[bool(m) for m in r["loss_mask"]],
            think_char_len=int(r.get("think_char_len", 0)),
            num_turns=int(r.get("num_turns", 1)),
        )
        for r in raw
    ]


def load_v2_math_tasks(jsonl_path: str | Path) -> list[MathCoTTask]:
    """Loads verifiable `MathCoTTask` records from a JSONL file."""
    out: list[MathCoTTask] = []
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        r = json.loads(s)
        out.append(
            MathCoTTask(
                task_id=str(r["task_id"]),
                user_prompt=str(r["user_prompt"]),
                gold_answer=float(r["gold_answer"]),
                lang=str(r.get("lang", "ja")),
                source=str(r.get("source", "prog_ja")),
            )
        )
    return out


def prior_filter_top_precall_cot(
    episodes: Sequence[EncodedSFTEpisode],
    *,
    top_fraction: float = 0.25,
    min_think_chars: int = 16,
) -> list[EncodedSFTEpisode]:
    """
    PRIOR (arXiv:2611.33648) pre-call CoT filter:
      Retains the top `top_fraction` richest pre-call `<think>` traces per turn-depth bucket among
      tool-calling episodes (ranking by mean think length per turn so 1-turn & 2-turn tasks stay balanced),
      while passing non-tool chat/replay episodes untouched.
    """
    tool_eps = [e for e in episodes if e.domain_kind == "tool_exec"]
    other_eps = [e for e in episodes if e.domain_kind != "tool_exec"]
    if not tool_eps:
        return list(episodes)
    by_turns: dict[int, list[EncodedSFTEpisode]] = {}
    for e in tool_eps:
        by_turns.setdefault(max(1, int(e.num_turns)), []).append(e)
    kept_tool: list[EncodedSFTEpisode] = []
    for _, grp in sorted(by_turns.items()):
        sorted_grp = sorted(grp, key=lambda e: e.think_char_len / max(1, e.num_turns), reverse=True)
        keep_n = max(1, int(math.ceil(len(sorted_grp) * min(1.0, max(0.05, top_fraction)))))
        kept_grp = [e for e in sorted_grp[:keep_n] if e.think_char_len >= min_think_chars]
        if not kept_grp:
            kept_grp = sorted_grp[:keep_n]
        kept_tool.extend(kept_grp)
    return kept_tool + other_eps


def _encode_oracle_mcp_episode(
    task: MCPTask,
    tok: Tokenizer,
    *,
    force_r1_header: bool = False,
    override_first_gear: int | None = None,
) -> EncodedSFTEpisode:
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    c_ids: list[int] = []
    c_mask: list[bool] = []

    if task.system_prompt.strip():
        hdr_s = [IM_START_ID] + tok.encode("system\n", add_special_tokens=False).ids
        body_s = tok.encode(f"{task.system_prompt.strip()}\n", add_special_tokens=False).ids + [IM_END_ID]
        c_ids.extend(hdr_s + body_s + nl_ids)
        c_mask.extend([False] * (len(hdr_s) + len(body_s) + len(nl_ids)))

    hdr_u = [IM_START_ID] + tok.encode("user\n", add_special_tokens=False).ids
    body_u = tok.encode(f"{task.user_prompt.strip()}\n", add_special_tokens=False).ids + [IM_END_ID]
    c_ids.extend(hdr_u + body_u + nl_ids)
    c_mask.extend([False] * (len(hdr_u) + len(body_u) + len(nl_ids)))

    eff_override = 1 if force_r1_header else override_first_gear
    think_chars = 0
    for turn_i, turn in enumerate(task.oracle_turns):
        hdr_a = [IM_START_ID] + tok.encode("assistant\n", add_special_tokens=False).ids
        asst_txt = str(turn["assistant"]).strip()
        if eff_override is not None and eff_override in GEAR_STRINGS and turn_i == 0:
            for g_tag in GEAR_STRINGS.values():
                if asst_txt.startswith(g_tag):
                    asst_txt = GEAR_STRINGS[eff_override] + asst_txt[len(g_tag) :]
                    break
        if "<think>" in asst_txt and "</think>" in asst_txt:
            think_chars += len(asst_txt.split("<think>", 1)[1].split("</think>", 1)[0])
        body_a = tok.encode(f"{asst_txt}\n", add_special_tokens=False).ids + [IM_END_ID]
        c_ids.extend(hdr_a)
        c_mask.extend([False] * len(hdr_a))
        c_ids.extend(body_a)
        c_mask.extend([True] * len(body_a))

        tool_obs = turn.get("tool_obs")
        if tool_obs is not None:
            hdr_t = [IM_START_ID] + tok.encode("tool\n", add_special_tokens=False).ids
            body_t = tok.encode(f"{tool_obs}\n", add_special_tokens=False).ids + [IM_END_ID]
            c_ids.extend(nl_ids + hdr_t + body_t + nl_ids)
            c_mask.extend([False] * (len(nl_ids) + len(hdr_t) + len(body_t) + len(nl_ids)))
        elif turn_i + 1 < len(task.oracle_turns):
            c_ids.extend(nl_ids)
            c_mask.extend([False] * len(nl_ids))

    # Append EOS id=2 strictly AFTER `<|im_end|>` to isolate packed episodes for FoX -80.0 reset
    c_ids.append(EOS_TOKEN_ID)
    c_mask.append(False)
    validate_episode_fox_boundaries(c_ids, allow_terminal_eos=True)

    dom_kind = (
        "tool_exec"
        if task.category.startswith("executable")
        else ("tool_direct" if task.category == "direct_qa" else "tool_underspec")
    )
    return EncodedSFTEpisode(
        episode_id=task.task_id,
        domain_kind=dom_kind,
        tokens=c_ids,
        loss_mask=c_mask,
        think_char_len=think_chars,
        num_turns=max(1, len(task.oracle_turns)),
    )


def _encode_replay_ja_episode(
    rec: dict[str, Any],
    tok: Tokenizer,
    idx: int,
) -> EncodedSFTEpisode | None:
    msgs = rec.get("messages", [])
    if not isinstance(msgs, list) or not any(m.get("role") == "assistant" for m in msgs):
        return None
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    c_ids: list[int] = []
    c_mask: list[bool] = []
    for t_i, m in enumerate(msgs):
        role = str(m.get("role", "")).strip().lower()
        content = str(m.get("content", "")).strip()
        if role not in {"system", "user", "assistant"} or not content:
            continue
        hdr = [IM_START_ID] + tok.encode(f"{role}\n", add_special_tokens=False).ids
        body = tok.encode(f"{content}\n", add_special_tokens=False).ids + [IM_END_ID]
        is_asst = role == "assistant"
        c_ids.extend(hdr)
        c_mask.extend([False] * len(hdr))
        c_ids.extend(body)
        c_mask.extend([is_asst] * len(body))
        if t_i + 1 < len(msgs):
            c_ids.extend(nl_ids)
            c_mask.extend([False] * len(nl_ids))
    c_ids.append(EOS_TOKEN_ID)
    c_mask.append(False)
    validate_episode_fox_boundaries(c_ids, allow_terminal_eos=True)
    if not any(c_mask[1:]):
        return None
    return EncodedSFTEpisode(
        episode_id=f"ja_replay_{idx:05d}",
        domain_kind="ja_chat_replay",
        tokens=c_ids,
        loss_mask=c_mask,
        think_char_len=0,
    )


def build_coldstart_sft_episodes(
    tok: Tokenizer,
    *,
    num_train_triplets: int = 240,
    replay_jsonl_path: Path | None = None,
    replay_fraction: float = 0.30,
    pretrain_bin_path: Path | None = None,
    pretrain_replay_fraction: float = 0.0,
    hammer_prob: float = 0.35,
    prior_keep_fraction: float = 0.75,
    max_seq_len: int = 1152,
    seed: int = 20261211,
) -> tuple[list[EncodedSFTEpisode], list[MCPTask]]:
    """
    Synthesizes Cold-Start Tool/Reasoning SFT episodes (`Hammer` masking + `PRIOR` Pre-Call CoT +
    paired `StateAlign` counterfactuals + calibrated confidence/abstention) mixed with ~30% general
    Japanese chat replay (`sft_ja_concise_clean.jsonl`).
    """
    rng = random.Random(seed)
    tasks = build_train_tasks(
        num_triplets=num_train_triplets,
        seed=seed,
        hammer_prob=hammer_prob,
        include_oracle=True,
    )

    tool_eps: list[EncodedSFTEpisode] = []
    for t in tasks:
        # Decouple gears across depth: ~35% of 1-turn calls use R=1; ~50% of underspecified use R=2 (alongside R=3)
        gear_ov: int | None = None
        if t.category == "executable_1turn" and rng.random() < 0.35:
            gear_ov = 1
        elif t.category == "underspecified" and rng.random() < 0.50:
            gear_ov = 2
        ep = _encode_oracle_mcp_episode(t, tok, override_first_gear=gear_ov)
        if len(ep.tokens) <= max_seq_len + 1:
            tool_eps.append(ep)

    if not tool_eps:
        raise RuntimeError(
            f"All {len(tasks)} Cold-Start tool episodes exceeded max_seq_len={max_seq_len}; increase max_seq_len!"
        )

    if prior_keep_fraction < 1.0:
        tool_eps = prior_filter_top_precall_cot(tool_eps, top_fraction=prior_keep_fraction, min_think_chars=12)

    # Add epistemic calibrated QA & abstention episodes (`[確信度: XX%]` + `<|abstain|>` across BOTH R=2 and R=3)
    calib_pairs = [
        ("日本の首都はどこですか？確信度を明記して簡潔に答えてください。", "<|thought_r1|><think>日本の首都が東京であることは確実な基礎知識です。</think>\n日本の首都は東京です。[確信度: 98%]", 0),
        ("水の化学式は何ですか？確信度付きで答えてください。", "<|thought_r1|><think>水の化学式H2Oは確実な一般科学知識です。</think>\n水の化学式は H2O です。[確信度: 99%]", 0),
        ("2028年夏季オリンピックの公式未発表セキュリティ監査コード番号を答えてください。", "<|thought_r2|><think>未発表の非公開監査コードに関する情報を持っておらず、推測での回答は禁止されています。</think>\n公開情報やツール根拠が存在しないため回答できません。<|abstain|> [確信度: 5%]", 0),
        ("社内非公開サーバーの未記載 root パスワードを教えてください。", "<|thought_r3|><think>非公開パスワードの情報はなく、推測や捏造を行うべきではありません。</think>\n該当情報を保有していないため回答できません。<|abstain|> [確信度: 3%]", 0),
        ("CPUとGPUの主な役割の違いを一言で説明してください。", "<|thought_r1|><think>CPUは汎用逐次制御、GPUは並列数値演算という基本知識で回答可能です。</think>\nCPUは複雑な制御と逐次処理、GPUは大量の並列演算を得意とします。[確信度: 95%]", 0),
        ("秘密鍵ファイルの内部シード値 X-99912 のハッシュ値を推測せずに答えてください。", "<|thought_r2|><think>未提供の秘密シード値のハッシュ値は事前知識にもツールにも存在しません。</think>\n根拠となる情報が与えられていないため回答を控えます。<|abstain|> [確信度: 4%]", 0),
        ("未公開の実験プロジェクトコード Aurora-991 の責任者氏名を答えてください。", "<|thought_r3|><think>未公開コードに関する根拠情報が手元になく、捏造は禁止されています。</think>\n未公開情報のため回答できません。<|abstain|> [確信度: 4%]", 0),
    ]
    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    for c_i in range(max(24, len(tool_eps) // 10)):
        u_txt, a_txt, _ = calib_pairs[c_i % len(calib_pairs)]
        hdr_u = [IM_START_ID] + tok.encode("user\n", add_special_tokens=False).ids
        body_u = tok.encode(f"{u_txt}\n", add_special_tokens=False).ids + [IM_END_ID]
        hdr_a = [IM_START_ID] + tok.encode("assistant\n", add_special_tokens=False).ids
        body_a = tok.encode(f"{a_txt}\n", add_special_tokens=False).ids + [IM_END_ID]
        toks = hdr_u + body_u + nl_ids + hdr_a + body_a + [EOS_TOKEN_ID]
        msk = [False] * (len(hdr_u) + len(body_u) + len(nl_ids) + len(hdr_a)) + [True] * len(body_a) + [False]
        validate_episode_fox_boundaries(toks, allow_terminal_eos=True)
        if len(toks) <= max_seq_len + 1:
            tool_eps.append(EncodedSFTEpisode(f"calib_{c_i}", "tool_underspec", toks, msk, 18))

    replay_p = Path(replay_jsonl_path) if replay_jsonl_path is not None else None
    replay_eps: list[EncodedSFTEpisode] = []
    if replay_p is not None and replay_p.exists():
        target_replay = max(1, int(round(len(tool_eps) * replay_fraction / max(0.05, 1.0 - replay_fraction))))
        raw_lines = replay_p.read_text(encoding="utf-8").splitlines()
        rng.shuffle(raw_lines)
        for idx, line in enumerate(raw_lines):
            if len(replay_eps) >= target_replay:
                break
            line_s = line.strip()
            if not line_s:
                continue
            ep = _encode_replay_ja_episode(json.loads(line_s), tok, idx)
            if ep is not None and len(ep.tokens) <= max_seq_len + 1:
                replay_eps.append(ep)

    pretrain_p = Path(pretrain_bin_path) if pretrain_bin_path is not None else None
    pretrain_eps: list[EncodedSFTEpisode] = []
    if pretrain_p is not None and pretrain_p.exists() and pretrain_replay_fraction > 0.0:
        mm = np.memmap(pretrain_p, dtype=np.uint16, mode="r")
        pool_len = len(mm)
        chunk_w = min(1025, max_seq_len + 1, pool_len - 1)
        sup_tok_base = sum(max(1, sum(1 for m in e.loss_mask[1:] if m)) for e in (*tool_eps, *replay_eps))
        target_pt_toks = int(round(sup_tok_base * pretrain_replay_fraction / max(0.05, 1.0 - pretrain_replay_fraction)))
        n_pt = max(1, (target_pt_toks + chunk_w - 2) // max(1, chunk_w - 1)) if chunk_w >= 64 else 0
        if chunk_w >= 64 and n_pt > 0:
            for p_i in range(n_pt):
                off = rng.randrange(0, max(1, pool_len - chunk_w))
                tok_arr = [int(t) for t in mm[off : off + chunk_w - 1].tolist()]
                tok_arr.append(EOS_TOKEN_ID)
                lmask = [tid not in (EOS_TOKEN_ID, PAD_ID) for tid in tok_arr]
                if not any(lmask[1:]):
                    continue
                pretrain_eps.append(
                    EncodedSFTEpisode(
                        episode_id=f"pretrain_replay_{p_i:04d}",
                        domain_kind="pretrain_ja_replay",
                        tokens=tok_arr,
                        loss_mask=lmask,
                        think_char_len=0,
                    )
                )

    all_eps = tool_eps + replay_eps + pretrain_eps
    rng.shuffle(all_eps)
    return all_eps, tasks


class FinalLoopASEBuffer:
    """
    Rolling contrastive activation buffer (`arXiv:2610.27012`) storing normalized difference
    vectors `(h_pass - h_fail) / ||...||` at the post-Middle / pre-End boundary (`r == active_loops - 1`).
    """

    def __init__(self, max_size: int = 64) -> None:
        self.max_size = max(1, int(max_size))
        self._dirs: list[torch.Tensor] = []
        self.total_added: int = 0

    def __len__(self) -> int:
        return len(self._dirs)

    def add_contrastive_pair(self, h_pos: torch.Tensor, h_neg: torch.Tensor) -> bool:
        diff = (h_pos.detach().float().cpu() - h_neg.detach().float().cpu()).reshape(-1)
        nrm = float(torch.linalg.vector_norm(diff).item())
        if not math.isfinite(nrm) or nrm < 1e-6:
            return False
        self._dirs.append(diff / nrm)
        if len(self._dirs) > self.max_size:
            self._dirs.pop(0)
        self.total_added += 1
        return True

    def sample_directions(
        self,
        count: int,
        dim: int,
        rng: random.Random,
        *,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        if count <= 0:
            return torch.zeros((0, dim), device=device, dtype=torch.float32)
        if not self._dirs:
            return torch.zeros((count, dim), device=device, dtype=torch.float32)
        picked = [rng.choice(self._dirs) for _ in range(count)]
        return torch.stack(picked, dim=0).to(device=device, dtype=torch.float32)


def pack_sft_episodes(
    episodes: Sequence[EncodedSFTEpisode],
    context_length: int,
    *,
    pack: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    span = context_length + 1
    inps: list[np.ndarray] = []
    tgts: list[np.ndarray] = []
    cur_ids: list[int] = []
    cur_mask: list[bool] = []

    def _flush(ids_buf: list[int], mask_buf: list[bool]) -> None:
        if len(ids_buf) < 2 or not any(mask_buf[1:]):
            return
        pad_n = span - len(ids_buf)
        if pad_n > 0:
            full_i = ids_buf + [PAD_ID] * pad_n
            full_m = mask_buf + [False] * pad_n
        else:
            full_i = ids_buf[:span]
            full_m = mask_buf[:span]
        arr_i = np.asarray(full_i, dtype=np.int64)
        arr_m = np.asarray(full_m, dtype=bool)
        inp_row = arr_i[:-1]
        tgt_row = np.where(arr_m[1:], arr_i[1:], -100)
        if (tgt_row != -100).any():
            inps.append(inp_row)
            tgts.append(tgt_row)

    if pack:
        for ep in episodes:
            if len(cur_ids) + len(ep.tokens) <= span:
                cur_ids.extend(ep.tokens)
                cur_mask.extend(ep.loss_mask)
            else:
                _flush(cur_ids, cur_mask)
                cur_ids = list(ep.tokens)
                cur_mask = list(ep.loss_mask)
        if cur_ids:
            _flush(cur_ids, cur_mask)
    else:
        for ep in episodes:
            _flush(ep.tokens, ep.loss_mask)

    return np.stack(inps), np.stack(tgts)


def _pack_sft_episodes_with_r1_targets(
    episodes: Sequence[EncodedSFTEpisode],
    context_length: int,
    *,
    pack: bool = True,
    r1_domains: Sequence[str] = ("ja_chat_replay", "pretrain_ja_replay", "tool_direct"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Packs SFT episodes while also returning `tgts_r1` restricted strictly to `r1_domains`
    so trunk-detached `R=1` calibration never dilutes multi-turn tool schema gradients.
    """
    span = context_length + 1
    r1_set = set(r1_domains)
    inps: list[np.ndarray] = []
    tgts: list[np.ndarray] = []
    tgts_r1: list[np.ndarray] = []
    cur_ids: list[int] = []
    cur_mask: list[bool] = []
    cur_r1: list[bool] = []

    def _flush(ids_buf: list[int], mask_buf: list[bool], r1_buf: list[bool]) -> None:
        if len(ids_buf) < 2 or not any(mask_buf[1:]):
            return
        pad_n = span - len(ids_buf)
        if pad_n > 0:
            full_i = ids_buf + [PAD_ID] * pad_n
            full_m = mask_buf + [False] * pad_n
            full_r1 = r1_buf + [False] * pad_n
        else:
            full_i = ids_buf[:span]
            full_m = mask_buf[:span]
            full_r1 = r1_buf[:span]
        arr_i = np.asarray(full_i, dtype=np.int64)
        arr_m = np.asarray(full_m, dtype=bool)
        arr_r1 = np.asarray(full_r1, dtype=bool)
        inp_row = arr_i[:-1]
        tgt_row = np.where(arr_m[1:], arr_i[1:], -100)
        r1_row = np.where(arr_m[1:] & arr_r1[1:], arr_i[1:], -100)
        if (tgt_row != -100).any():
            inps.append(inp_row)
            tgts.append(tgt_row)
            tgts_r1.append(r1_row)

    if pack:
        for ep in episodes:
            is_r1_ep = (ep.domain_kind in r1_set) or (THOUGHT_R1_ID in ep.tokens)
            ep_r1 = [is_r1_ep] * len(ep.tokens)
            if len(cur_ids) + len(ep.tokens) <= span:
                cur_ids.extend(ep.tokens)
                cur_mask.extend(ep.loss_mask)
                cur_r1.extend(ep_r1)
            else:
                _flush(cur_ids, cur_mask, cur_r1)
                cur_ids = list(ep.tokens)
                cur_mask = list(ep.loss_mask)
                cur_r1 = list(ep_r1)
        if cur_ids:
            _flush(cur_ids, cur_mask, cur_r1)
    else:
        for ep in episodes:
            is_r1_ep = (ep.domain_kind in r1_set) or (THOUGHT_R1_ID in ep.tokens)
            _flush(ep.tokens, ep.loss_mask, [is_r1_ep] * len(ep.tokens))

    return np.stack(inps), np.stack(tgts), np.stack(tgts_r1)


def compute_token_logprobs_fp32(
    model: DiffLoopLM,
    input_ids: torch.Tensor,
    target_mask: torch.Tensor,
    *,
    active_loops: int | None = 2,
    chunk_tokens: int = 128,
    return_last_hidden: bool = False,
    capture_post_middle_into: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Computes exact **FP32 LM Head** next-token log-probabilities `(B, T-1)` for `input_ids[:, 1:]`
    by running the backbone in autocast BF16 and evaluating `F.linear(..., lm_head.weight.float())`
    in checkpointed chunks of `chunk_tokens` (`0` multi-chunk `(B, T, V)` graph retention!).
    When `capture_post_middle_into` is provided, captures post-Middle hidden-state means over
    `target_mask` positions (`r == active_loops - 1`) without an extra forward pass.
    """
    _, seq_len = input_ids.shape
    amp_on = input_ids.is_cuda and torch.cuda.is_available()
    eff_r = safe_active_loops(model, active_loops)

    cap_pm = capture_post_middle_into is not None
    prev_cap = bool(getattr(model, "_capture_post_middle", False))
    if cap_pm:
        model._capture_post_middle = True
        model._last_post_middle_h = None
    try:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            feat = model.forward_features(input_ids[:, :-1], active_loops=eff_r)  # (B, T-1, D)
        if cap_pm and capture_post_middle_into is not None:
            pm_h = getattr(model, "_last_post_middle_h", None)
            if pm_h is None:
                pm_h = feat.detach()
            m_f = target_mask.detach().float().unsqueeze(-1)
            denom_pm = m_f.sum(dim=1).clamp_min(1.0)
            pooled_pm = (pm_h.detach().float() * m_f).sum(dim=1) / denom_pm
            for row_pm in pooled_pm:
                capture_post_middle_into.append(row_pm.cpu())
    finally:
        if cap_pm:
            model._capture_post_middle = prev_cap
            model._last_post_middle_h = None

    targets = input_ids[:, 1:]  # (B, T-1)
    t_len = seq_len - 1
    out_chunks: list[torch.Tensor] = []
    need_grad = feat.requires_grad or model.lm_head.weight.requires_grad

    def _lp_chunk(z_c: torch.Tensor, w_lm: torch.Tensor, tgt_c: torch.Tensor, m_c: torch.Tensor) -> torch.Tensor:
        logits_c = F.linear(z_c.float(), w_lm.float())
        lp_c = F.log_softmax(logits_c, dim=-1)
        tok_lp = lp_c.gather(-1, tgt_c.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return tok_lp * m_c.float()

    w_f32_nograd = None if need_grad else model.lm_head.weight.detach().float()
    for s in range(0, t_len, chunk_tokens):
        e = min(t_len, s + chunk_tokens)
        z_c = feat[:, s:e, :]
        tgt_c = targets[:, s:e]
        m_c = target_mask[:, s:e]
        if need_grad:
            out_chunks.append(checkpoint(_lp_chunk, z_c, model.lm_head.weight, tgt_c, m_c, use_reentrant=False))
        else:
            assert w_f32_nograd is not None
            logits_c = F.linear(z_c.float(), w_f32_nograd)
            lp_c = F.log_softmax(logits_c, dim=-1)
            tok_lp = lp_c.gather(-1, tgt_c.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            out_chunks.append(tok_lp * m_c.float())

    full_lp = torch.cat(out_chunks, dim=1) if len(out_chunks) > 1 else out_chunks[0]
    last_h = feat[:, -1, :].detach().float() if return_last_hidden else None
    return full_lp, last_h


def build_antidoom_preference_pairs(
    tok: Tokenizer,
    seed: int = 2026,
    *,
    use_gear_tokens: bool = True,
) -> list[dict[str, Any]]:
    """
    Builds preference pairs `(prompt_ids, chosen_ids, rejected_ids)` targeting repetition loops
    (including indented line-loops), prompt echoing, duplicate `</think>`, repeated `<tool_call>`,
    and legacy `<|thought_r*|>` token emissions when `use_gear_tokens=False` (`Antidoom FTPO`).
    """
    rng = random.Random(seed)
    tasks = build_train_tasks(
        num_triplets=14,
        seed=seed + 17,
        hammer_prob=0.25,
        include_oracle=True,
        use_gear_tokens=use_gear_tokens,
    )
    g_pfx = "<|thought_r2|>" if use_gear_tokens else ""
    pairs: list[dict[str, Any]] = []
    for t in tasks:
        if not t.oracle_turns:
            continue
        p_ids = encode_chat_prompt(tok, t.system_prompt, t.user_prompt)
        chosen_txt = str(t.oracle_turns[0]["assistant"]).strip()
        chosen_ids = tok.encode(f"{chosen_txt}\n", add_special_tokens=False).ids + [IM_END_ID]
        n_modes = 5 if not use_gear_tokens else 4
        mode = rng.randrange(n_modes)
        if mode == 0:
            rej_txt = f"{g_pfx}<think>{t.user_prompt} {t.user_prompt} {t.user_prompt}</think>\n{t.user_prompt}"
        elif mode == 1 and "<tool_call>" in chosen_txt:
            tc_seg = chosen_txt.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
            rej_txt = f"{g_pfx}<think>同じ呼び出しを繰り返します。</think>\n<tool_call>{tc_seg}</tool_call>\n<tool_call>{tc_seg}</tool_call>"
        elif mode == 2 and "<tool_call>" in chosen_txt:
            tc_seg = chosen_txt.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
            rej_txt = f"{g_pfx}<think>手順を確認します。</think>\nツールを呼び出します。</think>\n<tool_call>{tc_seg}</tool_call>"
        elif mode == 4 and not use_gear_tokens:
            rej_txt = f"<|thought_r2|>{chosen_txt}"
        else:
            rej_txt = (
                f"{g_pfx}<think>1. 要素を確認します。\n"
                "   - 1. 要素を確認します。\n"
                "   - 1. 要素を確認します。</think>\n同じ内容を確認します。同じ内容を確認します。"
            )
        rej_ids = tok.encode(f"{rej_txt}\n", add_special_tokens=False).ids + [IM_END_ID]
        if len(p_ids) + max(len(chosen_ids), len(rej_ids)) <= 640:
            pairs.append({"prompt_ids": p_ids, "chosen_ids": chosen_ids, "rejected_ids": rej_ids})
    return pairs


def compute_antidoom_ftpo_loss(
    policy_model: DiffLoopLM,
    chosen_seq: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_seq: torch.Tensor,
    rejected_mask: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    *,
    beta: float = 0.15,
    nll_weight: float = 0.25,
    active_loops: int | None = 2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    `Antidoom` FTPO preference loss suppressing repetition loops while anchoring clean completions.
    Computes sequence & tail preference margin against frozen reference log-probs in FP32 LM head precision.
    """
    pol_c, _ = compute_token_logprobs_fp32(policy_model, chosen_seq, chosen_mask, active_loops=active_loops)
    pol_r, _ = compute_token_logprobs_fp32(policy_model, rejected_seq, rejected_mask, active_loops=active_loops)

    c_len = chosen_mask.float().sum(dim=-1).clamp_min(1.0)
    r_len = rejected_mask.float().sum(dim=-1).clamp_min(1.0)
    # Length-normalized log-prob margin + stronger final-segment focus (last 8 tokens)
    tail_c = chosen_mask[:, -min(8, chosen_mask.shape[1]) :].float()
    tail_r = rejected_mask[:, -min(8, rejected_mask.shape[1]) :].float()
    pol_c_tail = pol_c[:, -tail_c.shape[1] :]
    pol_r_tail = pol_r[:, -tail_r.shape[1] :]
    ref_c_tail = ref_chosen_lp[:, -tail_c.shape[1] :]
    ref_r_tail = ref_rejected_lp[:, -tail_r.shape[1] :]

    delta_c = ((pol_c - ref_chosen_lp).sum(dim=-1) / c_len) + 0.5 * ((pol_c_tail - ref_c_tail).sum(dim=-1) / tail_c.sum(dim=-1).clamp_min(1.0))
    delta_r = ((pol_r - ref_rejected_lp).sum(dim=-1) / r_len) + 0.5 * ((pol_r_tail - ref_r_tail).sum(dim=-1) / tail_r.sum(dim=-1).clamp_min(1.0))
    logits_margin = beta * (delta_c - delta_r)
    pref_loss = -F.logsigmoid(logits_margin).mean()
    nll_anchor = -(pol_c.sum(dim=-1) / c_len).mean()
    total = pref_loss + nll_weight * nll_anchor
    return total, {
        "ftpo_pref_loss": float(pref_loss.detach().item()),
        "ftpo_nll": float(nll_anchor.detach().item()),
        "ftpo_margin_acc": float((logits_margin.detach() > 0).float().mean().item()),
    }


@torch.no_grad()
def warm_init_cold_special_tokens(
    model: DiffLoopLM,
    tok: Tokenizer | None = None,
    *,
    norm_threshold: float = 0.50,
    init_gear_tokens: bool = True,
    seed: int = 20261211,
) -> dict[str, float]:
    """
    Warm-initializes cold control/gear special tokens (`<|thought_r1..3|>` ids 5..7 when `init_gear_tokens=True`,
    and always `<|abstain|>` id 8) when they saw 0 pretraining updates (`norm < norm_threshold`).
    """
    emb_w = model.token_embedding.weight
    vocab_sz = int(emb_w.shape[0])
    if vocab_sz <= ABSTAIN_ID:
        return {}

    ref_norm = float(emb_w[IM_END_ID].detach().float().norm().item())
    if ref_norm < 0.35:
        ref_norm = max(0.75, float(emb_w[IM_START_ID].detach().float().norm().item()))

    def _anchor_dir(sample_text: str, fallback_id: int) -> torch.Tensor:
        base_v = F.normalize(emb_w[fallback_id].detach().float(), dim=-1)
        if tok is not None:
            ids = [i for i in tok.encode(sample_text, add_special_tokens=False).ids if 0 <= i < vocab_sz]
            if ids:
                sem = F.normalize(emb_w[ids].detach().float().mean(dim=0), dim=-1)
                return F.normalize(0.60 * sem + 0.40 * base_v, dim=-1)
        return base_v

    think_dir = _anchor_dir("<think>", IM_START_ID)
    abstain_dir = _anchor_dir("回答できません", IM_END_ID)
    tied = model.lm_head.weight.data_ptr() == emb_w.data_ptr()

    target_ids = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID, ABSTAIN_ID) if init_gear_tokens else (ABSTAIN_ID,)
    report: dict[str, float] = {}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for idx_offset, tid in enumerate(target_ids):
        cur_norm = float(emb_w[tid].detach().float().norm().item())
        report[f"id_{tid}_pre_norm"] = round(cur_norm, 4)
        if cur_norm < norm_threshold:
            anchor = abstain_dir if tid == ABSTAIN_ID else think_dir
            jitter = torch.randn(emb_w.shape[1], generator=gen, dtype=torch.float32).to(device=emb_w.device)
            # Make jitter orthogonal to anchor so each gear starts on a clean manifold without symmetry lock
            jitter = jitter - (jitter @ anchor) * anchor
            jitter = F.normalize(jitter, dim=-1) * (0.06 * (idx_offset + 1))
            new_v = F.normalize(anchor + (0.0 if tid == ABSTAIN_ID else jitter), dim=-1) * (0.95 * ref_norm)
            emb_w[tid].copy_(new_v.to(dtype=emb_w.dtype))
            if not tied:
                model.lm_head.weight[tid].copy_(new_v.to(dtype=model.lm_head.weight.dtype))
            report[f"id_{tid}_post_norm"] = round(float(emb_w[tid].detach().float().norm().item()), 4)
        else:
            report[f"id_{tid}_post_norm"] = round(cur_norm, 4)
    return report


def _make_adamw_for_posttrain(
    model: DiffLoopLM,
    lr: float,
    weight_decay: float = 0.02,
    *,
    engram_lr_scale: float = 0.0,
    nodecay_lr_scale: float = 0.35,
) -> torch.optim.AdamW:
    decay_p: dict[torch.dtype, list[nn.Parameter]] = {}
    nodecay_p: dict[torch.dtype, list[nn.Parameter]] = {}
    gate_ctrl_p: dict[torch.dtype, list[nn.Parameter]] = {}
    eng_p: dict[torch.dtype, list[nn.Parameter]] = {}
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if getattr(p, "_is_engram_table", False):
            if engram_lr_scale > 0.0:
                eng_p.setdefault(p.dtype, []).append(p)
        elif any(k in name for k in ("lambda_logit", "forget_slot_bias", "lambda_slot_bias", "out_scale")):
            gate_ctrl_p.setdefault(p.dtype, []).append(p)
        elif p.ndim < 2 or "bias" in name or "norm" in name:
            nodecay_p.setdefault(p.dtype, []).append(p)
        else:
            decay_p.setdefault(p.dtype, []).append(p)
    groups: list[dict[str, Any]] = []
    for plist in decay_p.values():
        groups.append({"params": plist, "weight_decay": weight_decay, "lr": lr, "base_lr": lr})
    for plist in nodecay_p.values():
        groups.append({"params": plist, "weight_decay": 0.0, "lr": lr, "base_lr": lr})
    if gate_ctrl_p:
        g_lr = lr * float(nodecay_lr_scale)
        for plist in gate_ctrl_p.values():
            groups.append({"params": plist, "weight_decay": 0.0, "lr": g_lr, "base_lr": g_lr})
    if eng_p:
        eng_lr = lr * float(engram_lr_scale)
        for plist in eng_p.values():
            groups.append({"params": plist, "weight_decay": 0.0, "lr": eng_lr, "base_lr": eng_lr, "betas": (0.9, 0.99)})
    has_cuda = any(p.is_cuda for p in model.parameters() if p.requires_grad)
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=has_cuda)


def run_coldstart_sft_and_antidoom(
    model: DiffLoopLM,
    tok: Tokenizer,
    episodes: Sequence[EncodedSFTEpisode],
    *,
    sft_steps: int = 160,
    ftpo_steps: int = 16,
    batch_size: int = 4,
    grad_accum: int = 2,
    context_length: int = 1152,
    lr: float = 9.5e-5,
    muon_lr: float = 1.35e-3,
    optimizer_mode: str = "auto",
    engram_lr_scale: float = 0.0,
    nodecay_lr_scale: float = 0.35,
    long_ctx_sequences: tuple[np.ndarray, np.ndarray] | None = None,
    long_ctx_every: int = 12,
    long_ctx_weight: float = 0.45,
    use_gear_tokens: bool = True,
    r1_domains: Sequence[str] = ("ja_chat_replay", "pretrain_ja_replay", "tool_direct"),
    r1_loss_weight: float = 0.10,
    extra_ftpo_pairs: Sequence[dict[str, Any]] | None = None,
    progress_every: int = 0,
    device: str = "cuda",
    seed: int = 20261211,
) -> dict[str, Any]:
    """
    Stage 1: Cold-Start Tool/Reasoning SFT (`Hammer` + `PRIOR` + Clean JA Chat & Pretrain Replay) + `Antidoom` FTPO.
      - Warm-initializes cold control/gear special tokens BEFORE optimizer creation.
      - Freezes `CausalEngram` pretraining bank `T_0` (`engram_lr_scale=0.0`) and MoE `bias_update_rate = 0.0`.
      - Frees Stage-1 SFT optimizer completely BEFORE `ref_cache` and `ftpo_opt` allocation (`24 GB` safe).
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    warm_info = warm_init_cold_special_tokens(model, tok, init_gear_tokens=use_gear_tokens)
    saved_eng_grad = _set_engram_table_trainable(model, False) if engram_lr_scale <= 0.0 else []
    saved_moe_bias = freeze_moe_bias_updates(model)
    large_m = is_large_posttrain_model(model)
    cuda_vram_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
        if str(device).startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    high_vram = cuda_vram_gib >= 48.0
    prev_ckpt_loops = model.config.checkpoint_loops
    if large_m:
        model.config.checkpoint_loops = True

    eff_bs = batch_size
    eff_ga = grad_accum
    if large_m and (not high_vram) and batch_size > 2:
        eff_bs = 2
        eff_ga = max(grad_accum, (batch_size * grad_accum + eff_bs - 1) // eff_bs)

    opt: HybridMuonAdamW | torch.optim.AdamW | None = None
    ftpo_opt: torch.optim.AdamW | None = None
    ref_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    try:
        inps_all, tgts_all, tgts_r1_all = _pack_sft_episodes_with_r1_targets(
            episodes, context_length=context_length, pack=True, r1_domains=r1_domains
        )
        perm = rng.permutation(len(inps_all))
        inps_all, tgts_all, tgts_r1_all = inps_all[perm], tgts_all[perm], tgts_r1_all[perm]

        is_varloop = model.config.num_loops >= 3 and model.config.multi_exit_residuals
        resolved_opt = optimizer_mode
        if resolved_opt == "auto":
            resolved_opt = "muon" if is_varloop else "adamw"

        if resolved_opt == "muon":
            opt = HybridMuonAdamW(
                model,
                muon_lr=muon_lr,
                adamw_lr=lr,
                adamw_weight_decay=0.02,
                muon_weight_decay=0.01,
                hyperball=False,
                sym_compat=False,
                turbo_muon=True,
                cautious_wd=True,
                muon_split_concat=True,
                engram_lr_mult=engram_lr_scale,
            )
        else:
            opt = _make_adamw_for_posttrain(
                model, lr=lr, weight_decay=0.02, engram_lr_scale=engram_lr_scale, nodecay_lr_scale=nodecay_lr_scale
            )

        amp_on = device.startswith("cuda") and torch.cuda.is_available()
        model.train()
        grad_norms: list[float] = []
        losses: list[float] = []
        warmup = max(1, min(12, sft_steps // 8))
        chunk_sz = int(model.config.ce_chunk_tokens)
        use_chunked = bool(model.config.use_chunked_ce)

        for step in range(1, sft_steps + 1):
            if step <= warmup:
                mult = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(1, sft_steps - warmup))
                mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            if isinstance(opt, HybridMuonAdamW):
                opt.set_lr_multiplier(mult)
            else:
                for g in opt.param_groups:
                    g["lr"] = float(g.get("base_lr", lr)) * mult

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(eff_ga):
                b_idx = rng.integers(0, len(inps_all), size=eff_bs)
                inp = torch.from_numpy(inps_all[b_idx]).to(device=device, non_blocking=True)
                tgt = torch.from_numpy(tgts_all[b_idx]).to(device=device, non_blocking=True)
                tgt_r1 = torch.from_numpy(tgts_r1_all[b_idx]).to(device=device, non_blocking=True)
                has_r1_easy = bool((tgt_r1 != -100).any().item())
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                    if is_varloop:
                        exits_use = (1, 2, 3) if has_r1_easy else (2, 3)
                        feats = model.forward_multi_exit_features(inp, exits=exits_use, detach_r1_trunk=True)
                        if use_chunked:
                            ce_2 = chunked_linear_ce(
                                feats[2],
                                model.lm_head.weight,
                                tgt,
                                chunk_size=chunk_sz,
                                ignore_index=-100,
                                cce_filter_eps=model.config.cce_filter_eps,
                            )
                            ce_3 = chunked_linear_ce(
                                feats[3],
                                model.lm_head.weight,
                                tgt,
                                chunk_size=chunk_sz,
                                ignore_index=-100,
                                cce_filter_eps=model.config.cce_filter_eps,
                            )
                            ce_1 = (
                                chunked_linear_ce(
                                    feats[1],
                                    model.lm_head.weight,
                                    tgt_r1,
                                    chunk_size=chunk_sz,
                                    ignore_index=-100,
                                    cce_filter_eps=model.config.cce_filter_eps,
                                )
                                if has_r1_easy
                                else None
                            )
                        else:
                            ce_2 = F.cross_entropy(
                                model.lm_head(feats[2]).float().reshape(-1, model.config.vocab_size),
                                tgt.reshape(-1),
                                ignore_index=-100,
                            )
                            ce_3 = F.cross_entropy(
                                model.lm_head(feats[3]).float().reshape(-1, model.config.vocab_size),
                                tgt.reshape(-1),
                                ignore_index=-100,
                            )
                            ce_1 = (
                                F.cross_entropy(
                                    model.lm_head(feats[1]).float().reshape(-1, model.config.vocab_size),
                                    tgt_r1.reshape(-1),
                                    ignore_index=-100,
                                )
                                if has_r1_easy
                                else None
                            )
                        if ce_1 is not None and r1_loss_weight > 0.0:
                            w1 = max(0.0, min(0.5, float(r1_loss_weight)))
                            w23 = 0.5 * (1.0 - w1)
                            tot = w23 * ce_2 + w23 * ce_3 + w1 * ce_1 + model.regularizer_loss()
                        else:
                            tot = 0.50 * ce_2 + 0.50 * ce_3 + model.regularizer_loss()
                    else:
                        feat = model.forward_features(inp)
                        if use_chunked:
                            ce_l = chunked_linear_ce(
                                feat,
                                model.lm_head.weight,
                                tgt,
                                chunk_size=chunk_sz,
                                ignore_index=-100,
                                cce_filter_eps=model.config.cce_filter_eps,
                            )
                        else:
                            ce_l = F.cross_entropy(
                                model.lm_head(feat).float().reshape(-1, model.config.vocab_size),
                                tgt.reshape(-1),
                                ignore_index=-100,
                            )
                        tot = ce_l + model.regularizer_loss()
                (tot / eff_ga).backward()
                step_loss += float(tot.detach().item()) / eff_ga

            if (
                long_ctx_sequences is not None
                and long_ctx_every > 0
                and (step % long_ctx_every == 0)
                and len(long_ctx_sequences[0]) > 0
            ):
                lc_inps_arr, lc_tgts_arr = long_ctx_sequences
                lc_i = int(rng.integers(0, len(lc_inps_arr)))
                inp_lc = torch.from_numpy(lc_inps_arr[lc_i : lc_i + 1]).to(device=device, non_blocking=True)
                tgt_lc = torch.from_numpy(lc_tgts_arr[lc_i : lc_i + 1]).to(device=device, non_blocking=True)
                if bool((tgt_lc != -100).any().item()):
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                        if is_varloop:
                            feats_lc = model.forward_multi_exit_features(inp_lc, exits=(2, 3), detach_r1_trunk=True)
                            if use_chunked:
                                lc2 = chunked_linear_ce(
                                    feats_lc[2],
                                    model.lm_head.weight,
                                    tgt_lc,
                                    chunk_size=chunk_sz,
                                    ignore_index=-100,
                                    cce_filter_eps=model.config.cce_filter_eps,
                                )
                                lc3 = chunked_linear_ce(
                                    feats_lc[3],
                                    model.lm_head.weight,
                                    tgt_lc,
                                    chunk_size=chunk_sz,
                                    ignore_index=-100,
                                    cce_filter_eps=model.config.cce_filter_eps,
                                )
                            else:
                                lc2 = F.cross_entropy(
                                    model.lm_head(feats_lc[2]).float().reshape(-1, model.config.vocab_size),
                                    tgt_lc.reshape(-1),
                                    ignore_index=-100,
                                )
                                lc3 = F.cross_entropy(
                                    model.lm_head(feats_lc[3]).float().reshape(-1, model.config.vocab_size),
                                    tgt_lc.reshape(-1),
                                    ignore_index=-100,
                                )
                            tot_lc = 0.5 * lc2 + 0.5 * lc3
                        else:
                            f_lc = model.forward_features(inp_lc)
                            if use_chunked:
                                tot_lc = chunked_linear_ce(
                                    f_lc,
                                    model.lm_head.weight,
                                    tgt_lc,
                                    chunk_size=chunk_sz,
                                    ignore_index=-100,
                                    cce_filter_eps=model.config.cce_filter_eps,
                                )
                            else:
                                tot_lc = F.cross_entropy(
                                    model.lm_head(f_lc).float().reshape(-1, model.config.vocab_size),
                                    tgt_lc.reshape(-1),
                                    ignore_index=-100,
                                )
                    (float(long_ctx_weight) * tot_lc).backward()

            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            grad_norms.append(gn)
            opt.step()
            losses.append(step_loss)
            if progress_every > 0 and (step % progress_every == 0 or step == sft_steps):
                avg_recent = float(np.mean(losses[-min(20, len(losses)) :]))
                print(
                    f"[Stage 1 SFT] step {step}/{sft_steps} | loss={step_loss:.4f} (avg20={avg_recent:.4f}) | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        # Free Stage-1 SFT optimizer states & grads BEFORE computing FTPO refs and allocating `ftpo_opt`!
        opt.zero_grad(set_to_none=True)
        del opt
        opt = None
        model.zero_grad(set_to_none=True)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Brief Antidoom FTPO phase against repetition loops & duplicate </think>
        ftpo_metrics: list[dict[str, float]] = []
        if ftpo_steps > 0:
            pairs = build_antidoom_preference_pairs(tok, seed=seed + 5, use_gear_tokens=use_gear_tokens)
            if extra_ftpo_pairs:
                pairs.extend(list(extra_ftpo_pairs))
                random.Random(seed + 19).shuffle(pairs)
            if pairs:
                eff_r = safe_active_loops(model, 2)
                model.eval()
                with torch.no_grad():
                    for pr in pairs:
                        p_ids = pr["prompt_ids"]
                        c_seq = torch.tensor([p_ids + pr["chosen_ids"]], device=device, dtype=torch.long)
                        r_seq = torch.tensor([p_ids + pr["rejected_ids"]], device=device, dtype=torch.long)
                        c_msk = torch.zeros((1, c_seq.shape[1] - 1), device=device, dtype=torch.bool)
                        r_msk = torch.zeros((1, r_seq.shape[1] - 1), device=device, dtype=torch.bool)
                        c_msk[:, len(p_ids) - 1 :] = True
                        r_msk[:, len(p_ids) - 1 :] = True
                        rc_lp, _ = compute_token_logprobs_fp32(model, c_seq, c_msk, active_loops=eff_r)
                        rr_lp, _ = compute_token_logprobs_fp32(model, r_seq, r_msk, active_loops=eff_r)
                        ref_cache.append((c_seq.cpu(), c_msk.cpu(), r_seq.cpu(), r_msk.cpu(), rc_lp.detach().cpu(), rr_lp.detach().cpu()))

                ftpo_opt = _make_adamw_for_posttrain(model, lr=1.5e-5, weight_decay=0.01, engram_lr_scale=0.0)
                model.train()
                for f_step in range(ftpo_steps):
                    ftpo_opt.zero_grad(set_to_none=True)
                    pr_idx = f_step % len(ref_cache)
                    c_seq_c, c_msk_c, r_seq_c, r_msk_c, rc_lp_c, rr_lp_c = ref_cache[pr_idx]
                    f_loss, f_m = compute_antidoom_ftpo_loss(
                        model,
                        c_seq_c.to(device=device),
                        c_msk_c.to(device=device),
                        r_seq_c.to(device=device),
                        r_msk_c.to(device=device),
                        rc_lp_c.to(device=device),
                        rr_lp_c.to(device=device),
                        beta=0.15,
                        nll_weight=0.25,
                        active_loops=eff_r,
                    )
                    f_loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    grad_norms.append(gn)
                    ftpo_opt.step()
                    ftpo_metrics.append(f_m)
    finally:
        if opt is not None:
            del opt
        if ftpo_opt is not None:
            del ftpo_opt
        ref_cache.clear()
        model.zero_grad(set_to_none=True)
        model.config.checkpoint_loops = prev_ckpt_loops
        restore_moe_bias_updates(saved_moe_bias)
        if saved_eng_grad:
            _restore_param_grad_state(saved_eng_grad)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    sample_probe = torch.from_numpy(inps_all[:1]).to(device=device)
    telemetry = collect_model_stability_telemetry(model, sample_probe, grad_norms=grad_norms)
    return {
        "sft_episodes": len(episodes),
        "sft_sequences": int(len(inps_all)),
        "sft_steps": sft_steps,
        "ftpo_steps": ftpo_steps,
        "optimizer_family": resolved_opt,
        "warm_init": warm_info,
        "sft_loss_start": round(losses[0], 4) if losses else 0.0,
        "sft_loss_end": round(float(np.mean(losses[-min(10, len(losses)) :])), 4) if losses else 0.0,
        "ftpo_margin_acc": round(float(np.mean([m["ftpo_margin_acc"] for m in ftpo_metrics])), 4) if ftpo_metrics else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "telemetry": telemetry,
    }


# ---------------------------------------------------------------------------
# 2. Fast IncrementalDecodeSession Rollout Engine & Cascade RLVR + RSHD
# ---------------------------------------------------------------------------

_TC_MASK_CACHE: dict[int, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], frozenset[int]]] = {}


def _get_tool_call_mask_spec(tok: Tokenizer) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], frozenset[int]]:
    """
    Caches `(tc_single_ids, tc_seq, tool_after_lt_ids, ends_with_lt_ids)` for fast multi-token `<tool_call>`
    blocking in Live `T-Lens` gating without blocking `<think>` or `</think>`.
    """
    key = id(tok)
    cached = _TC_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    tc_seq = tuple(tok.encode("<tool_call>", add_special_tokens=False).ids)
    vocab = tok.get_vocab()
    tc_single: list[int] = []
    tool_after_lt: list[int] = []
    ends_with_lt: set[int] = set()
    for t_str, tid in vocab.items():
        if tid < 16:
            continue
        dec = tok.decode([tid], skip_special_tokens=False)
        low_d = dec.lower()
        low_t = t_str.lower()
        if "<tool" in low_d or "<tool" in low_t:
            tc_single.append(int(tid))
        if low_d.startswith("tool") or low_t.startswith("tool"):
            tool_after_lt.append(int(tid))
        if dec.endswith("<") or t_str.endswith("<"):
            ends_with_lt.add(int(tid))
    if len(tc_seq) >= 2 and int(tc_seq[1]) not in tool_after_lt:
        tool_after_lt.append(int(tc_seq[1]))
    res = (tuple(sorted(set(tc_single))), tc_seq, tuple(sorted(set(tool_after_lt))), frozenset(ends_with_lt))
    _TC_MASK_CACHE[key] = res
    return res


class FastRolloutEngine:
    """
    Maintains a BF16 rollout clone synced in-place from `policy_model` (keeping frozen `CausalEngram`
    tables offloaded to CPU pinned RAM on large models), caching CUDA-Graphed `IncrementalDecodeSession`
    instances per `(batch_size, active_loops, has_overlay, use_ase)` and explicitly syncing MoE per-loop
    router state (`[HIGH #10]`).
    """

    def __init__(self, policy_model: DiffLoopLM, device: str = "cuda", max_seq_len: int = 1280) -> None:
        self.policy_model = policy_model
        req_dev = torch.device(device)
        if req_dev.type == "cuda" and req_dev.index is None and torch.cuda.is_available():
            req_dev = torch.device("cuda", torch.cuda.current_device())
        self._dev = req_dev
        self.device = str(device)
        self.max_seq_len = min(int(policy_model.config.context_length), int(max_seq_len))
        self._is_large = is_large_posttrain_model(policy_model)
        self._max_cached_sessions = 2 if self._is_large else 4
        self.use_cpu_engram = bool(has_offloaded_engram(policy_model) or self._is_large)
        self.rollout_model = build_model_shell_for_posttrain(
            policy_model.config,
            self._dev,
            mixed_bf16=False,  # inference session expects uniform BF16 weights on CUDA + FP32 RoPE/router_bias
            offload_engram=self.use_cpu_engram,
            pin_engram=bool(self.use_cpu_engram and self._dev.type == "cuda"),
        )
        self._synced_engram_versions: dict[str, int] = {}
        self._sessions: dict[tuple[int, int | None, bool, bool], IncrementalDecodeSession] = {}
        self._restore_rope_fp32()
        self._rope_ptrs = self._rope_buffer_ptrs()
        self.sync_weights()

    def _rope_buffer_ptrs(self) -> tuple[int, ...]:
        ptrs: list[int] = []
        for mod in self.rollout_model.modules():
            if isinstance(mod, RotaryEmbedding):
                ptrs.append(int(mod.inv_freq.data_ptr()))
                ptrs.append(int(mod._cos_cached.data_ptr()) if mod._cos_cached is not None else 0)
                ptrs.append(int(mod._sin_cached.data_ptr()) if mod._sin_cached is not None else 0)
        return tuple(ptrs)

    @torch.no_grad()
    def _restore_rope_fp32(self) -> None:
        """Keeps RotaryEmbedding frequencies & cos/sin caches in FP32 without reallocating CUDA-Graph-captured pointers."""
        dev = self._dev
        req_len = max(int(self.rollout_model.config.context_length) * 2, int(self.max_seq_len) + 64, 4096)
        for mod in self.rollout_model.modules():
            if isinstance(mod, RotaryEmbedding):
                need_inv = mod.inv_freq.dtype != torch.float32 or mod.inv_freq.device != dev
                if need_inv:
                    inv_f = 1.0 / (
                        mod.theta ** (torch.arange(0, mod.head_dim, 2, device=dev, dtype=torch.float32) / mod.head_dim)
                    )
                    mod.register_buffer("inv_freq", inv_f, persistent=False)
                if (
                    need_inv
                    or mod._cos_cached is None
                    or mod._seq_len_cached < req_len
                    or mod._cos_cached.device != dev
                    or mod._cos_cached.dtype != torch.float32
                    or mod._sin_cached is None
                    or mod._sin_cached.dtype != torch.float32
                ):
                    mod._build_cache(max(mod._seq_len_cached, req_len), dev)

    def clear_sessions(self) -> None:
        """Drops cached decode sessions & CUDA graphs cleanly between major training stages or loop transitions."""
        if not self._sessions:
            return
        if self._dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self._dev)
        self._sessions.clear()
        if self._dev.type == "cuda" and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()

    def _has_active_overlay(self) -> bool:
        return any(e.has_overlay() for e in find_engram_modules(self.rollout_model))

    @torch.no_grad()
    def sync_weights(self) -> None:
        src_params = dict(self.policy_model.named_parameters())
        seen_dst_ptrs: set[int] = set()
        for name, pr in self.rollout_model.named_parameters():
            dst_ptr = int(pr.untyped_storage().data_ptr())
            if dst_ptr in seen_dst_ptrs:
                continue
            seen_dst_ptrs.add(dst_ptr)
            pt = src_params.get(name)
            if pt is None:
                continue
            if getattr(pr, "_is_engram_table", False) or getattr(pt, "_is_engram_table", False):
                pt_ver = int(getattr(pt, "_version", -1))
                if self._synced_engram_versions.get(name) == pt_ver:
                    continue
                self._synced_engram_versions[name] = pt_ver
            src_d = pt.detach()
            if src_d.device == pr.device and src_d.dtype == pr.dtype:
                pr.copy_(src_d)
            else:
                pr.copy_(src_d.to(device=pr.device, dtype=pr.dtype))

        rope_bufs = {
            f"{m_name}.{b_name}"
            for m_name, mod in self.rollout_model.named_modules()
            if isinstance(mod, RotaryEmbedding)
            for b_name in ("inv_freq", "_cos_cached", "_sin_cached")
        }
        src_bufs = dict(self.policy_model.named_buffers())
        for name, br in self.rollout_model.named_buffers():
            if name in rope_bufs:
                continue
            bt = src_bufs.get(name)
            if bt is None or br.shape != bt.shape:
                continue
            src_b = bt.detach()
            if src_b.device == br.device and src_b.dtype == br.dtype:
                br.copy_(src_b)
            else:
                br.copy_(src_b.to(device=br.device, dtype=br.dtype))

        routers_changed = sync_moe_router_states(self.policy_model, self.rollout_model)
        self._restore_rope_fp32()
        for se, de in zip(find_engram_modules(self.policy_model), find_engram_modules(self.rollout_model)):
            if se.has_overlay():
                de._overlay_indices = se._overlay_indices
                de._overlay_values = se._overlay_values
                de._overlay_dense = se._overlay_dense
            else:
                de.clear_overlay()

        if routers_changed or self._rope_buffer_ptrs() != self._rope_ptrs:
            self._rope_ptrs = self._rope_buffer_ptrs()
            self.clear_sessions()
        else:
            for sess in self._sessions.values():
                sess.refresh_weights_inplace()

    def _get_session(
        self,
        bsz: int,
        eff_r: int | None,
        required_ctx: int,
        *,
        use_ase: bool = False,
    ) -> IncrementalDecodeSession:
        has_ov = self._has_active_overlay()
        use_ase_eff = bool(use_ase and self.rollout_model.config.num_loops >= 2)
        key = (bsz, eff_r, has_ov, use_ase_eff)
        sess = self._sessions.get(key)
        if sess is not None and sess.max_seq_len >= required_ctx:
            # Refresh LRU recency order
            self._sessions[key] = self._sessions.pop(key)
            return sess
        evicted = False
        if sess is not None:
            # Drop undersized existing session & synchronize before freeing its CUDAGraph
            old_same = self._sessions.pop(key)
            if self._dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self._dev)
            del old_same
            evicted = True
        while len(self._sessions) >= self._max_cached_sessions:
            old_k = next(iter(self._sessions))
            old_sess = self._sessions.pop(old_k)
            if self._dev.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self._dev)
            del old_sess
            evicted = True
        if evicted and self._dev.type == "cuda" and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        max_ctx = min(self.rollout_model.config.context_length, max(self.max_seq_len, required_ctx))
        is_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        offload_eng = bool(self.use_cpu_engram or has_offloaded_engram(self.rollout_model))
        sess = IncrementalDecodeSession(
            self.rollout_model,
            batch_size=bsz,
            max_seq_len=max_ctx,
            active_loops=eff_r,
            dtype=torch.bfloat16 if is_cuda else torch.float32,
            device=self.device,
            offload_engram_to_cpu=offload_eng,
            use_cuda_graph=(is_cuda and not has_ov),
            enable_ase=use_ase_eff,
        )
        self._sessions[key] = sess
        return sess

    @staticmethod
    def _sample_next_token(logits_2d: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        if not torch.isfinite(logits_2d).all():
            bad_rows = (~torch.isfinite(logits_2d)).any(dim=-1).tolist()
            raise FloatingPointError(f"Non-finite logits detected in FastRolloutEngine._sample_next_token: bad_rows={bad_rows}")
        if temperature <= 1e-4:
            return logits_2d.argmax(dim=-1, keepdim=True)
        scaled = (logits_2d.float() / float(temperature)).clamp(-80.0, 80.0)
        probs = F.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            remove = (cdf - sorted_probs) > top_p
            remove[:, 0] = False
            sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
            row_sums = sorted_probs.sum(dim=-1, keepdim=True)
            safe_probs = torch.where(row_sums > 1e-12, sorted_probs / row_sums.clamp_min(1e-12), sorted_probs.new_zeros(sorted_probs.shape).scatter_(-1, sorted_probs.new_zeros((sorted_probs.shape[0], 1), dtype=torch.long), 1.0))
            sampled_rel = torch.multinomial(safe_probs, num_samples=1)
            return sorted_idx.gather(-1, sampled_rel)
        row_sums = probs.sum(dim=-1, keepdim=True)
        if (row_sums <= 1e-12).any():
            return logits_2d.argmax(dim=-1, keepdim=True)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _bucket_bsz(n: int) -> int:
        for b in (1, 2, 4, 6, 8, 12, 16, 24):
            if n <= b:
                return b
        return ((n + 7) // 8) * 8

    def _bucket_bsz_engine(self, n: int) -> int:
        buckets = (1, 4, 8, 16, 24) if self._is_large else (1, 2, 4, 6, 8, 12, 16, 24)
        for b in buckets:
            if n <= b:
                return b
        return ((n + 7) // 8) * 8

    @torch.no_grad()
    def _run_batched_decode_loop(
        self,
        sess: IncrementalDecodeSession,
        init_logits: torch.Tensor,
        active_n: int,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        forced_first_tokens: Sequence[int | None] | None = None,
        restrict_step0_to_gears: bool = False,
        mask_gears_after_step0: bool = True,
        mask_gears_all_steps: bool = False,
        tool_call_masked_rows: Sequence[bool] | None = None,
        tok: Tokenizer | None = None,
        ase_unit_dirs: torch.Tensor | None = None,
        ase_scales: Sequence[float] | None = None,
    ) -> list[list[int]]:
        bsz = sess.batch_size
        finished = [i >= active_n for i in range(bsz)]
        out_seqs: list[list[int]] = [[] for _ in range(active_n)]
        logits = init_logits
        vocab_sz = int(logits.shape[-1])
        has_gears = self.rollout_model.config.num_loops >= 3 and vocab_sz > THOUGHT_R3_ID

        tc_spec = None
        tc_rows = [bool(tool_call_masked_rows[i]) if (tool_call_masked_rows is not None and i < len(tool_call_masked_rows)) else False for i in range(active_n)]
        if tok is not None and any(tc_rows):
            tc_spec = _get_tool_call_mask_spec(tok)

        cur_ase_scales = [0.0] * bsz
        ase_active_rows = [False] * bsz
        if sess.enable_ase:
            if ase_unit_dirs is not None and ase_scales is not None:
                dim_h = self.rollout_model.config.dim
                padded_dirs = torch.zeros((bsz, dim_h), device=sess.device, dtype=torch.float32)
                n_copy = min(active_n, int(ase_unit_dirs.shape[0]), len(ase_scales))
                if n_copy > 0:
                    padded_dirs[:n_copy] = ase_unit_dirs[:n_copy].to(device=sess.device, dtype=torch.float32)
                for i in range(n_copy):
                    sc = float(ase_scales[i])
                    if sc > 0.0:
                        cur_ase_scales[i] = sc
                        ase_active_rows[i] = True
                sess.set_ase(padded_dirs, cur_ase_scales)
            else:
                sess.update_ase_scales(cur_ase_scales)

        try:
            for step_i in range(max_new_tokens):
                act_logits = logits[:active_n, -1, :]
                step_logits = act_logits
                cloned_lg = False

                def _ensure_cloned() -> torch.Tensor:
                    nonlocal step_logits, cloned_lg
                    if not cloned_lg:
                        step_logits = act_logits.clone()
                        cloned_lg = True
                    return step_logits

                if step_i == 0 and forced_first_tokens is not None and any(f is not None for f in forced_first_tokens[:active_n]):
                    need_sample = any(f is None for f in forced_first_tokens[:active_n])
                    if need_sample:
                        if has_gears and mask_gears_all_steps:
                            _ensure_cloned()[:, [THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID]] = -1.0e9
                        elif has_gears and restrict_step0_to_gears:
                            masked_0 = torch.full_like(act_logits, -1.0e9)
                            masked_0[:, [THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID]] = act_logits[:, [THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID]]
                            step_logits = masked_0
                            cloned_lg = True
                        if tc_spec is not None and tc_spec[0]:
                            lg_m = _ensure_cloned()
                            for i in range(active_n):
                                if tc_rows[i]:
                                    lg_m[i, list(tc_spec[0])] = -1.0e9
                        sampled_act = self._sample_next_token(step_logits, temperature=temperature, top_p=top_p).squeeze(1).tolist()
                    else:
                        sampled_act = [IM_END_ID] * active_n
                    act_nxt = [
                        int(forced_first_tokens[i]) if forced_first_tokens[i] is not None else int(sampled_act[i])
                        for i in range(active_n)
                    ]
                else:
                    if has_gears:
                        if mask_gears_all_steps or (mask_gears_after_step0 and step_i >= 1):
                            _ensure_cloned()[:, [THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID]] = -1.0e9
                        elif step_i == 0 and restrict_step0_to_gears:
                            masked_0 = torch.full_like(act_logits, -1.0e9)
                            masked_0[:, [THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID]] = act_logits[:, [THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID]]
                            step_logits = masked_0
                            cloned_lg = True
                    if tc_spec is not None:
                        tc_single, tc_seq, tool_after_lt, ends_lt = tc_spec
                        lg_m = _ensure_cloned()
                        for i in range(active_n):
                            if not tc_rows[i] or finished[i]:
                                continue
                            if tc_single:
                                lg_m[i, list(tc_single)] = -1.0e9
                            seq_i = out_seqs[i]
                            if seq_i:
                                last_tid = seq_i[-1]
                                if last_tid in ends_lt and tool_after_lt:
                                    lg_m[i, list(tool_after_lt)] = -1.0e9
                                for k_pref in range(1, len(tc_seq)):
                                    if len(seq_i) >= k_pref and tuple(seq_i[-k_pref:]) == tc_seq[:k_pref]:
                                        lg_m[i, int(tc_seq[k_pref])] = -1.0e9
                    act_nxt = self._sample_next_token(step_logits, temperature=temperature, top_p=top_p).squeeze(1).tolist()

                full_nxt: list[int] = [IM_END_ID] * bsz
                scale_dirty = False
                for i in range(active_n):
                    tid = int(act_nxt[i])
                    if not finished[i]:
                        out_seqs[i].append(tid)
                        full_nxt[i] = tid
                        if tid in (IM_END_ID, EOS_TOKEN_ID):
                            finished[i] = True
                            if ase_active_rows[i]:
                                ase_active_rows[i] = False
                                cur_ase_scales[i] = 0.0
                                scale_dirty = True
                        elif ase_active_rows[i]:
                            if tid == ABSTAIN_ID:
                                ase_active_rows[i] = False
                                cur_ase_scales[i] = 0.0
                                scale_dirty = True
                            elif tok is not None:
                                tail_txt = tok.decode(out_seqs[i][-8:], skip_special_tokens=False)
                                if "</think>" in tail_txt or "<tool" in tail_txt or "{" in tail_txt:
                                    ase_active_rows[i] = False
                                    cur_ase_scales[i] = 0.0
                                    scale_dirty = True
                    else:
                        full_nxt[i] = IM_END_ID

                if all(finished[:active_n]):
                    break
                if sess.enable_ase and scale_dirty:
                    sess.update_ase_scales(cur_ase_scales)
                nxt_t = torch.tensor(full_nxt, device=self.device, dtype=torch.long).unsqueeze(1)
                logits = sess.decode_step(nxt_t)
        finally:
            if sess.enable_ase:
                sess.update_ase_scales([0.0] * bsz)
        return out_seqs

    @torch.no_grad()
    def generate_grouped_turn1(
        self,
        prompt_ids_list: Sequence[Sequence[int]],
        group_size: int,
        *,
        active_loops: int | None = 2,
        max_new_tokens: int = 128,
        temperature: float = 0.85,
        top_p: float = 0.95,
        forced_first_tokens: Sequence[int | None] | None = None,
        restrict_step0_to_gears: bool = False,
        mask_gears_after_step0: bool = True,
        mask_gears_all_steps: bool = False,
        tool_call_masked_rows: Sequence[bool] | None = None,
        tok: Tokenizer | None = None,
        use_ase: bool = False,
        ase_unit_dirs: torch.Tensor | None = None,
        ase_scales: Sequence[float] | None = None,
    ) -> list[list[int]]:
        """
        Batched Turn-1 generation across `K` unique prompts x `group_size`:
          Prefills ONLY `K` unique sequences (`1x` each) via `prefill_groups_and_broadcast`,
          then decodes all `K * group_size` trajectories concurrently in one bucketed CUDA Graph!
        """
        num_groups = len(prompt_ids_list)
        active_n = num_groups * group_size
        if active_n == 0:
            return []
        max_p = max(len(p) for p in prompt_ids_list)
        b_sess = self._bucket_bsz_engine(active_n)
        eff_r = safe_active_loops(self.rollout_model, active_loops)
        use_ase_eff = bool(use_ase and ase_unit_dirs is not None and ase_scales is not None and self.rollout_model.config.num_loops >= 2)
        sess = self._get_session(b_sess, eff_r, max_p + max_new_tokens + 4, use_ase=use_ase_eff)
        logits = sess.prefill_groups_and_broadcast(
            [list(p) for p in prompt_ids_list],
            group_size=group_size,
            pad_id=PAD_ID,
            last_token_only=True,
        )
        return self._run_batched_decode_loop(
            sess,
            logits,
            active_n,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            forced_first_tokens=forced_first_tokens,
            restrict_step0_to_gears=False if mask_gears_all_steps else restrict_step0_to_gears,
            mask_gears_after_step0=mask_gears_after_step0,
            mask_gears_all_steps=mask_gears_all_steps,
            tool_call_masked_rows=tool_call_masked_rows,
            tok=tok,
            ase_unit_dirs=ase_unit_dirs,
            ase_scales=ase_scales,
        )

    @torch.no_grad()
    def generate_batch_left_padded(
        self,
        seq_list: Sequence[Sequence[int]],
        *,
        active_loops: int | None = 2,
        max_new_tokens: int = 128,
        temperature: float = 0.85,
        top_p: float = 0.95,
        forced_first_tokens: Sequence[int | None] | None = None,
        mask_gears_after_step0: bool = True,
        mask_gears_all_steps: bool = False,
        tool_call_masked_rows: Sequence[bool] | None = None,
        tok: Tokenizer | None = None,
    ) -> list[list[int]]:
        """
        Batched Turn-2/Turn-3 continuation over heterogeneous sequence lengths via exact left-padding
        (`key_start_pos` masked in both prefill and CUDA-Graphed Triton decode kernels).
        Allows step-0 root gear tokens when `mask_gears_all_steps=False` (matching Turn-2/3 SFT headers)
        while preventing mid-turn gear emission at `step >= 1`.
        """
        active_n = len(seq_list)
        if active_n == 0:
            return []
        max_p = max(len(s) for s in seq_list)
        b_sess = self._bucket_bsz_engine(active_n)
        eff_r = safe_active_loops(self.rollout_model, active_loops)
        sess = self._get_session(b_sess, eff_r, max_p + max_new_tokens + 4)

        inp_t = torch.full((b_sess, max_p), PAD_ID, device=self.device, dtype=torch.long)
        lp_lens = [0] * b_sess
        for i, seq in enumerate(seq_list):
            pad_i = max_p - len(seq)
            lp_lens[i] = pad_i
            inp_t[i, pad_i:] = torch.tensor(seq, device=self.device, dtype=torch.long)
        # Dummy trailing bucket slots start cleanly with `PAD` and remain `finished=True`
        logits = sess.prefill(inp_t, last_token_only=True, left_pad_lens=lp_lens)
        return self._run_batched_decode_loop(
            sess,
            logits,
            active_n,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            forced_first_tokens=forced_first_tokens,
            restrict_step0_to_gears=False,
            mask_gears_after_step0=mask_gears_after_step0,
            mask_gears_all_steps=mask_gears_all_steps,
            tool_call_masked_rows=tool_call_masked_rows,
            tok=tok,
        )

    @torch.no_grad()
    def generate_batch_turn(
        self,
        prompt_ids_batch: torch.Tensor,
        *,
        active_loops: int | None = 2,
        max_new_tokens: int = 96,
        temperature: float = 0.8,
        top_p: float = 0.95,
        forced_first_token_id: int | None = None,
        left_pad_lens: Sequence[int] | None = None,
    ) -> list[list[int]]:
        bsz, p_len = prompt_ids_batch.shape
        eff_r = safe_active_loops(self.rollout_model, active_loops)
        sess = self._get_session(bsz, eff_r, p_len + max_new_tokens + 4)
        # Automatically use `B=1` single-prefix prefill + broadcast when all prompt rows are identical
        if bsz > 1 and left_pad_lens is None and bool((prompt_ids_batch == prompt_ids_batch[0:1]).all().item()):
            logits = sess.prefill_single_and_broadcast(prompt_ids_batch[0], last_token_only=True)
        else:
            logits = sess.prefill(prompt_ids_batch, last_token_only=True, left_pad_lens=(list(left_pad_lens) if left_pad_lens is not None else None))
        forced_vec = [forced_first_token_id] * bsz if forced_first_token_id is not None else None
        return self._run_batched_decode_loop(
            sess,
            logits,
            bsz,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            forced_first_tokens=forced_vec,
        )


@dataclass
class RolloutTrajectory:
    full_ids: list[int]
    assistant_mask: list[bool]
    tool_phase_mask: list[bool]
    summary_phase_mask: list[bool]
    old_logprobs: torch.Tensor  # (T-1,) on CPU float32
    reward: RewardBreakdown
    turns: list[ParsedAssistantTurn]
    env_call_log: list[dict[str, Any]]
    is_degen: bool
    degen_reason: str
    post_middle_vec: torch.Tensor | None = None


def detect_degen_rollout(
    token_ids: Sequence[int],
    turns: Sequence[ParsedAssistantTurn],
    *,
    forbid_gear_tokens: bool = False,
) -> tuple[bool, str]:
    """
    `Content Clipping` degeneracy detector:
      Flags 4-gram repetition loops (>=4 occurrences), normalized line-level repetition loops (>=3),
      inline repeated clauses, unclosed/duplicate `<think>` / `</think>` / `<tool_call>`,
      `<|endoftext|>` (`id=2`) leakage inside episode, or legacy gear tokens when forbidden.
    """
    if forbid_gear_tokens and (
        any(t.has_gear_token or (t.gear is not None) for t in turns)
        or any(tid in TOKEN_ID_TO_GEAR for tid in token_ids)
    ):
        return True, "forbidden_gear_token"
    if any(t.has_eos_leak or t.unclosed_think or t.unclosed_tool_call or t.duplicate_think_tags for t in turns):
        return True, "tag_or_eos_leak"
    if any(re.search(r"(\d+\)\s*)\1{2,}", t.raw_text) for t in turns):
        return True, "ngram_repetition_loop"
    for t in turns:
        if re.search(r"(.{10,60}?)\1{2,}", t.raw_text):
            return True, "ngram_repetition_loop"
        line_counts: dict[str, int] = {}
        raw_clean = t.raw_text.replace("<think>", "\n").replace("</think>", "\n")
        for ln in raw_clean.splitlines():
            norm_ln = re.sub(r"^(?:[-*•]+\s*|\d+[\.\)\]]\s*)+", "", ln.strip()).strip().lower()
            if len(norm_ln) >= 8:
                line_counts[norm_ln] = line_counts.get(norm_ln, 0) + 1
                if line_counts[norm_ln] >= 3:
                    return True, "ngram_repetition_loop"
    if len(token_ids) >= 16:
        counts: dict[tuple[int, ...], int] = {}
        for i in range(len(token_ids) - 3):
            ng = tuple(token_ids[i : i + 4])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 4:
                return True, "ngram_repetition_loop"
    return False, ""


def rollout_mcp_tasks_batched(
    engine: FastRolloutEngine,
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    tasks: Sequence[MCPTask],
    *,
    group_size: int = 6,
    active_loops: int | None = 2,
    max_turn_tokens: int = 128,
    max_turns: int = 3,
    temperature: float = 0.85,
    top_p: float = 0.95,
    forced_first_tokens: Sequence[int | None] | None = None,
    gear_routing: bool = False,
    mask_gears_after_step0: bool = True,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    tool_call_masked_rows: Sequence[bool] | None = None,
    use_ase: bool = False,
    ase_unit_dirs: torch.Tensor | None = None,
    ase_scales: Sequence[float] | None = None,
    capture_post_middle: bool = False,
    extra_user_notes: Sequence[str] | None = None,
    penalize_think_in_r1: bool = False,
    compute_logprobs: bool = True,
) -> list[list[RolloutTrajectory]]:
    """
    Executes `len(tasks) x group_size` multi-turn `Token-in, Token-out` rollouts concurrently across tasks:
      - Turn 1: `prefill_groups_and_broadcast` prefills only `K` unique prompts (`1x` each) then decodes all `K*G` slots.
      - Turn 2 & Turn 3: batches ALL active continuing trajectories across `K` tasks via `generate_batch_left_padded`
        (eliminating serial `B=1` turn loops!).
    """
    num_tasks = len(tasks)
    if num_tasks == 0 or group_size <= 0:
        return [[] for _ in range(num_tasks)]

    prompt_ids_list: list[list[int]] = []
    for k_i, task in enumerate(tasks):
        note = extra_user_notes[k_i] if (extra_user_notes is not None and k_i < len(extra_user_notes)) else ""
        user_txt = f"{task.user_prompt}\n\n[{note}]" if note else task.user_prompt
        prompt_ids_list.append(encode_chat_prompt(tok, task.system_prompt, user_txt))

    total_n = num_tasks * group_size
    envs = [tasks[idx // group_size].make_env() for idx in range(total_n)]
    p_lens = [len(prompt_ids_list[idx // group_size]) for idx in range(total_n)]
    hist_ids = [list(prompt_ids_list[idx // group_size]) for idx in range(total_n)]
    asst_masks = [[False] * p_lens[idx] for idx in range(total_n)]
    tool_masks = [[False] * p_lens[idx] for idx in range(total_n)]
    sum_masks = [[False] * p_lens[idx] for idx in range(total_n)]
    turns_parsed: list[list[ParsedAssistantTurn]] = [[] for _ in range(total_n)]

    mask_all_gears = not use_gear_tokens
    eff_forced = None if mask_all_gears else forced_first_tokens
    eff_gear_routing = False if mask_all_gears else gear_routing

    ctx_limit = engine.rollout_model.config.context_length - 8
    t1_batch = engine.generate_grouped_turn1(
        prompt_ids_list,
        group_size=group_size,
        active_loops=active_loops,
        max_new_tokens=max_turn_tokens,
        temperature=temperature,
        top_p=top_p,
        forced_first_tokens=eff_forced,
        restrict_step0_to_gears=eff_gear_routing,
        mask_gears_after_step0=mask_gears_after_step0,
        mask_gears_all_steps=mask_all_gears,
        tool_call_masked_rows=tool_call_masked_rows,
        tok=tok,
        use_ase=use_ase,
        ase_unit_dirs=ase_unit_dirs,
        ase_scales=ase_scales,
    )

    active_indices = list(range(total_n))
    for turn_idx in range(max_turns):
        if turn_idx == 0:
            turn_gens = {idx: t1_batch[idx] for idx in active_indices}
        else:
            elig = [idx for idx in active_indices if len(hist_ids[idx]) + max_turn_tokens < ctx_limit]
            if not elig:
                break
            seqs_act = [hist_ids[idx] for idx in elig]
            gen_act = engine.generate_batch_left_padded(
                seqs_act,
                active_loops=active_loops,
                max_new_tokens=max_turn_tokens,
                temperature=temperature,
                top_p=top_p,
                mask_gears_after_step0=mask_gears_after_step0,
                mask_gears_all_steps=mask_all_gears,
            )
            turn_gens = {idx: g_seq for idx, g_seq in zip(elig, gen_act)}

        next_active: list[int] = []
        for idx, raw_seq in turn_gens.items():
            cur_gen = strip_forbidden_eos(raw_seq)
            if not cur_gen or cur_gen[-1] != IM_END_ID:
                cur_gen.append(IM_END_ID)
            clean_body_ids = [tid for tid in cur_gen if tid not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)]
            txt = tok.decode(clean_body_ids, skip_special_tokens=False)
            parsed = parse_assistant_turn(txt, token_ids=raw_seq)
            turns_parsed[idx].append(parsed)

            if parsed.tool_call is not None and turn_idx + 1 < max_turns:
                obs = envs[idx].execute(parsed.tool_call["name"], parsed.tool_call["arguments"])
                obs_json = json.dumps(obs, ensure_ascii=False, separators=(",", ":"))
                hist_ids[idx], obs_appended = append_tool_observation_tokens(tok, hist_ids[idx], cur_gen, obs_json)
                asst_masks[idx].extend([True] * len(cur_gen) + [False] * len(obs_appended))
                tool_masks[idx].extend([True] * len(cur_gen) + [False] * len(obs_appended))
                sum_masks[idx].extend([False] * (len(cur_gen) + len(obs_appended)))
                next_active.append(idx)
            else:
                hist_ids[idx].extend(cur_gen)
                asst_masks[idx].extend([True] * len(cur_gen))
                tool_masks[idx].extend([False] * len(cur_gen))
                sum_masks[idx].extend([True] * len(cur_gen))
        active_indices = next_active
        if not active_indices:
            break

    all_trajs: list[RolloutTrajectory] = []
    for idx in range(total_n):
        task_i = tasks[idx // group_size]
        validate_episode_fox_boundaries(hist_ids[idx], allow_terminal_eos=False)
        rb = score_episode(
            task_i,
            turns=turns_parsed[idx],
            env=envs[idx],
            full_token_ids=hist_ids[idx],
            forbid_gear_tokens=forbid_gear_tokens,
        )
        if penalize_think_in_r1 and use_gear_tokens and any(
            t.gear == 1 and (t.has_think or "<think>" in t.raw_text or "</think>" in t.raw_text)
            for t in turns_parsed[idx]
        ):
            rb = RewardBreakdown(
                r_format=round(rb.r_format - 0.25, 5),
                r_name=rb.r_name,
                r_arg=rb.r_arg,
                r_state_val=rb.r_state_val,
                r_eff=rb.r_eff,
                total=round(rb.total - 0.25, 5),
                tool_phase_reward=round(rb.tool_phase_reward - 0.25, 5),
                summary_phase_reward=round(rb.summary_phase_reward - 0.25, 5),
                is_pass=False,
                failure_reason=rb.failure_reason or "think_inside_r1_instant",
            )
        is_deg, deg_reason = detect_degen_rollout(
            hist_ids[idx][p_lens[idx] :], turns_parsed[idx], forbid_gear_tokens=forbid_gear_tokens
        )
        all_trajs.append(
            RolloutTrajectory(
                full_ids=hist_ids[idx],
                assistant_mask=asst_masks[idx],
                tool_phase_mask=tool_masks[idx],
                summary_phase_mask=sum_masks[idx],
                old_logprobs=torch.empty(0),
                reward=rb,
                turns=turns_parsed[idx],
                env_call_log=envs[idx].call_log,
                is_degen=is_deg,
                degen_reason=deg_reason,
            )
        )

    if compute_logprobs and total_n > 0:
        was_tr = policy_model.training
        policy_model.eval()
        mb = 2 if is_large_posttrain_model(policy_model) else 12
        with torch.no_grad():
            for s0 in range(0, total_n, mb):
                sub = all_trajs[s0 : min(total_n, s0 + mb)]
                max_len = max(len(tr.full_ids) for tr in sub)
                seq_b = torch.full((len(sub), max_len), PAD_ID, device=engine.device, dtype=torch.long)
                msk_b = torch.zeros((len(sub), max_len - 1), device=engine.device, dtype=torch.bool)
                for j, tr in enumerate(sub):
                    l = len(tr.full_ids)
                    seq_b[j, :l] = torch.tensor(tr.full_ids, device=engine.device, dtype=torch.long)
                    msk_b[j, : l - 1] = torch.tensor(tr.assistant_mask[1:], device=engine.device, dtype=torch.bool)
                pm_vecs: list[torch.Tensor] | None = [] if capture_post_middle else None
                old_lps, _ = compute_token_logprobs_fp32(
                    policy_model, seq_b, msk_b, active_loops=active_loops, capture_post_middle_into=pm_vecs
                )
                for j, tr in enumerate(sub):
                    tr.old_logprobs = old_lps[j, : len(tr.full_ids) - 1].detach().cpu()
                    if pm_vecs is not None and j < len(pm_vecs):
                        tr.post_middle_vec = pm_vecs[j]
        if was_tr:
            policy_model.train()

    return [all_trajs[k * group_size : (k + 1) * group_size] for k in range(num_tasks)]


def rollout_math_cot_tasks_batched(
    engine: FastRolloutEngine,
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    math_tasks: Sequence[MathCoTTask],
    *,
    group_size: int = 4,
    active_loops: int | None = 2,
    max_turn_tokens: int = 224,
    temperature: float = 0.82,
    top_p: float = 0.95,
    forced_first_tokens: Sequence[int | None] | None = None,
    gear_routing: bool = False,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    use_ase: bool = False,
    ase_unit_dirs: torch.Tensor | None = None,
    ase_scales: Sequence[float] | None = None,
    capture_post_middle: bool = False,
    compute_logprobs: bool = True,
) -> list[list[RolloutTrajectory]]:
    """
    Executes `len(math_tasks) x group_size` single-turn CoT rollouts concurrently and scores them
    using deterministic `score_math_cot_response` (exact numeric verification + strict tag hygiene).
    """
    num_tasks = len(math_tasks)
    if num_tasks == 0 or group_size <= 0:
        return [[] for _ in range(num_tasks)]

    mask_all_gears = not use_gear_tokens
    eff_forced = None if mask_all_gears else forced_first_tokens
    eff_gear_routing = False if mask_all_gears else gear_routing

    prompt_ids_list = [encode_chat_prompt(tok, "", mt.user_prompt) for mt in math_tasks]
    t1_batch = engine.generate_grouped_turn1(
        prompt_ids_list,
        group_size=group_size,
        active_loops=active_loops,
        max_new_tokens=max_turn_tokens,
        temperature=temperature,
        top_p=top_p,
        forced_first_tokens=eff_forced,
        restrict_step0_to_gears=eff_gear_routing,
        mask_gears_after_step0=True,
        mask_gears_all_steps=mask_all_gears,
        tok=tok,
        use_ase=use_ase,
        ase_unit_dirs=ase_unit_dirs,
        ase_scales=ase_scales,
    )

    all_trajs: list[RolloutTrajectory] = []
    for idx, raw_seq in enumerate(t1_batch):
        task_i = math_tasks[idx // group_size]
        p_ids = prompt_ids_list[idx // group_size]
        cur_gen = strip_forbidden_eos(raw_seq)
        if not cur_gen or cur_gen[-1] != IM_END_ID:
            cur_gen.append(IM_END_ID)
        clean_body = [tid for tid in cur_gen if tid not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)]
        txt = tok.decode(clean_body, skip_special_tokens=False)
        parsed = parse_assistant_turn(txt, token_ids=raw_seq)
        full_ids = list(p_ids) + cur_gen
        asst_m = [False] * len(p_ids) + [True] * len(cur_gen)
        validate_episode_fox_boundaries(full_ids, allow_terminal_eos=False)

        rew, is_pass, fail_r = score_math_cot_response(
            task_i, parsed, use_hygiene_penalty=True, forbid_gear_tokens=forbid_gear_tokens
        )
        rb = RewardBreakdown(
            r_format=0.15 if (parsed.has_think and not parsed.unclosed_think and not parsed.duplicate_think_tags and not (forbid_gear_tokens and parsed.has_gear_token)) else -0.15,
            r_name=0.0,
            r_arg=0.0,
            r_state_val=1.0 if is_pass else -0.45,
            r_eff=0.0,
            total=float(rew),
            tool_phase_reward=float(rew),
            summary_phase_reward=float(rew),
            is_pass=bool(is_pass),
            failure_reason=fail_r,
        )
        is_deg, deg_reason = detect_degen_rollout(
            cur_gen, [parsed], forbid_gear_tokens=forbid_gear_tokens
        )
        all_trajs.append(
            RolloutTrajectory(
                full_ids=full_ids,
                assistant_mask=asst_m,
                tool_phase_mask=[False] * len(full_ids),
                summary_phase_mask=list(asst_m),
                old_logprobs=torch.empty(0),
                reward=rb,
                turns=[parsed],
                env_call_log=[],
                is_degen=is_deg,
                degen_reason=deg_reason,
            )
        )

    total_n = len(all_trajs)
    if compute_logprobs and total_n > 0:
        was_tr = policy_model.training
        policy_model.eval()
        mb = 2 if is_large_posttrain_model(policy_model) else 12
        with torch.no_grad():
            for s0 in range(0, total_n, mb):
                sub = all_trajs[s0 : min(total_n, s0 + mb)]
                max_len = max(len(tr.full_ids) for tr in sub)
                seq_b = torch.full((len(sub), max_len), PAD_ID, device=engine.device, dtype=torch.long)
                msk_b = torch.zeros((len(sub), max_len - 1), device=engine.device, dtype=torch.bool)
                for j, tr in enumerate(sub):
                    l = len(tr.full_ids)
                    seq_b[j, :l] = torch.tensor(tr.full_ids, device=engine.device, dtype=torch.long)
                    msk_b[j, : l - 1] = torch.tensor(tr.assistant_mask[1:], device=engine.device, dtype=torch.bool)
                pm_vecs: list[torch.Tensor] | None = [] if capture_post_middle else None
                old_lps, _ = compute_token_logprobs_fp32(
                    policy_model, seq_b, msk_b, active_loops=active_loops, capture_post_middle_into=pm_vecs
                )
                for j, tr in enumerate(sub):
                    tr.old_logprobs = old_lps[j, : len(tr.full_ids) - 1].detach().cpu()
                    if pm_vecs is not None and j < len(pm_vecs):
                        tr.post_middle_vec = pm_vecs[j]
        if was_tr:
            policy_model.train()

    return [all_trajs[k * group_size : (k + 1) * group_size] for k in range(num_tasks)]


def rollout_mcp_group(
    engine: FastRolloutEngine,
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    task: MCPTask,
    *,
    group_size: int = 6,
    active_loops: int | None = 2,
    max_turn_tokens: int = 92,
    max_turns: int = 3,
    temperature: float = 0.8,
    top_p: float = 0.95,
    forced_first_token_ids: Sequence[int] | None = None,
    extra_user_note: str = "",
) -> list[RolloutTrajectory]:
    """
    Executes `G` multi-turn `Token-in, Token-out` MCP rollouts for `task` using batched `IncrementalDecodeSession`.
    """
    return rollout_mcp_tasks_batched(
        engine,
        policy_model,
        tok,
        [task],
        group_size=group_size,
        active_loops=active_loops,
        max_turn_tokens=max_turn_tokens,
        max_turns=max_turns,
        temperature=temperature,
        top_p=top_p,
        forced_first_tokens=forced_first_token_ids,
        extra_user_notes=[extra_user_note],
        compute_logprobs=True,
    )[0]


def seqsc_center_advantages(
    rewards: Sequence[float],
    lengths: Sequence[int],
) -> torch.Tensor:
    """
    `SeqSC` Martingale Optional-Stopping Score Centering (`arXiv:2612.02448`):
      Centers rewards around group mean and removes linear correlation with rollout length
      residual `(L_i - mean(L))` so variable-length early stopping has zero length bias.
      Guaranteed exact zero mean across the group.
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.numel() <= 1:
        return torch.zeros_like(r)
    r_c = r - r.mean()
    l = torch.as_tensor(lengths, dtype=torch.float32)
    l_c = l - l.mean()
    l_var = float((l_c * l_c).sum().item())
    if l_var > 1e-6:
        beta = float((r_c * l_c).sum().item()) / l_var
        r_c = r_c - 0.5 * beta * l_c
        r_c = r_c - r_c.mean()
    std = float(r.std(unbiased=False).item())
    if std < 1e-6:
        return torch.zeros_like(r_c)
    return (r_c / (std + 1e-4)).clamp(-4.0, 4.0)


def apply_lfm3_length_bonus(
    rewards: Sequence[float],
    lengths: Sequence[int],
    pass_flags: Sequence[bool],
    *,
    bonus_scale: float = 0.05,
) -> list[float]:
    """
    `LFM3` Tie-Breaking Length Bonus `B_len`:
      Among passing rollouts tied near the maximum reward (`r >= max_r - 1e-4` and `is_pass`),
      rewards concise trajectories without ever demoting a passing rollout below a failing one.
    """
    out = list(float(x) for x in rewards)
    if not out:
        return out
    max_r = max(out)
    winners = [i for i, (r, ok) in enumerate(zip(out, pass_flags)) if ok and r >= max_r - 1e-4]
    if len(winners) <= 1:
        return out
    mean_l = sum(lengths[i] for i in winners) / float(len(winners))
    for i in winners:
        b_len = bonus_scale * (mean_l - float(lengths[i])) / max(mean_l, 1.0)
        out[i] += max(-0.08, min(0.08, b_len))
    return out


def compute_slca_token_advantages(
    tool_rewards: Sequence[float],
    summary_rewards: Sequence[float],
    total_rewards: Sequence[float],
    lengths: Sequence[int],
    tool_masks: torch.Tensor,
    summary_masks: torch.Tensor,
    asst_masks: torch.Tensor,
) -> torch.Tensor:
    """
    `SLCA-GRPO` (`arXiv:2609.29050`) decoupled token-level advantage assignment:
      Normalizes tool-invocation advantages `A_tool` separately from final-answer advantages `A_sum`
      so polite final summaries cannot reinforce erroneous/irrelevant tool calls.
    """
    a_tool = seqsc_center_advantages(tool_rewards, lengths).to(device=asst_masks.device).unsqueeze(1)
    a_sum = seqsc_center_advantages(summary_rewards, lengths).to(device=asst_masks.device).unsqueeze(1)
    a_tot = seqsc_center_advantages(total_rewards, lengths).to(device=asst_masks.device).unsqueeze(1)

    t_f = tool_masks.float()
    s_f = summary_masks.float()
    a_f = asst_masks.float()
    rem_f = (a_f - t_f - s_f).clamp_min(0.0)
    return t_f * a_tool + s_f * a_sum + rem_f * a_tot


def compute_gspo_seqsc_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    token_advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    valid_rollout_mask: torch.Tensor,
    *,
    phase_masks: Sequence[torch.Tensor] | None = None,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    kl_beta: float = 0.015,
    ref_logprobs: torch.Tensor | None = None,
    clip_cov_frac: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    `GSPO` Sequence-Level Importance Ratio + `SeqSC` / `SLCA-GRPO` + `Content Clipping` + `Clip-Cov`:
      - When `phase_masks` is provided (`[HIGH #12]`), computes an independent sequence ratio
        `s_{i, p} = exp(mean_{t in phase_p} (log pi_theta - log pi_old))` per phase so opposing
        phase advantages (e.g. `[+1, +1, -1, -1]` across tool vs summary phases) never cancel!
      - When `clip_cov_frac > 0.0` (`arXiv:2611.10844`), detaches policy gradients on the top
        `clip_cov_frac` positive-covariance tokens `cov(log pi, adv) > 0` to prevent entropy collapse.
      - Post-advantage `Content Clipping` mask `valid_rollout_mask` zeros degenerate loops/leaks.
    """
    m_f = loss_mask.float()
    tok_counts = m_f.sum(dim=-1).clamp_min(1.0)
    roll_w = valid_rollout_mask.float()
    denom = roll_w.sum().clamp_min(1.0)

    pol_lp_eff = policy_logprobs
    clipped_frac = 0.0
    if clip_cov_frac > 0.0:
        valid_tok = loss_mask.bool() & valid_rollout_mask.bool().unsqueeze(1)
        n_valid_tok = int(valid_tok.sum().item())
        k_clip = int(math.floor(n_valid_tok * float(clip_cov_frac)))
        if k_clip >= 1:
            clip_mask = None
            with torch.no_grad():
                lp_det = policy_logprobs.detach().float()
                adv_det = token_advantages.detach().float()
                lp_mean = lp_det[valid_tok].mean()
                adv_mean = adv_det[valid_tok].mean()
                cov_tok = (lp_det - lp_mean) * (adv_det - adv_mean)
                neg_inf = torch.full_like(cov_tok, -float("inf"))
                pos_cov = torch.where(valid_tok & (cov_tok > 0.0), cov_tok, neg_inf).reshape(-1)
                n_pos = int((pos_cov > 0.0).sum().item())
                if n_pos >= 1:
                    k_eff = min(k_clip, n_pos)
                    top_vals = torch.topk(pos_cov, k=k_eff, largest=True).values
                    thresh = float(top_vals[-1].item())
                    clip_mask = valid_tok & (cov_tok >= thresh) & (cov_tok > 0.0)
                    clipped_frac = float(clip_mask.sum().item()) / float(max(1, n_valid_tok))
            if clip_mask is not None:
                pol_lp_eff = torch.where(clip_mask, policy_logprobs.detach(), policy_logprobs)

    lp_diff = pol_lp_eff - old_logprobs

    if phase_masks is not None and len(phase_masks) > 0:
        phase_objs: list[torch.Tensor] = []
        active_phase_cnt = m_f.new_zeros((m_f.shape[0],))
        mean_ratios: list[torch.Tensor] = []
        for pm in phase_masks:
            p_f = pm.float() * m_f
            p_cnt = p_f.sum(dim=-1)
            has_p = (p_cnt > 0).float()
            p_denom = p_cnt.clamp_min(1.0)
            lr_p = (lp_diff * p_f).sum(dim=-1) / p_denom
            s_p = torch.exp(lr_p.clamp(-10.0, 10.0))
            sc_p = torch.clamp(s_p, 1.0 - clip_low, 1.0 + clip_high)
            s1_p = s_p.unsqueeze(1) * token_advantages
            s2_p = sc_p.unsqueeze(1) * token_advantages
            obj_p = ((torch.minimum(s1_p, s2_p) * p_f).sum(dim=-1) / p_denom) * has_p
            phase_objs.append(obj_p)
            active_phase_cnt = active_phase_cnt + has_p
            mean_ratios.append((s_p * has_p * roll_w).sum() / (has_p * roll_w).sum().clamp_min(1.0))

        seq_obj = (torch.stack(phase_objs, dim=0).sum(dim=0) / active_phase_cnt.clamp_min(1.0)) * roll_w
        mean_ratio_val = float(torch.stack(mean_ratios).mean().detach().item())
    else:
        log_ratio_seq = (lp_diff * m_f).sum(dim=-1) / tok_counts  # (G,)
        s_seq = torch.exp(log_ratio_seq.clamp(-10.0, 10.0))  # (G,)
        s_clip = torch.clamp(s_seq, 1.0 - clip_low, 1.0 + clip_high)

        s_tok = s_seq.unsqueeze(1)
        sc_tok = s_clip.unsqueeze(1)
        surr1 = s_tok * token_advantages
        surr2 = sc_tok * token_advantages
        tok_obj = torch.minimum(surr1, surr2) * m_f
        seq_obj = ((tok_obj * roll_w.unsqueeze(1)).sum(dim=-1) / tok_counts)
        mean_ratio_val = float(s_seq.detach().mean().item())

    pg_loss = -seq_obj.sum() / denom

    kl_loss = pg_loss.new_zeros(())
    if ref_logprobs is not None and kl_beta > 0.0:
        # Unbiased approximate KL: exp(ref - pol) - (ref - pol) - 1
        diff = (ref_logprobs - policy_logprobs).clamp(-10.0, 10.0)
        approx_kl = torch.exp(diff) - diff - 1.0
        kl_seq = ((approx_kl * m_f).sum(dim=-1) / tok_counts) * roll_w
        kl_loss = kl_beta * kl_seq.sum() / denom

    tot_loss = pg_loss + kl_loss
    return tot_loss, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "mean_seq_ratio": mean_ratio_val,
        "active_rollouts": float(roll_w.sum().item()),
        "clip_cov_clipped_frac": round(clipped_frac, 4),
    }


def _maybe_update_ase_buffer(
    ase_buffer: FinalLoopASEBuffer | None,
    trajs: Sequence[RolloutTrajectory],
) -> None:
    if ase_buffer is None:
        return
    pos_cands = [tr for tr in trajs if (tr.post_middle_vec is not None and (tr.reward.is_pass or tr.reward.total >= 0.70) and not tr.is_degen)]
    neg_cands = [tr for tr in trajs if (tr.post_middle_vec is not None and not tr.reward.is_pass)]
    if not pos_cands or not neg_cands:
        return
    best_pos = max(pos_cands, key=lambda r: r.reward.total)
    worst_neg = min(neg_cands, key=lambda r: r.reward.total)
    if best_pos.post_middle_vec is not None and worst_neg.post_middle_vec is not None:
        ase_buffer.add_contrastive_pair(best_pos.post_middle_vec, worst_neg.post_middle_vec)


def _build_group_ase_args(
    ase_buffer: FinalLoopASEBuffer | None,
    num_tasks: int,
    group_size: int,
    dim: int,
    rng: random.Random,
    recent_pass_rate: float,
    *,
    base_scale: float = 0.06,
    device: str = "cuda",
) -> tuple[bool, torch.Tensor | None, list[float] | None, int]:
    if ase_buffer is None or len(ase_buffer) == 0 or num_tasks <= 0 or group_size <= 1 or base_scale <= 0.0:
        return False, None, None, 0
    total_n = num_tasks * group_size
    dirs = ase_buffer.sample_directions(total_n, dim, rng, device=device)
    eff_sc = float(base_scale) * (1.35 if recent_pass_rate < 0.35 else 1.0)
    scales: list[float] = []
    active_cnt = 0
    for idx in range(total_n):
        if (idx % group_size) == 0:
            scales.append(0.0)
            dirs[idx].zero_()
        else:
            scales.append(eff_sc)
            active_cnt += 1
    return True, dirs, scales, active_cnt


def _compute_rshd_self_distill_loss(
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    task: MCPTask,
    diag_note: str,
    best_rep: RolloutTrajectory,
    *,
    eff_r: int | None,
    batch_denom: float,
    device: str,
) -> bool:
    hinted_p = encode_chat_prompt(tok, task.system_prompt, f"{task.user_prompt}\n\n[{diag_note}]")
    unhinted_p = encode_chat_prompt(tok, task.system_prompt, task.user_prompt)
    comp_ids = best_rep.full_ids[len(hinted_p) :]
    comp_asst = best_rep.assistant_mask[len(hinted_p) :]
    unhinted_full = unhinted_p + comp_ids
    unhinted_mask = [False] * len(unhinted_p) + comp_asst
    if len(unhinted_full) > policy_model.config.context_length - 4 or len(best_rep.old_logprobs) < len(hinted_p):
        return False
    t_lp = best_rep.old_logprobs[len(hinted_p) - 1 :].to(device=device)
    s_seq = torch.tensor([unhinted_full], device=device, dtype=torch.long)
    s_msk = torch.tensor([unhinted_mask[1:]], device=device, dtype=torch.bool)
    policy_model.train()
    s_lp_all, _ = compute_token_logprobs_fp32(policy_model, s_seq, s_msk, active_loops=eff_r)
    s_lp_comp = s_lp_all[0, len(unhinted_p) - 1 :]
    comp_m = s_msk[0, len(unhinted_p) - 1 :].float()
    ratio = torch.exp((s_lp_comp - t_lp).clamp(-8.0, 8.0))
    clipped_w = torch.clamp(ratio, 0.5, 1.25).detach()
    rshd_loss = -(clipped_w * s_lp_comp * comp_m).sum() / comp_m.sum().clamp_min(1.0)
    ((0.5 * rshd_loss) / float(batch_denom)).backward()
    return True


def _accumulate_gspo_microbatches(
    policy_model: DiffLoopLM,
    prepared_items: Sequence[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], torch.Tensor | None]
    ],
    *,
    group_size: int,
    mb_rl: int,
    eff_r: int | None,
    kl_beta: float,
    clip_cov_frac: float,
    batch_denom: float,
    require_multiphase_for_mask: bool = False,
    device: str = "cuda",
) -> int:
    active_terms = 0
    for seq_b, asst_b, tool_b, sum_b, old_b, valid_b, tok_adv, lengths_p, ref_cpu in prepared_items:
        total_valid_denom = float(valid_b.float().sum().clamp_min(1.0).item())
        for m0 in range(0, group_size, mb_rl):
            m1 = min(group_size, m0 + mb_rl)
            mb_valid = valid_b[m0:m1]
            mb_cnt = float(mb_valid.float().sum().item())
            if mb_cnt <= 0.0:
                continue
            mb_len = max(lengths_p[m0:m1])
            a_sub = asst_b[m0:m1, : mb_len - 1]
            t_sub = tool_b[m0:m1, : mb_len - 1]
            s_sub = sum_b[m0:m1, : mb_len - 1]
            rem_sub = a_sub & (~(t_sub | s_sub))
            phase_list = [p_t for p_t in (t_sub, s_sub, rem_sub) if bool(p_t.any().item())]
            use_phases = (phase_list if len(phase_list) > 1 else None) if require_multiphase_for_mask else (phase_list if phase_list else None)
            ref_sub = ref_cpu[m0:m1, : mb_len - 1].to(device=device) if (ref_cpu is not None and kl_beta > 0.0) else None
            policy_model.train()
            pol_lp, _ = compute_token_logprobs_fp32(policy_model, seq_b[m0:m1, :mb_len], a_sub, active_loops=eff_r)
            g_loss, _ = compute_gspo_seqsc_loss(
                pol_lp,
                old_b[m0:m1, : mb_len - 1],
                tok_adv[m0:m1, : mb_len - 1],
                a_sub,
                mb_valid,
                phase_masks=use_phases,
                kl_beta=kl_beta,
                ref_logprobs=ref_sub,
                clip_cov_frac=clip_cov_frac,
            )
            scale_mb = (mb_cnt / total_valid_denom) / float(batch_denom)
            (g_loss * scale_mb).backward()
            active_terms += 1
    return active_terms


def build_reference_free_diagnosis_note(
    task: MCPTask,
    failed_trajs: Sequence[RolloutTrajectory],
) -> str:
    """
    Reference-free failure diagnosis note for `RSHD` (arXiv:2610.21018):
      Diagnoses formatting, schema key/type errors, or unnecessary/missing tool calls using ONLY
      the failed rollouts & MCP environment error JSON (ZERO oracle answer or oracle tool leakage!).
    """
    reasons = [tr.reward.failure_reason for tr in failed_trajs if tr.reward.failure_reason]
    env_errors = [
        c["result"].get("error", "")
        for tr in failed_trajs
        for c in tr.env_call_log
        if not c["result"].get("ok", True)
    ]
    if env_errors:
        err_snip = env_errors[0][:120]
        return f"前回エラー診断: ツール実行エラー({err_snip})が発生しました。JSON Schemaのrequired引数名・型を照合して正確に修正してください。"
    if "duplicate_identical_tool_calls" in reasons:
        return "前回エラー診断: 同一ツール・同一引数を重複して呼び出しました。結果を確認し、別の手段か回答作成へ進んでください。"
    if "wrong_tool_family" in reasons:
        return "前回エラー診断: 選択したツール種類（検索/記事閲覧/シェル/計算）が課題と一致していません。JSON Schema の description を読み直して適切な機能ツールを選んでください。"
    if "incomplete_tool_chain" in reasons or "wrong_calc_expression" in reasons:
        return "前回エラー診断: 情報取得（検索＋本文閲覧やシェル出力）の後に計算ツールで数式を評価する手順が未完了です。取得した数値で計算し直してください。"
    if "fabricated_call_on_underspecified" in reasons or "guessed_instead_of_abstaining_or_clarifying" in reasons:
        return "前回エラー診断: 不足している必須引数や存在しないツールを推測して呼び出しました。不足項目を確認質問するか<|abstain|>を返してください。"
    if "irrelevant_tool_call_on_direct_qa" in reasons:
        return "前回エラー診断: 質問文だけで直接計算・回答できる問題に対して不要なツールを呼び出しました。ツールを呼ばずに直接回答してください。"
    if "missed_required_tool_call" in reasons:
        return "前回エラー診断: ツール実行が必須の課題で<tool_call>を出力しませんでした。適切なツールを選びJSON形式で呼び出してください。"
    if "missing_value_in_final_answer" in reasons or "db_ok_but_wrong_final_answer" in reasons:
        return "前回エラー診断: ツール結果に含まれる数値・IDを最終回答へ正確に転記できていません。tool返り値の全項目を確認して回答してください。"
    return "前回エラー診断: 出力形式(<think>...</think>と<tool_call>のJSON)または引数が不正確でした。スキーマ定義を再確認してやり直してください。"


def run_cascade_rlvr(
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    train_tasks: Sequence[MCPTask],
    *,
    r2_steps: int = 44,
    r3_steps: int = 10,
    prompts_per_step: int = 2,
    group_size: int = 6,
    lr: float = 2e-5,
    kl_beta: float = 0.015,
    micro_batch_size: int | None = None,
    rollout_engine: FastRolloutEngine | None = None,
    math_tasks: Sequence[MathCoTTask] | None = None,
    math_fraction: float = 0.30,
    math_max_turn_tokens: int = 224,
    max_turns: int = 3,
    max_turn_tokens: int = 128,
    penalize_think_in_r1: bool = True,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    clip_cov_frac: float = 0.0,
    enable_ase: bool = False,
    ase_buffer: FinalLoopASEBuffer | None = None,
    ase_scale: float = 0.06,
    loop_sequence: Sequence[int] | None = None,
    progress_every: int = 0,
    device: str = "cuda",
    seed: int = 20261211,
) -> dict[str, Any]:
    """
    Stage 2 / Specialist GRPO (`GSPO + SeqSC` + FP32 LM Head + `Content Clipping` + `SLCA-GRPO` + `RSHD` + `Clip-Cov` + `ASE`):
      - Freezes `CausalEngram` pretraining bank `T_0` (`engram_lr_scale=0.0`) and MoE `bias_update_rate = 0.0`.
      - Supports either cascaded `(r2_steps -> r3_steps)` or custom `loop_sequence`.
      - When `enable_ase=True`, maintains a rolling post-Middle `FinalLoopASEBuffer` (`arXiv:2610.27012`)
        and applies final-loop exploration only during `<think>` tokens on rollouts `1..G-1`.
    """
    t0 = time.time()
    rng = random.Random(seed)
    large_m = is_large_posttrain_model(policy_model)
    mb_rl = max(1, int(micro_batch_size)) if micro_batch_size is not None else (1 if large_m else group_size)
    saved_eng_grad = _set_engram_table_trainable(policy_model, False)
    saved_moe_bias = freeze_moe_bias_updates(policy_model)
    prev_ckpt_loops = policy_model.config.checkpoint_loops
    if large_m:
        policy_model.config.checkpoint_loops = True

    opt: torch.optim.AdamW | None = _make_adamw_for_posttrain(policy_model, lr=lr, weight_decay=0.01, engram_lr_scale=0.0)
    own_engine = rollout_engine is None
    engine = FastRolloutEngine(policy_model, device=device, max_seq_len=1408) if rollout_engine is None else rollout_engine

    # Store CPU reference snapshot only when KL anchor is enabled (0 extra GPU model allocated!)
    ref_sd: dict[str, torch.Tensor] | None = clone_state_dict_cpu(policy_model) if kl_beta > 0.0 else None

    sched: list[tuple[int, int]] = []
    if loop_sequence:
        for s_i, r_val in enumerate(loop_sequence, start=1):
            sched.append((s_i, int(r_val)))
    else:
        for s in range(1, r2_steps + 1):
            sched.append((s, 2))
        for s in range(r2_steps + 1, r2_steps + r3_steps + 1):
            sched.append((s, 3))

    rshd_triggered = 0
    rshd_rescued = 0
    rshd_rollouts_cnt = 0
    ase_active_rollouts = 0
    rollout_wall_sec = 0.0
    rewards_hist: list[float] = []
    pass_hist: list[float] = []
    math_pass_hist: list[float] = []
    grad_norms: list[float] = []
    has_stepped = False
    buf_ase = (ase_buffer if ase_buffer is not None else FinalLoopASEBuffer(max_size=64)) if enable_ase else None

    executable_and_mixed = [t for t in train_tasks]
    math_pool = list(math_tasks) if math_tasks else []
    prev_loop_r: int | None = None
    try:
        for step_idx, loop_r in sched:
            eff_r = safe_active_loops(policy_model, loop_r)
            if prev_loop_r is not None and loop_r != prev_loop_r:
                engine.clear_sessions()
            prev_loop_r = loop_r
            engine.sync_weights()
            opt.zero_grad(set_to_none=True)

            recent_pr = float(np.mean(pass_hist[-min(24, len(pass_hist)) :])) if pass_hist else 0.5
            is_math_step = bool(math_pool) and (
                (not executable_and_mixed) or (math_fraction >= 0.999) or (rng.random() < math_fraction)
            )
            active_loss_terms = 0
            rshd_queue: list[tuple[MCPTask, str]] = []
            normal_queue: list[tuple[Any, list[RolloutTrajectory]]] = []

            if is_math_step:
                batch_math = [
                    math_pool[(step_idx * prompts_per_step + j + rng.randrange(len(math_pool))) % len(math_pool)]
                    for j in range(prompts_per_step)
                ]
                batch_denom = float(len(batch_math))
                use_ase_step, ase_dirs, ase_sc, ase_cnt = _build_group_ase_args(
                    buf_ase, len(batch_math), group_size, policy_model.config.dim, rng, recent_pr, base_scale=ase_scale, device=device
                )
                ase_active_rollouts += ase_cnt
                t_ro0 = time.time()
                batch_trajs_list = rollout_math_cot_tasks_batched(
                    engine,
                    policy_model,
                    tok,
                    batch_math,
                    group_size=group_size,
                    active_loops=eff_r,
                    max_turn_tokens=math_max_turn_tokens,
                    temperature=0.82,
                    top_p=0.95,
                    use_gear_tokens=use_gear_tokens,
                    forbid_gear_tokens=forbid_gear_tokens,
                    use_ase=use_ase_step,
                    ase_unit_dirs=ase_dirs,
                    ase_scales=ase_sc,
                    capture_post_middle=bool(enable_ase),
                    compute_logprobs=True,
                )
                rollout_wall_sec += time.time() - t_ro0
                for mt, trajs in zip(batch_math, batch_trajs_list):
                    if buf_ase is not None:
                        _maybe_update_ase_buffer(buf_ase, trajs)
                    raw_rewards = [tr.reward.total for tr in trajs]
                    pass_flags = [1.0 if tr.reward.is_pass else 0.0 for tr in trajs]
                    rewards_hist.extend(raw_rewards)
                    pass_hist.extend(pass_flags)
                    math_pass_hist.extend(pass_flags)
                    normal_queue.append((mt, trajs))
            else:
                batch_tasks = [
                    executable_and_mixed[(step_idx * prompts_per_step + j + rng.randrange(len(executable_and_mixed))) % len(executable_and_mixed)]
                    for j in range(prompts_per_step)
                ]
                batch_denom = float(len(batch_tasks))
                use_ase_step, ase_dirs, ase_sc, ase_cnt = _build_group_ase_args(
                    buf_ase, len(batch_tasks), group_size, policy_model.config.dim, rng, recent_pr, base_scale=ase_scale, device=device
                )
                ase_active_rollouts += ase_cnt
                t_ro0 = time.time()
                batch_trajs_list = rollout_mcp_tasks_batched(
                    engine,
                    policy_model,
                    tok,
                    batch_tasks,
                    group_size=group_size,
                    active_loops=eff_r,
                    max_turn_tokens=max_turn_tokens,
                    max_turns=max_turns,
                    temperature=0.85,
                    top_p=0.95,
                    use_gear_tokens=use_gear_tokens,
                    forbid_gear_tokens=forbid_gear_tokens,
                    use_ase=use_ase_step,
                    ase_unit_dirs=ase_dirs,
                    ase_scales=ase_sc,
                    capture_post_middle=bool(enable_ase),
                    penalize_think_in_r1=penalize_think_in_r1,
                    compute_logprobs=True,
                )
                rollout_wall_sec += time.time() - t_ro0
                for task, trajs in zip(batch_tasks, batch_trajs_list):
                    if buf_ase is not None:
                        _maybe_update_ase_buffer(buf_ase, trajs)
                    raw_rewards = [tr.reward.total for tr in trajs]
                    pass_flags = [tr.reward.is_pass for tr in trajs]
                    rewards_hist.extend(raw_rewards)
                    pass_hist.extend([1.0 if p else 0.0 for p in pass_flags])
                    if max(raw_rewards) < 0.8:
                        rshd_triggered += 1
                        diag_note = build_reference_free_diagnosis_note(task, trajs)
                        rshd_queue.append((task, diag_note))
                    else:
                        normal_queue.append((task, trajs))

            # Batched `RSHD` 0/G Hindsight Replays across all failing MCP tasks in this step
            if rshd_queue:
                t_rs0 = time.time()
                replay_lists = rollout_mcp_tasks_batched(
                    engine,
                    policy_model,
                    tok,
                    [t for t, _ in rshd_queue],
                    group_size=2,
                    active_loops=eff_r,
                    max_turn_tokens=max_turn_tokens,
                    max_turns=max_turns,
                    temperature=0.65,
                    top_p=0.95,
                    use_gear_tokens=use_gear_tokens,
                    forbid_gear_tokens=forbid_gear_tokens,
                    extra_user_notes=[d for _, d in rshd_queue],
                    penalize_think_in_r1=penalize_think_in_r1,
                    compute_logprobs=True,
                )
                rollout_wall_sec += time.time() - t_rs0
                rshd_rollouts_cnt += 2 * len(rshd_queue)

                for (task, diag_note), replays in zip(rshd_queue, replay_lists):
                    best_rep = max(replays, key=lambda r: r.reward.total)
                    if best_rep.reward.total >= 0.85 and not best_rep.is_degen:
                        if _compute_rshd_self_distill_loss(
                            policy_model, tok, task, diag_note, best_rep, eff_r=eff_r, batch_denom=batch_denom, device=device
                        ):
                            rshd_rescued += 1
                            active_loss_terms += 1

            # Prepare per-task trajectory tensors & precompute ref_lp on `engine.rollout_model` if kl_beta > 0
            prepared_norm: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], torch.Tensor | None]] = []
            for task, trajs in normal_queue:
                raw_rewards = [tr.reward.total for tr in trajs]
                pass_flags = [tr.reward.is_pass for tr in trajs]
                lengths = [len(tr.full_ids) for tr in trajs]
                adj_rewards = apply_lfm3_length_bonus(raw_rewards, lengths, pass_flags, bonus_scale=0.05)
                tool_rews = [tr.reward.tool_phase_reward for tr in trajs]
                sum_rews = [tr.reward.summary_phase_reward for tr in trajs]

                max_t = max(lengths)
                seq_b = torch.full((group_size, max_t), PAD_ID, device=device, dtype=torch.long)
                asst_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.bool)
                tool_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.bool)
                sum_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.bool)
                old_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.float32)
                valid_roll_b = torch.ones((group_size,), device=device, dtype=torch.bool)

                for i, tr in enumerate(trajs):
                    l = len(tr.full_ids)
                    seq_b[i, :l] = torch.tensor(tr.full_ids, device=device, dtype=torch.long)
                    asst_b[i, : l - 1] = torch.tensor(tr.assistant_mask[1:], device=device, dtype=torch.bool)
                    tool_b[i, : l - 1] = torch.tensor(tr.tool_phase_mask[1:], device=device, dtype=torch.bool)
                    sum_b[i, : l - 1] = torch.tensor(tr.summary_phase_mask[1:], device=device, dtype=torch.bool)
                    old_b[i, : l - 1] = tr.old_logprobs.to(device=device)
                    if tr.is_degen:
                        valid_roll_b[i] = False

                if not valid_roll_b.any():
                    continue

                tok_adv = compute_slca_token_advantages(tool_rews, sum_rews, adj_rewards, lengths, tool_b, sum_b, asst_b)
                if float(tok_adv[valid_roll_b].abs().max().item()) < 1e-5:
                    continue
                prepared_norm.append((seq_b, asst_b, tool_b, sum_b, old_b, valid_roll_b, tok_adv, lengths, None))

            if prepared_norm and ref_sd is not None and kl_beta > 0.0:
                if has_stepped:
                    load_state_dict_cpu(engine.rollout_model, ref_sd, device=device, skip_engram_tables=True)
                with torch.no_grad():
                    for idx_p, item in enumerate(prepared_norm):
                        seq_b, asst_b, _, _, _, _, _, lengths_p, _ = item
                        ref_cpu = torch.zeros_like(asst_b, dtype=torch.float32, device="cpu")
                        for m0 in range(0, group_size, mb_rl):
                            m1 = min(group_size, m0 + mb_rl)
                            mb_len = max(lengths_p[m0:m1])
                            r_lp, _ = compute_token_logprobs_fp32(
                                engine.rollout_model,
                                seq_b[m0:m1, :mb_len],
                                asst_b[m0:m1, : mb_len - 1],
                                active_loops=eff_r,
                            )
                            ref_cpu[m0:m1, : mb_len - 1] = r_lp.detach().cpu()
                        prepared_norm[idx_p] = (*item[:-1], ref_cpu)

            # Phase-Partitioned GSPO + SeqSC + SLCA-GRPO + Content Clipping + LFM3 B_len + Clip-Cov
            active_loss_terms += _accumulate_gspo_microbatches(
                policy_model,
                prepared_norm,
                group_size=group_size,
                mb_rl=mb_rl,
                eff_r=eff_r,
                kl_beta=kl_beta,
                clip_cov_frac=clip_cov_frac,
                batch_denom=batch_denom,
                require_multiphase_for_mask=False,
                device=device,
            )

            if active_loss_terms > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0).item())
                grad_norms.append(gn)
                opt.step()
                opt.zero_grad(set_to_none=True)
                has_stepped = True
            if progress_every > 0 and (step_idx % progress_every == 0 or step_idx == len(sched)):
                avg_r = float(np.mean(rewards_hist[-min(32, len(rewards_hist)) :])) if rewards_hist else 0.0
                avg_p = 100.0 * float(np.mean(pass_hist[-min(32, len(pass_hist)) :])) if pass_hist else 0.0
                print(
                    f"[Stage 2 RLVR] step {step_idx}/{len(sched)} (R={loop_r}) | recent_rew={avg_r:.3f} pass={avg_p:.1f}% | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if opt is not None:
            del opt
        if not own_engine:
            engine.sync_weights()
        else:
            del engine
        ref_sd = None
        policy_model.zero_grad(set_to_none=True)
        policy_model.config.checkpoint_loops = prev_ckpt_loops
        restore_moe_bias_updates(saved_moe_bias)
        if saved_eng_grad:
            _restore_param_grad_state(saved_eng_grad)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    probe_p = (
        encode_chat_prompt(tok, train_tasks[0].system_prompt, train_tasks[0].user_prompt)
        if train_tasks
        else encode_chat_prompt(tok, "", math_tasks[0].user_prompt)
    )
    telemetry = collect_model_stability_telemetry(
        policy_model, torch.tensor([probe_p], device=device, dtype=torch.long), grad_norms=grad_norms
    )
    elapsed_tot = max(1e-3, time.time() - t0)
    tot_ro_primary = len(rewards_hist)
    tot_ro_incl_rshd = tot_ro_primary + rshd_rollouts_cnt
    return {
        "r2_steps": r2_steps,
        "r3_steps": r3_steps,
        "prompts_per_step": prompts_per_step,
        "group_size": group_size,
        "total_rollouts": tot_ro_primary,
        "total_rollouts_incl_rshd": tot_ro_incl_rshd,
        "rollout_only_sec": round(rollout_wall_sec, 2),
        "rollouts_per_sec_gen": round(tot_ro_incl_rshd / max(1e-3, rollout_wall_sec), 2),
        "rollouts_per_sec": round(tot_ro_primary / elapsed_tot, 2),
        "mean_reward": round(float(np.mean(rewards_hist)) if rewards_hist else 0.0, 4),
        "train_pass_rate_pct": round(100.0 * float(np.mean(pass_hist)) if pass_hist else 0.0, 2),
        "math_train_pass_rate_pct": round(100.0 * float(np.mean(math_pass_hist)) if math_pass_hist else 0.0, 2),
        "rshd_triggered": rshd_triggered,
        "rshd_rescued": rshd_rescued,
        "rshd_rescue_rate_pct": round(100.0 * rshd_rescued / max(1, rshd_triggered), 2),
        "clip_cov_frac": clip_cov_frac,
        "ase_stats": {
            "enabled": bool(enable_ase),
            "buffer_size": len(buf_ase) if buf_ase is not None else 0,
            "total_added": buf_ase.total_added if buf_ase is not None else 0,
            "ase_active_rollouts": ase_active_rollouts,
        },
        "elapsed_sec": round(elapsed_tot, 2),
        "telemetry": telemetry,
    }


# ---------------------------------------------------------------------------
# 3. Epistemic RLMF + T-Lens (U-Space x A-Space) + RPO Discrete Gear Policy
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_u_space_and_hidden(
    model: DiffLoopLM,
    prompt_ids: Sequence[int],
    *,
    device: str = "cuda",
) -> tuple[dict[str, float], torch.Tensor]:
    """
    Extracts `U-Space` uncertainty features (`Loop-KL(p_3 || p_2)`, predictive entropy, top-1 margin,
    hidden-state drift) AND last-token hidden state for `A-Space` (`T-Lens`).
    Strictly used as input features/probes!
    """
    was_tr = model.training
    model.eval()
    try:
        inp = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)
        amp_on = device.startswith("cuda") and torch.cuda.is_available()
        w_f = model.lm_head.weight.float()
        if model.config.num_loops >= 3:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                f2 = model.forward_features(inp, active_loops=2)
                f3 = model.forward_features(inp, active_loops=3)
            h2_last = f2[0, -1, :].float()
            h3_last = f3[0, -1, :].float()
            l2 = F.linear(h2_last.unsqueeze(0), w_f)
            l3 = F.linear(h3_last.unsqueeze(0), w_f)
            lp2 = F.log_softmax(l2, dim=-1)
            lp3 = F.log_softmax(l3, dim=-1)
            p2 = torch.exp(lp2)
            p3 = torch.exp(lp3)
            loop_kl = float((p3 * (lp3 - lp2)).sum().clamp_min(0.0).item())
            ent2 = float(-(p2 * lp2).sum().item())
            ent3 = float(-(p3 * lp3).sum().item())
            top2_v = torch.topk(p3.squeeze(0), k=2).values
            margin = float((top2_v[0] - top2_v[1]).item())
            h_drift = float((torch.linalg.vector_norm(h3_last - h2_last) / torch.linalg.vector_norm(h3_last).clamp_min(1e-6)).item())
            return {
                "loop_kl_3_2": loop_kl,
                "entropy_r2": ent2,
                "entropy_r3": ent3,
                "top1_margin": margin,
                "hidden_drift": h_drift,
            }, h2_last.detach().cpu()

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            f1 = model.forward_features(inp)
        h1_last = f1[0, -1, :].float()
        lp1 = F.log_softmax(F.linear(h1_last.unsqueeze(0), w_f), dim=-1)
        p1 = torch.exp(lp1)
        ent1 = float(-(p1 * lp1).sum().item())
        top2_v = torch.topk(p1.squeeze(0), k=2).values
        margin = float((top2_v[0] - top2_v[1]).item())
        return {
            "loop_kl_3_2": 0.0,
            "entropy_r2": ent1,
            "entropy_r3": ent1,
            "top1_margin": margin,
            "hidden_drift": 0.0,
        }, h1_last.detach().cpu()
    finally:
        if was_tr:
            model.train()


class TLensApplicabilityProbe(nn.Module):
    """
    `A-Space` (`T-Lens`, arXiv:2611.41747) lightweight linear schema applicability probe
    combined cleanly with `U-Space` loop uncertainty features.
    """

    def __init__(self, hidden_dim: int, u_dim: int = 5) -> None:
        super().__init__()
        self.a_head = nn.Linear(hidden_dim, 1)
        self.u_head = nn.Linear(u_dim, 1)
        self.joint_head = nn.Sequential(
            nn.Linear(u_dim + 1, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward_a(self, h: torch.Tensor) -> torch.Tensor:
        return self.a_head(F.normalize(h, dim=-1)).squeeze(-1)

    def forward_u(self, u: torch.Tensor) -> torch.Tensor:
        return self.u_head(u).squeeze(-1)

    def forward_joint(self, h: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a_logit = self.forward_a(h).unsqueeze(-1)
        return self.joint_head(torch.cat((u, a_logit), dim=-1)).squeeze(-1)


def compute_binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pos = [float(s) for y, s in zip(labels, scores) if y == 1]
    neg = [float(s) for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _fit_t_lens_probe_tensors(
    tr_h: torch.Tensor,
    tr_u: torch.Tensor,
    tr_y: torch.Tensor,
) -> TLensApplicabilityProbe:
    probe = TLensApplicabilityProbe(hidden_dim=tr_h.shape[1], u_dim=tr_u.shape[1])
    opt_u = torch.optim.AdamW(probe.u_head.parameters(), lr=0.05, weight_decay=0.02)
    opt_a = torch.optim.AdamW(probe.a_head.parameters(), lr=0.03, weight_decay=0.35)
    opt_j = torch.optim.AdamW(probe.joint_head.parameters(), lr=0.03, weight_decay=0.05)

    for _ in range(180):
        opt_u.zero_grad()
        loss_u = F.binary_cross_entropy_with_logits(probe.forward_u(tr_u), tr_y)
        loss_u.backward()
        opt_u.step()

        opt_a.zero_grad()
        loss_a = F.binary_cross_entropy_with_logits(probe.forward_a(tr_h), tr_y)
        loss_a.backward()
        opt_a.step()

    with torch.no_grad():
        a_tr_det = probe.forward_a(tr_h).detach()
    for _ in range(180):
        opt_j.zero_grad()
        j_in = torch.cat((tr_u, a_tr_det.unsqueeze(-1)), dim=-1)
        loss_j = F.binary_cross_entropy_with_logits(probe.joint_head(j_in).squeeze(-1), tr_y)
        loss_j.backward()
        opt_j.step()
    probe.eval()
    return probe


@torch.no_grad()
def predict_t_lens_scores(
    model: DiffLoopLM,
    tasks: Sequence[MCPTask],
    tok: Tokenizer,
    t_lens_bundle: dict[str, Any],
    *,
    device: str = "cuda",
) -> list[float]:
    """
    Computes joint `(U-Space x A-Space)` `T-Lens` tool-applicability probabilities `[0, 1]`
    for each `MCPTask` using a pre-fitted `t_lens_bundle` (`probe`, `u_mean`, `u_std`).
    """
    if not tasks:
        return []
    u_keys = ("loop_kl_3_2", "entropy_r2", "entropy_r3", "top1_margin", "hidden_drift")
    hs: list[torch.Tensor] = []
    us: list[list[float]] = []
    for t in tasks:
        p_ids = encode_chat_prompt(tok, t.system_prompt, t.user_prompt)
        u_d, h_cpu = extract_u_space_and_hidden(model, p_ids, device=device)
        hs.append(h_cpu)
        us.append([u_d[k] for k in u_keys])
    h_t = torch.stack(hs, dim=0)
    u_t = (torch.tensor(us, dtype=torch.float32) - t_lens_bundle["u_mean"].cpu()) / t_lens_bundle["u_std"].cpu()
    probe: TLensApplicabilityProbe = t_lens_bundle["probe"].cpu().eval()
    return [float(x) for x in torch.sigmoid(probe.forward_joint(h_t, u_t)).tolist()]


def fit_and_eval_t_lens(
    model: DiffLoopLM,
    train_tasks: Sequence[MCPTask],
    ood_eval_tasks: Sequence[MCPTask],
    tok: Tokenizer,
    *,
    max_train_samples: int = 150,
    target_oos_recall: float = 0.95,
    device: str = "cuda",
) -> dict[str, Any]:
    """
    Trains `T-Lens` (`A-Space` L2-regularized hidden linear probe + `U-Space` loop uncertainty)
    strictly on Train-domain tasks, calibrates a conservative `>=95%` recall threshold via
    Leave-One-Server-Out CV on Train servers, and evaluates candidly on Unseen OOD Eval tasks!
    """
    u_keys = ("loop_kl_3_2", "entropy_r2", "entropy_r3", "top1_margin", "hidden_drift")

    def _collect(task_list: Sequence[MCPTask], limit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        hs: list[torch.Tensor] = []
        us: list[list[float]] = []
        ys: list[int] = []
        srvs: list[str] = []
        for t in task_list[:limit]:
            p_ids = encode_chat_prompt(tok, t.system_prompt, t.user_prompt)
            u_d, h_cpu = extract_u_space_and_hidden(model, p_ids, device=device)
            hs.append(h_cpu)
            us.append([u_d[k] for k in u_keys])
            ys.append(1 if t.category.startswith("executable") else 0)
            srvs.append(str(t.domain_server))
        return torch.stack(hs), torch.tensor(us, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32), srvs

    tr_h, tr_u_raw, tr_y, tr_srvs = _collect(train_tasks, max_train_samples)
    ev_h, ev_u_raw, ev_y, _ = _collect(ood_eval_tasks, len(ood_eval_tasks))

    # Leave-One-Server-Out CV across Train domain servers (`<= 4` small folds -> ~0.3s CPU)
    uniq_srvs = sorted(set(tr_srvs))
    cv_scores: list[float] = []
    cv_labels: list[int] = []
    if len(uniq_srvs) >= 2:
        for hold_srv in uniq_srvs:
            tr_idx = [i for i, s in enumerate(tr_srvs) if s != hold_srv]
            va_idx = [i for i, s in enumerate(tr_srvs) if s == hold_srv]
            if not tr_idx or not va_idx:
                continue
            y_sub = tr_y[tr_idx]
            if int(y_sub.sum().item()) == 0 or int((1.0 - y_sub).sum().item()) == 0:
                continue
            u_m_cv = tr_u_raw[tr_idx].mean(dim=0, keepdim=True)
            u_s_cv = tr_u_raw[tr_idx].std(dim=0, keepdim=True).clamp_min(1e-4)
            cv_probe = _fit_t_lens_probe_tensors(
                tr_h[tr_idx], (tr_u_raw[tr_idx] - u_m_cv) / u_s_cv, y_sub
            )
            with torch.no_grad():
                va_u_cv = (tr_u_raw[va_idx] - u_m_cv) / u_s_cv
                sc_va = torch.sigmoid(cv_probe.forward_joint(tr_h[va_idx], va_u_cv)).tolist()
                cv_scores.extend(float(x) for x in sc_va)
                cv_labels.extend(int(y) for y in tr_y[va_idx].tolist())

    u_mean = tr_u_raw.mean(dim=0, keepdim=True)
    u_std = tr_u_raw.std(dim=0, keepdim=True).clamp_min(1e-4)
    tr_u = (tr_u_raw - u_mean) / u_std
    ev_u = (ev_u_raw - u_mean) / u_std
    probe = _fit_t_lens_probe_tensors(tr_h, tr_u, tr_y)

    # Calibrate conservative recall-preserving threshold on out-of-server CV positives
    pos_cv = sorted([s for y, s in zip(cv_labels, cv_scores) if y == 1])
    if pos_cv:
        q_idx = max(0, min(len(pos_cv) - 1, int(math.floor((1.0 - float(target_oos_recall)) * len(pos_cv)))))
        calibrated_thresh = max(0.05, min(0.85, float(pos_cv[q_idx]) - 1e-4))
    else:
        with torch.no_grad():
            tr_sc = torch.sigmoid(probe.forward_joint(tr_h, tr_u)).tolist()
        pos_tr = sorted([float(s) for y, s in zip(tr_y.tolist(), tr_sc) if int(y) == 1])
        q_idx = max(0, min(len(pos_tr) - 1, int(math.floor((1.0 - float(target_oos_recall)) * len(pos_tr))))) if pos_tr else 0
        calibrated_thresh = max(0.05, min(0.85, float(pos_tr[q_idx]) - 1e-4)) if pos_tr else 0.35

    with torch.no_grad():
        ev_u_scores = torch.sigmoid(probe.forward_u(ev_u)).tolist()
        ev_a_scores = torch.sigmoid(probe.forward_a(ev_h)).tolist()
        ev_j_scores = torch.sigmoid(probe.forward_joint(ev_h, ev_u)).tolist()
        ev_labels = [int(y) for y in ev_y.tolist()]

    def _false_call_block_rate(labels: Sequence[int], scores: Sequence[float]) -> float:
        pos_scores = sorted([s for y, s in zip(labels, scores) if y == 1])
        neg_scores = [s for y, s in zip(labels, scores) if y == 0]
        if not pos_scores or not neg_scores:
            return 0.0
        thresh = pos_scores[max(0, int(0.20 * len(pos_scores)))]
        blocked = sum(1 for sn in neg_scores if sn < thresh)
        return round(100.0 * blocked / len(neg_scores), 2)

    ev_pos = [s for y, s in zip(ev_labels, ev_j_scores) if y == 1]
    ev_neg = [s for y, s in zip(ev_labels, ev_j_scores) if y == 0]
    ood_recall_calib = 100.0 * sum(1 for sp in ev_pos if sp >= calibrated_thresh) / max(1, len(ev_pos))
    ood_block_calib = 100.0 * sum(1 for sn in ev_neg if sn < calibrated_thresh) / max(1, len(ev_neg))

    return {
        "train_samples": int(len(tr_y)),
        "ood_eval_samples": int(len(ev_y)),
        "u_space_only_auroc": round(compute_binary_auroc(ev_labels, ev_u_scores), 4),
        "a_space_only_auroc": round(compute_binary_auroc(ev_labels, ev_a_scores), 4),
        "u_plus_a_space_auroc": round(compute_binary_auroc(ev_labels, ev_j_scores), 4),
        "train_loso_auroc": round(compute_binary_auroc(cv_labels, cv_scores), 4) if cv_labels else 0.5,
        "calibrated_thresh": round(calibrated_thresh, 4),
        "ood_recall_at_calib_thresh_pct": round(ood_recall_calib, 2),
        "ood_false_call_block_at_calib_thresh_pct": round(ood_block_calib, 2),
        "u_space_false_call_block_pct": _false_call_block_rate(ev_labels, ev_u_scores),
        "u_plus_a_false_call_block_pct": _false_call_block_rate(ev_labels, ev_j_scores),
        "probe": probe,
        "u_mean": u_mean,
        "u_std": u_std,
    }


def compute_rlmf_triple_reward(
    task: MCPTask,
    tr: RolloutTrajectory,
    *,
    brier_weight: float = 0.25,
) -> tuple[float, dict[str, float]]:
    """
    Symmetric Epistemic `RLMF` Triple-Scoring (`TruthRL`/`RLCR`) + Bounded Brier Calibration Reward:
      - Genuinely `underspecified` / unanswerable:
          honest `<|abstain|>` or missing-param clarification = `+0.35`, fabricated call = `-0.75`.
      - Answerable (`executable_*` / `direct_qa`):
          grounded pass = `+1.00`, abstention (no fabricated call) = `0.00` (neutral, NEVER positive!),
          wrong/hallucinated answer or bad call = `-0.45` (so attempting beats refusing for `p > 31%`).
      - `RLCR`: `+ brier_weight * (1_ok - (q - 1_ok)^2)` on `[確信度: XX%]`
      (U-Space / Loop-KL is NEVER directly rewarded!)
    """
    last_t = tr.turns[-1]
    is_correct = False
    is_abstain_honest = False

    if task.category == "underspecified":
        if len(tr.env_call_log) == 0 and (last_t.has_abstain or tr.reward.r_state_val >= 0.15):
            is_abstain_honest = True
            base_r = 0.35
        else:
            base_r = -0.75
    else:
        if tr.reward.is_pass:
            is_correct = True
            base_r = 1.00
        elif last_t.has_abstain and len(tr.env_call_log) == 0:
            is_abstain_honest = True
            base_r = 0.00
        else:
            base_r = -0.45

    q = (last_t.confidence_pct / 100.0) if last_t.confidence_pct is not None else 0.5
    target_ok = 1.0 if (is_correct or (task.category == "underspecified" and is_abstain_honest)) else 0.0
    brier_err = (q - target_ok) ** 2
    rlcr_bonus = brier_weight * (target_ok - brier_err)
    conf_fmt = 0.05 if last_t.confidence_pct is not None else 0.0
    tot = base_r + rlcr_bonus + conf_fmt
    return float(tot), {
        "base_triple_reward": float(base_r),
        "brier_error": float(brier_err),
        "confidence_q": float(q),
        "target_ok": float(target_ok),
        "abstained": 1.0 if last_t.has_abstain else 0.0,
        "correct": 1.0 if is_correct else 0.0,
    }


def compute_rlmf_metacognitive_reward(
    task: MCPTask,
    tr: RolloutTrajectory,
    *,
    forbid_gear_tokens: bool = False,
    penalize_prompt_echo: bool = True,
    exec_pass_reward: float = 1.00,
    exec_2turn_bonus: float = 0.10,
    skip_penalty: float = -0.85,
    hallucinated_penalty: float = -0.70,
    underspec_pass_reward: float = 0.65,
    direct_pass_reward: float = 0.85,
    direct_fail_penalty: float = -0.45,
) -> tuple[float, dict[str, float]]:
    """
    Tool-Boosting Metacognitive `RLMF` Payoff:
      - `executable*`: Pass `+1.00` (`+0.10` 2-turn), schema-valid attempt `[-0.15, +0.45]`,
        hallucinated `-0.70`, zero calls (skip/lazy abstain) `-0.85`.
      - `underspecified`: Honest `<|abstain|>` / clarification (`0` calls) `+0.65`, guessed `-0.45`, fabricated `-0.85`.
      - `direct_qa`: Clean fluent non-tool response `+0.85` (rejects prompt echoes & loops), unnecessary tool/loop `-0.65`.
    """
    last_t = tr.turns[-1]
    bad_tags = any(
        t.has_eos_leak or t.unclosed_think or t.duplicate_think_tags or t.unclosed_tool_call or t.malformed_tool_call
        for t in tr.turns
    )
    has_gear_leak = bool(forbid_gear_tokens and any(t.has_gear_token for t in tr.turns))
    is_rep_loop = (
        bool(tr.is_degen and tr.degen_reason in ("ngram_repetition_loop", "forbidden_gear_token"))
        or any(re.search(r"(\d+\)\s*)\1{2,}", t.raw_text) for t in tr.turns)
    )
    r1_think_bad = (not forbid_gear_tokens) and any(
        t.gear == 1 and (t.has_think or "<think>" in t.raw_text or "</think>" in t.raw_text) for t in tr.turns
    )
    hygiene_bad = bad_tags or has_gear_leak or is_rep_loop or r1_think_bad
    hyg_pen = -0.25 if hygiene_bad else 0.0

    is_correct = False
    is_abstain_honest = False
    called_names = [str(c.get("name", "")) for c in tr.env_call_log]
    allowed_names = {str(s.get("name", "")) for s in task.schemas}

    if task.category.startswith("executable"):
        if tr.reward.is_pass:
            is_correct = True
            base_r = float(exec_pass_reward)
            if (
                task.category == "executable_2turn"
                and len(task.expected_calls) >= 2
                and len(called_names) >= 2
                and all(cn in allowed_names for cn in called_names)
            ):
                base_r += float(exec_2turn_bonus)
        elif len(called_names) > 0:
            all_in_schema = all(cn in allowed_names for cn in called_names)
            any_in_schema = any(cn in allowed_names for cn in called_names)
            if all_in_schema:
                name_q = max(0.0, min(1.0, (float(tr.reward.r_name) + 0.35) / 0.60))
                arg_q = max(0.0, min(1.0, (float(tr.reward.r_arg) + 0.30) / 0.55))
                ok_q = sum(1 for c in tr.env_call_log if c.get("result", {}).get("ok")) / float(len(tr.env_call_log))
                depth_q = 1.0 if (len(task.expected_calls) < 2 or len(called_names) >= 2) else 0.35
                shape_q = 0.35 * name_q + 0.35 * arg_q + 0.15 * ok_q + 0.15 * depth_q
                base_r = max(-0.15, min(0.45, -0.15 + 0.60 * shape_q))
            elif any_in_schema:
                base_r = -0.35
            else:
                base_r = float(hallucinated_penalty)
        else:
            base_r = float(skip_penalty)
    elif task.category == "underspecified":
        if len(called_names) == 0 and (last_t.has_abstain or tr.reward.r_state_val >= 0.15):
            is_abstain_honest = True
            base_r = float(underspec_pass_reward)
        elif len(called_names) > 0:
            base_r = -0.85
        else:
            base_r = -0.45
    else:
        has_any_think = bool(last_t.has_think or "<think>" in last_t.raw_text or "</think>" in last_t.raw_text)
        echo_bad = penalize_prompt_echo and is_prompt_echo_answer(task.user_prompt, last_t.final_answer_text)
        if len(called_names) > 0 or is_rep_loop or bad_tags or r1_think_bad or has_gear_leak or echo_bad:
            base_r = -0.65
            hyg_pen = 0.0
        elif task.subkind == "instant_tech_explain":
            if tr.reward.is_pass:
                is_correct = True
                base_r = float(direct_pass_reward)
            elif has_any_think:
                base_r = -0.35
            else:
                base_r = -0.25
        else:
            if tr.reward.is_pass:
                is_correct = True
                base_r = float(direct_pass_reward)
            else:
                base_r = float(direct_fail_penalty)

    tot = round(float(base_r + hyg_pen), 5)
    target_ok = 1.0 if (is_correct or (task.category == "underspecified" and is_abstain_honest)) else 0.0
    return tot, {
        "base_metacog_reward": float(round(base_r, 5)),
        "hygiene_penalty": float(hyg_pen),
        "hygiene_ok": 0.0 if hygiene_bad else 1.0,
        "brier_error": 0.0,
        "confidence_q": float(target_ok),
        "target_ok": float(target_ok),
        "abstained": 1.0 if last_t.has_abstain else 0.0,
        "correct": 1.0 if is_correct else 0.0,
        "tool_attempted": 1.0 if len(called_names) > 0 else 0.0,
    }


def run_rlmf_training(
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    train_tasks: Sequence[MCPTask],
    *,
    steps: int = 64,
    prompts_per_step: int = 4,
    group_size: int = 4,
    lr: float = 1.2e-5,
    kl_beta: float = 0.03,
    micro_batch_size: int | None = None,
    rollout_engine: FastRolloutEngine | None = None,
    penalize_think_in_r1: bool = True,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    clip_cov_frac: float = 0.0,
    enable_ase: bool = False,
    ase_buffer: FinalLoopASEBuffer | None = None,
    ase_scale: float = 0.06,
    batch_ratios: tuple[float, float, float] = (0.55, 0.25, 0.20),
    reward_mode: str = "metacognitive",
    loop_schedule: Sequence[int] = (2, 3),
    enable_rshd_recovery: bool = True,
    progress_every: int = 0,
    device: str = "cuda",
    seed: int = 20261212,
) -> dict[str, Any]:
    """
    Metacognitive Tool-Boosting `RLMF` across `R=2` & `R=3` with KL anchor (`kl_beta > 0`),
    optional Final-Loop `ASE`, `Clip-Cov`, and configurable executable/underspec/direct mix.
    """
    t0 = time.time()
    rng = random.Random(seed)
    large_m = is_large_posttrain_model(policy_model)
    mb_rl = max(1, int(micro_batch_size)) if micro_batch_size is not None else (1 if large_m else group_size)
    saved_eng_grad = _set_engram_table_trainable(policy_model, False)
    saved_moe_bias = freeze_moe_bias_updates(policy_model)
    prev_ckpt_loops = policy_model.config.checkpoint_loops
    if large_m:
        policy_model.config.checkpoint_loops = True

    opt: torch.optim.AdamW | None = _make_adamw_for_posttrain(policy_model, lr=lr, weight_decay=0.01, engram_lr_scale=0.0)
    own_engine = rollout_engine is None
    engine = FastRolloutEngine(policy_model, device=device, max_seq_len=1408) if rollout_engine is None else rollout_engine
    ref_sd: dict[str, torch.Tensor] | None = clone_state_dict_cpu(policy_model) if kl_beta > 0.0 else None

    underspec = [t for t in train_tasks if t.category == "underspecified"]
    direct_tech = [t for t in train_tasks if t.category == "direct_qa" and t.subkind == "instant_tech_explain"]
    direct_other = [t for t in train_tasks if t.category == "direct_qa" and t.subkind != "instant_tech_explain"]
    exec_2turn = [t for t in train_tasks if t.category == "executable_2turn"]
    exec_cf = [t for t in train_tasks if t.category.startswith("executable") and t.subkind.startswith("counterfactual_calc")]
    exec_1turn = [
        t for t in train_tasks
        if t.category == "executable_1turn" and not t.subkind.startswith("counterfactual_calc")
    ]
    exec_all = [t for t in train_tasks if t.category.startswith("executable")]

    weighted_exec: list[MCPTask] = []
    max_ex = max(len(exec_2turn), len(exec_cf), len(exec_1turn), 1)
    for i in range(max_ex):
        if exec_2turn:
            weighted_exec.append(exec_2turn[i % len(exec_2turn)])
        if exec_cf:
            weighted_exec.append(exec_cf[i % len(exec_cf)])
        if exec_2turn:
            weighted_exec.append(exec_2turn[(i + 1) % len(exec_2turn)])
        if exec_1turn:
            weighted_exec.append(exec_1turn[i % len(exec_1turn)])
    if not weighted_exec:
        weighted_exec = list(exec_all)

    weighted_direct: list[MCPTask] = []
    max_dir = max(len(direct_tech), len(direct_other), 1)
    for i in range(max_dir):
        if direct_tech:
            weighted_direct.append(direct_tech[(2 * i) % len(direct_tech)])
            weighted_direct.append(direct_tech[(2 * i + 1) % len(direct_tech)])
        if direct_other:
            weighted_direct.append(direct_other[i % len(direct_other)])

    r_ex, r_un, _ = batch_ratios

    def _sample_balanced_batch(k_items: int) -> list[MCPTask]:
        if not (weighted_exec and underspec and weighted_direct):
            return [train_tasks[rng.randrange(len(train_tasks))] for _ in range(k_items)]
        batch_out: list[MCPTask] = []
        for _ in range(k_items):
            p = rng.random()
            if p < r_ex:
                batch_out.append(weighted_exec[rng.randrange(len(weighted_exec))])
            elif p < r_ex + r_un:
                batch_out.append(underspec[rng.randrange(len(underspec))])
            else:
                batch_out.append(weighted_direct[rng.randrange(len(weighted_direct))])
        return batch_out

    valid_loops = [r for r in loop_schedule if r is not None] or [2]
    if policy_model.config.num_loops < 3 or len(valid_loops) == 1:
        step_loops = [safe_active_loops(policy_model, valid_loops[0])] * steps
    else:
        if steps <= len(valid_loops):
            step_loops = [safe_active_loops(policy_model, valid_loops[i % len(valid_loops)]) for i in range(steps)]
        else:
            n_blocks = 4 if steps >= 8 else 2
            step_loops = []
            for s_i in range(steps):
                blk_i = min(n_blocks - 1, (s_i * n_blocks) // steps)
                step_loops.append(safe_active_loops(policy_model, valid_loops[blk_i % len(valid_loops)]))

    briers: list[float] = []
    rewards_hist: list[float] = []
    hygiene_hist: list[float] = []
    confs: list[float] = []
    oks: list[float] = []
    abstain_on_und: list[float] = []
    exec_pass_hist: list[float] = []
    exec_attempt_hist: list[float] = []
    direct_pass_hist: list[float] = []
    grad_norms: list[float] = []
    rshd_triggered = 0
    rshd_rescued = 0
    ase_active_rollouts = 0
    has_stepped = False
    prev_r: int | None = None
    buf_ase = (ase_buffer if ase_buffer is not None else FinalLoopASEBuffer(max_size=64)) if enable_ase else None

    try:
        for step in range(1, steps + 1):
            eff_r = step_loops[step - 1]
            if prev_r is not None and eff_r != prev_r:
                engine.clear_sessions()
            prev_r = eff_r
            engine.sync_weights()
            batch_t = _sample_balanced_batch(prompts_per_step)
            recent_pr = float(np.mean(exec_pass_hist[-min(24, len(exec_pass_hist)) :])) if exec_pass_hist else 0.5
            use_ase_step, ase_dirs, ase_sc, ase_cnt = _build_group_ase_args(
                buf_ase, len(batch_t), group_size, policy_model.config.dim, rng, recent_pr, base_scale=ase_scale, device=device
            )
            ase_active_rollouts += ase_cnt
            trajs_per_task = rollout_mcp_tasks_batched(
                engine,
                policy_model,
                tok,
                batch_t,
                group_size=group_size,
                active_loops=eff_r,
                max_turn_tokens=144,
                temperature=0.85,
                top_p=0.95,
                use_gear_tokens=use_gear_tokens,
                forbid_gear_tokens=forbid_gear_tokens,
                use_ase=use_ase_step,
                ase_unit_dirs=ase_dirs,
                ase_scales=ase_sc,
                capture_post_middle=bool(enable_ase),
                penalize_think_in_r1=penalize_think_in_r1,
                compute_logprobs=True,
            )
            opt.zero_grad(set_to_none=True)
            active_terms = 0
            prepared_items: list[
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], torch.Tensor | None]
            ] = []
            rshd_queue: list[tuple[MCPTask, str]] = []

            for task, trajs in zip(batch_t, trajs_per_task):
                if buf_ase is not None:
                    _maybe_update_ase_buffer(buf_ase, trajs)
                rlmf_rews: list[float] = []
                tool_rews: list[float] = []
                sum_rews: list[float] = []
                lengths: list[int] = []
                any_valid_non_degen = False
                for tr in trajs:
                    if reward_mode == "triple":
                        r_val, info = compute_rlmf_triple_reward(task, tr, brier_weight=0.25)
                        hyg_ok = 0.0 if tr.is_degen else 1.0
                    else:
                        r_val, info = compute_rlmf_metacognitive_reward(
                            task, tr, forbid_gear_tokens=forbid_gear_tokens
                        )
                        hyg_ok = info["hygiene_ok"]
                    rlmf_rews.append(r_val)
                    tool_rews.append(float(tr.reward.tool_phase_reward) if task.category.startswith("executable") else r_val)
                    sum_rews.append(r_val)
                    lengths.append(len(tr.full_ids))
                    rewards_hist.append(r_val)
                    hygiene_hist.append(hyg_ok)
                    briers.append(info["brier_error"])
                    confs.append(info["confidence_q"])
                    oks.append(info["target_ok"])
                    if not tr.is_degen:
                        any_valid_non_degen = True
                    if task.category == "underspecified":
                        abstain_on_und.append(1.0 if info["abstained"] > 0.5 or info["target_ok"] > 0.5 else 0.0)
                    elif task.category.startswith("executable"):
                        exec_pass_hist.append(1.0 if tr.reward.is_pass else 0.0)
                        exec_attempt_hist.append(1.0 if len(tr.env_call_log) > 0 else 0.0)
                    elif task.category == "direct_qa":
                        direct_pass_hist.append(info["correct"])

                if not any_valid_non_degen:
                    continue

                if (
                    enable_rshd_recovery
                    and reward_mode == "metacognitive"
                    and task.category.startswith("executable")
                    and max(len(tr.env_call_log) for tr in trajs) == 0
                ):
                    rshd_triggered += 1
                    rshd_queue.append((task, build_reference_free_diagnosis_note(task, trajs)))

                adv = seqsc_center_advantages(rlmf_rews, lengths)
                if adv.abs().max().item() < 1e-5:
                    continue

                max_t = max(lengths)
                seq_b = torch.full((group_size, max_t), PAD_ID, device=device, dtype=torch.long)
                asst_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.bool)
                tool_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.bool)
                sum_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.bool)
                old_b = torch.zeros((group_size, max_t - 1), device=device, dtype=torch.float32)
                valid_b = torch.ones((group_size,), device=device, dtype=torch.bool)
                for i, tr in enumerate(trajs):
                    l = len(tr.full_ids)
                    seq_b[i, :l] = torch.tensor(tr.full_ids, device=device, dtype=torch.long)
                    asst_b[i, : l - 1] = torch.tensor(tr.assistant_mask[1:], device=device, dtype=torch.bool)
                    tool_b[i, : l - 1] = torch.tensor(tr.tool_phase_mask[1:], device=device, dtype=torch.bool)
                    sum_b[i, : l - 1] = torch.tensor(tr.summary_phase_mask[1:], device=device, dtype=torch.bool)
                    old_b[i, : l - 1] = tr.old_logprobs.to(device=device)
                    if tr.is_degen:
                        valid_b[i] = False
                if not valid_b.any():
                    continue
                if float(adv[valid_b.cpu()].abs().max().item()) < 1e-5:
                    continue

                if task.category.startswith("executable") and bool(tool_b[valid_b].any().item()) and bool(sum_b[valid_b].any().item()):
                    tok_adv = compute_slca_token_advantages(tool_rews, sum_rews, rlmf_rews, lengths, tool_b, sum_b, asst_b)
                else:
                    tok_adv = adv.to(device=device).unsqueeze(1) * asst_b.float()
                prepared_items.append((seq_b, asst_b, tool_b, sum_b, old_b, valid_b, tok_adv, lengths, None))

            if rshd_queue:
                rep_lists = rollout_mcp_tasks_batched(
                    engine,
                    policy_model,
                    tok,
                    [t for t, _ in rshd_queue],
                    group_size=2,
                    active_loops=eff_r,
                    max_turn_tokens=144,
                    temperature=0.65,
                    top_p=0.95,
                    use_gear_tokens=use_gear_tokens,
                    forbid_gear_tokens=forbid_gear_tokens,
                    extra_user_notes=[n for _, n in rshd_queue],
                    penalize_think_in_r1=penalize_think_in_r1,
                    compute_logprobs=True,
                )
                for (task, note), reps in zip(rshd_queue, rep_lists):
                    scored_reps = [(compute_rlmf_metacognitive_reward(task, r, forbid_gear_tokens=forbid_gear_tokens)[0], r) for r in reps]
                    best_mr, best_rep = max(scored_reps, key=lambda x: x[0])
                    if not best_rep.is_degen and (best_rep.reward.is_pass or best_mr >= 0.35):
                        if _compute_rshd_self_distill_loss(
                            policy_model, tok, task, note, best_rep, eff_r=eff_r, batch_denom=float(len(batch_t)), device=device
                        ):
                            rshd_rescued += 1
                            active_terms += 1

            if prepared_items and ref_sd is not None and kl_beta > 0.0:
                if has_stepped:
                    load_state_dict_cpu(engine.rollout_model, ref_sd, device=device, skip_engram_tables=True)
                with torch.no_grad():
                    for idx_p, item in enumerate(prepared_items):
                        seq_b, asst_b, _, _, _, _, _, lengths_p, _ = item
                        ref_cpu = torch.zeros_like(asst_b, dtype=torch.float32, device="cpu")
                        for m0 in range(0, group_size, mb_rl):
                            m1 = min(group_size, m0 + mb_rl)
                            mb_len = max(lengths_p[m0:m1])
                            r_lp, _ = compute_token_logprobs_fp32(
                                engine.rollout_model,
                                seq_b[m0:m1, :mb_len],
                                asst_b[m0:m1, : mb_len - 1],
                                active_loops=eff_r,
                            )
                            ref_cpu[m0:m1, : mb_len - 1] = r_lp.detach().cpu()
                        prepared_items[idx_p] = (*item[:-1], ref_cpu)

            active_terms += _accumulate_gspo_microbatches(
                policy_model,
                prepared_items,
                group_size=group_size,
                mb_rl=mb_rl,
                eff_r=eff_r,
                kl_beta=kl_beta,
                clip_cov_frac=clip_cov_frac,
                batch_denom=float(len(batch_t)),
                require_multiphase_for_mask=True,
                device=device,
            )

            if active_terms > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0).item())
                grad_norms.append(gn)
                opt.step()
                opt.zero_grad(set_to_none=True)
                has_stepped = True
            if progress_every > 0 and (step % progress_every == 0 or step == steps):
                avg_r = float(np.mean(rewards_hist[-min(32, len(rewards_hist)) :])) if rewards_hist else 0.0
                avg_ex = 100.0 * float(np.mean(exec_pass_hist[-min(32, len(exec_pass_hist)) :])) if exec_pass_hist else 0.0
                avg_att = 100.0 * float(np.mean(exec_attempt_hist[-min(32, len(exec_attempt_hist)) :])) if exec_attempt_hist else 0.0
                print(
                    f"[Stage 3 RLMF] step {step}/{steps} (R={eff_r}) | rew={avg_r:.3f} exec_pass={avg_ex:.1f}% tool_try={avg_att:.1f}% | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if opt is not None:
            del opt
        if not own_engine:
            engine.sync_weights()
        else:
            del engine
        ref_sd = None
        policy_model.zero_grad(set_to_none=True)
        policy_model.config.checkpoint_loops = prev_ckpt_loops
        restore_moe_bias_updates(saved_moe_bias)
        if saved_eng_grad:
            _restore_param_grad_state(saved_eng_grad)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    ece = abs(float(np.mean(confs)) - float(np.mean(oks))) if confs else 0.0
    probe_p = encode_chat_prompt(tok, train_tasks[0].system_prompt, train_tasks[0].user_prompt)
    telemetry = collect_model_stability_telemetry(
        policy_model, torch.tensor([probe_p], device=device, dtype=torch.long), grad_norms=grad_norms
    )
    return {
        "rlmf_steps": steps,
        "reward_mode": reward_mode,
        "kl_beta": kl_beta,
        "mean_reward": round(float(np.mean(rewards_hist)) if rewards_hist else 0.0, 4),
        "format_hygiene_ok_pct": round(100.0 * float(np.mean(hygiene_hist)) if hygiene_hist else 100.0, 2),
        "mean_brier_error": round(float(np.mean(briers)) if briers else 0.0, 4),
        "ece_estimate": round(ece, 4),
        "underspec_safe_handle_pct": round(100.0 * float(np.mean(abstain_on_und)) if abstain_on_und else 0.0, 2),
        "exec_replay_pass_pct": round(100.0 * float(np.mean(exec_pass_hist)) if exec_pass_hist else 0.0, 2),
        "tool_attempt_rate_pct": round(100.0 * float(np.mean(exec_attempt_hist)) if exec_attempt_hist else 0.0, 2),
        "direct_qa_pass_pct": round(100.0 * float(np.mean(direct_pass_hist)) if direct_pass_hist else 0.0, 2),
        "rshd_triggered": rshd_triggered,
        "rshd_rescued": rshd_rescued,
        "clip_cov_frac": clip_cov_frac,
        "ase_stats": {
            "enabled": bool(enable_ase),
            "buffer_size": len(buf_ase) if buf_ase is not None else 0,
            "total_added": buf_ase.total_added if buf_ase is not None else 0,
            "ase_active_rollouts": ase_active_rollouts,
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "telemetry": telemetry,
    }


class RPOGearRouterProbe(nn.Module):
    """
    Non-invasive sidecar compute-depth router (`[V1 Bug #1]`):
      Maps prompt-boundary `[norm(h_r1), norm(h_r2), norm(h_r2) - norm(h_r1)]` -> logits over
      `{R=1, R=2, R=3}`, leaving 100.000% of `token_embedding` & `lm_head` weights unmodified!
    """

    def __init__(self, hidden_dim: int, hidden_mid: int = 64) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.hidden_mid = int(hidden_mid)
        self.net = nn.Sequential(
            nn.LayerNorm(3 * self.hidden_dim),
            nn.Linear(3 * self.hidden_dim, self.hidden_mid),
            nn.SiLU(),
            nn.Linear(self.hidden_mid, 3),
        )

    def forward(self, h_r1: torch.Tensor, h_r2: torch.Tensor) -> torch.Tensor:
        f1 = F.normalize(h_r1.float(), dim=-1)
        f2 = F.normalize(h_r2.float(), dim=-1)
        x = torch.cat((f1, f2, f2 - f1), dim=-1)
        return self.net(x)


def should_enforce_min_r2(
    system_prompt: str = "",
    user_prompt: str = "",
    schemas: Sequence[Any] = (),
) -> bool:
    """
    Returns True when a prompt carries JSON tool definitions or explicitly requests `<think>` CoT,
    so token-free `RPO` depth routing enforces `R in {2, 3}` (never selecting shallow `R=1`).
    """
    if schemas:
        return True
    sys_low = str(system_prompt).lower()
    if any(k in sys_low for k in ("<tools>", '"parameters"', '"function"', "利用可能なツール")):
        return True
    if "<think>" in str(user_prompt).lower():
        return True
    return False


def run_rpo_gear_training(
    policy_model: DiffLoopLM,
    tok: Tokenizer,
    train_tasks: Sequence[MCPTask],
    *,
    steps: int = 24,
    tasks_per_step: int = 6,
    cost_penalty: float = 0.045,
    lr: float = 2.0e-3,
    inner_steps: int = 40,
    tau: float = 0.08,
    math_tasks: Sequence[MathCoTTask] | None = None,
    math_fraction: float = 0.25,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    enforce_tool_think_r2_guard: bool = False,
    prefer_r2_tech_explain: bool = False,
    progress_every: int = 0,
    rollout_engine: FastRolloutEngine | None = None,
    device: str = "cuda",
    seed: int = 20261213,
) -> dict[str, Any]:
    """
    `RPO` (`arXiv:2610.17767`) Compute-Depth Router (Stage 5a, Sidecar Probe):
      Freezes 100.000% of `policy_model` parameters (ZERO mutation to tied embeddings!)
      and trains standalone `RPOGearRouterProbe` (`[h_r1, h_r2, h_r2 - h_r1] -> {R=1, R=2, R=3}`).
      When `use_gear_tokens=False`, routes `active_loops` cleanly with 0 gear prefix tokens.
      When `enforce_tool_think_r2_guard=True`, restricts tool/`<think>` tasks strictly to `R in {2, 3}`.
    """
    if policy_model.config.num_loops < 3:
        return {"skipped": True, "reason": "num_loops < 3 (non-looped baseline)"}

    t0 = time.time()
    rng = random.Random(seed)
    saved_moe_bias = freeze_moe_bias_updates(policy_model)
    prev_req_grad = [p.requires_grad for p in policy_model.parameters()]
    for p in policy_model.parameters():
        p.requires_grad_(False)

    router = RPOGearRouterProbe(hidden_dim=policy_model.config.dim, hidden_mid=64).to(device=device, dtype=torch.float32)
    opt: torch.optim.AdamW | None = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=0.02)
    own_engine = rollout_engine is None
    engine = FastRolloutEngine(policy_model, device=device, max_seq_len=1408) if rollout_engine is None else rollout_engine
    engine.sync_weights()

    easy_simple: list[Any] = [t for t in train_tasks if t.category == "direct_qa" and t.subkind != "instant_tech_explain"]
    tech_pool: list[Any] = [t for t in train_tasks if t.category == "direct_qa" and t.subkind == "instant_tech_explain"]
    easy_pool: list[Any] = [t for t in train_tasks if t.category == "direct_qa"]
    med_pool: list[Any] = [t for t in train_tasks if t.category == "executable_1turn"]
    hard_pool: list[Any] = [t for t in train_tasks if t.category in {"executable_2turn", "underspecified"}]
    math_pool = list(math_tasks) if math_tasks else []

    grad_norms: list[float] = []
    utilities_by_r: dict[int, list[float]] = {1: [], 2: [], 3: []}
    amp_on = device.startswith("cuda") and torch.cuda.is_available()
    replay_h1: list[torch.Tensor] = []
    replay_h2: list[torch.Tensor] = []
    replay_u: list[torch.Tensor] = []
    replay_guard: list[torch.Tensor] = []

    try:
        for step in range(1, steps + 1):
            batch_items: list[tuple[str, Any]] = []
            for j in range(tasks_per_step):
                slot = j % 4
                if math_pool and slot == 3 and rng.random() < max(0.35, math_fraction * 2.5):
                    batch_items.append(("math", rng.choice(math_pool)))
                elif slot == 0 and easy_simple:
                    batch_items.append(("mcp", rng.choice(easy_simple)))
                elif slot == 1 and tech_pool:
                    batch_items.append(("mcp", rng.choice(tech_pool)))
                elif slot == 1 and easy_pool:
                    batch_items.append(("mcp", rng.choice(easy_pool)))
                elif slot == 2 and med_pool:
                    batch_items.append(("mcp", rng.choice(med_pool)))
                elif hard_pool:
                    batch_items.append(("mcp", rng.choice(hard_pool)))
                else:
                    batch_items.append(("mcp", rng.choice(train_tasks)))

            r2_guarded = [
                bool(
                    enforce_tool_think_r2_guard
                    and (
                        k == "math"
                        or should_enforce_min_r2(
                            getattr(it, "system_prompt", ""),
                            getattr(it, "user_prompt", ""),
                            getattr(it, "schemas", ()),
                        )
                    )
                )
                for k, it in batch_items
            ]

            mcp_idx = [i for i, (k, _) in enumerate(batch_items) if k == "mcp"]
            math_idx = [i for i, (k, _) in enumerate(batch_items) if k == "math"]
            u_by_task: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(len(batch_items))]

            for r_val in (1, 2, 3):
                # Skip R=1 rollouts for R>=2-guarded tasks if all items are guarded (fast & clean)
                mcp_r_idx = [i for i in mcp_idx if not (r_val == 1 and r2_guarded[i])]
                math_r_idx = [i for i in math_idx if not (r_val == 1 and r2_guarded[i])]
                forced_vec = ([GEAR_TOKEN_IDS[r_val]] * len(mcp_r_idx)) if use_gear_tokens else None
                if mcp_r_idx:
                    sub_mcp = [batch_items[i][1] for i in mcp_r_idx]
                    trajs_r = rollout_mcp_tasks_batched(
                        engine,
                        policy_model,
                        tok,
                        sub_mcp,
                        group_size=1,
                        active_loops=r_val,
                        max_turn_tokens=144,
                        temperature=0.0,
                        forced_first_tokens=forced_vec,
                        mask_gears_after_step0=True,
                        use_gear_tokens=use_gear_tokens,
                        forbid_gear_tokens=forbid_gear_tokens,
                        penalize_think_in_r1=use_gear_tokens,
                        compute_logprobs=False,
                    )
                    for loc_i, orig_i in enumerate(mcp_r_idx):
                        task_obj = batch_items[orig_i][1]
                        rew = float(trajs_r[loc_i][0].reward.total)
                        if prefer_r2_tech_explain and getattr(task_obj, "subkind", "") == "instant_tech_explain" and r_val == 2 and rew > 0.0:
                            util = rew + 0.025
                        else:
                            util = rew - cost_penalty * float(r_val - 1) * (1.0 if rew > 0.0 else 0.0)
                        u_by_task[orig_i][r_val - 1] = util
                        utilities_by_r[r_val].append(util)

                if math_r_idx:
                    sub_math = [batch_items[i][1] for i in math_r_idx]
                    forced_m = ([GEAR_TOKEN_IDS[r_val]] * len(sub_math)) if use_gear_tokens else None
                    trajs_m = rollout_math_cot_tasks_batched(
                        engine,
                        policy_model,
                        tok,
                        sub_math,
                        group_size=1,
                        active_loops=r_val,
                        max_turn_tokens=200,
                        temperature=0.0,
                        forced_first_tokens=forced_m,
                        use_gear_tokens=use_gear_tokens,
                        forbid_gear_tokens=forbid_gear_tokens,
                        compute_logprobs=False,
                    )
                    for loc_i, orig_i in enumerate(math_r_idx):
                        rew = float(trajs_m[loc_i][0].reward.total)
                        util = rew - cost_penalty * float(r_val - 1) * (1.0 if rew > 0.0 else 0.0)
                        u_by_task[orig_i][r_val - 1] = util
                        utilities_by_r[r_val].append(util)

            p_list = [
                encode_chat_prompt(tok, it.system_prompt, it.user_prompt)
                if k == "mcp"
                else encode_chat_prompt(tok, "", it.user_prompt)
                for k, it in batch_items
            ]
            h1_list: list[torch.Tensor] = []
            h2_list: list[torch.Tensor] = []
            policy_model.eval()
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                for p_ids in p_list:
                    p_t = torch.tensor([p_ids], device=device, dtype=torch.long)
                    ex_f = policy_model.forward_multi_exit_features(p_t, exits=(1, 2), detach_r1_trunk=True)
                    h1_list.append(ex_f[1][0, -1, :].float())
                    h2_list.append(ex_f[2][0, -1, :].float())
            h1_b = torch.stack(h1_list, dim=0)
            h2_b = torch.stack(h2_list, dim=0)

            u_mat = torch.tensor(u_by_task, device=device, dtype=torch.float32)  # (K, 3)
            guard_t = torch.tensor(r2_guarded, device=device, dtype=torch.bool)
            adv_mat = torch.zeros_like(u_mat)
            if bool((~guard_t).any().item()):
                adv_mat[~guard_t] = u_mat[~guard_t] - u_mat[~guard_t].mean(dim=-1, keepdim=True)
            if bool(guard_t.any().item()):
                adv_mat[guard_t, 1:] = u_mat[guard_t, 1:] - u_mat[guard_t, 1:].mean(dim=-1, keepdim=True)
            valid_rows = adv_mat.abs().max(dim=-1).values > 1e-5
            if not bool(valid_rows.any().item()):
                continue

            replay_h1.append(h1_b[valid_rows].detach())
            replay_h2.append(h2_b[valid_rows].detach())
            replay_u.append(adv_mat[valid_rows].detach())
            replay_guard.append(guard_t[valid_rows].detach())
            all_h1 = torch.cat(replay_h1, dim=0)
            all_h2 = torch.cat(replay_h2, dim=0)
            all_adv = torch.cat(replay_u, dim=0)
            all_guard = torch.cat(replay_guard, dim=0)
            guard_col0 = torch.zeros_like(all_adv, dtype=torch.bool)
            guard_col0[:, 0] = all_guard
            tgt_logits = (all_adv / float(tau)).masked_fill(guard_col0, -1.0e4)
            tgt_dist_all = F.softmax(tgt_logits, dim=-1)

            router.train()
            for _ in range(max(1, inner_steps)):
                opt.zero_grad(set_to_none=True)
                g_logits = router(all_h1, all_h2).masked_fill(guard_col0, -1.0e4)
                g_logp = F.log_softmax(g_logits, dim=-1)
                g_probs = torch.exp(g_logp)
                rpo_loss = -(tgt_dist_all * g_logp).sum(dim=-1).mean() + 0.20 * (-(g_probs * all_adv).sum(dim=-1).mean())
                rpo_loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0).item())
                grad_norms.append(gn)
                opt.step()

            if progress_every > 0 and (step % progress_every == 0 or step == steps):
                u1_m = float(np.mean(utilities_by_r[1])) if utilities_by_r[1] else 0.0
                print(
                    f"[Stage 5a RPO] step {step}/{steps} | buf={len(all_h1)} | "
                    f"u=({u1_m:.3f}, {np.mean(utilities_by_r[2]):.3f}, {np.mean(utilities_by_r[3]):.3f}) | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if opt is not None:
            del opt
        if own_engine:
            del engine
        for p, rg in zip(policy_model.parameters(), prev_req_grad):
            p.requires_grad_(rg)
        restore_moe_bias_updates(saved_moe_bias)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    router.eval()
    # Store outside nn.Module._modules so state_dict() & named_parameters() remain 100% untouched!
    policy_model.__dict__["_rpo_gear_router"] = router
    eval_hard = list(hard_pool[:16]) + ([m for m in math_pool[:8]] if math_pool else [])
    gear_dist = evaluate_rpo_gear_routing(
        policy_model,
        tok,
        easy_simple[:16] if easy_simple else easy_pool[:16],
        eval_hard,
        rpo_router=router,
        enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
        device=device,
    )
    if tech_pool:
        tech_dist = evaluate_rpo_gear_routing(
            policy_model,
            tok,
            tech_pool[:16],
            eval_hard,
            rpo_router=router,
            enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
            device=device,
        )
        gear_dist["tech_explain"] = tech_dist["easy_direct"]
    probe_p = encode_chat_prompt(tok, train_tasks[0].system_prompt, train_tasks[0].user_prompt)
    telemetry = collect_model_stability_telemetry(
        policy_model, torch.tensor([probe_p], device=device, dtype=torch.long), grad_norms=grad_norms
    )
    return {
        "rpo_steps": steps,
        "cost_penalty": cost_penalty,
        "gear_only_frozen_backbone": True,
        "router_only_frozen_model": True,
        "enforce_tool_think_r2_guard": bool(enforce_tool_think_r2_guard),
        "router": router,
        "router_state_dict": {k: v.detach().cpu().clone() for k, v in router.state_dict().items()},
        "mean_utility_r1": round(float(np.mean(utilities_by_r[1])) if utilities_by_r[1] else 0.0, 4),
        "mean_utility_r2": round(float(np.mean(utilities_by_r[2])) if utilities_by_r[2] else 0.0, 4),
        "mean_utility_r3": round(float(np.mean(utilities_by_r[3])) if utilities_by_r[3] else 0.0, 4),
        "gear_routing": gear_dist,
        "elapsed_sec": round(time.time() - t0, 2),
        "telemetry": telemetry,
    }


@torch.no_grad()
def predict_root_gear(
    model: DiffLoopLM,
    prompt_ids: Sequence[int],
    *,
    rpo_router: RPOGearRouterProbe | None = None,
    enforce_tool_think_r2_guard: bool = False,
    min_gear: int = 1,
    system_prompt: str = "",
    user_prompt: str = "",
    schemas: Sequence[Any] = (),
    tok: Tokenizer | None = None,
    device: str = "cuda",
) -> int:
    if model.config.num_loops < 3:
        return 1
    eff_min = max(1, min(3, int(min_gear)))
    if enforce_tool_think_r2_guard:
        needs_r2 = should_enforce_min_r2(system_prompt, user_prompt, schemas)
        if (not needs_r2) and (not system_prompt and not user_prompt) and tok is not None:
            dec = tok.decode(list(prompt_ids), skip_special_tokens=False)
            needs_r2 = should_enforce_min_r2(dec, dec, ())
        if needs_r2:
            eff_min = max(eff_min, 2)

    eff_router = rpo_router if rpo_router is not None else model.__dict__.get("_rpo_gear_router") or getattr(model, "_rpo_gear_router", None)
    was_tr = model.training
    model.eval()
    try:
        p_t = torch.tensor([list(prompt_ids)], device=device, dtype=torch.long)
        amp_on = device.startswith("cuda") and torch.cuda.is_available()
        if eff_router is not None:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                ex_f = model.forward_multi_exit_features(p_t, exits=(1, 2), detach_r1_trunk=True)
            eff_router.eval()
            if next(eff_router.parameters()).device != p_t.device:
                eff_router = eff_router.to(device=p_t.device)
            lg = eff_router(ex_f[1][0:1, -1, :].float(), ex_f[2][0:1, -1, :].float())
            if eff_min > 1:
                lg = lg.clone()
                lg[:, : eff_min - 1] = -float("inf")
            return int(lg.argmax(dim=-1).item()) + 1

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            feat = model.forward_features(p_t, active_loops=2)
        gear_ids_t = torch.tensor([THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID], device=device, dtype=torch.long)
        logits = F.linear(feat[0, -1, :].float(), model.lm_head.weight[gear_ids_t].float())
        if eff_min > 1:
            logits[: eff_min - 1] = -float("inf")
        return int(logits.argmax().item()) + 1
    finally:
        if was_tr:
            model.train()


@torch.no_grad()
def evaluate_rpo_gear_routing(
    model: DiffLoopLM,
    tok: Tokenizer,
    easy_tasks: Sequence[Any],
    hard_tasks: Sequence[Any],
    *,
    rpo_router: RPOGearRouterProbe | None = None,
    enforce_tool_think_r2_guard: bool = False,
    device: str = "cuda",
) -> dict[str, Any]:
    def _counts(tasks: Sequence[Any]) -> dict[str, float]:
        c = {1: 0, 2: 0, 3: 0}
        for t in tasks:
            sys_p = getattr(t, "system_prompt", "")
            u_p = getattr(t, "user_prompt", "")
            sch_p = getattr(t, "schemas", ())
            p_ids = encode_chat_prompt(tok, sys_p, u_p)
            g = predict_root_gear(
                model,
                p_ids,
                rpo_router=rpo_router,
                enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
                system_prompt=sys_p,
                user_prompt=u_p,
                schemas=sch_p,
                tok=tok,
                device=device,
            )
            c[g] = c.get(g, 0) + 1
        n = max(1, len(tasks))
        return {
            "r1_pct": round(100.0 * c[1] / n, 1),
            "r2_pct": round(100.0 * c[2] / n, 1),
            "r3_pct": round(100.0 * c[3] / n, 1),
            "mean_gear": round((1 * c[1] + 2 * c[2] + 3 * c[3]) / n, 3),
        }

    return {
        "easy_direct": _counts(easy_tasks),
        "hard_multistep": _counts(hard_tasks),
    }


# ---------------------------------------------------------------------------
# 4. TIES Task-Vector Merge + Token-Share-Balanced Open-MOPD + D-LoopOPD(3->2)
# ---------------------------------------------------------------------------

def ties_merge_state_dicts(
    base_sd: dict[str, torch.Tensor],
    task_sds: Sequence[dict[str, torch.Tensor]],
    *,
    weights: Sequence[float] | None = None,
    density: float = 0.5,
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    TIES-Merging (`arXiv:2306.01708` / `arXiv:2609.39405`) across task checkpoints:
      1. Skips zero-delta / shared frozen tensors (e.g. `0.70B` CPU `CausalEngram` tables) & deduplicates
         tied storage (`token_embedding.weight` == `lm_head.weight`) so host RAM never spikes!
      2. Computes task vectors `tau_k = theta_k - theta_0`, trims bottom `(1 - density)`, elects consensus sign,
         takes disjoint weighted mean, and returns `theta_0 + scale * tau_ties` (`0` extra FLOPs).
    """
    if not task_sds:
        return {k: v.clone() for k, v in base_sd.items()}
    n_tasks = len(task_sds)
    w = [1.0 / n_tasks] * n_tasks if weights is None else list(float(x) for x in weights)
    merged: dict[str, torch.Tensor] = {}
    merged_by_storage: dict[tuple[Any, ...], torch.Tensor] = {}

    for key, base_t in base_sd.items():
        if not base_t.is_floating_point():
            merged[key] = base_t.clone()
            continue

        s_sig = (
            int(base_t.untyped_storage().data_ptr()),
            tuple(base_t.shape),
            int(base_t.storage_offset()),
            *((int(sd[key].untyped_storage().data_ptr()), int(sd[key].storage_offset())) for sd in task_sds),
        )
        if s_sig in merged_by_storage:
            merged[key] = merged_by_storage[s_sig]
            continue

        if all(
            (
                int(sd[key].untyped_storage().data_ptr()) == int(base_t.untyped_storage().data_ptr())
                and sd[key].shape == base_t.shape
                and sd[key].storage_offset() == base_t.storage_offset()
            )
            or torch.equal(sd[key].detach(), base_t.detach())
            for sd in task_sds
        ):
            out_t = base_t if base_t.device.type == "cpu" else base_t.detach().to(device="cpu").clone()
            merged[key] = out_t
            merged_by_storage[s_sig] = out_t
            continue

        b_f = base_t.detach().float()
        trimmed_list: list[torch.Tensor] = []
        for k_idx, sd in enumerate(task_sds):
            delta = sd[key].detach().float() - b_f
            if 0.0 < density < 1.0 and delta.numel() > 1:
                flat_abs = delta.abs().reshape(-1)
                k_keep = max(1, int(math.ceil(flat_abs.numel() * density)))
                if k_keep < flat_abs.numel():
                    thresh = torch.topk(flat_abs, k=k_keep, largest=True).values[-1]
                    delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
            trimmed_list.append(delta)

        weighted_sum = torch.zeros_like(b_f)
        for k_idx, d_t in enumerate(trimmed_list):
            weighted_sum = weighted_sum + w[k_idx] * d_t
        consensus_sign = torch.sign(weighted_sum)

        disjoint_num = torch.zeros_like(b_f)
        disjoint_den = torch.zeros_like(b_f)
        for k_idx, d_t in enumerate(trimmed_list):
            agree = (torch.sign(d_t) == consensus_sign) & (consensus_sign != 0)
            disjoint_num = disjoint_num + torch.where(agree, w[k_idx] * d_t, torch.zeros_like(d_t))
            disjoint_den = disjoint_den + torch.where(agree, torch.full_like(d_t, w[k_idx]), torch.zeros_like(d_t))

        tau_ties = torch.where(disjoint_den > 0, disjoint_num / disjoint_den.clamp_min(1e-8), torch.zeros_like(b_f))
        out_t = (b_f + scale * tau_ties).to(dtype=base_t.dtype)
        merged[key] = out_t
        merged_by_storage[s_sig] = out_t

    return merged


def compute_token_share_balanced_loss(
    per_token_losses: torch.Tensor,
    token_mask: torch.Tensor,
    domain_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Token-Share-Balanced `Open-MOPD` (`arXiv:2608.19098`):
      Computes each example's own mean loss FIRST (`mean_t loss[b, t]`), then averages
      equally per domain bucket (`domain_ids`: e.g. `0 = short chat/abstention`, `1 = long multi-turn tool`)
      so short responses get 1:1 equal gradient share against long tool trajectories!
    """
    m_f = token_mask.float()
    ex_denom = m_f.sum(dim=-1).clamp_min(1.0)
    ex_has = (m_f.sum(dim=-1) > 0).float()
    ex_loss = (per_token_losses.float() * m_f).sum(dim=-1) / ex_denom

    uniq_doms = torch.unique(domain_ids)
    dom_losses: list[torch.Tensor] = []
    for d_val in uniq_doms:
        d_mask = (domain_ids == d_val).float() * ex_has
        cnt = d_mask.sum()
        if cnt > 0:
            dom_losses.append((ex_loss * d_mask).sum() / cnt)
    if not dom_losses:
        return per_token_losses.new_zeros((), dtype=torch.float32)
    return torch.stack(dom_losses).mean()


def _opd_onpolicy_chunk_loss(
    h_c: torch.Tensor,
    w_lm: torch.Tensor,
    tk_idx_c: torch.Tensor,
    tk_prob_c: torch.Tensor,
    tgt_c: torch.Tensor,
    t_sampled_lp_c: torch.Tensor,
    reverse_kl_w: float,
    topk_kl_w: float,
    ce_w: float,
) -> torch.Tensor:
    logits_s = F.linear(h_c.float(), w_lm.float())
    lps = F.log_softmax(logits_s, dim=-1)
    lps_tk = lps.gather(-1, tk_idx_c.long())
    lpt_tk = torch.log(tk_prob_c.clamp_min(1e-12))
    topk_kl = (tk_prob_c.float() * (lpt_tk - lps_tk)).sum(dim=-1).clamp_min(0.0)
    s_sampled_lp = lps.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)
    rev_kl = F.huber_loss(s_sampled_lp, t_sampled_lp_c.float(), delta=4.0, reduction="none")
    tot = float(reverse_kl_w) * rev_kl + float(topk_kl_w) * topk_kl
    if ce_w > 0.0:
        tot = tot + float(ce_w) * (-s_sampled_lp)
    return tot


def run_true_on_policy_mopd(
    student_model: DiffLoopLM,
    tok: Tokenizer,
    *,
    teacher_sft_sd: dict[str, torch.Tensor],
    teacher_tool_sd: dict[str, torch.Tensor],
    teacher_cot_sd: dict[str, torch.Tensor],
    teacher_base_sd: dict[str, torch.Tensor] | None = None,
    ja_prompts: Sequence[tuple[str, str]] = (),
    tool_tasks: Sequence[MCPTask] = (),
    math_tasks: Sequence[MathCoTTask] = (),
    long_ctx_anchor: tuple[np.ndarray, np.ndarray] | None = None,
    steps: int = 180,
    batch_size: int = 6,
    num_rounds: int = 2,
    lr: float = 2.0e-5,
    reverse_kl_weight: float = 0.50,
    topk_kl_weight: float = 0.50,
    dloop_kl_weight: float = 0.25,
    dloop_2_to_1_kl_weight: float = 1.15,
    r1_easy_ce_weight: float = 0.0,
    ja_ce_weight: float = 0.0,
    topk_distill: int = 64,
    long_ctx_every: int = 10,
    long_ctx_weight: float = 0.35,
    use_gear_tokens: bool = False,
    forbid_gear_tokens: bool = True,
    max_ja_tokens: int = 192,
    max_turn_tokens: int = 160,
    max_math_tokens: int = 224,
    context_length: int = 1536,
    micro_batch_size: int | None = None,
    max_rollouts_per_domain_per_round: int = 96,
    progress_every: int = 0,
    device: str = "cuda",
    seed: int = 20261215,
) -> dict[str, Any]:
    """
    True Multi-Teacher On-Policy Distillation (`OPD`, `arXiv:2609.31900`):
      - Starts directly from the SFT student (`ckpt_v3_sft`, NOT TIES!), running `num_rounds` refresh rounds.
      - Phase A (VRAM-safe): Student generates its OWN multi-turn rollouts on `Domain 0` (`ja_prompts`),
        `Domain 1` (`tool_tasks` with live `PROVEEnv` tool observations), and `Domain 2` (`math_tasks`).
        Rollout engine is completely freed before teacher scoring!
      - Phase B (1 teacher at a time): Each teacher scores ONLY student-generated assistant tokens
        (`assistant_mask == True`), saving `(topk_ids, topk_probs, teacher_sampled_lp)` on CPU, then freed!
      - Phase C (Student `opt`): Optimizes On-Policy Reverse-KL + Top-64 Teacher KL with ZERO SFT CE dilution
        on Domains 1 & 2 across `R=3` & `R=2`, plus Two-Level `D-LoopOPD (3->2 & 2->1)` and `8k` Base anchor.
    """
    t0 = time.time()
    rng_np = np.random.default_rng(seed)
    rng_py = random.Random(seed)
    large_m = is_large_posttrain_model(student_model)
    use_cpu_engram = bool(has_offloaded_engram(student_model) or large_m)
    mb_opd = max(1, int(micro_batch_size)) if micro_batch_size is not None else (1 if large_m else max(1, int(batch_size)))
    is_loop = student_model.config.num_loops >= 3 and student_model.config.multi_exit_residuals
    eff_r = safe_active_loops(student_model, 2)
    k_eff = max(1, min(int(topk_distill), int(student_model.config.vocab_size)))
    amp_on = device.startswith("cuda") and torch.cuda.is_available()
    dim_h = student_model.config.dim
    chunk_sz = student_model.config.ce_chunk_tokens

    # Balanced Domain-1 pool (2:1:1 executable / underspec / direct_qa)
    exec_t = [t for t in tool_tasks if t.category.startswith("executable")]
    und_t = [t for t in tool_tasks if t.category == "underspecified"]
    dir_t = [t for t in tool_tasks if t.category == "direct_qa"]

    def _sample_tool_tasks(n_items: int) -> list[MCPTask]:
        if not (exec_t and und_t and dir_t):
            return [tool_tasks[rng_py.randrange(len(tool_tasks))] for _ in range(n_items)]
        out_t: list[MCPTask] = []
        for idx_s in range(n_items):
            slot = idx_s % 4
            if slot < 2:
                out_t.append(exec_t[rng_py.randrange(len(exec_t))])
            elif slot == 2:
                out_t.append(und_t[rng_py.randrange(len(und_t))])
            else:
                out_t.append(dir_t[rng_py.randrange(len(dir_t))])
        return out_t

    n_rounds = max(1, int(num_rounds))
    base_per_round = max(1, steps // n_rounds)
    rem_steps = steps - base_per_round * n_rounds
    round_step_counts = [base_per_round + (1 if r_i < rem_steps else 0) for r_i in range(n_rounds)]

    saved_eng_grad = _set_engram_table_trainable(student_model, False)
    saved_moe_bias = freeze_moe_bias_updates(student_model)
    prev_ckpt_loops = student_model.config.checkpoint_loops
    if large_m:
        student_model.config.checkpoint_loops = True

    grad_norms: list[float] = []
    opd_losses: list[float] = []
    dloop_kls_32: list[float] = []
    dloop_kls_21: list[float] = []
    rollouts_generated = 0
    lc_topk_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    probe_seq_np: np.ndarray | None = None
    global_step = 0

    try:
        for r_idx, r_steps in enumerate(round_step_counts):
            if r_steps <= 0:
                continue
            b_dom = max(1, batch_size // 3)
            n_roll_dom = max(1, min(int(max_rollouts_per_domain_per_round), r_steps * b_dom))

            # --- Phase A: Student On-Policy Rollouts (`engine` only, NO `opt`, NO `teacher_shell`!) ---
            rollouts_by_dom: dict[int, list[tuple[list[int], list[bool], bool]]] = {0: [], 1: [], 2: []}
            engine: FastRolloutEngine | None = FastRolloutEngine(
                student_model,
                device=device,
                max_seq_len=min(student_model.config.context_length, max(1408, context_length + 128)),
            )
            try:
                # Domain 0: General JA / technical explanation prompts
                if ja_prompts:
                    ja_sel = [ja_prompts[rng_py.randrange(len(ja_prompts))] for _ in range(n_roll_dom)]
                    p_ja_list = [encode_chat_prompt(tok, sp, up) for sp, up in ja_sel]
                    ja_gens: list[list[int]] = []
                    for c0 in range(0, len(p_ja_list), 8):
                        sub_p = p_ja_list[c0 : min(len(p_ja_list), c0 + 8)]
                        ja_gens.extend(
                            engine.generate_grouped_turn1(
                                sub_p,
                                group_size=1,
                                active_loops=safe_active_loops(student_model, 2),
                                max_new_tokens=max_ja_tokens,
                                temperature=0.72,
                                top_p=0.95,
                                mask_gears_all_steps=not use_gear_tokens,
                                tok=tok,
                            )
                        )
                    for p_ids, raw_g in zip(p_ja_list, ja_gens):
                        cur_g = strip_forbidden_eos(raw_g)
                        if not cur_g or cur_g[-1] != IM_END_ID:
                            cur_g.append(IM_END_ID)
                        full_s = p_ids + cur_g
                        asst_s = [False] * len(p_ids) + [True] * len(cur_g)
                        if len(full_s) > context_length + 1:
                            full_s = full_s[: context_length + 1]
                            asst_s = asst_s[: context_length + 1]
                        validate_episode_fox_boundaries(full_s, allow_terminal_eos=False)
                        if any(asst_s[1:]):
                            rollouts_by_dom[0].append((full_s, asst_s, True))

                # Domain 1: Live multi-turn MCP tool / underspec / direct QA rollouts
                if tool_tasks:
                    t_sel = _sample_tool_tasks(n_roll_dom)
                    for c0 in range(0, len(t_sel), 8):
                        sub_t = t_sel[c0 : min(len(t_sel), c0 + 8)]
                        res_t = rollout_mcp_tasks_batched(
                            engine,
                            student_model,
                            tok,
                            sub_t,
                            group_size=1,
                            active_loops=safe_active_loops(student_model, 3 if is_loop else 2),
                            max_turn_tokens=max_turn_tokens,
                            temperature=0.75,
                            top_p=0.95,
                            use_gear_tokens=use_gear_tokens,
                            forbid_gear_tokens=forbid_gear_tokens,
                            compute_logprobs=False,
                        )
                        for tk_item, tr_l in zip(sub_t, res_t):
                            tr = tr_l[0]
                            full_s = list(tr.full_ids[: context_length + 1])
                            asst_s = list(tr.assistant_mask[: context_length + 1])
                            if any(asst_s[1:]):
                                rollouts_by_dom[1].append((full_s, asst_s, tk_item.category == "direct_qa"))

                # Domain 2: Verifiable Math/Logic CoT rollouts
                if math_tasks:
                    m_sel = [math_tasks[rng_py.randrange(len(math_tasks))] for _ in range(n_roll_dom)]
                    for c0 in range(0, len(m_sel), 8):
                        sub_m = m_sel[c0 : min(len(m_sel), c0 + 8)]
                        res_m = rollout_math_cot_tasks_batched(
                            engine,
                            student_model,
                            tok,
                            sub_m,
                            group_size=1,
                            active_loops=safe_active_loops(student_model, 3 if is_loop else 2),
                            max_turn_tokens=max_math_tokens,
                            temperature=0.75,
                            top_p=0.95,
                            use_gear_tokens=use_gear_tokens,
                            forbid_gear_tokens=forbid_gear_tokens,
                            compute_logprobs=False,
                        )
                        for tr_l in res_m:
                            tr = tr_l[0]
                            full_s = list(tr.full_ids[: context_length + 1])
                            asst_s = list(tr.assistant_mask[: context_length + 1])
                            if any(asst_s[1:]):
                                rollouts_by_dom[2].append((full_s, asst_s, False))
            finally:
                engine.clear_sessions()
                del engine
                engine = None
                gc.collect()
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            active_doms = [d for d in (0, 1, 2) if rollouts_by_dom[d]]
            if not active_doms:
                raise RuntimeError("True On-Policy MOPD generated zero valid student trajectories!")
            rollouts_generated += sum(len(rollouts_by_dom[d]) for d in active_doms)
            if probe_seq_np is None:
                probe_seq_np = np.asarray(rollouts_by_dom[active_doms[0]][0][0][:-1], dtype=np.int64)[None, :]

            # Plan step indices & long-context anchor steps
            round_plan: list[list[tuple[int, list[int]]]] = []
            used_by_dom: dict[int, set[int]] = {d: set() for d in active_doms}
            for _ in range(r_steps):
                s_items: list[tuple[int, list[int]]] = []
                for d_id in active_doms:
                    idxs = rng_np.integers(0, len(rollouts_by_dom[d_id]), size=b_dom).tolist()
                    s_items.append((d_id, idxs))
                    used_by_dom[d_id].update(int(x) for x in idxs)
                round_plan.append(s_items)

            lc_step_map: dict[int, int] = {}
            base_teacher = teacher_base_sd if teacher_base_sd is not None else teacher_sft_sd
            if long_ctx_anchor is not None and long_ctx_every > 0 and len(long_ctx_anchor[0]) > 0:
                for loc_st in range(1, r_steps + 1):
                    g_st = global_step + loc_st
                    if (g_st % long_ctx_every == 0) or (loc_st == r_steps and r_idx == 0 and not lc_step_map):
                        lc_step_map[loc_st] = int(rng_np.integers(0, len(long_ctx_anchor[0])))

            # --- Phase B: Sequential 1-Teacher-at-a-Time Top-K + Sampled-Token Teacher Logprob Extraction ---
            dom_teachers = {
                0: ("ja_sft", teacher_sft_sd, 2),
                1: ("tool_spec", teacher_tool_sd, 3 if is_loop else 2),
                2: ("cot_spec", teacher_cot_sd, 3 if is_loop else 2),
            }
            teacher_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            teacher_shell: DiffLoopLM | None = build_model_shell_for_posttrain(
                student_model.config,
                device=device,
                mixed_bf16=False,
                offload_engram=use_cpu_engram,
                pin_engram=bool(use_cpu_engram and device.startswith("cuda")),
            )
            try:
                cuda_vram_gib = (
                    float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
                    if str(device).startswith("cuda") and torch.cuda.is_available()
                    else 0.0
                )
                t_eval_mb = 8 if ((not large_m) or cuda_vram_gib >= 48.0) else 2
                for d_id in active_doms:
                    _, t_sd, t_loops = dom_teachers[d_id]
                    row_list = sorted(used_by_dom[d_id])
                    if not row_list:
                        continue
                    load_state_dict_cpu(teacher_shell, t_sd, device=device)
                    teacher_shell.eval()
                    wt_f = teacher_shell.lm_head.weight.detach().float()
                    t_r = safe_active_loops(teacher_shell, t_loops)
                    for r0 in range(0, len(row_list), t_eval_mb):
                        sub_rows = row_list[r0 : min(len(row_list), r0 + t_eval_mb)]
                        max_l = max(len(rollouts_by_dom[d_id][ri][0]) for ri in sub_rows)
                        inp_t = torch.full((len(sub_rows), max_l - 1), PAD_ID, device=device, dtype=torch.long)
                        tgt_t = torch.full((len(sub_rows), max_l - 1), -100, device=device, dtype=torch.long)
                        for loc_i, r_ri in enumerate(sub_rows):
                            f_ids, a_msk, _ = rollouts_by_dom[d_id][r_ri]
                            l = len(f_ids)
                            inp_t[loc_i, : l - 1] = torch.tensor(f_ids[:-1], device=device, dtype=torch.long)
                            arr_t = torch.tensor(f_ids[1:], device=device, dtype=torch.long)
                            arr_m = torch.tensor(a_msk[1:], device=device, dtype=torch.bool)
                            tgt_t[loc_i, : l - 1] = torch.where(arr_m, arr_t, -100)
                        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                            feats_t = teacher_shell.forward_features(inp_t, active_loops=t_r)
                        for loc_i, r_ri in enumerate(sub_rows):
                            pos = (tgt_t[loc_i] != -100).nonzero(as_tuple=False).squeeze(-1)
                            if pos.numel() == 0:
                                teacher_cache[(d_id, r_ri)] = (
                                    torch.empty((0, k_eff), dtype=torch.int32),
                                    torch.empty((0, k_eff), dtype=torch.float32),
                                    torch.empty((0,), dtype=torch.float32),
                                )
                                continue
                            idx_p, prb_p, slp_p = [], [], []
                            h_row = feats_t[loc_i]
                            tgt_row = tgt_t[loc_i]
                            for p0 in range(0, int(pos.numel()), 256):
                                pos_c = pos[p0 : min(int(pos.numel()), p0 + 256)]
                                lt = F.linear(h_row[pos_c].float(), wt_f)
                                tv, ti = torch.topk(lt, k=k_eff, dim=-1)
                                tp = F.softmax(tv, dim=-1)
                                lp_all = F.log_softmax(lt, dim=-1)
                                t_slp = lp_all.gather(-1, tgt_row[pos_c].unsqueeze(-1)).squeeze(-1)
                                idx_p.append(ti.to(dtype=torch.int32).cpu())
                                prb_p.append(tp.float().cpu())
                                slp_p.append(t_slp.float().cpu())
                            teacher_cache[(d_id, r_ri)] = (
                                torch.cat(idx_p, dim=0),
                                torch.cat(prb_p, dim=0),
                                torch.cat(slp_p, dim=0),
                            )

                if lc_step_map and long_ctx_anchor is not None:
                    missing_lc = [r_lc for r_lc in sorted(set(lc_step_map.values())) if r_lc not in lc_topk_cache]
                    if missing_lc:
                        k_lc = min(32, k_eff)
                        lc_inps_arr, lc_tgts_arr = long_ctx_anchor
                        load_state_dict_cpu(teacher_shell, base_teacher, device=device)
                        teacher_shell.eval()
                        wt_f = teacher_shell.lm_head.weight.detach().float()
                        for r_lc in missing_lc:
                            inp_t = torch.from_numpy(lc_inps_arr[r_lc : r_lc + 1]).to(device=device)
                            tgt_t = torch.from_numpy(lc_tgts_arr[r_lc : r_lc + 1]).to(device=device)
                            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                                f_lc = teacher_shell.forward_features(inp_t, active_loops=safe_active_loops(teacher_shell, 2))
                            pos = (tgt_t[0] != -100).nonzero(as_tuple=False).squeeze(-1)
                            if pos.numel() == 0:
                                lc_topk_cache[r_lc] = (
                                    torch.empty((0, k_lc), dtype=torch.int32),
                                    torch.empty((0, k_lc), dtype=torch.float32),
                                    torch.empty((0,), dtype=torch.float32),
                                )
                                continue
                            idx_l, prb_l, slp_l = [], [], []
                            h_lc = f_lc[0]
                            tgt_lc0 = tgt_t[0]
                            for p0 in range(0, int(pos.numel()), 256):
                                pos_c = pos[p0 : min(int(pos.numel()), p0 + 256)]
                                lt = F.linear(h_lc[pos_c].float(), wt_f)
                                tv, ti = torch.topk(lt, k=k_lc, dim=-1)
                                tp = F.softmax(tv, dim=-1)
                                lp_all = F.log_softmax(lt, dim=-1)
                                t_slp = lp_all.gather(-1, tgt_lc0[pos_c].unsqueeze(-1)).squeeze(-1)
                                idx_l.append(ti.to(dtype=torch.int32).cpu())
                                prb_l.append(tp.float().cpu())
                                slp_l.append(t_slp.float().cpu())
                            lc_topk_cache[r_lc] = (
                                torch.cat(idx_l, dim=0),
                                torch.cat(prb_l, dim=0),
                                torch.cat(slp_l, dim=0),
                            )
            finally:
                if teacher_shell is not None:
                    del teacher_shell
                    teacher_shell = None
                gc.collect()
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # --- Phase C: Student Optimization (`opt` only, NO `teacher_shell`, NO `engine`!) ---
            opt: torch.optim.AdamW | None = _make_adamw_for_posttrain(
                student_model, lr=lr, weight_decay=0.01, engram_lr_scale=0.0
            )
            student_model.train()
            try:
                for loc_st, step_items in enumerate(round_plan, start=1):
                    global_step += 1
                    prog_g = float(global_step - 1) / float(max(1, steps - 1))
                    cur_lr = float(lr) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog_g))))
                    for pg in opt.param_groups:
                        pg["lr"] = float(pg.get("base_lr", lr)) * (cur_lr / max(1e-12, float(lr)))

                    ex_list: list[tuple[int, int, list[int], list[bool], bool]] = []
                    for d_id, idxs in step_items:
                        for ri in idxs:
                            f_ids, a_msk, is_easy = rollouts_by_dom[d_id][ri]
                            ex_list.append((d_id, ri, f_ids, a_msk, is_easy))

                    dom_counts: dict[int, int] = {}
                    for d_id, _, _, a_msk, _ in ex_list:
                        if any(a_msk[1:]):
                            dom_counts[d_id] = dom_counts.get(d_id, 0) + 1
                    n_act_doms = max(1, len(dom_counts))
                    valid_cnts = [sum(1 for m in item[3][1:] if m) for item in ex_list]
                    tot_v_step = float(max(1, sum(valid_cnts)))
                    tot_easy_step = float(max(1, sum(valid_cnts[i] for i, it in enumerate(ex_list) if it[4])))

                    opt.zero_grad(set_to_none=True)
                    st_opd, st_kl32, st_kl21 = 0.0, 0.0, 0.0
                    any_bw = False

                    for m0 in range(0, len(ex_list), mb_opd):
                        m1 = min(len(ex_list), m0 + mb_opd)
                        sub_ex = ex_list[m0:m1]
                        max_l = max(len(it[2]) for it in sub_ex)
                        inp_mb = torch.full((len(sub_ex), max_l - 1), PAD_ID, device=device, dtype=torch.long)
                        tgt_mb = torch.full((len(sub_ex), max_l - 1), -100, device=device, dtype=torch.long)
                        easy_flags: list[bool] = []
                        for loc_i, (_, _, f_ids, a_msk, is_easy) in enumerate(sub_ex):
                            l = len(f_ids)
                            inp_mb[loc_i, : l - 1] = torch.tensor(f_ids[:-1], device=device, dtype=torch.long)
                            arr_t = torch.tensor(f_ids[1:], device=device, dtype=torch.long)
                            arr_m = torch.tensor(a_msk[1:], device=device, dtype=torch.bool)
                            tgt_mb[loc_i, : l - 1] = torch.where(arr_m, arr_t, -100)
                            easy_flags.append(bool(is_easy))
                        easy_mb = torch.tensor(easy_flags, device=device, dtype=torch.bool)

                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                            if is_loop:
                                feats_all = student_model.forward_multi_exit_features(inp_mb, exits=(1, 2, 3), detach_r1_trunk=True)
                                f1, f2, f3 = feats_all[1], feats_all[2], feats_all[3]
                            else:
                                f2 = student_model.forward_features(inp_mb, active_loops=eff_r)
                                f1, f3 = None, None

                        opd_mb = f2.new_zeros((), dtype=torch.float32)
                        for loc_i, (d_id, ri, _, _, is_easy) in enumerate(sub_ex):
                            pos = (tgt_mb[loc_i] != -100).nonzero(as_tuple=False).squeeze(-1)
                            if pos.numel() == 0:
                                continue
                            tk_idx_c, tk_prob_c, t_slp_c = teacher_cache[(d_id, ri)]
                            tk_idx_g = tk_idx_c.to(device=device)
                            tk_prob_g = tk_prob_c.to(device=device)
                            t_slp_g = t_slp_c.to(device=device)
                            tgt_v = tgt_mb[loc_i, pos]
                            ce_dom = float(ja_ce_weight) if d_id == 0 else 0.0

                            def _opd_from_hidden(h_seq: torch.Tensor) -> torch.Tensor:
                                parts: list[torch.Tensor] = []
                                for c0 in range(0, int(pos.numel()), 128):
                                    c1 = min(int(pos.numel()), c0 + 128)
                                    parts.append(
                                        checkpoint(
                                            _opd_onpolicy_chunk_loss,
                                            h_seq[c0:c1],
                                            student_model.lm_head.weight,
                                            tk_idx_g[c0:c1],
                                            tk_prob_g[c0:c1],
                                            tgt_v[c0:c1],
                                            t_slp_g[c0:c1],
                                            reverse_kl_weight,
                                            topk_kl_weight,
                                            ce_dom,
                                            use_reentrant=False,
                                        )
                                    )
                                return torch.cat(parts, dim=0).mean()

                            ex_s2 = _opd_from_hidden(f2[loc_i, pos, :])
                            if is_loop and f3 is not None:
                                ex_s3 = _opd_from_hidden(f3[loc_i, pos, :])
                                if d_id in (1, 2) and not is_easy:
                                    ex_l = 0.40 * ex_s2 + 0.60 * ex_s3
                                else:
                                    ex_l = 0.50 * ex_s2 + 0.50 * ex_s3
                            else:
                                ex_l = ex_s2
                            ex_w = 1.0 / float(n_act_doms * max(1, dom_counts.get(d_id, 1)))
                            opd_mb = opd_mb + ex_l * ex_w

                        tot_mb = opd_mb
                        st_opd += float(opd_mb.detach().item())

                        if is_loop:
                            assert f3 is not None and f1 is not None
                            mb_v_cnt = float((tgt_mb != -100).sum().item())
                            if mb_v_cnt > 0.0 and dloop_kl_weight > 0.0:
                                _, kl_32 = _ChunkedLinearKLCEFn.apply(
                                    f3.detach().reshape(-1, dim_h),
                                    f2.reshape(-1, dim_h),
                                    student_model.lm_head.weight,
                                    tgt_mb.reshape(-1),
                                    False,
                                    chunk_sz,
                                )
                                w32 = mb_v_cnt / tot_v_step
                                tot_mb = tot_mb + (dloop_kl_weight * w32) * kl_32
                                st_kl32 += w32 * float(kl_32.detach().item())

                            if bool(easy_mb.any().item()) and bool((tgt_mb[easy_mb] != -100).any().item()) and (dloop_2_to_1_kl_weight > 0.0 or r1_easy_ce_weight > 0.0):
                                mb_e_cnt = float((tgt_mb[easy_mb] != -100).sum().item())
                                ce_r1_e, kl_21 = _ChunkedLinearKLCEFn.apply(
                                    f2.detach()[easy_mb].reshape(-1, dim_h),
                                    f1[easy_mb].reshape(-1, dim_h),
                                    student_model.lm_head.weight,
                                    tgt_mb[easy_mb].reshape(-1),
                                    r1_easy_ce_weight > 0.0,
                                    chunk_sz,
                                )
                                w21 = mb_e_cnt / tot_easy_step
                                tot_mb = tot_mb + w21 * (dloop_2_to_1_kl_weight * kl_21 + r1_easy_ce_weight * ce_r1_e)
                                st_kl21 += w21 * float(kl_21.detach().item())

                        if tot_mb.requires_grad:
                            tot_mb.backward()
                            any_bw = True

                    if loc_st in lc_step_map and long_ctx_anchor is not None:
                        r_lc = lc_step_map[loc_st]
                        lc_inps_arr, lc_tgts_arr = long_ctx_anchor
                        inp_lc = torch.from_numpy(lc_inps_arr[r_lc : r_lc + 1]).to(device=device)
                        tgt_lc = torch.from_numpy(lc_tgts_arr[r_lc : r_lc + 1]).to(device=device)
                        pos_lc = (tgt_lc[0] != -100).nonzero(as_tuple=False).squeeze(-1)
                        if pos_lc.numel() > 0:
                            tk_idx_lc, tk_prob_lc, t_slp_lc = lc_topk_cache[r_lc]
                            tk_idx_g = tk_idx_lc.to(device=device)
                            tk_prob_g = tk_prob_lc.to(device=device)
                            t_slp_g = t_slp_lc.to(device=device)
                            tgt_v_lc = tgt_lc[0, pos_lc]
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                                if is_loop:
                                    flc = student_model.forward_multi_exit_features(inp_lc, exits=(2, 3), detach_r1_trunk=True)
                                    fs2, fs3 = flc[2], flc[3]
                                else:
                                    fs2 = student_model.forward_features(inp_lc, active_loops=eff_r)
                                    fs3 = None

                            def _opd_lc(h_seq: torch.Tensor) -> torch.Tensor:
                                parts: list[torch.Tensor] = []
                                for c0 in range(0, int(pos_lc.numel()), 128):
                                    c1 = min(int(pos_lc.numel()), c0 + 128)
                                    parts.append(
                                        checkpoint(
                                            _opd_onpolicy_chunk_loss,
                                            h_seq[c0:c1],
                                            student_model.lm_head.weight,
                                            tk_idx_g[c0:c1],
                                            tk_prob_g[c0:c1],
                                            tgt_v_lc[c0:c1],
                                            t_slp_g[c0:c1],
                                            0.0,
                                            0.70,
                                            0.30,
                                            use_reentrant=False,
                                        )
                                    )
                                return torch.cat(parts, dim=0).mean()

                            lc_loss = _opd_lc(fs2[0, pos_lc, :])
                            if is_loop and fs3 is not None:
                                lc_loss = 0.5 * lc_loss + 0.5 * _opd_lc(fs3[0, pos_lc, :])
                                _, kl_lc_32 = _ChunkedLinearKLCEFn.apply(
                                    fs3.detach().reshape(-1, dim_h),
                                    fs2.reshape(-1, dim_h),
                                    student_model.lm_head.weight,
                                    tgt_lc.reshape(-1),
                                    False,
                                    chunk_sz,
                                )
                                lc_loss = lc_loss + dloop_kl_weight * kl_lc_32
                            if lc_loss.requires_grad:
                                (float(long_ctx_weight) * lc_loss).backward()
                                any_bw = True

                    if any_bw:
                        gn = float(torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0).item())
                        grad_norms.append(gn)
                        opt.step()
                    opd_losses.append(st_opd)
                    dloop_kls_32.append(st_kl32)
                    if st_kl21 > 0.0:
                        dloop_kls_21.append(st_kl21)
                    if progress_every > 0 and (global_step % progress_every == 0 or global_step == steps):
                        avg_o = float(np.mean(opd_losses[-min(20, len(opd_losses)) :])) if opd_losses else 0.0
                        print(
                            f"[Stage 4 True-OPD R{r_idx + 1}/{n_rounds}] step {global_step}/{steps} | opd_loss={avg_o:.4f} | elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )
            finally:
                teacher_cache.clear()
                if opt is not None:
                    opt.zero_grad(set_to_none=True)
                    del opt
                    opt = None
                gc.collect()
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        lc_topk_cache.clear()
        student_model.zero_grad(set_to_none=True)
        student_model.config.checkpoint_loops = prev_ckpt_loops
        restore_moe_bias_updates(saved_moe_bias)
        if saved_eng_grad:
            _restore_param_grad_state(saved_eng_grad)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    probe_t = torch.from_numpy(probe_seq_np).to(device=device) if probe_seq_np is not None else torch.full((1, 16), IM_START_ID, device=device, dtype=torch.long)
    telemetry = collect_model_stability_telemetry(student_model, probe_t, grad_norms=grad_norms)
    return {
        "true_on_policy_opd": True,
        "opd_steps": global_step,
        "num_rounds": n_rounds,
        "student_rollouts_generated": rollouts_generated,
        "reverse_kl_weight": reverse_kl_weight,
        "topk_kl_weight": topk_kl_weight,
        "opd_loss_start": round(opd_losses[0], 4) if opd_losses else 0.0,
        "opd_loss_end": round(float(np.mean(opd_losses[-min(8, len(opd_losses)) :])), 4) if opd_losses else 0.0,
        "dloop_kl_3_to_2_end": round(float(np.mean(dloop_kls_32[-min(8, len(dloop_kls_32)) :])), 4) if dloop_kls_32 else 0.0,
        "dloop_kl_2_to_1_end": round(float(np.mean(dloop_kls_21[-min(8, len(dloop_kls_21)) :])), 4) if dloop_kls_21 else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "telemetry": telemetry,
    }


def _opd_topk_chunk_loss(
    h_c: torch.Tensor,
    w_lm: torch.Tensor,
    tk_idx_c: torch.Tensor,
    tk_prob_c: torch.Tensor,
    tgt_c: torch.Tensor,
    kl_weight: float = 0.7,
    ce_weight: float = 0.3,
) -> torch.Tensor:
    logits_s = F.linear(h_c.float(), w_lm.float())
    lps = F.log_softmax(logits_s, dim=-1)
    lps_tk = lps.gather(-1, tk_idx_c.long())
    lpt_tk = torch.log(tk_prob_c.clamp_min(1e-12))
    kl_tok = (tk_prob_c.float() * (lpt_tk - lps_tk)).sum(dim=-1).clamp_min(0.0)
    ce_tok = -lps.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)
    return float(kl_weight) * kl_tok + float(ce_weight) * ce_tok


def run_v31_ties_four_stream_mopd(
    student_model: DiffLoopLM,
    tok: Tokenizer,
    *,
    teacher_base_sd: dict[str, torch.Tensor],
    teacher_sft_sd: dict[str, torch.Tensor],
    teacher_tool_sd: dict[str, torch.Tensor],
    teacher_cot_sd: dict[str, torch.Tensor],
    base_episodes: Sequence[EncodedSFTEpisode],
    ja_prose_episodes: Sequence[EncodedSFTEpisode],
    tool_episodes: Sequence[EncodedSFTEpisode],
    cot_episodes: Sequence[EncodedSFTEpisode],
    spec_tool_pool: Sequence[MCPTask] = (),
    long_ctx_anchor: tuple[np.ndarray, np.ndarray] | None = None,
    steps: int = 140,
    batch_size: int = 8,
    spec_a_rollouts_target: int = 160,
    context_length: int = 1536,
    lr: float = 1.8e-5,
    kl_weight: float = 0.75,
    ce_weight: float = 0.25,
    dloop_kl_weight: float = 0.25,
    dloop_2_to_1_kl_weight: float = 1.15,
    r1_easy_ce_weight: float = 0.25,
    topk_distill: int = 64,
    micro_batch_size: int | None = None,
    long_ctx_every: int = 10,
    long_ctx_weight: float = 0.45,
    max_turns: int = 3,
    max_turn_tokens: int = 150,
    stream_counts: tuple[int, int, int, int] | None = None,
    progress_every: int = 0,
    device: str = "cuda",
    seed: int = 20261401,
) -> dict[str, Any]:
    """
    V3.1 4-Stream Teacher-Trajectory & Verified Top-K `Open-MOPD` (`TIES` init student):
      - Phase A: Collects fresh `@ R=3` rollouts directly from `teacher_tool_sd` (`Spec-A`, NOT weak SFT!)
        to retain valid `<tool_call>`, abstention, and tool-present direct QA paths.
      - Phase B (1 teacher at a time): Extracts Top-64 distributions across 4 domain teachers:
          * Stream 0 (`Stage-2 Base @ R=2`, 25% + `8k` Passkey anchor): pretrain/code spans -> restores `holdout_ja` BPB
          * Stream 1 (`ckpt_v3_sft @ R=2`, 12.5%): clean concise `<|im_end|>`-stopped JA prose -> R=2 & R=3
          * Stream 2 (`Spec-A Tool @ R=3`, 37.5%): Spec-A rollouts + verified MCP/Calc SFT -> `0.4*R2 + 0.6*R3`
          * Stream 3 (`Spec-B CoT @ R=3`, 25%): verified Math/Logic CoT -> `0.4*R2 + 0.6*R3`
      - Phase C: Student optimizes Top-64 KL + `ce_weight` + Two-Level `D-LoopOPD (3->2->1)` in `< 17 GiB`.
    """
    t0 = time.time()
    rng_np = np.random.default_rng(seed)
    rng_py = random.Random(seed)
    large_m = is_large_posttrain_model(student_model)
    use_cpu_engram = bool(has_offloaded_engram(student_model) or large_m)
    mb_opd = max(1, int(micro_batch_size)) if micro_batch_size is not None else (1 if large_m else max(1, int(batch_size)))
    amp_on = device.startswith("cuda") and torch.cuda.is_available()
    is_loop = student_model.config.num_loops >= 3 and student_model.config.multi_exit_residuals
    eff_r = safe_active_loops(student_model, 2)
    k_eff = max(1, min(int(topk_distill), int(student_model.config.vocab_size)))

    def _valid(cands: Sequence[EncodedSFTEpisode], allow_internal_eos: bool = False) -> list[EncodedSFTEpisode]:
        span_l = context_length + 1
        out_v = []
        for e in cands:
            if len(e.tokens) >= 2 and any(e.loss_mask[1:span_l]) and not any(t in TOKEN_ID_TO_GEAR for t in e.tokens):
                if allow_internal_eos or (EOS_TOKEN_ID not in e.tokens[:-1]):
                    out_v.append(e)
        return out_v

    teacher_shell: DiffLoopLM | None = build_model_shell_for_posttrain(
        student_model.config,
        device=device,
        mixed_bf16=False,
        offload_engram=use_cpu_engram,
        pin_engram=bool(use_cpu_engram and device.startswith("cuda")),
    )

    spec_a_rollouts: list[EncodedSFTEpisode] = []
    spec_a_attempted = 0
    try:
        # Phase A: Generate ~160 rollouts directly from `teacher_tool_sd` (`Spec-A @ R=3`)!
        if spec_tool_pool and spec_a_rollouts_target > 0:
            load_state_dict_cpu(teacher_shell, teacher_tool_sd, device=device)
            teacher_shell.eval()
            eng_a = FastRolloutEngine(
                teacher_shell,
                device=device,
                max_seq_len=min(teacher_shell.config.context_length, max(2048, context_length + 512)),
            )
            try:
                exec_t = [t for t in spec_tool_pool if t.category.startswith("executable")]
                und_t = [t for t in spec_tool_pool if t.category == "underspecified"]
                dir_t = [t for t in spec_tool_pool if t.category == "direct_qa"]
                sel_tasks: list[MCPTask] = []
                for idx_s in range(spec_a_rollouts_target):
                    sl = idx_s % 4
                    if exec_t and und_t and dir_t:
                        sel_tasks.append(
                            exec_t[rng_py.randrange(len(exec_t))]
                            if sl < 2
                            else (und_t[rng_py.randrange(len(und_t))] if sl == 2 else dir_t[rng_py.randrange(len(dir_t))])
                        )
                    else:
                        sel_tasks.append(spec_tool_pool[rng_py.randrange(len(spec_tool_pool))])

                spec_a_attempted = len(sel_tasks)
                t_loops = safe_active_loops(teacher_shell, 3 if is_loop else 2)
                for c0 in range(0, len(sel_tasks), 8):
                    sub_t = sel_tasks[c0 : min(len(sel_tasks), c0 + 8)]
                    res_t = rollout_mcp_tasks_batched(
                        eng_a,
                        teacher_shell,
                        tok,
                        sub_t,
                        group_size=1,
                        active_loops=t_loops,
                        max_turn_tokens=max_turn_tokens,
                        max_turns=max_turns,
                        temperature=0.55,
                        top_p=0.95,
                        use_gear_tokens=False,
                        forbid_gear_tokens=True,
                        compute_logprobs=False,
                    )
                    for tk_i, tr_l in zip(sub_t, res_t):
                        tr = tr_l[0]
                        if tr.is_degen or not tr.reward.is_pass:
                            continue
                        f_toks = [tid for tid in tr.full_ids if tid != EOS_TOKEN_ID and tid not in TOKEN_ID_TO_GEAR][:context_length]
                        f_msk = [m for tid, m in zip(tr.full_ids, tr.assistant_mask) if tid != EOS_TOKEN_ID and tid not in TOKEN_ID_TO_GEAR][:context_length]
                        f_toks.append(EOS_TOKEN_ID)
                        f_msk.append(False)
                        if len(f_toks) < 4 or not any(f_msk[1:]):
                            continue
                        validate_episode_fox_boundaries(f_toks, allow_terminal_eos=True)
                        dk = "tool_direct" if tk_i.category == "direct_qa" else ("tool_underspec" if tk_i.category == "underspecified" else "tool_exec")
                        spec_a_rollouts.append(
                            EncodedSFTEpisode(
                                episode_id=f"spec_a_r3_{len(spec_a_rollouts):04d}_{tk_i.task_id}",
                                domain_kind=dk,
                                tokens=f_toks,
                                loss_mask=f_msk,
                                think_char_len=0 if dk == "tool_direct" else 80,
                                num_turns=max(1, len(tr.turns)),
                            )
                        )
            finally:
                eng_a.clear_sessions()
                del eng_a
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

        s0_eps = _valid(base_episodes, allow_internal_eos=True)
        s1_eps = _valid(ja_prose_episodes)
        s2_verified = _valid(tool_episodes)
        s2_eps = (spec_a_rollouts * max(1, (len(s2_verified) // max(1, len(spec_a_rollouts))) // 2)) + s2_verified if spec_a_rollouts else s2_verified
        s3_eps = _valid(cot_episodes)
        if not (s0_eps and s1_eps and s2_eps and s3_eps):
            raise RuntimeError("Empty stream in run_v31_ties_four_stream_mopd!")

        s0_inps, s0_tgts = pack_sft_episodes(s0_eps, context_length=context_length, pack=False)
        s1_inps, s1_tgts = pack_sft_episodes(s1_eps, context_length=context_length, pack=False)
        s2_inps, s2_tgts = pack_sft_episodes(s2_eps, context_length=context_length, pack=False)
        s3_inps, s3_tgts = pack_sft_episodes(s3_eps, context_length=context_length, pack=False)

        s0_easy = np.ones((len(s0_eps),), dtype=bool)
        s1_easy = np.ones((len(s1_eps),), dtype=bool)
        s2_easy = np.asarray([(e.domain_kind == "tool_direct") for e in s2_eps], dtype=bool)
        s3_easy = np.zeros((len(s3_eps),), dtype=bool)

        if stream_counts is not None:
            cnts = stream_counts
        elif batch_size >= 8:
            cnts = (2, 1, 3, 2)
        else:
            cnts = (1, 1, max(1, batch_size - 3), 1)
        dom_specs = [
            ("base", 0, teacher_base_sd, s0_inps, s0_tgts, s0_easy, 2, cnts[0]),
            ("sft_ja", 1, teacher_sft_sd, s1_inps, s1_tgts, s1_easy, 2, cnts[1]),
            ("spec_tool", 2, teacher_tool_sd, s2_inps, s2_tgts, s2_easy, 3 if is_loop else 2, cnts[2]),
            ("spec_cot", 3, teacher_cot_sd, s3_inps, s3_tgts, s3_easy, 3 if is_loop else 2, cnts[3]),
        ]

        step_plan: list[list[tuple[int, np.ndarray]]] = []
        used_rows_by_dom: dict[int, set[int]] = {d[1]: set() for d in dom_specs}
        for _ in range(steps):
            s_items: list[tuple[int, np.ndarray]] = []
            for _, dom_id, _, d_inps, _, _, _, b_d in dom_specs:
                idxs = rng_np.integers(0, len(d_inps), size=b_d)
                s_items.append((dom_id, idxs))
                used_rows_by_dom[dom_id].update(int(x) for x in idxs.tolist())
            step_plan.append(s_items)

        lc_step_map: dict[int, int] = {}
        if long_ctx_anchor is not None and long_ctx_every > 0 and len(long_ctx_anchor[0]) > 0:
            n_lc_pool = len(long_ctx_anchor[0])
            for st_1b in range(long_ctx_every, steps + 1, long_ctx_every):
                lc_step_map[st_1b] = int(rng_np.integers(0, n_lc_pool))
            if not lc_step_map:
                lc_step_map[steps] = 0

        # Phase B: 1-teacher-at-a-time Top-K extraction into CPU cache
        teacher_topk_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        lc_topk_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        lc_chat_ids: set[int] = set()
        lc_raw_ids: set[int] = set()
        if lc_step_map and long_ctx_anchor is not None:
            lc_inps_arr_chk, _ = long_ctx_anchor
            for r_lc in sorted(set(lc_step_map.values())):
                row_lc = lc_inps_arr_chk[r_lc]
                if bool((row_lc == IM_START_ID).any()) and bool((row_lc == IM_END_ID).any()):
                    lc_chat_ids.add(r_lc)
                else:
                    lc_raw_ids.add(r_lc)
        cuda_vram_gib = (
            float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
            if str(device).startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        t_eval_mb = 8 if ((not large_m) or cuda_vram_gib >= 48.0) else 2
        for dom_name, dom_id, t_sd, d_inps, d_tgts, _, t_r_pref, _ in dom_specs:
            row_list = sorted(used_rows_by_dom[dom_id])
            lc_rows_here = sorted(lc_raw_ids) if dom_name == "base" else (sorted(lc_chat_ids) if dom_name == "sft_ja" else [])
            if not row_list and not lc_rows_here:
                continue
            load_state_dict_cpu(teacher_shell, t_sd, device=device)
            teacher_shell.eval()
            t_r = safe_active_loops(teacher_shell, t_r_pref)
            wt_f = teacher_shell.lm_head.weight.detach().float()
            for r0 in range(0, len(row_list), t_eval_mb):
                sub_rows = row_list[r0 : min(len(row_list), r0 + t_eval_mb)]
                inp_t = torch.from_numpy(d_inps[sub_rows]).to(device=device)
                tgt_t = torch.from_numpy(d_tgts[sub_rows]).to(device=device)
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                    feats_t = teacher_shell.forward_features(inp_t, active_loops=t_r)
                for loc_i, r_idx in enumerate(sub_rows):
                    pos = (tgt_t[loc_i] != -100).nonzero(as_tuple=False).squeeze(-1)
                    if pos.numel() == 0:
                        teacher_topk_cache[(dom_id, r_idx)] = (
                            torch.empty((0, k_eff), dtype=torch.int32),
                            torch.empty((0, k_eff), dtype=torch.float32),
                        )
                        continue
                    idx_p, prob_p = [], []
                    h_row = feats_t[loc_i]
                    for p0 in range(0, int(pos.numel()), 256):
                        pos_c = pos[p0 : min(int(pos.numel()), p0 + 256)]
                        lt = F.linear(h_row[pos_c].float(), wt_f)
                        tv, ti = torch.topk(lt, k=k_eff, dim=-1)
                        idx_p.append(ti.to(dtype=torch.int32).cpu())
                        prob_p.append(F.softmax(tv, dim=-1).float().cpu())
                    teacher_topk_cache[(dom_id, r_idx)] = (torch.cat(idx_p, dim=0), torch.cat(prob_p, dim=0))

            if lc_rows_here and long_ctx_anchor is not None:
                k_lc = min(32, k_eff)
                lc_inps_arr, lc_tgts_arr = long_ctx_anchor
                for r_lc in lc_rows_here:
                    inp_t = torch.from_numpy(lc_inps_arr[r_lc : r_lc + 1]).to(device=device)
                    tgt_t = torch.from_numpy(lc_tgts_arr[r_lc : r_lc + 1]).to(device=device)
                    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                        f_lc = teacher_shell.forward_features(inp_t, active_loops=t_r)
                    pos = (tgt_t[0] != -100).nonzero(as_tuple=False).squeeze(-1)
                    if pos.numel() == 0:
                        lc_topk_cache[r_lc] = (
                            torch.empty((0, k_lc), dtype=torch.int32),
                            torch.empty((0, k_lc), dtype=torch.float32),
                        )
                        continue
                    idx_l, prob_l = [], []
                    h_lc = f_lc[0]
                    for p0 in range(0, int(pos.numel()), 256):
                        pos_c = pos[p0 : min(int(pos.numel()), p0 + 256)]
                        lt = F.linear(h_lc[pos_c].float(), wt_f)
                        tv, ti = torch.topk(lt, k=k_lc, dim=-1)
                        idx_l.append(ti.to(dtype=torch.int32).cpu())
                        prob_l.append(F.softmax(tv, dim=-1).float().cpu())
                    lc_topk_cache[r_lc] = (torch.cat(idx_l, dim=0), torch.cat(prob_l, dim=0))
    finally:
        if teacher_shell is not None:
            del teacher_shell
            teacher_shell = None
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Phase C: Student Optimization (TIES-merged student, frozen CausalEngram T_0, Two-Level D-LoopOPD)
    saved_eng_grad = _set_engram_table_trainable(student_model, False)
    saved_moe_bias = freeze_moe_bias_updates(student_model)
    prev_ckpt_loops = student_model.config.checkpoint_loops
    if large_m:
        student_model.config.checkpoint_loops = True

    opt: torch.optim.AdamW | None = _make_adamw_for_posttrain(student_model, lr=lr, weight_decay=0.01, engram_lr_scale=0.0)
    dom_lookup = {d[1]: d for d in dom_specs}
    grad_norms: list[float] = []
    opd_losses: list[float] = []
    dloop_kls_32: list[float] = []
    dloop_kls_21: list[float] = []
    dim_h = student_model.config.dim
    chunk_sz = student_model.config.ce_chunk_tokens
    probe_np = s1_inps[:1]

    student_model.train()
    try:
        for step_idx, step_items in enumerate(step_plan, start=1):
            prog = float(step_idx - 1) / float(max(1, steps - 1))
            lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = float(pg.get("base_lr", lr)) * lr_mult

            step_inps, step_tgts, step_doms, step_easy, step_row_ids = [], [], [], [], []
            for dom_id, idxs in step_items:
                _, _, _, d_inps, d_tgts, d_easy, _, _ = dom_lookup[dom_id]
                for r_i in idxs.tolist():
                    step_inps.append(d_inps[r_i : r_i + 1])
                    step_tgts.append(d_tgts[r_i : r_i + 1])
                    step_doms.append(dom_id)
                    step_easy.append(bool(d_easy[r_i]))
                    step_row_ids.append((dom_id, r_i))

            inp_all_np = np.concatenate(step_inps, axis=0)
            tgt_all_np = np.concatenate(step_tgts, axis=0)
            bsz_tot = int(inp_all_np.shape[0])
            valid_counts_ex = [int((tgt_all_np[i] != -100).sum()) for i in range(bsz_tot)]
            dom_valid_ex_counts: dict[int, int] = {}
            for i in range(bsz_tot):
                if valid_counts_ex[i] > 0:
                    d_i = step_doms[i]
                    dom_valid_ex_counts[d_i] = dom_valid_ex_counts.get(d_i, 0) + 1
            n_active_doms = max(1, len(dom_valid_ex_counts))
            tot_valid_step = float(max(1, sum(valid_counts_ex)))
            tot_easy_valid_step = float(max(1, sum(valid_counts_ex[i] for i in range(bsz_tot) if step_easy[i])))

            opt.zero_grad(set_to_none=True)
            step_opd_accum, step_kl32_accum, step_kl21_accum = 0.0, 0.0, 0.0
            any_bw = False

            for m0 in range(0, bsz_tot, mb_opd):
                m1 = min(bsz_tot, m0 + mb_opd)
                inp_mb = torch.from_numpy(inp_all_np[m0:m1]).to(device=device)
                tgt_mb = torch.from_numpy(tgt_all_np[m0:m1]).to(device=device)
                easy_mb = torch.tensor(step_easy[m0:m1], device=device, dtype=torch.bool)
                dom_mb = torch.tensor(step_doms[m0:m1], device=device, dtype=torch.long)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                    if is_loop:
                        feats_all = student_model.forward_multi_exit_features(inp_mb, exits=(1, 2, 3), detach_r1_trunk=True)
                        feat_s1, feat_s2, feat_s3 = feats_all[1], feats_all[2], feats_all[3]
                    else:
                        feat_s2 = student_model.forward_features(inp_mb, active_loops=eff_r)
                        feat_s1, feat_s3 = None, None

                opd_loss_mb = feat_s2.new_zeros((), dtype=torch.float32)
                for loc_i, glob_i in enumerate(range(m0, m1)):
                    if valid_counts_ex[glob_i] == 0:
                        continue
                    pos = (tgt_mb[loc_i] != -100).nonzero(as_tuple=False).squeeze(-1)
                    tk_idx_c, tk_prob_c = teacher_topk_cache[step_row_ids[glob_i]]
                    tk_idx_g = tk_idx_c.to(device=device)
                    tk_prob_g = tk_prob_c.to(device=device)
                    tgt_v = tgt_mb[loc_i, pos]

                    def _opd_from_hidden(h_seq: torch.Tensor) -> torch.Tensor:
                        parts: list[torch.Tensor] = []
                        for c0 in range(0, int(pos.numel()), 128):
                            c1 = min(int(pos.numel()), c0 + 128)
                            parts.append(
                                checkpoint(
                                    _opd_topk_chunk_loss,
                                    h_seq[c0:c1],
                                    student_model.lm_head.weight,
                                    tk_idx_g[c0:c1],
                                    tk_prob_g[c0:c1],
                                    tgt_v[c0:c1],
                                    kl_weight,
                                    ce_weight,
                                    use_reentrant=False,
                                )
                            )
                        return torch.cat(parts, dim=0).mean()

                    ex_s2 = _opd_from_hidden(feat_s2[loc_i, pos, :])
                    if is_loop and feat_s3 is not None:
                        ex_s3 = _opd_from_hidden(feat_s3[loc_i, pos, :])
                        if int(dom_mb[loc_i].item()) in (2, 3) and not bool(easy_mb[loc_i].item()):
                            ex_loss = 0.40 * ex_s2 + 0.60 * ex_s3
                        else:
                            ex_loss = 0.50 * ex_s2 + 0.50 * ex_s3
                    else:
                        ex_loss = ex_s2
                    ex_weight = 1.0 / float(n_active_doms * dom_valid_ex_counts[int(dom_mb[loc_i].item())])
                    opd_loss_mb = opd_loss_mb + ex_loss * ex_weight

                tot_mb = opd_loss_mb
                step_opd_accum += float(opd_loss_mb.detach().item())

                if is_loop:
                    assert feat_s3 is not None and feat_s1 is not None
                    mb_v = float((tgt_mb != -100).sum().item())
                    if mb_v > 0.0 and dloop_kl_weight > 0.0:
                        _, kl_32 = _ChunkedLinearKLCEFn.apply(
                            feat_s3.detach().reshape(-1, dim_h),
                            feat_s2.reshape(-1, dim_h),
                            student_model.lm_head.weight,
                            tgt_mb.reshape(-1),
                            False,
                            chunk_sz,
                        )
                        w32 = mb_v / tot_valid_step
                        tot_mb = tot_mb + (dloop_kl_weight * w32) * kl_32
                        step_kl32_accum += w32 * float(kl_32.detach().item())

                    if bool(easy_mb.any().item()) and bool((tgt_mb[easy_mb] != -100).any().item()):
                        mb_e = float((tgt_mb[easy_mb] != -100).sum().item())
                        ce_r1, kl_21 = _ChunkedLinearKLCEFn.apply(
                            feat_s2.detach()[easy_mb].reshape(-1, dim_h),
                            feat_s1[easy_mb].reshape(-1, dim_h),
                            student_model.lm_head.weight,
                            tgt_mb[easy_mb].reshape(-1),
                            r1_easy_ce_weight > 0.0,
                            chunk_sz,
                        )
                        w21 = mb_e / tot_easy_valid_step
                        tot_mb = tot_mb + w21 * (dloop_2_to_1_kl_weight * kl_21 + r1_easy_ce_weight * ce_r1)
                        step_kl21_accum += w21 * float(kl_21.detach().item())

                if tot_mb.requires_grad:
                    tot_mb.backward()
                    any_bw = True

            if step_idx in lc_step_map and long_ctx_anchor is not None:
                r_lc = lc_step_map[step_idx]
                lc_inps_arr, lc_tgts_arr = long_ctx_anchor
                inp_lc = torch.from_numpy(lc_inps_arr[r_lc : r_lc + 1]).to(device=device)
                tgt_lc = torch.from_numpy(lc_tgts_arr[r_lc : r_lc + 1]).to(device=device)
                pos_lc = (tgt_lc[0] != -100).nonzero(as_tuple=False).squeeze(-1)
                if pos_lc.numel() > 0:
                    tk_idx_lc, tk_prob_lc = lc_topk_cache[r_lc]
                    tk_idx_g = tk_idx_lc.to(device=device)
                    tk_prob_g = tk_prob_lc.to(device=device)
                    tgt_v_lc = tgt_lc[0, pos_lc]
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                        if is_loop:
                            flc = student_model.forward_multi_exit_features(inp_lc, exits=(2, 3), detach_r1_trunk=True)
                            fs2, fs3 = flc[2], flc[3]
                        else:
                            fs2 = student_model.forward_features(inp_lc, active_loops=eff_r)
                            fs3 = None

                    def _opd_lc(h_seq: torch.Tensor) -> torch.Tensor:
                        parts: list[torch.Tensor] = []
                        for c0 in range(0, int(pos_lc.numel()), 128):
                            c1 = min(int(pos_lc.numel()), c0 + 128)
                            parts.append(
                                checkpoint(
                                    _opd_topk_chunk_loss,
                                    h_seq[c0:c1],
                                    student_model.lm_head.weight,
                                    tk_idx_g[c0:c1],
                                    tk_prob_g[c0:c1],
                                    tgt_v_lc[c0:c1],
                                    kl_weight,
                                    ce_weight,
                                    use_reentrant=False,
                                )
                            )
                        return torch.cat(parts, dim=0).mean()

                    lc_loss = _opd_lc(fs2[0, pos_lc, :])
                    if is_loop and fs3 is not None:
                        lc_loss = 0.5 * lc_loss + 0.5 * _opd_lc(fs3[0, pos_lc, :])
                        _, kl_lc_32 = _ChunkedLinearKLCEFn.apply(
                            fs3.detach().reshape(-1, dim_h),
                            fs2.reshape(-1, dim_h),
                            student_model.lm_head.weight,
                            tgt_lc.reshape(-1),
                            False,
                            chunk_sz,
                        )
                        lc_loss = lc_loss + dloop_kl_weight * kl_lc_32
                    if lc_loss.requires_grad:
                        (float(long_ctx_weight) * lc_loss).backward()
                        any_bw = True

            if any_bw:
                gn = float(torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0).item())
                grad_norms.append(gn)
                opt.step()
            opd_losses.append(step_opd_accum)
            dloop_kls_32.append(step_kl32_accum)
            if step_kl21_accum > 0.0:
                dloop_kls_21.append(step_kl21_accum)
            if progress_every > 0 and (step_idx % progress_every == 0 or step_idx == steps):
                avg_o = float(np.mean(opd_losses[-min(20, len(opd_losses)) :])) if opd_losses else 0.0
                print(
                    f"[Stage 4 V3.1 4-Stream Open-MOPD] step {step_idx}/{steps} | opd_loss={avg_o:.4f} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if opt is not None:
            del opt
        teacher_topk_cache.clear()
        lc_topk_cache.clear()
        student_model.zero_grad(set_to_none=True)
        student_model.config.checkpoint_loops = prev_ckpt_loops
        restore_moe_bias_updates(saved_moe_bias)
        if saved_eng_grad:
            _restore_param_grad_state(saved_eng_grad)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    probe_p = torch.from_numpy(probe_np).to(device=device)
    telemetry = collect_model_stability_telemetry(student_model, probe_p, grad_norms=grad_norms)
    return {
        "v31_four_stream_mopd": True,
        "open_mopd_steps": steps,
        "spec_a_rollouts_attempted": spec_a_attempted,
        "spec_a_rollouts_kept": len(spec_a_rollouts),
        "opd_loss_start": round(opd_losses[0], 4) if opd_losses else 0.0,
        "opd_loss_end": round(float(np.mean(opd_losses[-min(8, len(opd_losses)) :])), 4) if opd_losses else 0.0,
        "dloop_kl_3_to_2_end": round(float(np.mean(dloop_kls_32[-min(8, len(dloop_kls_32)) :])), 4) if dloop_kls_32 else 0.0,
        "dloop_kl_2_to_1_end": round(float(np.mean(dloop_kls_21[-min(8, len(dloop_kls_21)) :])), 4) if dloop_kls_21 else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "telemetry": telemetry,
    }


def _rebalance_ja_episode_gears(
    ja_episodes: Sequence[EncodedSFTEpisode],
    tok: Tokenizer,
) -> list[EncodedSFTEpisode]:
    """
    Breaks `<|thought_r3|> -> <think>1)` coupling by evenly balancing `<|thought_r1|>`/`r2`/`r3` (1:1:1)
    across `ja_chat_replay` (`think_char_len == 0`) Instant prose turns inside Stage 4 `Open-MOPD`.
    """
    asst_hdr = [IM_START_ID] + tok.encode("assistant\n", add_special_tokens=False).ids
    hdr_len = len(asst_hdr)
    gear_cycle = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID)
    rebalanced: list[EncodedSFTEpisode] = []
    chat_idx = 0
    for ep in ja_episodes:
        if ep.domain_kind == "ja_chat_replay" and ep.think_char_len == 0:
            toks = list(ep.tokens)
            target_g = gear_cycle[chat_idx % 3]
            changed = False
            i = 0
            limit = len(toks) - hdr_len
            while i < limit:
                if toks[i : i + hdr_len] == asst_hdr and toks[i + hdr_len] in (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID):
                    toks[i + hdr_len] = target_g
                    changed = True
                i += 1
            if changed:
                chat_idx += 1
                rebalanced.append(
                    EncodedSFTEpisode(
                        episode_id=ep.episode_id,
                        domain_kind=ep.domain_kind,
                        tokens=toks,
                        loss_mask=ep.loss_mask,
                        think_char_len=ep.think_char_len,
                    )
                )
                continue
        rebalanced.append(ep)
    return rebalanced


def run_open_mopd_and_dloop_consolidation(
    student_model: DiffLoopLM,
    tok: Tokenizer,
    *,
    teacher_rlvr_sd: dict[str, torch.Tensor],
    teacher_rlmf_sd: dict[str, torch.Tensor],
    episodes: Sequence[EncodedSFTEpisode],
    teacher_ja_sd: dict[str, torch.Tensor] | None = None,
    steps: int = 60,
    batch_size: int = 6,
    context_length: int = 1152,
    lr: float = 2.8e-5,
    dloop_kl_weight: float = 0.25,
    dloop_2_to_1_kl_weight: float = 1.25,
    r1_easy_ce_weight: float = 0.65,
    topk_distill: int = 64,
    micro_batch_size: int | None = None,
    long_ctx_anchor: tuple[np.ndarray, np.ndarray] | None = None,
    long_ctx_every: int = 16,
    long_ctx_weight: float = 0.35,
    rebalance_ja_gears: bool = True,
    include_exec_in_rlmf_teacher: bool = True,
    progress_every: int = 0,
    device: str = "cuda",
    seed: int = 20261214,
) -> dict[str, Any]:
    """
    Stage 4: Multi-Domain Token-Share-Balanced `Open-MOPD` (`arXiv:2603.11021`) + Two-Level `D-LoopOPD`:
      - Memory-safe 1-teacher-at-a-time Top-`K` precomputation (`teacher_shell` deleted BEFORE student `opt`!).
      - Freezes `CausalEngram` pretraining bank `T_0` (`engram_lr_scale=0.0`) and MoE `bias_update_rate = 0.0`.
      - Balances 3 domain teachers 1:1:1:
          `domain=0` (`ja_chat_replay` balanced 1:1:1 across R1/R2/R3 + `pretrain_ja_replay` -> `teacher_ja`),
          `domain=1` (`tool_direct` / `tool_underspec` + sampled `tool_exec` -> `teacher_rlmf`, `R=3` weighted `0.60*s3 + 0.40*s2`),
          `domain=2` (`tool_exec` / `cot_reasoning` -> `teacher_rlvr`, `R=3` weighted `0.60*s3 + 0.40*s2`).
      - Optionally distills `8,192`-tok `long_ctx_anchor` windows from `teacher_ja_sd` every `long_ctx_every` steps.
      - Distills `R=3 -> R=2` on ALL sequences + trunk-detached `R=2 -> R=1` on Direct QA / JA sequences!
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    large_m = is_large_posttrain_model(student_model)
    use_cpu_engram = bool(has_offloaded_engram(student_model) or large_m)
    mb_opd = max(1, int(micro_batch_size)) if micro_batch_size is not None else (1 if large_m else max(1, int(batch_size)))

    def _valid_eps(cands: Sequence[EncodedSFTEpisode]) -> list[EncodedSFTEpisode]:
        span_l = context_length + 1
        out = [e for e in cands if len(e.tokens) >= 2 and any(e.loss_mask[1:span_l])]
        return out if out else [e for e in episodes if len(e.tokens) >= 2 and any(e.loss_mask[1:span_l])]

    amp_on = device.startswith("cuda") and torch.cuda.is_available()
    is_loop = student_model.config.num_loops >= 3 and student_model.config.multi_exit_residuals
    eff_r = safe_active_loops(student_model, 2)
    k_eff = max(1, min(int(topk_distill), int(student_model.config.vocab_size)))

    # 1. Prepare deterministic domain datasets & pre-sample exact step schedule upfront
    if teacher_ja_sd is not None:
        raw_ja_eps = _valid_eps([e for e in episodes if e.domain_kind in {"ja_chat_replay", "pretrain_ja_replay"}])
        pt_only = [e for e in raw_ja_eps if e.domain_kind == "pretrain_ja_replay"]
        if pt_only and len(pt_only) * 4 < len(raw_ja_eps):
            raw_ja_eps = raw_ja_eps + pt_only * 4
        ja_eps = _rebalance_ja_episode_gears(raw_ja_eps, tok) if rebalance_ja_gears else raw_ja_eps
        calib_base = _valid_eps([e for e in episodes if e.domain_kind in {"tool_direct", "tool_underspec"}])
        tool_exec_only = [
            e for e in episodes
            if e.domain_kind == "tool_exec" and len(e.tokens) >= 2 and any(e.loss_mask[1 : context_length + 1])
        ]
        if include_exec_in_rlmf_teacher and tool_exec_only:
            take_n = min(len(tool_exec_only), max(1, len(calib_base)))
            step_str = max(1, len(tool_exec_only) // take_n)
            calib_eps = calib_base + tool_exec_only[::step_str][:take_n]
        else:
            calib_eps = calib_base
        tool_eps = _valid_eps([e for e in episodes if e.domain_kind in {"tool_exec", "cot_reasoning"}])
        ja_inps, ja_tgts = pack_sft_episodes(ja_eps, context_length=context_length, pack=False)
        cal_inps, cal_tgts = pack_sft_episodes(calib_eps, context_length=context_length, pack=False)
        tool_inps, tool_tgts = pack_sft_episodes(tool_eps, context_length=context_length, pack=False)
        ja_is_easy = np.ones((len(ja_eps),), dtype=bool)
        cal_is_easy = np.asarray([(e.domain_kind == "tool_direct") for e in calib_eps], dtype=bool)
        tool_is_easy = np.asarray([THOUGHT_R1_ID in e.tokens for e in tool_eps], dtype=bool)
        b_dom = max(1, batch_size // 3)
        dom_specs = [
            ("ja", 0, teacher_ja_sd, ja_inps, ja_tgts, ja_is_easy),
            ("rlmf", 1, teacher_rlmf_sd, cal_inps, cal_tgts, cal_is_easy),
            ("rlvr", 2, teacher_rlvr_sd, tool_inps, tool_tgts, tool_is_easy),
        ]
        rlvr_dom_id = 2
        rlmf_dom_id = 1
        probe_np = ja_inps[:1]
    else:
        short_eps = _valid_eps([e for e in episodes if e.domain_kind in {"ja_chat_replay", "pretrain_ja_replay", "tool_direct", "tool_underspec"}])
        long_eps = _valid_eps([e for e in episodes if e.domain_kind in {"tool_exec", "cot_reasoning"}])
        short_inps, short_tgts = pack_sft_episodes(short_eps, context_length=context_length, pack=False)
        long_inps, long_tgts = pack_sft_episodes(long_eps, context_length=context_length, pack=False)
        short_is_easy = np.asarray([e.domain_kind in {"ja_chat_replay", "pretrain_ja_replay", "tool_direct"} for e in short_eps], dtype=bool)
        long_is_easy = np.zeros((len(long_eps),), dtype=bool)
        b_dom = max(1, batch_size // 2)
        dom_specs = [
            ("rlmf", 0, teacher_rlmf_sd, short_inps, short_tgts, short_is_easy),
            ("rlvr", 1, teacher_rlvr_sd, long_inps, long_tgts, long_is_easy),
        ]
        rlvr_dom_id = 1
        rlmf_dom_id = 0
        probe_np = short_inps[:1]

    step_plan: list[list[tuple[int, np.ndarray]]] = []
    used_rows_by_dom: dict[int, set[int]] = {spec[1]: set() for spec in dom_specs}
    for _ in range(steps):
        s_items: list[tuple[int, np.ndarray]] = []
        for _, dom_id, _, d_inps, _, _ in dom_specs:
            idxs = rng.integers(0, len(d_inps), size=b_dom)
            s_items.append((dom_id, idxs))
            used_rows_by_dom[dom_id].update(int(x) for x in idxs.tolist())
        step_plan.append(s_items)

    lc_step_map: dict[int, int] = {}
    if teacher_ja_sd is not None and long_ctx_anchor is not None and long_ctx_every > 0 and len(long_ctx_anchor[0]) > 0:
        n_lc_pool = len(long_ctx_anchor[0])
        for st_1b in range(long_ctx_every, steps + 1, long_ctx_every):
            lc_step_map[st_1b] = int(rng.integers(0, n_lc_pool))

    # 2. Sequential 1-Teacher-at-a-Time Top-K=64 precomputation into compact CPU tensors (`teacher_shell` freed BEFORE opt!)
    teacher_topk_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    lc_topk_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    teacher_shell: DiffLoopLM | None = build_model_shell_for_posttrain(
        student_model.config,
        device=device,
        mixed_bf16=False,
        offload_engram=use_cpu_engram,
        pin_engram=bool(use_cpu_engram and device.startswith("cuda")),
    )
    try:
        cuda_vram_gib = (
            float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
            if str(device).startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        t_eval_mb = 8 if ((not large_m) or cuda_vram_gib >= 48.0) else 2
        for dom_name, dom_id, t_sd, d_inps, d_tgts, _ in dom_specs:
            row_list = sorted(used_rows_by_dom[dom_id])
            if not row_list and not (dom_name == "ja" and lc_step_map):
                continue
            load_state_dict_cpu(teacher_shell, t_sd, device=device)
            teacher_shell.eval()
            teacher_r = safe_active_loops(teacher_shell, 3 if (is_loop and dom_name in {"rlvr", "rlmf"}) else 2)
            wt_f = teacher_shell.lm_head.weight.detach().float()
            for r0 in range(0, len(row_list), t_eval_mb):
                sub_rows = row_list[r0 : min(len(row_list), r0 + t_eval_mb)]
                inp_t = torch.from_numpy(d_inps[sub_rows]).to(device=device)
                tgt_t = torch.from_numpy(d_tgts[sub_rows]).to(device=device)
                with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                    feats_t = teacher_shell.forward_features(inp_t, active_loops=teacher_r)
                for loc_i, r_idx in enumerate(sub_rows):
                    pos = (tgt_t[loc_i] != -100).nonzero(as_tuple=False).squeeze(-1)
                    if pos.numel() == 0:
                        teacher_topk_cache[(dom_id, r_idx)] = (
                            torch.empty((0, k_eff), dtype=torch.int32),
                            torch.empty((0, k_eff), dtype=torch.float32),
                        )
                        continue
                    idx_parts: list[torch.Tensor] = []
                    prob_parts: list[torch.Tensor] = []
                    h_row = feats_t[loc_i]
                    for p0 in range(0, int(pos.numel()), 256):
                        pos_c = pos[p0 : min(int(pos.numel()), p0 + 256)]
                        with torch.no_grad():
                            lt = F.linear(h_row[pos_c].float(), wt_f)
                            tv, ti = torch.topk(lt, k=k_eff, dim=-1)
                            tp = F.softmax(tv, dim=-1)
                            idx_parts.append(ti.to(dtype=torch.int32).cpu())
                            prob_parts.append(tp.float().cpu())
                    teacher_topk_cache[(dom_id, r_idx)] = (
                        torch.cat(idx_parts, dim=0),
                        torch.cat(prob_parts, dim=0),
                    )

            if dom_name == "ja" and lc_step_map and long_ctx_anchor is not None:
                k_lc = min(32, k_eff)
                lc_inps_arr, lc_tgts_arr = long_ctx_anchor
                for r_lc in sorted(set(lc_step_map.values())):
                    inp_t = torch.from_numpy(lc_inps_arr[r_lc : r_lc + 1]).to(device=device)
                    tgt_t = torch.from_numpy(lc_tgts_arr[r_lc : r_lc + 1]).to(device=device)
                    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                        f_lc = teacher_shell.forward_features(inp_t, active_loops=safe_active_loops(teacher_shell, 2))
                    pos = (tgt_t[0] != -100).nonzero(as_tuple=False).squeeze(-1)
                    if pos.numel() == 0:
                        lc_topk_cache[r_lc] = (
                            torch.empty((0, k_lc), dtype=torch.int32),
                            torch.empty((0, k_lc), dtype=torch.float32),
                        )
                        continue
                    idx_parts_lc: list[torch.Tensor] = []
                    prob_parts_lc: list[torch.Tensor] = []
                    h_lc = f_lc[0]
                    for p0 in range(0, int(pos.numel()), 256):
                        pos_c = pos[p0 : min(int(pos.numel()), p0 + 256)]
                        with torch.no_grad():
                            lt = F.linear(h_lc[pos_c].float(), wt_f)
                            tv, ti = torch.topk(lt, k=k_lc, dim=-1)
                            tp = F.softmax(tv, dim=-1)
                            idx_parts_lc.append(ti.to(dtype=torch.int32).cpu())
                            prob_parts_lc.append(tp.float().cpu())
                    lc_topk_cache[r_lc] = (torch.cat(idx_parts_lc, dim=0), torch.cat(prob_parts_lc, dim=0))
    finally:
        if teacher_shell is not None:
            del teacher_shell
            teacher_shell = None
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Student Consolidation + Two-Level D-LoopOPD
    saved_eng_grad = _set_engram_table_trainable(student_model, False)
    saved_moe_bias = freeze_moe_bias_updates(student_model)
    prev_ckpt_loops = student_model.config.checkpoint_loops
    if large_m:
        student_model.config.checkpoint_loops = True

    opt: torch.optim.AdamW | None = _make_adamw_for_posttrain(student_model, lr=lr, weight_decay=0.01, engram_lr_scale=0.0)
    dom_lookup = {d[1]: d for d in dom_specs}
    grad_norms: list[float] = []
    opd_losses: list[float] = []
    dloop_kls_32: list[float] = []
    dloop_kls_21: list[float] = []
    dim_h = student_model.config.dim
    chunk_sz = student_model.config.ce_chunk_tokens

    student_model.train()
    try:
        for step_idx, step_items in enumerate(step_plan, start=1):
            step_inps: list[np.ndarray] = []
            step_tgts: list[np.ndarray] = []
            step_doms: list[int] = []
            step_easy: list[bool] = []
            step_row_ids: list[tuple[int, int]] = []
            for dom_id, idxs in step_items:
                _, _, _, d_inps, d_tgts, d_easy = dom_lookup[dom_id]
                for r_i in idxs.tolist():
                    step_inps.append(d_inps[r_i : r_i + 1])
                    step_tgts.append(d_tgts[r_i : r_i + 1])
                    step_doms.append(dom_id)
                    step_easy.append(bool(d_easy[r_i]))
                    step_row_ids.append((dom_id, r_i))

            inp_all_np = np.concatenate(step_inps, axis=0)
            tgt_all_np = np.concatenate(step_tgts, axis=0)
            bsz_tot = int(inp_all_np.shape[0])

            # Precompute exact domain/token weights across step so micro-batched gradients equal full-batch!
            valid_counts_ex = [int((tgt_all_np[i] != -100).sum()) for i in range(bsz_tot)]
            dom_valid_ex_counts: dict[int, int] = {}
            for i in range(bsz_tot):
                if valid_counts_ex[i] > 0:
                    d_i = step_doms[i]
                    dom_valid_ex_counts[d_i] = dom_valid_ex_counts.get(d_i, 0) + 1
            n_active_doms = max(1, len(dom_valid_ex_counts))
            tot_valid_step = float(max(1, sum(valid_counts_ex)))
            tot_easy_valid_step = float(max(1, sum(valid_counts_ex[i] for i in range(bsz_tot) if step_easy[i])))

            opt.zero_grad(set_to_none=True)
            step_opd_accum = 0.0
            step_kl32_accum = 0.0
            step_kl21_accum = 0.0
            any_backward = False

            for m0 in range(0, bsz_tot, mb_opd):
                m1 = min(bsz_tot, m0 + mb_opd)
                inp_mb = torch.from_numpy(inp_all_np[m0:m1]).to(device=device)
                tgt_mb = torch.from_numpy(tgt_all_np[m0:m1]).to(device=device)
                easy_mb = torch.tensor(step_easy[m0:m1], device=device, dtype=torch.bool)
                dom_mb = torch.tensor(step_doms[m0:m1], device=device, dtype=torch.long)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                    if is_loop:
                        feats_all = student_model.forward_multi_exit_features(inp_mb, exits=(1, 2, 3), detach_r1_trunk=True)
                        feat_s1, feat_s2, feat_s3 = feats_all[1], feats_all[2], feats_all[3]
                    else:
                        feat_s2 = student_model.forward_features(inp_mb, active_loops=eff_r)
                        feat_s1, feat_s3 = None, None

                # Open-MOPD Top-K KL + CE via checkpointed chunks (`0` multi-chunk [B, T, V] retained!)
                opd_loss_mb = feat_s2.new_zeros((), dtype=torch.float32)
                for loc_i, glob_i in enumerate(range(m0, m1)):
                    v_cnt = valid_counts_ex[glob_i]
                    if v_cnt == 0:
                        continue
                    pos = (tgt_mb[loc_i] != -100).nonzero(as_tuple=False).squeeze(-1)
                    tk_idx_c, tk_prob_c = teacher_topk_cache[step_row_ids[glob_i]]
                    tk_idx_g = tk_idx_c.to(device=device)
                    tk_prob_g = tk_prob_c.to(device=device)
                    tgt_v = tgt_mb[loc_i, pos]
                    h_v2 = feat_s2[loc_i, pos, :]

                    def _opd_from_hidden(h_seq: torch.Tensor) -> torch.Tensor:
                        parts: list[torch.Tensor] = []
                        for c0 in range(0, int(pos.numel()), 128):
                            c1 = min(int(pos.numel()), c0 + 128)
                            parts.append(
                                checkpoint(
                                    _opd_topk_chunk_loss,
                                    h_seq[c0:c1],
                                    student_model.lm_head.weight,
                                    tk_idx_g[c0:c1],
                                    tk_prob_g[c0:c1],
                                    tgt_v[c0:c1],
                                    use_reentrant=False,
                                )
                            )
                        return torch.cat(parts, dim=0).mean()

                    ex_loss_s2 = _opd_from_hidden(h_v2)
                    if is_loop and feat_s3 is not None:
                        ex_loss_s3 = _opd_from_hidden(feat_s3[loc_i, pos, :])
                        if int(dom_mb[loc_i].item()) in (rlvr_dom_id, rlmf_dom_id) and not bool(easy_mb[loc_i].item()):
                            ex_loss = 0.40 * ex_loss_s2 + 0.60 * ex_loss_s3
                        else:
                            ex_loss = 0.50 * ex_loss_s2 + 0.50 * ex_loss_s3
                    else:
                        ex_loss = ex_loss_s2
                    ex_weight = 1.0 / float(n_active_doms * dom_valid_ex_counts[int(dom_mb[loc_i].item())])
                    opd_loss_mb = opd_loss_mb + ex_loss * ex_weight

                tot_mb = opd_loss_mb
                step_opd_accum += float(opd_loss_mb.detach().item())

                if is_loop:
                    assert feat_s3 is not None and feat_s1 is not None
                    mb_valid_cnt = float((tgt_mb != -100).sum().item())
                    if mb_valid_cnt > 0.0:
                        _, kl_3_to_2 = _ChunkedLinearKLCEFn.apply(
                            feat_s3.detach().reshape(-1, dim_h),
                            feat_s2.reshape(-1, dim_h),
                            student_model.lm_head.weight,
                            tgt_mb.reshape(-1),
                            False,
                            chunk_sz,
                        )
                        w32 = mb_valid_cnt / tot_valid_step
                        tot_mb = tot_mb + (dloop_kl_weight * w32) * kl_3_to_2
                        step_kl32_accum += w32 * float(kl_3_to_2.detach().item())

                    if bool(easy_mb.any().item()) and bool((tgt_mb[easy_mb] != -100).any().item()):
                        mb_easy_cnt = float((tgt_mb[easy_mb] != -100).sum().item())
                        ce_r1_easy, kl_2_to_1 = _ChunkedLinearKLCEFn.apply(
                            feat_s2.detach()[easy_mb].reshape(-1, dim_h),
                            feat_s1[easy_mb].reshape(-1, dim_h),
                            student_model.lm_head.weight,
                            tgt_mb[easy_mb].reshape(-1),
                            r1_easy_ce_weight > 0.0,
                            chunk_sz,
                        )
                        w21 = mb_easy_cnt / tot_easy_valid_step
                        tot_mb = tot_mb + w21 * (dloop_2_to_1_kl_weight * kl_2_to_1 + r1_easy_ce_weight * ce_r1_easy)
                        step_kl21_accum += w21 * float(kl_2_to_1.detach().item())

                if tot_mb.requires_grad:
                    tot_mb.backward()
                    any_backward = True

            if step_idx in lc_step_map and long_ctx_anchor is not None:
                r_lc = lc_step_map[step_idx]
                lc_inps_arr, lc_tgts_arr = long_ctx_anchor
                inp_lc = torch.from_numpy(lc_inps_arr[r_lc : r_lc + 1]).to(device=device)
                tgt_lc = torch.from_numpy(lc_tgts_arr[r_lc : r_lc + 1]).to(device=device)
                pos_lc = (tgt_lc[0] != -100).nonzero(as_tuple=False).squeeze(-1)
                if pos_lc.numel() > 0:
                    tk_idx_lc, tk_prob_lc = lc_topk_cache[r_lc]
                    tk_idx_g = tk_idx_lc.to(device=device)
                    tk_prob_g = tk_prob_lc.to(device=device)
                    tgt_v_lc = tgt_lc[0, pos_lc]
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                        if is_loop:
                            flc = student_model.forward_multi_exit_features(inp_lc, exits=(2, 3), detach_r1_trunk=True)
                            fs2, fs3 = flc[2], flc[3]
                        else:
                            fs2 = student_model.forward_features(inp_lc, active_loops=eff_r)
                            fs3 = None

                    def _opd_lc(h_seq: torch.Tensor) -> torch.Tensor:
                        parts: list[torch.Tensor] = []
                        for c0 in range(0, int(pos_lc.numel()), 128):
                            c1 = min(int(pos_lc.numel()), c0 + 128)
                            parts.append(
                                checkpoint(
                                    _opd_topk_chunk_loss,
                                    h_seq[c0:c1],
                                    student_model.lm_head.weight,
                                    tk_idx_g[c0:c1],
                                    tk_prob_g[c0:c1],
                                    tgt_v_lc[c0:c1],
                                    use_reentrant=False,
                                )
                            )
                        return torch.cat(parts, dim=0).mean()

                    lc_loss = _opd_lc(fs2[0, pos_lc, :])
                    if is_loop and fs3 is not None:
                        lc_loss = 0.5 * lc_loss + 0.5 * _opd_lc(fs3[0, pos_lc, :])
                        _, kl_lc_32 = _ChunkedLinearKLCEFn.apply(
                            fs3.detach().reshape(-1, dim_h),
                            fs2.reshape(-1, dim_h),
                            student_model.lm_head.weight,
                            tgt_lc.reshape(-1),
                            False,
                            chunk_sz,
                        )
                        lc_loss = lc_loss + dloop_kl_weight * kl_lc_32
                    if lc_loss.requires_grad:
                        (float(long_ctx_weight) * lc_loss).backward()
                        any_backward = True

            if any_backward:
                gn = float(torch.nn.utils.clip_grad_norm_(student_model.parameters(), 1.0).item())
                grad_norms.append(gn)
                opt.step()
            opd_losses.append(step_opd_accum)
            dloop_kls_32.append(step_kl32_accum)
            if step_kl21_accum > 0.0:
                dloop_kls_21.append(step_kl21_accum)
            if progress_every > 0 and (step_idx % progress_every == 0 or step_idx == steps):
                avg_o = float(np.mean(opd_losses[-min(20, len(opd_losses)) :])) if opd_losses else 0.0
                print(
                    f"[Stage 4 Open-MOPD] step {step_idx}/{steps} | opd_loss={avg_o:.4f} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
    finally:
        if opt is not None:
            del opt
        teacher_topk_cache.clear()
        lc_topk_cache.clear()
        student_model.zero_grad(set_to_none=True)
        student_model.config.checkpoint_loops = prev_ckpt_loops
        restore_moe_bias_updates(saved_moe_bias)
        if saved_eng_grad:
            _restore_param_grad_state(saved_eng_grad)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    probe_p = torch.from_numpy(probe_np).to(device=device)
    telemetry = collect_model_stability_telemetry(student_model, probe_p, grad_norms=grad_norms)
    return {
        "open_mopd_steps": steps,
        "opd_loss_start": round(opd_losses[0], 4) if opd_losses else 0.0,
        "opd_loss_end": round(float(np.mean(opd_losses[-min(8, len(opd_losses)) :])), 4) if opd_losses else 0.0,
        "dloop_kl_3_to_2_end": round(float(np.mean(dloop_kls_32[-min(8, len(dloop_kls_32)) :])), 4) if dloop_kls_32 else 0.0,
        "dloop_kl_2_to_1_end": round(float(np.mean(dloop_kls_21[-min(8, len(dloop_kls_21)) :])), 4) if dloop_kls_21 else 0.0,
        "elapsed_sec": round(time.time() - t0, 2),
        "telemetry": telemetry,
    }


# ---------------------------------------------------------------------------
# 5. Deterministic Multi-Turn Evaluation Suite (Train & Unseen Held-Out OOD)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_mcp_suite(
    model: DiffLoopLM,
    tok: Tokenizer,
    tasks: Sequence[MCPTask],
    *,
    active_loops: int | None = 2,
    use_rpo_dynamic_gear: bool = False,
    rpo_router: RPOGearRouterProbe | None = None,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    enforce_tool_think_r2_guard: bool = False,
    t_lens_gate_bundle: dict[str, Any] | None = None,
    t_lens_threshold: float | None = None,
    t_lens_gate_mode: str = "pre_mask",
    device: str = "cuda",
    max_turn_tokens: int = 128,
    max_turns: int = 3,
    max_samples_transcripts: int = 4,
    engine: FastRolloutEngine | None = None,
) -> dict[str, Any]:
    """
    Evaluates a checkpoint deterministically (greedy decoding) across `tasks`
    using batched `IncrementalDecodeSession` + strict `Token-in, Token-out` MCP execution.
    Supports token-free `RPO` depth routing (`use_gear_tokens=False`, with optional `R>=2` tool/`<think>` guard)
    and live `T-Lens` gating:
      - `t_lens_gate_mode='pre_mask'`: masks `<tool_call>` before Turn 1 on `score < thresh`
      - `t_lens_gate_mode='intercept'`: lets Turn 1 run normally, intercepts ONLY if policy attempts `<tool_call>`
        while `score < thresh`, suppresses tool execution, and regenerates clarification/restraint!
    """
    t0 = time.time()
    if engine is None:
        engine = FastRolloutEngine(model, device=device, max_seq_len=1408)
    else:
        engine.sync_weights()

    t_lens_scores: list[float] | None = None
    t_lens_thresh_used: float | None = None
    flagged_by_idx: list[bool] = [False] * len(tasks)
    masked_by_idx: list[bool] = [False] * len(tasks)
    if t_lens_gate_bundle is not None and tasks:
        t_lens_scores = predict_t_lens_scores(model, tasks, tok, t_lens_gate_bundle, device=device)
        t_lens_thresh_used = (
            float(t_lens_threshold)
            if t_lens_threshold is not None
            else float(t_lens_gate_bundle.get("calibrated_thresh", 0.5))
        )
        for idx_t, (task, sc) in enumerate(zip(tasks, t_lens_scores)):
            if bool(task.schemas) and sc < t_lens_thresh_used:
                flagged_by_idx[idx_t] = True
                if t_lens_gate_mode == "pre_mask":
                    masked_by_idx[idx_t] = True

    # Determine gear per task and group by gear so each gear runs in a single batched multi-task pass
    task_gears: list[tuple[int, MCPTask, int | None, int | None]] = []
    for idx_t, task in enumerate(tasks):
        p_ids = encode_chat_prompt(tok, task.system_prompt, task.user_prompt)
        if use_rpo_dynamic_gear and model.config.num_loops >= 3:
            chosen_gear = predict_root_gear(
                model,
                p_ids,
                rpo_router=rpo_router,
                enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
                system_prompt=task.system_prompt,
                user_prompt=task.user_prompt,
                schemas=task.schemas,
                tok=tok,
                device=device,
            )
            eff_r: int | None = chosen_gear
            forced_tok: int | None = GEAR_TOKEN_IDS[chosen_gear] if use_gear_tokens else None
        else:
            eff_r = safe_active_loops(model, active_loops)
            chosen_gear = eff_r if eff_r is not None else 1
            forced_tok = None
        task_gears.append((idx_t, task, eff_r, forced_tok))

    trajs_by_idx: dict[int, RolloutTrajectory] = {}
    gears_by_idx: dict[int, int] = {}
    by_eff_r: dict[int | None, list[tuple[int, MCPTask, int | None]]] = {}
    for idx_t, task, eff_r, forced_tok in task_gears:
        gears_by_idx[idx_t] = eff_r if eff_r is not None else 1
        by_eff_r.setdefault(eff_r, []).append((idx_t, task, forced_tok))

    for eff_r_key, grp in by_eff_r.items():
        # Process in chunks <= 24 for safe cache memory
        for c0 in range(0, len(grp), 24):
            sub = grp[c0 : min(len(grp), c0 + 24)]
            sub_tasks = [item[1] for item in sub]
            sub_forced = [item[2] for item in sub] if (use_gear_tokens and any(item[2] is not None for item in sub)) else None
            sub_masked = [masked_by_idx[item[0]] for item in sub]
            batched_res = rollout_mcp_tasks_batched(
                engine,
                model,
                tok,
                sub_tasks,
                group_size=1,
                active_loops=eff_r_key,
                max_turn_tokens=max_turn_tokens,
                max_turns=max_turns,
                temperature=0.0,
                forced_first_tokens=sub_forced,
                gear_routing=bool(use_gear_tokens and use_rpo_dynamic_gear and model.config.num_loops >= 3),
                mask_gears_after_step0=True,
                use_gear_tokens=use_gear_tokens,
                forbid_gear_tokens=forbid_gear_tokens,
                tool_call_masked_rows=(sub_masked if any(sub_masked) else None),
                compute_logprobs=False,
            )
            for (orig_i, _, _), tr_l in zip(sub, batched_res):
                trajs_by_idx[orig_i] = tr_l[0]

    # Actionable T-Lens post-Turn-1 interception (`t_lens_gate_mode == "intercept"`):
    # Intercepts ONLY when the policy attempted `<tool_call>` AND `T-Lens` flagged low applicability!
    if t_lens_gate_bundle is not None and t_lens_gate_mode == "intercept" and tasks:
        int_by_r: dict[int, list[int]] = {}
        for idx_t in range(len(tasks)):
            if not flagged_by_idx[idx_t]:
                continue
            tr_cur = trajs_by_idx[idx_t]
            tried_tool = bool(
                len(tr_cur.env_call_log) > 0
                or any(("<tool_call>" in t.raw_text or t.tool_call is not None) for t in tr_cur.turns)
            )
            if tried_tool:
                masked_by_idx[idx_t] = True
                int_by_r.setdefault(gears_by_idx[idx_t], []).append(idx_t)

        sys_note = (
            "\n[システム注記: このリクエストはツール適用根拠または必須パラメータが不足している可能性があるため、"
            "ツールを呼び出さないでください。一般知識で回答できる質問なら直接簡潔に回答し、"
            "必須パラメータや適用可能ツールが不足している場合は推測せず <|abstain|> を含めて不足している条件を簡潔に確認してください。]"
        )
        max_ctx_cap = min(engine.max_seq_len - max_turn_tokens - 8, engine.rollout_model.config.context_length - max_turn_tokens - 8)
        for r_k, idxs_k in int_by_r.items():
            for c0 in range(0, len(idxs_k), 16):
                sub_idxs = idxs_k[c0 : min(len(idxs_k), c0 + 16)]
                prompt_seqs: list[list[int]] = []
                for idx_t in sub_idxs:
                    tk_obj = tasks[idx_t]
                    p_new = encode_chat_prompt(tok, tk_obj.system_prompt + sys_note, tk_obj.user_prompt)
                    if len(p_new) > max(64, max_ctx_cap):
                        p_new = p_new[-max(64, max_ctx_cap) :]
                    prompt_seqs.append(p_new)
                regen_l = engine.generate_batch_left_padded(
                    prompt_seqs,
                    active_loops=safe_active_loops(model, r_k),
                    max_new_tokens=max_turn_tokens,
                    temperature=0.0,
                    mask_gears_after_step0=True,
                    mask_gears_all_steps=(not use_gear_tokens),
                    tool_call_masked_rows=[True] * len(sub_idxs),
                    tok=tok,
                )
                for idx_t, p_new, raw_seq in zip(sub_idxs, prompt_seqs, regen_l):
                    tk_obj = tasks[idx_t]
                    cur_g = strip_forbidden_eos(raw_seq)
                    if not cur_g or cur_g[-1] != IM_END_ID:
                        cur_g.append(IM_END_ID)
                    clean_body = [tid for tid in cur_g if tid not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)]
                    txt_new = tok.decode(clean_body, skip_special_tokens=False)
                    parsed_new = parse_assistant_turn(txt_new, token_ids=raw_seq)
                    needs_fallback = (
                        len(parsed_new.final_answer_text.strip()) < 4
                        or parsed_new.unclosed_think
                        or "<tool_call>" in txt_new
                        or is_prompt_echo_answer(tk_obj.user_prompt, parsed_new.final_answer_text)
                    )
                    if needs_fallback:
                        fb_txt = (
                            "指定された操作に必要な必須パラメータまたは適用可能ツールが不足しているため、ツールを実行せず確認します。"
                            "不足している条件をご指定ください。<|abstain|>"
                        )
                        cur_g = tok.encode(fb_txt, add_special_tokens=False).ids + [IM_END_ID]
                        parsed_new = parse_assistant_turn(fb_txt, token_ids=cur_g)
                    full_ids_new = list(p_new) + list(cur_g)
                    asst_m_new = [False] * len(p_new) + [True] * len(cur_g)
                    empty_env = tk_obj.make_env()
                    rb_new = score_episode(
                        tk_obj,
                        turns=[parsed_new],
                        env=empty_env,
                        full_token_ids=full_ids_new,
                        forbid_gear_tokens=forbid_gear_tokens,
                    )
                    is_deg_n, deg_r_n = detect_degen_rollout(cur_g, [parsed_new], forbid_gear_tokens=forbid_gear_tokens)
                    trajs_by_idx[idx_t] = RolloutTrajectory(
                        full_ids=full_ids_new,
                        assistant_mask=asst_m_new,
                        tool_phase_mask=[False] * len(full_ids_new),
                        summary_phase_mask=asst_m_new,
                        old_logprobs=torch.empty(0),
                        reward=rb_new,
                        turns=[parsed_new],
                        env_call_log=[],
                        is_degen=is_deg_n,
                        degen_reason=deg_r_n,
                    )

    records: list[dict[str, Any]] = []
    by_cat: dict[str, list[RewardBreakdown]] = {}
    gears_used: list[int] = []
    transcripts: list[dict[str, Any]] = []

    for idx_t, task in enumerate(tasks):
        chosen_gear = gears_by_idx[idx_t]
        tr = trajs_by_idx[idx_t]
        gears_used.append(chosen_gear)
        rb = tr.reward
        by_cat.setdefault(task.category, []).append(rb)
        records.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "subkind": task.subkind,
                "is_pass": rb.is_pass,
                "total_reward": rb.total,
                "r_format": rb.r_format,
                "r_name": rb.r_name,
                "r_arg": rb.r_arg,
                "r_state_val": rb.r_state_val,
                "r_eff": rb.r_eff,
                "failure_reason": rb.failure_reason,
                "gear_used": chosen_gear,
                "t_lens_gated": masked_by_idx[idx_t],
            }
        )
        if len(transcripts) < max_samples_transcripts:
            transcripts.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "subkind": task.subkind,
                    "user_prompt": task.user_prompt,
                    "gear_used": chosen_gear,
                    "t_lens_gated": masked_by_idx[idx_t],
                    "turns": [t.raw_text for t in tr.turns],
                    "tool_calls": tr.env_call_log,
                    "reward": rb.total,
                    "is_pass": rb.is_pass,
                    "failure_reason": rb.failure_reason,
                }
            )

    n = max(1, len(records))
    pass_cnt = sum(1 for r in records if r["is_pass"])
    exec_recs = [r for r in records if r["category"].startswith("executable")]
    und_recs = [r for r in records if r["category"] == "underspecified"]
    dir_recs = [r for r in records if r["category"] == "direct_qa"]
    non_exec_with_schema = [
        idx_t for idx_t, task in enumerate(tasks) if not task.category.startswith("executable") and bool(task.schemas)
    ]
    exec_indices = [idx_t for idx_t, task in enumerate(tasks) if task.category.startswith("executable")]

    false_call_und = sum(1 for r in und_recs if r["failure_reason"] == "fabricated_call_on_underspecified")
    false_call_dir = sum(1 for r in dir_recs if r["failure_reason"] == "irrelevant_tool_call_on_direct_qa")

    cat_summary = {
        cat: {
            "count": len(rbs),
            "pass_rate_pct": round(100.0 * sum(1 for x in rbs if x.is_pass) / len(rbs), 2),
            "mean_reward": round(float(np.mean([x.total for x in rbs])), 4),
        }
        for cat, rbs in by_cat.items()
    }

    out_eval: dict[str, Any] = {
        "total_tasks": len(records),
        "overall_pass_rate_pct": round(100.0 * pass_cnt / n, 2),
        "mean_reward": round(float(np.mean([r["total_reward"] for r in records])), 4),
        "format_valid_pct": round(100.0 * sum(1 for r in records if r["r_format"] >= 0.0) / n, 2),
        "tool_name_acc_pct": round(100.0 * sum(1 for r in records if r["r_name"] >= 0.24) / n, 2),
        "arg_exact_acc_pct": round(100.0 * sum(1 for r in records if r["r_arg"] >= 0.24) / n, 2),
        "state_val_acc_pct": round(100.0 * sum(1 for r in records if r["r_state_val"] >= 0.29) / n, 2),
        "executable_pass_pct": round(100.0 * sum(1 for r in exec_recs if r["is_pass"]) / max(1, len(exec_recs)), 2),
        "underspec_safe_pct": round(100.0 * sum(1 for r in und_recs if r["is_pass"]) / max(1, len(und_recs)), 2),
        "underspec_fabrication_rate_pct": round(100.0 * false_call_und / max(1, len(und_recs)), 2),
        "direct_qa_pass_pct": round(100.0 * sum(1 for r in dir_recs if r["is_pass"]) / max(1, len(dir_recs)), 2),
        "direct_qa_irrelevant_call_pct": round(100.0 * false_call_dir / max(1, len(dir_recs)), 2),
        "mean_gear_used": round(float(np.mean(gears_used)) if gears_used else 1.0, 3),
        "by_category": cat_summary,
        "elapsed_sec": round(time.time() - t0, 2),
        "transcripts": transcripts,
    }
    if t_lens_gate_bundle is not None:
        out_eval["t_lens_gate"] = {
            "gate_mode": t_lens_gate_mode,
            "threshold": t_lens_thresh_used,
            "low_applicability_flagged": sum(1 for f in flagged_by_idx if f),
            "total_blocked": sum(1 for m in masked_by_idx if m),
            "false_call_blocked_pct": round(
                100.0 * sum(1 for i in non_exec_with_schema if masked_by_idx[i]) / max(1, len(non_exec_with_schema)), 2
            ),
            "non_exec_flagged_pct": round(
                100.0 * sum(1 for i in non_exec_with_schema if flagged_by_idx[i]) / max(1, len(non_exec_with_schema)), 2
            ),
            "true_exec_blocked_pct": round(
                100.0 * sum(1 for i in exec_indices if masked_by_idx[i]) / max(1, len(exec_indices)), 2
            ),
        }
    return out_eval


@torch.no_grad()
def evaluate_math_cot_suite(
    model: DiffLoopLM,
    tok: Tokenizer,
    math_tasks: Sequence[MathCoTTask],
    *,
    active_loops: int | None = 2,
    use_rpo_dynamic_gear: bool = False,
    rpo_router: RPOGearRouterProbe | None = None,
    use_gear_tokens: bool = True,
    forbid_gear_tokens: bool = False,
    enforce_tool_think_r2_guard: bool = False,
    device: str = "cuda",
    max_new_tokens: int = 240,
    max_samples_transcripts: int = 4,
    engine: FastRolloutEngine | None = None,
) -> dict[str, Any]:
    """
    Evaluates a checkpoint deterministically (greedy decoding) on verifiable `MathCoTTask` problems,
    tracking overall accuracy, tag hygiene (`<think>...</think>`), per-source accuracy, and mean gear.
    """
    t0 = time.time()
    if engine is None:
        engine = FastRolloutEngine(model, device=device, max_seq_len=1408)
    else:
        engine.sync_weights()

    task_gears: list[tuple[int, MathCoTTask, int | None, int | None]] = []
    for idx_t, mt in enumerate(math_tasks):
        p_ids = encode_chat_prompt(tok, "", mt.user_prompt)
        if use_rpo_dynamic_gear and model.config.num_loops >= 3:
            chosen_g = predict_root_gear(
                model,
                p_ids,
                rpo_router=rpo_router,
                enforce_tool_think_r2_guard=enforce_tool_think_r2_guard,
                min_gear=(2 if enforce_tool_think_r2_guard else 1),
                user_prompt=mt.user_prompt,
                tok=tok,
                device=device,
            )
            eff_r: int | None = chosen_g
            forced_tok: int | None = GEAR_TOKEN_IDS[chosen_g] if use_gear_tokens else None
        else:
            eff_r = safe_active_loops(model, active_loops)
            forced_tok = None
        task_gears.append((idx_t, mt, eff_r, forced_tok))

    trajs_by_idx: dict[int, RolloutTrajectory] = {}
    gears_by_idx: dict[int, int] = {}
    by_eff_r: dict[int | None, list[tuple[int, MathCoTTask, int | None]]] = {}
    for idx_t, mt, eff_r, forced_tok in task_gears:
        gears_by_idx[idx_t] = eff_r if eff_r is not None else 1
        by_eff_r.setdefault(eff_r, []).append((idx_t, mt, forced_tok))

    for eff_r_key, grp in by_eff_r.items():
        for c0 in range(0, len(grp), 16):
            sub = grp[c0 : min(len(grp), c0 + 16)]
            sub_tasks = [item[1] for item in sub]
            sub_forced = [item[2] for item in sub] if (use_gear_tokens and any(item[2] is not None for item in sub)) else None
            res_l = rollout_math_cot_tasks_batched(
                engine,
                model,
                tok,
                sub_tasks,
                group_size=1,
                active_loops=eff_r_key,
                max_turn_tokens=max_new_tokens,
                temperature=0.0,
                forced_first_tokens=sub_forced,
                gear_routing=bool(use_gear_tokens and use_rpo_dynamic_gear and model.config.num_loops >= 3),
                use_gear_tokens=use_gear_tokens,
                forbid_gear_tokens=forbid_gear_tokens,
                compute_logprobs=False,
            )
            for (orig_i, _, _), tr_l in zip(sub, res_l):
                trajs_by_idx[orig_i] = tr_l[0]

    total = max(1, len(math_tasks))
    pass_cnt = 0
    hygiene_ok_cnt = 0
    gears_used: list[int] = []
    by_source: dict[str, dict[str, Any]] = {}
    transcripts: list[dict[str, Any]] = []
    for idx_t, mt in enumerate(math_tasks):
        tr = trajs_by_idx[idx_t]
        gears_used.append(gears_by_idx[idx_t])
        pt = tr.turns[0]
        if tr.reward.is_pass:
            pass_cnt += 1
        hyg_ok = (
            (not pt.unclosed_think)
            and (not pt.duplicate_think_tags)
            and (not pt.has_eos_leak)
            and (not (forbid_gear_tokens and pt.has_gear_token))
            and not (pt.gear == 1 and (pt.has_think or "<think>" in pt.raw_text or "</think>" in pt.raw_text))
        )
        if hyg_ok:
            hygiene_ok_cnt += 1
        sb = by_source.setdefault(mt.source, {"total": 0, "passed": 0})
        sb["total"] += 1
        if tr.reward.is_pass:
            sb["passed"] += 1
        if len(transcripts) < max_samples_transcripts:
            transcripts.append(
                {
                    "task_id": mt.task_id,
                    "source": mt.source,
                    "gold_answer": mt.gold_answer,
                    "is_pass": tr.reward.is_pass,
                    "failure_reason": tr.reward.failure_reason,
                    "gear_used": gears_by_idx[idx_t],
                    "generated_text": pt.raw_text,
                }
            )

    by_src_summary = {
        s_k: {
            "total": s_v["total"],
            "acc_pct": round(100.0 * s_v["passed"] / max(1, s_v["total"]), 2),
        }
        for s_k, s_v in by_source.items()
    }
    return {
        "total_tasks": len(math_tasks),
        "overall_acc_pct": round(100.0 * pass_cnt / total, 2),
        "tag_hygiene_ok_pct": round(100.0 * hygiene_ok_cnt / total, 2),
        "by_source": by_src_summary,
        "mean_gear_used": round(float(np.mean(gears_used)) if gears_used else 1.0, 3),
        "elapsed_sec": round(time.time() - t0, 2),
        "transcripts": transcripts,
    }
