from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import (  # noqa: E402
    DiffLoopConfig,
    DiffLoopLM,
    HybridMuonAdamW,
    chunked_linear_ce,
    count_parameters,
    estimate_diff_loop_flops,
)


def _normalize_messages(rec: dict[str, Any]) -> list[dict[str, str]]:
    if "messages" in rec and isinstance(rec["messages"], list):
        out = []
        for m in rec["messages"]:
            role = str(m.get("role", "")).strip().lower()
            if role in {"human", "user"}:
                role = "user"
            elif role in {"gpt", "assistant", "bot"}:
                role = "assistant"
            content = str(m.get("content", "")).strip()
            if role in {"system", "user", "assistant"} and content:
                out.append({"role": role, "content": content})
        return out

    if "conversations" in rec and isinstance(rec["conversations"], list):
        out = []
        for m in rec["conversations"]:
            frm = str(m.get("from", m.get("role", ""))).strip().lower()
            role = "user" if frm in {"human", "user"} else ("assistant" if frm in {"gpt", "assistant"} else frm)
            val = str(m.get("value", m.get("content", ""))).strip()
            if role in {"system", "user", "assistant"} and val:
                out.append({"role": role, "content": val})
        return out

    instr = str(rec.get("instruction", rec.get("prompt", rec.get("question", "")))).strip()
    inp = str(rec.get("input", rec.get("context", ""))).strip()
    ans = str(rec.get("output", rec.get("response", rec.get("answer", "")))).strip()
    if not instr or not ans:
        return []
    user_text = f"{instr}\n\n{inp}" if inp else instr
    return [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": ans},
    ]


def encode_and_pack_sft_dataset(
    jsonl_path: Path,
    tok: Tokenizer,
    context_length: int,
    *,
    eos_id: int = 2,
    im_start_id: int = 3,
    im_end_id: int = 4,
    pad_id: int = 9,
    pack: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Tokenizes chat conversations into `<|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n...\n<|im_end|><|endoftext|>`
    where ONLY assistant response body tokens + closing `<|im_end|>` (`id=4`) have `loss_mask=True`,
    while `<|endoftext|>` (`id=2`) isolates packed conversations via FoX -80.0 reset without resetting inside multi-turn chat.
    Returns `(inputs_i64 [N, T], targets_i64 [N, T], stats)`.
    """
    if im_end_id == eos_id:
        raise ValueError("im_end_id (4) must be strictly distinct from eos_id (2) so multi-turn history is preserved!")

    nl_ids = tok.encode("\n", add_special_tokens=False).ids
    role_header_cache: dict[str, list[int]] = {}
    for r_name in ("system", "user", "assistant"):
        role_header_cache[r_name] = [im_start_id] + tok.encode(f"{r_name}\n", add_special_tokens=False).ids

    encoded_convs: list[tuple[list[int], list[bool]]] = []
    overlong_fallback: list[tuple[list[int], list[bool]]] = []
    dropped_overlong = 0
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        msgs = _normalize_messages(rec)
        if not any(m["role"] == "assistant" for m in msgs):
            continue

        c_ids: list[int] = []
        c_mask: list[bool] = []
        for t_i, m in enumerate(msgs):
            role = m["role"]
            hdr = role_header_cache[role]
            body = tok.encode(f"{m['content']}\n", add_special_tokens=False).ids + [im_end_id]
            is_asst = role == "assistant"

            c_ids.extend(hdr)
            c_mask.extend([False] * len(hdr))

            c_ids.extend(body)
            c_mask.extend([is_asst] * len(body))

            if t_i + 1 < len(msgs):
                c_ids.extend(nl_ids)
                c_mask.extend([False] * len(nl_ids))

        # Append `<|endoftext|>` (id=2) AFTER `<|im_end|>` to reset FoX across packed conversations
        c_ids.append(eos_id)
        c_mask.append(False)

        if len(c_ids) > context_length + 1:
            dropped_overlong += 1
            t_ids = c_ids[: context_length + 1]
            t_msk = c_mask[: context_length + 1]
            if any(t_msk[1:]):
                overlong_fallback.append((t_ids, t_msk))
            continue
        if any(c_mask[1:]):
            encoded_convs.append((c_ids, c_mask))

    if not encoded_convs and overlong_fallback:
        encoded_convs = overlong_fallback

    if not encoded_convs:
        raise ValueError(f"No valid assistant-supervised SFT conversations found in {jsonl_path}")

    span = context_length + 1
    packed_inps: list[np.ndarray] = []
    packed_tgts: list[np.ndarray] = []
    cur_ids: list[int] = []
    cur_mask: list[bool] = []

    def _flush_chunk(ids_buf: list[int], mask_buf: list[bool]) -> None:
        if not any(mask_buf[1:]):
            return
        pad_needed = span - len(ids_buf)
        if pad_needed > 0:
            ids_full = ids_buf + [pad_id] * pad_needed
            mask_full = mask_buf + [False] * pad_needed
        else:
            ids_full = ids_buf[:span]
            mask_full = mask_buf[:span]
        arr_ids = np.asarray(ids_full, dtype=np.int64)
        arr_mask = np.asarray(mask_full, dtype=bool)
        inp_row = arr_ids[:-1]
        tgt_row = np.where(arr_mask[1:], arr_ids[1:], -100)
        if (tgt_row != -100).any():
            packed_inps.append(inp_row)
            packed_tgts.append(tgt_row)

    if pack:
        for c_ids, c_mask in encoded_convs:
            if len(cur_ids) + len(c_ids) <= span:
                cur_ids.extend(c_ids)
                cur_mask.extend(c_mask)
            else:
                _flush_chunk(cur_ids, cur_mask)
                cur_ids = list(c_ids)
                cur_mask = list(c_mask)
        if cur_ids:
            _flush_chunk(cur_ids, cur_mask)
    else:
        for c_ids, c_mask in encoded_convs:
            _flush_chunk(c_ids, c_mask)

    inps_arr = np.stack(packed_inps)
    tgts_arr = np.stack(packed_tgts)
    sup_toks = int((tgts_arr != -100).sum())
    tot_toks = int(tgts_arr.size)
    stats = {
        "conversations": len(encoded_convs),
        "packed_sequences": int(inps_arr.shape[0]),
        "context_length": context_length,
        "supervised_assistant_tokens": sup_toks,
        "supervised_token_fraction": round(sup_toks / max(1, tot_toks), 4),
    }
    return inps_arr, tgts_arr, stats


@torch.no_grad()
def evaluate_sft(
    model: DiffLoopLM,
    val_inps: np.ndarray,
    val_tgts: np.ndarray,
    batch_size: int,
    device: str,
    use_bf16_amp: bool,
    active_loops: int | None = None,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_valid = 0
    try:
        for start in range(0, len(val_inps), batch_size):
            end = min(len(val_inps), start + batch_size)
            inp = torch.from_numpy(val_inps[start:end]).to(device=device)
            tgt = torch.from_numpy(val_tgts[start:end]).to(device=device)
            valid = int((tgt != -100).sum().item())
            if valid == 0:
                continue
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                feat = model.forward_features(inp, active_loops=active_loops)
                loss = chunked_linear_ce(
                    feat,
                    model.lm_head.weight,
                    tgt,
                    chunk_size=model.config.ce_chunk_tokens,
                    ignore_index=-100,
                )
            total_loss += float(loss.item()) * valid
            total_valid += valid
    finally:
        if was_training:
            model.train()
    return total_loss / max(1, total_valid)


def main() -> None:
    p = argparse.ArgumentParser(description="Assistant-Masked Japanese Q&A Chat SFT for Baseline 12L & Anytime DiffLoopLM.")
    p.add_argument("--init-checkpoint", required=True, help="Pretrained checkpoint (.pt)")
    p.add_argument("--sft-jsonl", required=True, help="Path to sft_ja_qa.jsonl")
    p.add_argument("--tokenizer", required=True, help="Path to DH-MinGram tokenizer.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--context-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--optimizer", default="auto", choices=["auto", "adamw", "muon"])
    p.add_argument("--lr", type=float, default=1.5e-4, help="AdamW SFT peak LR")
    p.add_argument("--muon-lr", type=float, default=0.0025, help="Muon SFT peak LR when --optimizer muon")
    p.add_argument(
        "--engram-lr-mult",
        type=float,
        default=2.0,
        help="LR multiplier on --lr for sparse Engram memory_table (weight_decay=0.0, betas=(0.9,0.99))",
    )
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=25)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--no-pack", action="store_true", help="Keep 1 conversation per sequence starting at pos=0")
    p.add_argument("--compile-model", dest="compile_model", action="store_true", default=None)
    p.add_argument("--no-compile-model", dest="compile_model", action="store_false")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer))

    ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    valid_fields = DiffLoopConfig.__dataclass_fields__
    cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_fields}
    if "engram_orders" in cfg_dict and isinstance(cfg_dict["engram_orders"], list):
        cfg_dict["engram_orders"] = tuple(cfg_dict["engram_orders"])
    cfg_dict["use_chunked_ce"] = True
    cfg = DiffLoopConfig(**cfg_dict)

    raw_model = DiffLoopLM(cfg).to(device=args.device, dtype=torch.float32)
    raw_model.load_state_dict(ckpt["model"], strict=True)

    use_compile = args.device.startswith("cuda") if args.compile_model is None else bool(args.compile_model)
    if use_compile:
        raw_model.compile_blocks()

    eos_id = int(cfg.eos_token_id)
    inps_all, tgts_all, pack_stats = encode_and_pack_sft_dataset(
        Path(args.sft_jsonl),
        tok,
        args.context_length,
        eos_id=eos_id,
        im_start_id=3,
        im_end_id=4,
        pad_id=9,
        pack=not args.no_pack,
    )
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(inps_all))
    inps_all = inps_all[perm]
    tgts_all = tgts_all[perm]

    n_val = min(max(1, len(inps_all) // 20), 64)
    if len(inps_all) > n_val + 1:
        val_inps, val_tgts = inps_all[:n_val], tgts_all[:n_val]
        train_inps, train_tgts = inps_all[n_val:], tgts_all[n_val:]
    else:
        val_inps, val_tgts = inps_all, tgts_all
        train_inps, train_tgts = inps_all, tgts_all

    is_multi_exit_3l = cfg.num_loops >= 3 and cfg.multi_exit_residuals
    resolved_opt = args.optimizer
    if resolved_opt == "auto":
        prev_opt = str(ckpt.get("args", {}).get("optimizer", "adamw"))
        resolved_opt = "muon" if prev_opt in {"muon", "muonh", "muonh_v2", "muonh_true"} else "adamw"

    if resolved_opt == "muon":
        optimizer: HybridMuonAdamW | torch.optim.AdamW = HybridMuonAdamW(
            raw_model,
            muon_lr=args.muon_lr,
            adamw_lr=args.lr,
            adamw_weight_decay=args.weight_decay,
            muon_weight_decay=0.01,
            hyperball=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            engram_lr_mult=args.engram_lr_mult,
        )
    else:
        decay_p: list[torch.nn.Parameter] = []
        nodecay_p: list[torch.nn.Parameter] = []
        engram_tbl_p: list[torch.nn.Parameter] = []
        seen_p: set[int] = set()
        for pn, prm in raw_model.named_parameters():
            if not prm.requires_grad or id(prm) in seen_p:
                continue
            seen_p.add(id(prm))
            if getattr(prm, "_is_engram_table", False):
                engram_tbl_p.append(prm)
            elif prm.ndim < 2 or "out_scale" in pn or "bias" in pn or "norm" in pn:
                nodecay_p.append(prm)
            else:
                decay_p.append(prm)
        sft_adam_groups: list[dict[str, Any]] = [
            {"params": decay_p, "weight_decay": args.weight_decay, "base_lr": args.lr},
            {"params": nodecay_p, "weight_decay": 0.0, "base_lr": args.lr},
        ]
        if engram_tbl_p:
            eng_sft_lr = float(args.lr) * float(args.engram_lr_mult)
            sft_adam_groups.append(
                {
                    "params": engram_tbl_p,
                    "weight_decay": 0.0,
                    "lr": eng_sft_lr,
                    "base_lr": eng_sft_lr,
                    "betas": (0.9, 0.99),
                }
            )
        optimizer = torch.optim.AdamW(
            sft_adam_groups,
            lr=args.lr,
            betas=(0.9, 0.95),
            fused=args.device.startswith("cuda"),
        )

    use_bf16_amp = args.dtype == "bf16" and args.device.startswith("cuda")
    torch.manual_seed(args.seed)
    raw_model.train()
    metrics_path = out_dir / "sft_metrics.jsonl"
    cum_sec = 0.0

    with metrics_path.open("w", encoding="utf-8") as m_fp:
        for step in range(1, args.max_steps + 1):
            if args.warmup_steps > 0 and step <= args.warmup_steps:
                mult = step / float(args.warmup_steps)
            else:
                prog = (step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
                mult = args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

            if isinstance(optimizer, HybridMuonAdamW):
                optimizer.set_lr_multiplier(mult)
            else:
                for g in optimizer.param_groups:
                    g["lr"] = float(g.get("base_lr", args.lr)) * mult

            should_log = step == 1 or (args.log_every > 0 and step % args.log_every == 0) or step == args.max_steps
            optimizer.zero_grad(set_to_none=True)
            t0 = time.time()
            loss_accum = 0.0

            for _ in range(args.grad_accum_steps):
                b_idx = rng.integers(0, len(train_inps), size=args.batch_size)
                inp = torch.from_numpy(train_inps[b_idx]).to(device=args.device, non_blocking=True)
                tgt = torch.from_numpy(train_tgts[b_idx]).to(device=args.device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                    if is_multi_exit_3l:
                        # Jointly align @1, @2, and @3 on assistant response tokens only!
                        eff_mtp = cfg.loop_mtp_weight if cfg.resolved_mtp_mode != "none" else 0.0
                        main_loss, mtp_loss, _ = raw_model.forward_late_varloop_stage2_losses(
                            inp,
                            tgt,
                            r3_ce_weight=0.40,
                            r2_ce_weight=0.35,
                            r1_ce_weight=0.25,
                            r2_kl_weight=0.02,
                            r1_kl_weight=0.02,
                            mtp_weight=eff_mtp,
                        )
                        tot = main_loss + eff_mtp * mtp_loss + raw_model.regularizer_loss()
                    else:
                        feat = raw_model.forward_features(inp)
                        ce_loss, mtp_loss = raw_model.forward_ntp_and_mtp_losses(feat, tgt)
                        tot = ce_loss + cfg.loop_mtp_weight * mtp_loss + raw_model.regularizer_loss()
                (tot / args.grad_accum_steps).backward()
                loss_accum += float(tot.detach().item()) / args.grad_accum_steps

            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            optimizer.step()
            if args.device.startswith("cuda") and should_log:
                torch.cuda.synchronize()
            cum_sec += time.time() - t0

            if should_log:
                rec: dict[str, Any] = {
                    "step": step,
                    "lr_mult": round(mult, 6),
                    "sft_train_loss": round(loss_accum, 5),
                    "elapsed_sft_sec": round(cum_sec, 2),
                }
                if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                    if is_multi_exit_3l:
                        for r_ev in (1, 2, 3):
                            rec[f"sft_val_loss_r{r_ev}"] = round(
                                evaluate_sft(raw_model, val_inps, val_tgts, args.batch_size, args.device, use_bf16_amp, active_loops=r_ev),
                                5,
                            )
                        rec["sft_val_loss"] = rec["sft_val_loss_r2"]
                    else:
                        rec["sft_val_loss"] = round(
                            evaluate_sft(raw_model, val_inps, val_tgts, args.batch_size, args.device, use_bf16_amp),
                            5,
                        )
                print(json.dumps(rec, sort_keys=True), flush=True)
                m_fp.write(json.dumps(rec, sort_keys=True) + "\n")
                m_fp.flush()

    final_sft_path = out_dir / "model-sft-final.pt"
    torch.save(
        {
            "step": args.max_steps,
            "model": raw_model.state_dict(),
            "config": asdict(cfg),
            "args": vars(args),
            "sft_pack_stats": pack_stats,
            "parameters": count_parameters(raw_model),
            "flops": estimate_diff_loop_flops(cfg),
        },
        final_sft_path,
    )
    print(json.dumps({"event": "sft_completed", "checkpoint": str(final_sft_path), "stats": pack_stats}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
