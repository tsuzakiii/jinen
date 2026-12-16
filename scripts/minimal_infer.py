"""
Standalone CPU/CUDA inference & tool-calling CLI for Jinen-2B (1.970B).

Automatically downloads `jinen-2b.pt` and `tokenizer.json` from `tsuza/Jinen-2B`
via `huggingface_hub` when local files are not passed explicitly.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from tokenizers import Tokenizer
import torch

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE / "src", _HERE.parent / "src", _HERE.parents[2] / "src" if len(_HERE.parents) >= 3 else _HERE):
    if (_cand / "diff_loop_llm").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from diff_loop_llm import DiffLoopConfig, DiffLoopLM, IncrementalDecodeSession  # noqa: E402
from diff_loop_llm.mcp_env import (  # noqa: E402
    EOS_TOKEN_ID,
    IM_END_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    encode_chat_prompt,
    format_mcp_system_prompt,
)
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    build_model_shell_for_posttrain,
    load_state_dict_cpu,
)

DEFAULT_HF_REPO = "tsuza/Jinen-2B"
DEFAULT_CKPT_NAMES = ("jinen-2b.pt", "diffloop-v2-moe-2b-v5-instruct.pt")
FORBIDDEN_GEAR_IDS = (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID)


def resolve_artifact(local_hint: str | None, filenames: tuple[str, ...], repo_id: str) -> Path:
    if local_hint:
        p = Path(local_hint)
        if p.exists():
            return p
    for name in filenames:
        cand = _HERE / name
        if cand.exists():
            return cand
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo_id, filename=filenames[0]))


def load_jinen_model(
    ckpt_path: Path,
    *,
    device: str = "cuda",
    offload_engram_to_cpu: bool = False,
) -> DiffLoopLM:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(ckpt["config"])
    valid_fields = DiffLoopConfig.__dataclass_fields__
    cfg_d = {k: v for k, v in raw_cfg.items() if k in valid_fields}
    if isinstance(cfg_d.get("engram_orders"), list):
        cfg_d["engram_orders"] = tuple(int(x) for x in cfg_d["engram_orders"])
    cfg_d["use_chunked_ce"] = True
    cfg = DiffLoopConfig(**cfg_d)

    model = build_model_shell_for_posttrain(
        cfg,
        device=device,
        mixed_bf16=False,
        offload_engram=bool(offload_engram_to_cpu),
        pin_engram=bool(offload_engram_to_cpu and device.startswith("cuda")),
        trainable=False,
    )
    model.config.checkpoint_loops = False
    load_state_dict_cpu(model, ckpt["model"], device=device)
    model.eval()
    del ckpt
    return model


@torch.no_grad()
def generate_reply(
    model: DiffLoopLM,
    tok: Tokenizer,
    *,
    system_prompt: str,
    user_prompt: str,
    active_loops: int = 2,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.0,
    offload_engram_to_cpu: bool = False,
    device: str = "cuda",
) -> str:
    if active_loops not in (1, 2, 3):
        raise ValueError(f"active_loops must be 1, 2, or 3 (got {active_loops})")

    prompt_ids = encode_chat_prompt(tok, system_prompt, user_prompt)
    max_sess_ctx = min(int(model.config.context_length), len(prompt_ids) + int(max_new_tokens) + 32)
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    sess = IncrementalDecodeSession(
        model=model,
        batch_size=1,
        max_seq_len=max_sess_ctx,
        active_loops=int(active_loops),
        dtype=torch.bfloat16 if is_cuda else torch.float32,
        device=device,
        use_cuda_graph=is_cuda,
        offload_engram_to_cpu=bool(offload_engram_to_cpu),
    )
    inp = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    logits = sess.prefill(inp, last_token_only=True)[:, -1, :].float()

    gear_t = torch.tensor(FORBIDDEN_GEAR_IDS, device=device, dtype=torch.long)
    stop_set = {int(IM_END_ID), int(EOS_TOKEN_ID)}
    seen: set[int] = set()
    generated: list[int] = []

    for _ in range(int(max_new_tokens)):
        scores = logits.clone()
        scores.index_fill_(1, gear_t, -1.0e9)
        if repetition_penalty != 1.0 and seen:
            rep_idx = torch.tensor(sorted(seen), device=device, dtype=torch.long)
            vals = scores[0, rep_idx]
            scores[0, rep_idx] = torch.where(vals < 0.0, vals * repetition_penalty, vals / repetition_penalty)
        next_tok = scores.argmax(dim=-1)
        tid = int(next_tok.item())
        if tid in stop_set:
            break
        generated.append(tid)
        seen.add(tid)
        logits = sess.decode_step(next_tok.unsqueeze(0))[:, -1, :].float()

    return tok.decode(generated, skip_special_tokens=True).strip()


def _demo_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "get_weather_forecast",
            "description": "Retrieve current weather forecast for a given city and unit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g., Tokyo"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
        {
            "name": "python_calc",
            "description": "Evaluate an arithmetic expression accurately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression"},
                },
                "required": ["expression"],
            },
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal inference & tool-calling demo for Jinen-2B.")
    ap.add_argument("--repo-id", default=DEFAULT_HF_REPO, help="Hugging Face repo ID for auto-download")
    ap.add_argument("--ckpt", default=None, help="Optional local path to jinen-2b.pt")
    ap.add_argument("--tokenizer", default=None, help="Optional local path to tokenizer.json")
    ap.add_argument("--loops", type=int, default=2, choices=[1, 2, 3], help="Inference loop depth R in {1, 2, 3}")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--offload-engram-to-cpu", action="store_true", help="Keep 0.70B Engram table in pinned host RAM")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--system", default="あなたは自然で正確な日本語で応答するアシスタントです。")
    ap.add_argument("--prompt", default="データベースにインデックスを貼ると検索が速くなる仕組みとトレードオフを簡潔に説明してください。")
    ap.add_argument("--tool-demo", action="store_true", help="Run a multi-tool JSON Schema <tool_call> prompt")
    ap.add_argument("--check-only", action="store_true", help="Validate tokenizer & CLI wiring without loading weights")
    args = ap.parse_args()

    tok_path = resolve_artifact(args.tokenizer, ("tokenizer.json",), args.repo_id)
    tok = Tokenizer.from_file(str(tok_path))
    if args.check_only:
        ids = encode_chat_prompt(tok, args.system, args.prompt)
        print(f"[check-only] tokenizer vocab={tok.get_vocab_size()}, encoded_prompt_len={len(ids)}")
        return

    ckpt_path = resolve_artifact(args.ckpt, DEFAULT_CKPT_NAMES, args.repo_id)
    model = load_jinen_model(
        ckpt_path,
        device=args.device,
        offload_engram_to_cpu=args.offload_engram_to_cpu,
    )
    if args.tool_demo:
        sys_p = format_mcp_system_prompt(_demo_tools(), lang="en")
        user_p = "What is the weather in Tokyo in celsius?"
    else:
        sys_p = args.system
        user_p = args.prompt

    reply = generate_reply(
        model,
        tok,
        system_prompt=sys_p,
        user_prompt=user_p,
        active_loops=args.loops,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        offload_engram_to_cpu=args.offload_engram_to_cpu,
        device=args.device,
    )
    print(f"=== Jinen-2B Output (R={args.loops}) ===\n{reply}")


if __name__ == "__main__":
    main()
