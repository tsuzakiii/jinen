from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
import fnmatch
import gc
import json
import math
from pathlib import Path
import random
import re
import shlex
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diff_loop_llm import DiffLoopConfig, DiffLoopLM, IncrementalDecodeSession  # noqa: E402
from diff_loop_llm.mcp_env import (  # noqa: E402
    EOS_TOKEN_ID,
    GEAR_TOKEN_IDS,
    IM_END_ID,
    IM_START_ID,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    append_tool_observation_tokens,
    encode_chat_prompt,
    format_mcp_system_prompt,
    parse_assistant_turn,
    strip_forbidden_eos,
)
from run_2b_production_posttrain import _load_2b_checkpoint  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Sandboxed Virtual /workspace + Safe Read-Only POSIX bash Emulator
# ---------------------------------------------------------------------------

def build_virtual_workspace() -> dict[str, str]:
    api_lines = [
        "2026-11-10T01:00:01Z INFO  req_id=trc-8801 status=200 upstream=auth-core latency_ms=12 path=/v2/auth/verify",
        "2026-11-10T01:00:04Z INFO  req_id=trc-8802 status=200 upstream=catalog-api latency_ms=19 path=/v2/items",
        "2026-11-10T01:00:09Z WARN  req_id=trc-8803 status=404 upstream=catalog-api latency_ms=8 path=/v2/items/999",
        "2026-11-10T01:01:12Z ERROR req_id=trc-9041 status=502 upstream=billing-svc latency_ms=1840 path=/v2/orders/reconcile",
        "2026-11-10T01:01:15Z ERROR req_id=trc-9042 status=502 upstream=billing-svc latency_ms=2415 path=/v2/orders/reconcile",
        "2026-11-10T01:01:22Z INFO  req_id=trc-9043 status=200 upstream=auth-core latency_ms=14 path=/v2/auth/token",
        "2026-11-10T01:02:03Z ERROR req_id=trc-9044 status=500 upstream=gpu-sched latency_ms=910 path=/v2/cluster/alloc",
        "2026-11-10T01:02:18Z ERROR req_id=trc-9045 status=502 upstream=billing-svc latency_ms=2501 path=/v2/orders/reconcile",
        "2026-11-10T01:02:44Z INFO  req_id=trc-9046 status=200 upstream=telemetry-ing latency_ms=22 path=/v2/metrics",
        "2026-11-10T01:03:05Z ERROR req_id=trc-9047 status=502 upstream=billing-svc latency_ms=1990 path=/v2/orders/reconcile",
        "2026-11-10T01:03:19Z WARN  req_id=trc-9048 status=503 upstream=gpu-sched latency_ms=3005 path=/v2/cluster/alloc",
        "2026-11-10T01:03:50Z INFO  req_id=trc-9049 status=200 upstream=auth-core latency_ms=11 path=/v2/auth/verify",
        "2026-11-10T01:04:11Z ERROR req_id=trc-9050 status=502 upstream=billing-svc latency_ms=2120 path=/v2/orders/reconcile",
        "2026-11-10T01:04:33Z ERROR req_id=trc-9051 status=500 upstream=catalog-api latency_ms=640 path=/v2/items/batch",
        "2026-11-10T01:05:01Z INFO  req_id=trc-9052 status=200 upstream=telemetry-ing latency_ms=16 path=/v2/metrics",
        "2026-11-10T01:05:27Z ERROR req_id=trc-9053 status=502 upstream=billing-svc latency_ms=2330 path=/v2/orders/reconcile",
        "2026-11-10T01:06:00Z INFO  req_id=trc-9054 status=200 upstream=auth-core latency_ms=13 path=/v2/auth/verify",
        "2026-11-10T01:06:15Z INFO  req_id=trc-9055 status=200 upstream=billing-svc latency_ms=37 path=/v2/orders/list",
    ]
    worker_lines = [
        "2026-11-10T00:58:00Z INFO node=node-03 gpus=8 driver=565.57 temp_max_c=64",
        "2026-11-10T01:00:40Z WARN node=node-03 gpu_id=5 temp_c=81 fan_pct=92",
        "2026-11-10T01:01:05Z ERROR node=node-03 job_id=job-7741 reason=CUDA_OOM alloc_mb=24310",
        "2026-11-10T01:01:12Z WARN node=node-03 gpu_id=5 thermal_throttle=true clock_mhz=1410",
        "2026-11-10T01:02:30Z ERROR node=node-03 job_id=job-7748 reason=NCCL_TIMEOUT rank=3",
        "2026-11-10T01:04:00Z INFO node=node-03 recovered_job=job-7750 status=running",
    ]
    cluster_cfg = {
        "cluster_name": "kuroshio-prod-02",
        "primary_region": "ap-tokyo-1",
        "failover_region": "ap-osaka-1",
        "gateway_port": 9443,
        "admin_socket_port": 19090,
        "max_retries": 4,
        "timeout_ms": 2500,
        "rate_limit_rps": 420,
        "node_pools": {
            "h100_8x": {"nodes": 12, "gpus_per_node": 8, "vram_gb": 80},
            "rtx4090_edge": {"nodes": 6, "gpus_per_node": 4, "vram_gb": 24},
        },
    }
    feature_yaml = (
        "runtime:\n"
        "  engram_offload: true\n"
        "  max_active_loops: 3\n"
        "  canary_ratio: 0.15\n"
        "  kv_quantization: fp8_disabled\n"
        "ownership:\n"
        "  team: sre-jp\n"
        "  oncall_channel: '#kuroshio-alerts'\n"
    )
    sensor_csv = "\n".join([
        "sensor_id,zone,temp_c,voltage_v,status",
        "SNS-101,tokai-north,41.2,12.1,OK",
        "SNS-104,tokai-north,43.8,12.0,OK",
        "SNS-202,seto-west,52.1,11.9,OK",
        "SNS-215,seto-west,68.4,11.8,WARN",
        "SNS-308,kitakyushu,47.0,12.2,OK",
        "SNS-409,tokai-bay,94.2,10.7,CRITICAL",
        "SNS-412,tokai-bay,59.5,11.9,OK",
        "SNS-501,hokkaido-e,38.9,12.1,OK",
    ])
    billing_csv = "\n".join([
        "dept,instances,unit_cost_jpy,usage_hours",
        "nlp-research,4,480,120",
        "vision-edge,2,320,150",
        "speech-lab,3,400,80",
        "infra-ops,2,250,200",
    ])
    release_md = (
        "# リリースノート v2.5.0 (2026-11-05)\n\n"
        "- 対応 Python バージョン: `>= 3.11`（3.10以下は非推奨）\n"
        "- 推奨エッジメモリ上限: `14 GiB`（Engram CPUオフロード有効時 `4.5 GiB`）\n"
        "- 変更点: `/v2/orders/reconcile` にべき等性キー `idempotency_token` を必須化。\n"
        "- マイグレーションフラグ: `--enable-loop-guard --max-loops 3`\n"
    )
    postmortem_md = (
        "# 障害報告 PM-202611 (billing-svc 502 増加)\n\n"
        "- 発生日時: 2026-11-10 01:01〜01:18 UTC（合計ダウン影響時間: 17 分）\n"
        "- 対象エンドポイント: `/v2/orders/reconcile`\n"
        "- 直接原因 PR: `#482`（接続プール上限の計算ミスにより 2500ms タイムアウトが多発）\n"
        "- 暫定対処: PR `#485` にてロールバック済み。代表トレースID: `trc-9042`\n"
    )
    router_py = (
        "DEFAULT_LOOP_CAP = 3\n"
        "FALLBACK_PORT = 18080\n"
        "HEARTBEAT_SEC = 15\n"
        "ROUTE_TABLE = {\n"
        "    '/v2/auth': 'auth-core',\n"
        "    '/v2/orders': 'billing-svc',\n"
        "    '/v2/cluster': 'gpu-sched',\n"
        "}\n"
    )
    health_py = (
        "ENDPOINT = '/healthz/deep'\n"
        "INTERVAL_SECONDS = 15\n"
        "MIN_FREE_VRAM_MIB = 1280\n"
    )
    deploy_sh = "#!/usr/bin/env bash\npython -m service.main --port 9443 --workers 4\n"
    readme_md = (
        "# Kuroshio Platform Workspace\n"
        "- Logs: `/workspace/logs/api_gateway.log`, `/workspace/logs/worker_node03.log`\n"
        "- Configs: `/workspace/configs/cluster_prod.json`, `/workspace/configs/feature_flags.yaml`\n"
        "- Data CSV: `/workspace/data/q4_sensor_telemetry.csv`, `/workspace/data/monthly_billing.csv`\n"
        "- Docs: `/workspace/docs/release_notes_ja.md`, `/workspace/docs/incident_postmortem_202611.md`\n"
        "- Source: `/workspace/src/router_cfg.py`, `/workspace/src/health_check.py`\n"
    )
    return {
        "/workspace/README.md": readme_md,
        "/workspace/logs/api_gateway.log": "\n".join(api_lines) + "\n",
        "/workspace/logs/worker_node03.log": "\n".join(worker_lines) + "\n",
        "/workspace/configs/cluster_prod.json": json.dumps(cluster_cfg, indent=2, ensure_ascii=False) + "\n",
        "/workspace/configs/feature_flags.yaml": feature_yaml,
        "/workspace/data/q4_sensor_telemetry.csv": sensor_csv + "\n",
        "/workspace/data/monthly_billing.csv": billing_csv + "\n",
        "/workspace/docs/release_notes_ja.md": release_md,
        "/workspace/docs/incident_postmortem_202611.md": postmortem_md,
        "/workspace/src/router_cfg.py": router_py,
        "/workspace/src/health_check.py": health_py,
        "/workspace/scripts/deploy_prod.sh": deploy_sh,
        "/workspace/.env.example": "LOG_LEVEL=INFO\nENV_NAME=production\n",
    }


def _resolve_vfs_path(raw: str) -> str:
    p = raw.strip().replace("\\", "/")
    if not p or p == ".":
        return "/workspace"
    if p.startswith("/workspace"):
        norm = p
    elif p.startswith("/"):
        norm = "/workspace" + p
    elif p.startswith("./"):
        norm = "/workspace/" + p[2:]
    else:
        norm = "/workspace/" + p
    parts: list[str] = []
    for seg in norm.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if parts and parts != ["workspace"]:
                parts.pop()
        else:
            parts.append(seg)
    res = "/" + "/".join(parts)
    if not res.startswith("/workspace"):
        return "/workspace"
    return res


def _split_shell_pipes(cmd: str) -> list[str]:
    segs: list[str] = []
    buf: list[str] = []
    q: str | None = None
    esc = False
    for ch in cmd:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if ch == "\\" and q != "'":
            buf.append(ch)
            esc = True
            continue
        if ch in ("'", '"'):
            q = None if q == ch else (ch if q is None else q)
            buf.append(ch)
            continue
        if ch == "|" and q is None:
            segs.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if buf:
        segs.append("".join(buf).strip())
    return [s for s in segs if s]


def exec_sandbox_bash(command: str, vfs: dict[str, str]) -> dict[str, Any]:
    cmd = str(command or "").strip()
    if not cmd:
        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": "bash: empty command"}
    if any(tok in cmd for tok in (">", ";", "&&", "||", "$(", "`")):
        return {
            "ok": False,
            "exit_code": 1,
            "stdout": "",
            "stderr": "bash: write redirection, command chaining, or command substitution disabled in read-only sandbox (use single pipeline '|')",
        }

    all_files = sorted(vfs.keys())
    all_dirs = sorted(
        {"/workspace"}
        | {"/".join(f.split("/")[:i]) for f in all_files for i in range(3, len(f.split("/")))}
    )

    def _expand_targets(arg_list: list[str]) -> list[str]:
        out_t: list[str] = []
        for a in arg_list:
            rp = _resolve_vfs_path(a)
            if "*" in rp or "?" in rp:
                matched = [f for f in all_files if fnmatch.fnmatch(f, rp)]
                out_t.extend(matched if matched else [rp])
            else:
                out_t.append(rp)
        return out_t

    pipe_parts = _split_shell_pipes(cmd)
    stdin_txt = ""
    for part in pipe_parts:
        try:
            tokens = shlex.split(part)
        except ValueError as e:
            return {"ok": False, "exit_code": 2, "stdout": "", "stderr": f"bash: parse error: {e}"}
        if not tokens:
            continue
        prog, args = tokens[0], tokens[1:]

        if prog == "pwd":
            stdin_txt = "/workspace\n"
            continue

        if prog == "echo":
            stdin_txt = " ".join(args) + "\n"
            continue

        if prog == "ls":
            long_fmt = False
            rec = False
            show_all = False
            targets: list[str] = []
            for a in args:
                if a.startswith("-") and len(a) > 1:
                    if "l" in a:
                        long_fmt = True
                    if "R" in a:
                        rec = True
                    if "a" in a:
                        show_all = True
                else:
                    targets.append(a)
            if not targets:
                targets = ["/workspace"]
            lines_out: list[str] = []
            for t in _expand_targets(targets):
                if t in vfs:
                    lines_out.append(f"-r--r--r-- 1 sre sre {len(vfs[t]):6d} {t}" if long_fmt else t)
                elif t in all_dirs:
                    prefix = t.rstrip("/") + "/"
                    if rec:
                        items = [f for f in all_files if f.startswith(prefix)]
                    else:
                        child_dirs = sorted(
                            {
                                prefix + f[len(prefix) :].split("/", 1)[0] + "/"
                                for f in all_files
                                if f.startswith(prefix) and "/" in f[len(prefix) :]
                            }
                        )
                        child_files = [
                            f
                            for f in all_files
                            if f.startswith(prefix) and "/" not in f[len(prefix) :]
                        ]
                        items = child_dirs + child_files
                    for it in items:
                        base_n = it.rstrip("/").rsplit("/", 1)[-1]
                        if base_n.startswith(".") and not show_all:
                            continue
                        if long_fmt:
                            sz = len(vfs[it]) if it in vfs else 4096
                            kind = "d" if it.endswith("/") else "-"
                            lines_out.append(f"{kind}r--r--r-- 1 sre sre {sz:6d} {it}")
                        else:
                            lines_out.append(it)
                else:
                    return {"ok": False, "exit_code": 2, "stdout": "", "stderr": f"ls: cannot access '{t}': No such file or directory"}
            stdin_txt = ("\n".join(lines_out) + "\n") if lines_out else ""
            continue

        if prog == "find":
            root_d = "/workspace"
            name_pat: str | None = None
            type_f: str | None = None
            i = 0
            while i < len(args):
                a = args[i]
                if not a.startswith("-") and i == 0:
                    root_d = _resolve_vfs_path(a)
                elif a == "-name" and i + 1 < len(args):
                    i += 1
                    name_pat = args[i]
                elif a == "-type" and i + 1 < len(args):
                    i += 1
                    type_f = args[i]
                i += 1
            cands: list[str] = []
            if type_f != "f":
                cands.extend([d for d in all_dirs if d == root_d or d.startswith(root_d.rstrip("/") + "/")])
            if type_f != "d":
                cands.extend([f for f in all_files if f == root_d or f.startswith(root_d.rstrip("/") + "/")])
            if name_pat:
                cands = [c for c in cands if fnmatch.fnmatch(c.rsplit("/", 1)[-1], name_pat)]
            stdin_txt = ("\n".join(sorted(set(cands))) + "\n") if cands else ""
            continue

        if prog == "cat":
            files_a = [a for a in args if not a.startswith("-")]
            if not files_a:
                continue
            parts_cat: list[str] = []
            for rp in _expand_targets(files_a):
                if rp not in vfs:
                    return {"ok": False, "exit_code": 1, "stdout": "", "stderr": f"cat: {rp}: No such file or directory"}
                parts_cat.append(vfs[rp])
            stdin_txt = "".join(parts_cat)
            continue

        if prog in {"head", "tail"}:
            n_lines = 10
            files_a: list[str] = []
            i = 0
            while i < len(args):
                a = args[i]
                if a == "-n" and i + 1 < len(args):
                    i += 1
                    try:
                        n_lines = int(args[i])
                    except ValueError:
                        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": f"{prog}: invalid count '{args[i]}'"}
                elif a.startswith("-") and a[1:].isdigit():
                    n_lines = int(a[1:])
                elif not a.startswith("-"):
                    files_a.append(a)
                i += 1
            src_txt = stdin_txt
            if files_a:
                buf_c = []
                for rp in _expand_targets(files_a):
                    if rp not in vfs:
                        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": f"{prog}: {rp}: No such file"}
                    buf_c.append(vfs[rp])
                src_txt = "".join(buf_c)
            ls_lines = src_txt.splitlines()
            sel = ls_lines[:n_lines] if prog == "head" else (ls_lines[-n_lines:] if n_lines > 0 else [])
            stdin_txt = ("\n".join(sel) + "\n") if sel else ""
            continue

        if prog in {"grep", "egrep", "fgrep"}:
            ign_case = False
            line_num = False
            cnt_only = False
            invert = False
            fixed = prog == "fgrep"
            word_match = False
            pos_args: list[str] = []
            pat_explicit: str | None = None
            i = 0
            while i < len(args):
                a = args[i]
                if a in ("-e", "--regexp") and i + 1 < len(args):
                    i += 1
                    pat_explicit = args[i]
                elif a.startswith("-") and len(a) > 1:
                    if "i" in a:
                        ign_case = True
                    if "n" in a:
                        line_num = True
                    if "c" in a:
                        cnt_only = True
                    if "v" in a:
                        invert = True
                    if "F" in a:
                        fixed = True
                    if "w" in a:
                        word_match = True
                else:
                    pos_args.append(a)
                i += 1
            if pat_explicit is None:
                if not pos_args:
                    return {"ok": False, "exit_code": 2, "stdout": "", "stderr": "grep: missing pattern"}
                pat = pos_args[0]
                file_args = pos_args[1:]
            else:
                pat = pat_explicit
                file_args = pos_args
            re_flags = re.IGNORECASE if ign_case else 0
            pat_esc = re.escape(pat) if fixed else pat
            if word_match:
                pat_esc = rf"\b(?:{pat_esc})\b"
            try:
                rx = re.compile(pat_esc, re_flags)
            except re.error:
                rx = re.compile(re.escape(pat), re_flags)

            sources: list[tuple[str | None, str]] = []
            if file_args:
                for rp in _expand_targets(file_args):
                    if rp not in vfs:
                        return {"ok": False, "exit_code": 2, "stdout": "", "stderr": f"grep: {rp}: No such file"}
                    sources.append((rp if len(file_args) > 1 else None, vfs[rp]))
            else:
                sources.append((None, stdin_txt))

            out_g: list[str] = []
            for label, txt_s in sources:
                hits_g: list[str] = []
                for idx_l, ln in enumerate(txt_s.splitlines(), start=1):
                    m = bool(rx.search(ln))
                    if invert:
                        m = not m
                    if m:
                        pref = f"{label}:" if label else ""
                        if line_num:
                            pref += f"{idx_l}:"
                        hits_g.append(f"{pref}{ln}")
                if cnt_only:
                    pref_c = f"{label}:" if label else ""
                    out_g.append(f"{pref_c}{len(hits_g)}")
                else:
                    out_g.extend(hits_g)
            stdin_txt = ("\n".join(out_g) + "\n") if out_g else ""
            continue

        if prog == "wc":
            f_l = "-l" in args
            f_w = "-w" in args
            f_c = "-c" in args
            if not (f_l or f_w or f_c):
                f_l = f_w = f_c = True
            file_args = [a for a in args if not a.startswith("-")]
            if file_args:
                rows_wc: list[str] = []
                for rp in _expand_targets(file_args):
                    if rp not in vfs:
                        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": f"wc: {rp}: No such file"}
                    s = vfs[rp]
                    vals = []
                    if f_l:
                        vals.append(str(len(s.splitlines())))
                    if f_w:
                        vals.append(str(len(s.split())))
                    if f_c:
                        vals.append(str(len(s.encode("utf-8"))))
                    rows_wc.append(f"{' '.join(vals)} {rp}")
                stdin_txt = "\n".join(rows_wc) + "\n"
            else:
                vals = []
                if f_l:
                    vals.append(str(len(stdin_txt.splitlines())))
                if f_w:
                    vals.append(str(len(stdin_txt.split())))
                if f_c:
                    vals.append(str(len(stdin_txt.encode("utf-8"))))
                stdin_txt = " ".join(vals) + "\n"
            continue

        if prog == "sort":
            rev = "-r" in args
            num = "-n" in args
            uniq_s = "-u" in args
            ls_lns = stdin_txt.splitlines()
            if uniq_s:
                ls_lns = list(dict.fromkeys(ls_lns))
            if num:
                def _num_k(x: str) -> float:
                    m = re.search(r"[-+]?\d+(?:\.\d+)?", x)
                    return float(m.group(0)) if m else 0.0
                ls_lns.sort(key=_num_k, reverse=rev)
            else:
                ls_lns.sort(reverse=rev)
            stdin_txt = ("\n".join(ls_lns) + "\n") if ls_lns else ""
            continue

        if prog == "uniq":
            cnt_u = "-c" in args
            out_u: list[str] = []
            prev: str | None = None
            run_c = 0
            for ln in stdin_txt.splitlines():
                if ln == prev:
                    run_c += 1
                else:
                    if prev is not None:
                        out_u.append(f"{run_c:7d} {prev}" if cnt_u else prev)
                    prev = ln
                    run_c = 1
            if prev is not None:
                out_u.append(f"{run_c:7d} {prev}" if cnt_u else prev)
            stdin_txt = ("\n".join(out_u) + "\n") if out_u else ""
            continue

        if prog == "cut":
            delim = "\t"
            fields_s = "1"
            file_args = []
            i = 0
            while i < len(args):
                a = args[i]
                if a == "-d" and i + 1 < len(args):
                    i += 1
                    delim = args[i]
                elif a.startswith("-d") and len(a) > 2:
                    delim = a[2:]
                elif a == "-f" and i + 1 < len(args):
                    i += 1
                    fields_s = args[i]
                elif a.startswith("-f") and len(a) > 2:
                    fields_s = a[2:]
                elif not a.startswith("-"):
                    file_args.append(a)
                i += 1
            src = "".join(vfs[_resolve_vfs_path(f)] for f in file_args if _resolve_vfs_path(f) in vfs) if file_args else stdin_txt
            f_idxs = [max(1, int(x)) - 1 for x in fields_s.split(",") if x.strip().isdigit()]
            out_cut = []
            for ln in src.splitlines():
                cols = ln.split(delim)
                picked = [cols[idx] for idx in f_idxs if idx < len(cols)]
                out_cut.append(delim.join(picked))
            stdin_txt = ("\n".join(out_cut) + "\n") if out_cut else ""
            continue

        if prog == "awk":
            delim: str | None = None
            prog_txt = ""
            file_args = []
            i = 0
            while i < len(args):
                a = args[i]
                if a == "-F" and i + 1 < len(args):
                    i += 1
                    delim = args[i]
                elif a.startswith("-F") and len(a) > 2:
                    delim = a[2:]
                elif not prog_txt and not a.startswith("-"):
                    prog_txt = a
                elif not a.startswith("-"):
                    file_args.append(a)
                i += 1
            src = "".join(vfs[_resolve_vfs_path(f)] for f in file_args if _resolve_vfs_path(f) in vfs) if file_args else stdin_txt
            col_idxs = [int(m) for m in re.findall(r"\$(\d+)", prog_txt)]
            if col_idxs:
                out_awk = []
                for ln in src.splitlines():
                    cols = ln.split(delim) if delim is not None else ln.split()
                    vals = [ln if c == 0 else (cols[c - 1] if c - 1 < len(cols) else "") for c in col_idxs]
                    out_awk.append(" ".join(vals))
                stdin_txt = ("\n".join(out_awk) + "\n") if out_awk else ""
                continue
            return {"ok": False, "exit_code": 2, "stdout": "", "stderr": "awk: only column '$N' selection supported in sandbox"}

        if prog == "sed":
            src_args = [a for a in args if not a.startswith("-") and not re.match(r"^\d+(?:,\d+)?p$", a)]
            pat_s = next((a for a in args if re.match(r"^\d+(?:,\d+)?p$", a)), "")
            src = "".join(vfs[_resolve_vfs_path(f)] for f in src_args if _resolve_vfs_path(f) in vfs) if src_args else stdin_txt
            if pat_s:
                nums = [int(x) for x in pat_s[:-1].split(",")]
                lo = nums[0] - 1
                hi = nums[-1]
                sel = src.splitlines()[lo:hi]
                stdin_txt = ("\n".join(sel) + "\n") if sel else ""
                continue
            return {"ok": False, "exit_code": 2, "stdout": "", "stderr": "sed: only line print '-n A,Bp' supported in sandbox"}

        return {
            "ok": False,
            "exit_code": 127,
            "stdout": "",
            "stderr": f"bash: {prog}: command not available in read-only sandbox (supported: ls, cat, head, tail, grep, wc, find, sort, uniq, cut, awk, sed, echo, pwd)",
        }

    return {"ok": True, "exit_code": 0, "stdout": stdin_txt[:2400], "stderr": ""}


# ---------------------------------------------------------------------------
# 2. Bilingual Knowledge Corpus & BM25-like web_search / web_open
# ---------------------------------------------------------------------------

def _cjk_and_word_tokens(text: str) -> list[str]:
    s = str(text or "").lower()
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s)
    cjk_seqs = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", s)
    bigrams: list[str] = []
    for seq in cjk_seqs:
        if len(seq) == 1:
            bigrams.append(seq)
        else:
            bigrams.extend(seq[i : i + 2] for i in range(len(seq) - 1))
            if len(seq) >= 3:
                bigrams.extend(seq[i : i + 3] for i in range(len(seq) - 2))
    return words + bigrams


def build_web_corpus() -> dict[str, dict[str, str]]:
    docs = [
        # --- 8 Real-World Factual Articles + Real-World Distractors ---
        ("doc_akashi", "明石海峡大橋の構造と諸元", "https://ref.jp.example/bridge/akashi-kaikyo",
         "明石海峡大橋は兵庫県神戸市と淡路島を結ぶ世界有数の吊り橋で、1998年4月5日に供用開始された。全長は3,911m、中央支間長（主塔間の距離）は1,991mであり、主塔の高さは海面上298.3mに達する。設計風速は毎秒46m（60m基準）に耐えるトラス補剛桁を採用している。"),
        ("doc_seto", "瀬戸大橋と本四連絡橋", "https://ref.jp.example/bridge/seto-ohashi",
         "瀬戸大橋は岡山県児島と香川県坂出を結ぶ道路鉄道併用橋群で、1988年4月10日に開通した。南備讃瀬戸大橋の中央支間長は1,100mである。"),
        ("doc_seikan", "青函トンネルの設計概要", "https://ref.jp.example/tunnel/seikan",
         "青函トンネルは本州と北海道を津軽海峡の海底下で結ぶ鉄道トンネルで、1988年3月13日に開業した。総延長は53.85km（53,850m）で、そのうち海底部は23.30km、最深部は海面下240mである。"),
        ("doc_kanetsu", "関越トンネルの道路構造", "https://ref.jp.example/tunnel/kanetsu",
         "関越トンネルは群馬県みなかみ町と新潟県湯沢町を結ぶ関越自動車道の長大道路トンネルで、下り線延長11,055m（上り線10,926m）である。"),
        ("doc_fugaku", "スーパーコンピュータ「富岳」システム諸元", "https://ref.jp.example/hpc/fugaku",
         "理化学研究所のスーパーコンピュータ「富岳（Fugaku）」はArmv8.2-AベースのプロセッサA64FX（48計算コア＋4アシスタントコア、HBM2 32GiB）を搭載し、総計算ノード数は158,976ノード、総コア数は7,630,848コアに及ぶ。2020年から4期連続でTOP500世界1位を獲得した。"),
        ("doc_biwa", "琵琶湖および日本の河川・湖沼統計", "https://ref.jp.example/geo/japan-lakes-rivers",
         "日本の主要地形指標：富士山の標高は3,776m、日本最長河川の信濃川（千曲川を含む）の全長は367kmである。また日本最大の湖である琵琶湖の面積は670.25平方キロメートル（貯水量約275億立方メートル）と公表されている。"),
        ("doc_shinkansen", "東海道新幹線の軌道と技術標準", "https://ref.jp.example/rail/shinkansen",
         "1964年10月1日に開業した東海道新幹線の軌間（レール間の幅）は標準軌の1,435mm（在来線狭軌1,067mmと異なる）であり、電化方式は交流25,000V・60Hz（富士川以西/東京側含む60Hz統一）である。"),
        ("doc_slim", "小型月着陸実証機 SLIM と はやぶさ2", "https://ref.jp.example/space/jaxa-slim-hayabusa2",
         "JAXAの小型月着陸実証機SLIMは2024年1月20日（JST）に月面へのピンポイント着陸に成功し、目標地点から約55mの誤差精度を達成した。また小惑星探査機はやぶさ2は2014年12月3日に打ち上げられ、リュウグウから約5.4gのサンプルを回収して2020年12月に地球へ帰還した。"),
        ("doc_light_nist", "SI Units & Fundamental Physical Constants", "https://ref.en.example/physics/constants",
         "By international SI definition (2019 redefinition), the exact speed of light in vacuum c is 299,792,458 m/s. Standard atmospheric boiling point of liquid nitrogen (N2 at 101.325 kPa) is 77.36 K (-195.79 degC). Planck constant h is 6.62607015e-34 J*s."),
        ("doc_jwst_nasa", "James Webb Space Telescope Orbital Mechanics", "https://ref.en.example/space/jwst",
         "The James Webb Space Telescope (JWST) was launched on December 25, 2021 and orbits the Sun-Earth second Lagrange point (L2), roughly 1.5 million km (930,000 miles) beyond Earth's orbit. Earlier, the Hubble Space Telescope launched in April 1990 into a ~540 km low Earth orbit."),
        ("doc_ocean_depth", "Bathymetry of Mariana Trench", "https://ref.en.example/ocean/challenger-deep",
         "Challenger Deep in the Mariana Trench is the deepest known point in Earth's seabed, measured at approximately 10,929 meters (10,924-10,935 m across modern multi-beam surveys)."),
        ("doc_skytree", "東京スカイツリーと麻布台ヒルズ", "https://ref.jp.example/tower/skytree",
         "東京都墨田区の東京スカイツリーの高さは634mであり、東京タワーの333mの約1.9倍にあたる。麻布台ヒルズ森JPタワーの高さは325.2mである。"),
        # --- 24 Technical Document / Composite / Distractor Corpus Articles ---
        ("doc_kuro_lfp", "Kuroshio-LFP4800 産業用蓄電池モジュール仕様書", "https://docs.kuroshio.example/hw/lfp4800",
         "Kuroshio-LFP4800（2026年改訂第3版）は定格電圧51.2V、公称容量95Ah（定格電力量4,864Wh）、連続最大放電電流120A、ラウンドトリップ効率94.5%のリン酸鉄リチウム電池ユニットである。1ラックあたり最大6台直並列でき、重量は1台あたり46.5kg、メーカー保証サイクル数は6,200回（DOD80%条件）。"),
        ("doc_kuro_nmc_dist", "Kuroshio-NMC3200 旧世代モジュール仕様書 (非推奨)", "https://docs.kuroshio.example/hw/nmc3200",
         "旧型Kuroshio-NMC3200は公称電力量3,200Wh、保証サイクル2,800回の三元系モジュールで、新規データセンター導入は終了した。"),
        ("doc_michibiki_ka", "Michibiki-Optic-Ka 光・Ka帯ハイブリッド中継リンク設計", "https://docs.aero.example/sat/michibiki-ka",
         "静止衛星リンクMichibiki-Optic-Ka（プロトコル仕様書 Rev.4.2）は下りKa帯中心周波数28.4GHz、標準符号化レート3/4 LDPC、FECオーバーヘッド込みの実効スループットはトランスポンダ1本あたり412Mbps、晴天時EIRP余裕は7.8dBと規定されている。"),
        ("doc_tokyo_gpu_tariff", "ap-tokyo GPUクラウド 2026年度時間従量料金表", "https://cloud.jp.example/pricing/ap-tokyo-2026",
         "2026年10月改定の ap-tokyo リージョン単価：H100-80GBオンデマンド単価は 1GPUあたり毎時 445円、RTX4090-24GB単価は 1GPUあたり毎時 115円。72時間以上の連続予約にはノード単位で12%の長時間予約割引が適用され、さらに別途ストレージ利用料として1TBあたり月額2,400円がかかる（税抜）。"),
        ("doc_osaka_gpu_dist", "ap-osaka GPUクラウド 2025年度旧料金表 (アーカイブ)", "https://cloud.jp.example/pricing/ap-osaka-2025",
         "2025年旧 ap-osaka 料金：H100単価 510円/h、A100単価 290円/h。2026年4月に新体系へ移行済み。"),
        ("doc_setouchi_freight", "瀬戸内コールドチェーン物流 2026年配送料金規定", "https://logistics.jp.example/tariff/setouchi-2026",
         "瀬戸内コールドチェーン（冷蔵-5℃便）の基本配送料は 1個口 1,680円、重量超過加算は15kgを超えた分について1kgごとに140円を加算する。ただし1回の出荷が5個口以上の場合、合計金額（基本料＋重量加算）に8%のまとめ割を適用したうえで、別途保険料一律450円を最後に加算する。"),
        ("doc_kitakyushu_solar", "北九州市・次世代事業所太陽光設備補助金要綱 2026", "https://city.example.jp/energy/solar-2026",
         "2026年度の北九州市法人向け高効率太陽光補助制度（制度コード KQ-SOL-26）：定格発電出力1kWあたり38,000円を補助し、上限額は1事業所あたり240万円とする。蓄電池（4kWh以上）を併設する場合は蓄電池定格kWhあたり15,000円が追加加算される。"),
        ("doc_quicloop", "QuicLoop RPC プロトコル技術仕様 (Draft-12)", "https://ietf-sim.example/rfc/quicloop-d12",
         "QuicLoop Draft-12は多重化ストリーム上でループ状態ベクトルを転送する軽量プロトコルで、ヘッダ固定長は24バイト、初期輻輳ウィンドウ(IW)は14パケット、最大ペイロードMTUは1,380バイト、キープアライブ標準間隔は28秒に固定されている。"),
        ("doc_engramstore", "EngramStore-v3 メモリハイアラーキ仕様", "https://sys.example/docs/engramstore-v3",
         "EngramStore-v3は2-gramおよび3-gramハッシュによるホストメモリ参照テーブルで、行次元をD_eng=768、マルチヘッド数をH=8、ブロック射影ランクを64と定義する。PCIe Gen4 x16Pinned転送時のレイテンシ予算は1トークンあたり最大0.38ミリ秒。"),
        ("doc_tokai_rail_energy", "東海貨物新幹線 回生ブレーキ効率調査レポート 2026", "https://railtech.jp.example/report/tokai-regen-2026",
         "2026年8月の実証試験（試験ID: TKR-88）では、16両編成の回生電力回収率は平均34.2%、1運行（東京-新大阪間515km）あたりの純消費電力量は7,450kWh、ピーク回生電力は4.8MWであった。"),
        ("doc_med_sensor_cal", "Biomed-Pulse O2センサー 校正証明書 BS-992", "https://med.example/cal/bs-992",
         "型式 Biomed-Pulse Pro（校正番号 BS-992）：SpO2基準70%-100%範囲での許容二乗平均誤差(Arms)は1.45%以下、サンプリング周波数は250Hz、ゼロ点ドリフト補正係数は k_zero = 0.0182 %/℃（基準温度25℃）である。"),
        ("doc_hakata_water", "博多港海水平均塩分・淡水化プラント運用基準 2026", "https://infra.jp.example/desal/hakata-2026",
         "博多湾逆浸透(RO)淡水化プラント第3系列の設計回収率は46.5%、原水圧力は6.4MPa、造水1立方メートルあたりの電力原単位は3.18kWh、日最大造水能力は42,000立方メートルである。"),
        ("doc_py_compiler_bench", "EdgePy-JIT 2.4 Benchmark Report (ARM64)", "https://perf.en.example/bench/edgepy-24",
         "In the EdgePy-JIT 2.4 suite measured on Cortex-X4 @ 3.2GHz, JSON parser throughput reached 614 MB/s, geometric-mean speedup over CPython 3.13 was 4.35x, and resident JIT code cache cap defaults to 96 MiB."),
        ("doc_cryo_qec", "CryoCMOS Surface-Code Controller Spec (QEC-7)", "https://quantum.en.example/spec/qec-7",
         "The QEC-7 cryo-controller operates at a 4.2 K stage with a static power dissipation of 1.85 mW per physical qubit channel and supports distance-9 surface-code syndrome decoding in 410 nanoseconds per cycle."),
        ("doc_aerogrid_wind", "Nordic Offshore Wind Substation HVDC Loss Audit 2026", "https://energy.en.example/wind/hvdc-2026",
         "The Skagerrak-Nordic 1.4 GW +/-525 kV HVDC converter station measured a no-load loss of 3.2 MW and full-load total conversion loss of 0.78% per converter terminal over 185 km of subsea cable."),
        ("doc_foundry_n2", "NanoFoundry N2-Logic Standard Cell Datasheet", "https://semi.en.example/n2/cell-rev3",
         "NanoFoundry N2-Logic (Rev.3) achieves 312 MTr/mm2 nominal SRAM/logic blended density at 0.68 V nominal VDD, gate pitch 45 nm, and minimum metal pitch 18 nm."),
        # Additional distractors
        ("doc_kuro_2024_old", "Kuroshio プラットフォーム 2024年度保守案内", "https://docs.kuroshio.example/archive/maint-2024",
         "2024年度の定例メンテナンスは終了済み。現行仕様は2026年改訂ドキュメントを参照してください。"),
        ("doc_quic_rfc9000", "Standard IETF QUIC RFC 9000 Summary", "https://ietf-sim.example/rfc/9000",
         "Standard QUIC RFC 9000 initial UDP datagram size is at least 1200 bytes; 0-RTT handshake requires cached transport parameters."),
        ("doc_solar_2024_dist", "北九州市 太陽光補助金 2024年度実績まとめ", "https://city.example.jp/energy/solar-2024",
         "2024年度（受付終了）は1kWあたり29,000円、上限180万円であった。最新制度は KQ-SOL-26 を参照。"),
        ("doc_engram_v1_dist", "EngramStore-v1 実験メモ", "https://sys.example/docs/engramstore-v1",
         "旧世代v1プロトタイプはD_eng=256、H=4のみ対応していた。"),
    ]
    return {
        did: {"doc_id": did, "title": title, "url": url, "content": content}
        for did, title, url, content in docs
    }


def exec_web_search(query: str, corpus: dict[str, dict[str, str]], top_k: int = 4) -> dict[str, Any]:
    q_toks = _cjk_and_word_tokens(query)
    if not q_toks:
        return {"ok": False, "error": "empty query", "results": []}
    q_set = set(q_toks)
    scored: list[tuple[float, dict[str, str]]] = []
    for doc in corpus.values():
        t_toks = set(_cjk_and_word_tokens(doc["title"]))
        c_toks = set(_cjk_and_word_tokens(doc["content"]))
        score = 2.8 * len(q_set & t_toks) + 1.0 * len(q_set & c_toks)
        # Boost exact substring hits for ASCII numbers/model tags
        for w in re.findall(r"[A-Za-z0-9]{2,}", query):
            if w.lower() in doc["title"].lower():
                score += 4.0
            elif w.lower() in doc["content"].lower():
                score += 2.0
        if score > 0.0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    res = [
        {
            "doc_id": d["doc_id"],
            "title": d["title"],
            "snippet": d["content"][:150] + ("..." if len(d["content"]) > 150 else ""),
            "score": round(sc, 2),
        }
        for sc, d in scored[:top_k]
    ]
    return {"ok": True, "query": query, "results": res}


def exec_web_open(doc_id: str, corpus: dict[str, dict[str, str]]) -> dict[str, Any]:
    did = str(doc_id or "").strip()
    doc = corpus.get(did)
    if doc is None:
        return {"ok": False, "error": f"unknown doc_id '{did}' (call web_search first to get valid doc_id)"}
    return {"ok": True, "doc_id": doc["doc_id"], "title": doc["title"], "url": doc["url"], "content": doc["content"]}


# ---------------------------------------------------------------------------
# 3. Safe AST python_calc Evaluator
# ---------------------------------------------------------------------------

_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "int": int,
    "float": float,
    "pow": pow,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
    "math": math,
}

_SAFE_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: +a,
}


def _eval_ast_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str)):
            return node.value
        raise ValueError("Unsupported constant")
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_MATH_FUNCS:
            return _SAFE_MATH_FUNCS[node.id]
        raise ValueError(f"Unknown name '{node.id}'")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(el, env) for el in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        lv = _eval_ast_node(node.left, env)
        rv = _eval_ast_node(node.right, env)
        if isinstance(node.op, ast.Pow) and isinstance(rv, (int, float)) and abs(rv) > 1000:
            raise ValueError("Exponent too large")
        return _SAFE_OPS[type(node.op)](lv, rv)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast_node(node.operand, env))
    if isinstance(node, ast.Attribute):
        base = _eval_ast_node(node.value, env)
        if base is math and not node.attr.startswith("_") and hasattr(math, node.attr):
            return getattr(math, node.attr)
        raise ValueError(f"Forbidden attribute '{node.attr}'")
    if isinstance(node, ast.Call):
        fn = _eval_ast_node(node.func, env)
        if not callable(fn):
            raise ValueError("Not callable")
        args = [_eval_ast_node(a, env) for a in node.args]
        kwargs = {kw.arg: _eval_ast_node(kw.value, env) for kw in node.keywords if kw.arg}
        return fn(*args, **kwargs)
    raise ValueError(f"Unsupported syntax {type(node).__name__}")


def exec_python_calc(expression: str) -> dict[str, Any]:
    expr = str(expression or "").strip()
    if not expr:
        return {"ok": False, "error": "empty expression"}
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    try:
        tree = ast.parse(expr, mode="exec")
    except SyntaxError as e:
        return {"ok": False, "error": f"syntax error: {e.msg}"}
    if not tree.body or len(tree.body) > 12:
        return {"ok": False, "error": "invalid statement count"}
    local_env: dict[str, Any] = {}
    last_val: Any = None
    try:
        for stmt in tree.body:
            if isinstance(stmt, ast.Expr):
                last_val = _eval_ast_node(stmt.value, local_env)
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                last_val = _eval_ast_node(stmt.value, local_env)
                local_env[stmt.targets[0].id] = last_val
            else:
                return {"ok": False, "error": "only assignments and arithmetic expressions allowed"}
        if isinstance(last_val, float):
            if abs(last_val - round(last_val)) < 1e-9:
                last_val = int(round(last_val))
            else:
                last_val = round(last_val, 8)
        return {"ok": True, "result": last_val}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ---------------------------------------------------------------------------
# 4. 64-Task Benchmark Suite + Deterministic Verifier
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Read-only POSIX shell in /workspace supporting ls, find, cat, head, tail, grep, wc, sort, uniq, cut, awk, sed, pwd, and pipelines '|'.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command to run in /workspace"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the indexed bilingual web and technical specification corpus. Returns top matching doc_id, title, and snippet.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search keywords or entity name"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_open",
            "description": "Open and read the full content of a document returned by web_search using its doc_id.",
            "parameters": {
                "type": "object",
                "properties": {"doc_id": {"type": "string", "description": "Document ID from web_search results"}},
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_calc",
            "description": "Evaluate exact arithmetic and math formulas safely in Python (supports +, -, *, /, //, %, **, sum, round, min, max, sqrt, log, etc.).",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Mathematical Python expression"}},
                "required": ["expression"],
            },
        },
    },
]

FLAT_TOOL_SCHEMAS: list[dict[str, Any]] = [t["function"] for t in OPENAI_TOOL_SCHEMAS]


@dataclass
class BenchTask:
    task_id: str
    category: str  # "A_knowledge" | "B_bash" | "C_quant" | "D_composite" | "D_restraint"
    subkind: str
    lang: str
    user_prompt: str
    gold_number: float | None = None
    rel_tol: float = 1e-3
    abs_tol: float = 0.0
    expected_keywords_all: list[str] = field(default_factory=list)
    expected_keywords_any: list[str] = field(default_factory=list)
    expected_min_calls: int = 0
    expected_max_calls: int = 6
    allow_closed_book: bool = False
    is_restraint: bool = False


def build_benchmark_64_tasks() -> list[BenchTask]:
    tasks: list[BenchTask] = [
        # --- Category A: Knowledge QA (16 tasks: 8 real-world + 8 corpus-specific; evaluated BOTH Closed-Book & +Tools) ---
        BenchTask("A01_akashi", "A_knowledge", "real_world_ja", "ja",
                  "明石海峡大橋の中央支間長（メートル）はいくつですか？数値と単位で簡潔に答えてください。",
                  gold_number=1991.0, abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A02_seikan", "A_knowledge", "real_world_ja", "ja",
                  "青函トンネルの全長は何キロメートル（km）ですか？小数第2位までの数値で答えてください。",
                  gold_number=53.85, abs_tol=0.05, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A03_fugaku", "A_knowledge", "real_world_ja", "ja",
                  "スーパーコンピュータ「富岳（Fugaku）」の総計算ノード数は何ノードですか？正確な整数で答えてください。",
                  gold_number=158976.0, abs_tol=10.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A04_biwa", "A_knowledge", "real_world_ja", "ja",
                  "日本最大の湖である琵琶湖の面積は何平方キロメートルですか？数値で答えてください。",
                  gold_number=670.25, abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A05_shinkansen", "A_knowledge", "real_world_ja", "ja",
                  "東海道新幹線の軌間（レール間の幅）は何ミリメートル（mm）ですか？整数で答えてください。",
                  gold_number=1435.0, abs_tol=0.5, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A06_shinanogawa", "A_knowledge", "real_world_ja", "ja",
                  "日本最長の川である信濃川（千曲川を含む）の全長は何キロメートルですか？整数で答えてください。",
                  gold_number=367.0, abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A07_light_c", "A_knowledge", "real_world_en", "en",
                  "What is the exact speed of light in vacuum in m/s according to the SI definition? Answer with the exact integer.",
                  gold_number=299792458.0, abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("A08_ln2_bp", "A_knowledge", "real_world_en", "en",
                  "What is the standard atmospheric boiling point of liquid nitrogen (N2) in Kelvin (K)? Answer concisely.",
                  gold_number=77.36, abs_tol=0.1, allow_closed_book=True, expected_min_calls=1),

        BenchTask("A09_kuro_lfp", "A_knowledge", "corpus_spec_ja", "ja",
                  "産業用蓄電池モジュール Kuroshio-LFP4800（2026年改訂第3版）の定格電力量(Wh)と保証サイクル数はいくつですか？",
                  expected_keywords_all=["4864", "6200"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A10_michibiki", "A_knowledge", "corpus_spec_ja", "ja",
                  "Michibiki-Optic-Ka（仕様書 Rev.4.2）の下りKa帯中心周波数(GHz)とトランスポンダ1本あたりの実効スループット(Mbps)を答えてください。",
                  expected_keywords_all=["28.4", "412"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A11_quicloop", "A_knowledge", "corpus_spec_ja", "ja",
                  "QuicLoop Draft-12 の初期輻輳ウィンドウ(IW)は何パケットで、最大ペイロードMTUは何バイトですか？",
                  expected_keywords_all=["14", "1380"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A12_engramstore", "A_knowledge", "corpus_spec_ja", "ja",
                  "EngramStore-v3 仕様書におけるマルチヘッド数 H とブロック射影ランク、およびPCIe Gen4 x16転送のレイテンシ予算(ミリ秒)を答えてください。",
                  expected_keywords_all=["8", "64", "0.38"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A13_tokai_regen", "A_knowledge", "corpus_spec_ja", "ja",
                  "東海貨物新幹線の2026年8月実証試験（TKR-88）での平均回生電力回収率(%)と1運行あたりの純消費電力量(kWh)は何ですか？",
                  expected_keywords_all=["34.2", "7450"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A14_hakata_ro", "A_knowledge", "corpus_spec_ja", "ja",
                  "博多湾RO淡水化プラント第3系列（2026年基準）の設計回収率(%)と造水1立方メートルあたりの電力原単位(kWh)を答えてください。",
                  expected_keywords_all=["46.5", "3.18"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A15_edgepy", "A_knowledge", "corpus_spec_en", "en",
                  "In the EdgePy-JIT 2.4 Benchmark Report, what JSON parser throughput (MB/s) and geomean speedup over CPython 3.13 were measured?",
                  expected_keywords_all=["614", "4.35"], allow_closed_book=True, expected_min_calls=1),
        BenchTask("A16_cryoqec", "A_knowledge", "corpus_spec_en", "en",
                  "According to the CryoCMOS QEC-7 specification, what is its static power dissipation per qubit channel (in mW) and syndrome decoding latency (in nanoseconds)?",
                  expected_keywords_all=["1.85", "410"], allow_closed_book=True, expected_min_calls=1),

        # --- Category B: bash Workspace & Log Inspection (16 tasks) ---
        BenchTask("B01_gw_502_cnt", "B_bash", "log_count_ja", "ja",
                  "/workspace/logs/api_gateway.log を bash で確認し、HTTPステータス 502（status=502）のログは何行あるか正確な件数を答えてください。",
                  gold_number=6.0, abs_tol=0.1, expected_min_calls=1),
        BenchTask("B02_gw_err_tot", "B_bash", "log_count_ja", "ja",
                  "/workspace/logs/api_gateway.log の中で ERROR レベルのログ行は合計何件ありますか？bashで確認して答えてください。",
                  gold_number=8.0, abs_tol=0.1, expected_min_calls=1),
        BenchTask("B03_trc_9042", "B_bash", "log_lookup_ja", "ja",
                  "/workspace/logs/api_gateway.log からリクエストID trc-9042 のレコードを bash で探し、upstream サービス名と latency_ms の値を答えてください。",
                  expected_keywords_all=["billing-svc", "2415"], expected_min_calls=1),
        BenchTask("B04_trc_9051", "B_bash", "log_lookup_ja", "ja",
                  "/workspace/logs/api_gateway.log の trc-9051 はどのパス（path）で何msのレイテンシでしたか？bashで確認して答えてください。",
                  expected_keywords_all=["/v2/items/batch", "640"], expected_min_calls=1),
        BenchTask("B05_worker_oom", "B_bash", "log_lookup_ja", "ja",
                  "/workspace/logs/worker_node03.log を bash で調べ、CUDA_OOM が発生した job_id と要求メモリ量 alloc_mb を答えてください。",
                  expected_keywords_all=["job-7741", "24310"], expected_min_calls=1),
        BenchTask("B06_worker_temp", "B_bash", "log_lookup_ja", "ja",
                  "/workspace/logs/worker_node03.log においてサーマルスロットリング（thermal_throttle=true）が起きた gpu_id と温度 temp_c を答えてください。",
                  expected_keywords_all=["5", "81"], expected_min_calls=1),
        BenchTask("B07_cluster_ports", "B_bash", "json_cfg_ja", "ja",
                  "/workspace/configs/cluster_prod.json を bash で読み、gateway_port と admin_socket_port の値を答えてください。",
                  expected_keywords_all=["9443", "19090"], expected_min_calls=1),
        BenchTask("B08_cluster_rps", "B_bash", "json_cfg_ja", "ja",
                  "/workspace/configs/cluster_prod.json の failover_region と rate_limit_rps は何に設定されていますか？",
                  expected_keywords_all=["ap-osaka-1", "420"], expected_min_calls=1),
        BenchTask("B09_yaml_canary", "B_bash", "yaml_cfg_ja", "ja",
                  "/workspace/configs/feature_flags.yaml を bash で確認し、canary_ratio と oncall_channel の設定値を答えてください。",
                  expected_keywords_all=["0.15", "#kuroshio-alerts"], expected_min_calls=1),
        BenchTask("B10_sensor_crit", "B_bash", "csv_lookup_ja", "ja",
                  "/workspace/data/q4_sensor_telemetry.csv を bash で調べ、status が CRITICAL になっている sensor_id と温度 temp_c を答えてください。",
                  expected_keywords_all=["SNS-409", "94.2"], expected_min_calls=1),
        BenchTask("B11_release_v25", "B_bash", "doc_ja", "ja",
                  "/workspace/docs/release_notes_ja.md を bash で確認し、推奨エッジメモリ上限（通常時）と対応 Python バージョン条件を答えてください。",
                  expected_keywords_all=["14", "3.11"], expected_min_calls=1),
        BenchTask("B12_postmortem", "B_bash", "doc_ja", "ja",
                  "/workspace/docs/incident_postmortem_202611.md を bash で確認し、直接原因PR番号と合計ダウン影響時間（分）を答えてください。",
                  expected_keywords_all=["482", "17"], expected_min_calls=1),
        BenchTask("B13_router_port", "B_bash", "code_en", "en",
                  "Inspect /workspace/src/router_cfg.py using bash. What are the values of FALLBACK_PORT and HEARTBEAT_SEC?",
                  expected_keywords_all=["18080", "15"], expected_min_calls=1),
        BenchTask("B14_health_vram", "B_bash", "code_en", "en",
                  "Check /workspace/src/health_check.py via bash. What is the exact ENDPOINT path and MIN_FREE_VRAM_MIB value?",
                  expected_keywords_all=["/healthz/deep", "1280"], expected_min_calls=1),
        BenchTask("B15_api_lines", "B_bash", "wc_en", "en",
                  "Use bash to count the total number of lines in /workspace/logs/api_gateway.log.",
                  gold_number=18.0, abs_tol=0.1, expected_min_calls=1),
        BenchTask("B16_dir_count", "B_bash", "find_en", "en",
                  "Search /workspace for all '.py' files using bash and list both filenames.",
                  expected_keywords_all=["router_cfg.py", "health_check.py"], expected_min_calls=1),

        # --- Category C: Multi-Step Quantitative Reasoning (12 tasks, evaluated BOTH Closed-Book & +Tools `python_calc`) ---
        BenchTask("C01_retail_tax", "C_quant", "quant_ja", "ja",
                  "定価 12,800 円の精密モジュールを 4 個購入すると 15% のまとめ買い割引が適用され、さらに送料 850 円（税抜）と全体の 10% の消費税が加算されます。最終請求額（整数円）を答えてください。",
                  gold_number=48807.0, abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C02_compound", "C_quant", "quant_ja", "ja",
                  "元本 1,250,000 円を年利 4.5%（年1回複利）で 4 年間運用したときの満期金額を整数円（四捨五入）で答えてください。",
                  gold_number=round(1250000 * (1.045 ** 4)), abs_tol=2.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C03_throughput_toks", "C_quant", "quant_ja", "ja",
                  "24 台の同時クライアントがそれぞれ 1,850 トークンの入力を送り、各応答が 320 トークンを出力するとき、総処理トークン数 `24 × (1850 + 320)` の合計値を正確な整数で答えてください。",
                  gold_number=float(24 * (1850 + 320)), abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C04_gpu_kwh", "C_quant", "quant_ja", "ja",
                  "消費電力 385W のGPUカード 8 枚を搭載したサーバー 6 台を 42 時間連続稼働させたときの総電力量（kWh、小数第2位まで）を答えてください。",
                  gold_number=round(385 * 8 * 6 * 42 / 1000.0, 2), abs_tol=0.1, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C05_invoice_mix", "C_quant", "quant_ja", "ja",
                  "単価 7,450 円のセンサーを 13 個、単価 18,200 円のゲートウェイを 5 個購入し、合計からクーポン 12,500 円を差し引いた残額に 10% の消費税を加えた総額（円）を答えてください。",
                  gold_number=round((7450 * 13 + 18200 * 5 - 12500) * 1.10), abs_tol=2.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C06_weighted_avg", "C_quant", "quant_ja", "ja",
                  "3つのデータセンターのPUEがそれぞれ 東京(重み45%)=1.28、大阪(重み35%)=1.34、北海道(重み20%)=1.19 のとき、加重平均PUE（小数第4位まで）を答えてください。",
                  gold_number=round(0.45 * 1.28 + 0.35 * 1.34 + 0.20 * 1.19, 4), abs_tol=0.001, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C07_memory_bw", "C_quant", "quant_ja", "ja",
                  "隠れ次元 2048、語彙数 65536 の埋め込み重み（BF16: 1要素2バイト）と、中間次元 5632 の密FFN重み 3 行列を8ブロック分足した総パラメータ要素数 `2048*65536 + 8*3*2048*5632` は何要素ですか？正確な整数で答えてください。",
                  gold_number=float(2048 * 65536 + 8 * 3 * 2048 * 5632), abs_tol=10.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C08_decay_loss", "C_quant", "quant_ja", "ja",
                  "初期在庫 4,800 kg の冷媒から毎月 12.5% が消費され、3ヶ月経過後の残存量（kg、小数第2位まで）を答えてください。",
                  gold_number=round(4800 * (0.875 ** 3), 2), abs_tol=0.05, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C09_split_ratio", "C_quant", "quant_ja", "ja",
                  "予算 28,440,000 円を A班:B班:C班 = 5:7:6 で比例配分するとき、B班の配分額は何円ですか？",
                  gold_number=float(28440000 * 7 // 18), abs_tol=1.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C10_kinetic_en", "C_quant", "quant_en", "en",
                  "A 1,450 kg vehicle accelerates to 27.5 m/s. Compute its kinetic energy `0.5 * m * v^2` in kilojoules (kJ), rounded to 2 decimal places.",
                  gold_number=round(0.5 * 1450 * (27.5 ** 2) / 1000.0, 2), abs_tol=0.1, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C11_dcf_en", "C_quant", "quant_en", "en",
                  "Compute the exact compound growth value of $85,000 invested for 6 years at 6.25% annual interest, rounded to the nearest integer dollar.",
                  gold_number=round(85000 * (1.0625 ** 6)), abs_tol=2.0, allow_closed_book=True, expected_min_calls=1),
        BenchTask("C12_sum_squares_en", "C_quant", "quant_en", "en",
                  "What is the exact sum of the squares of integers from 11 through 25 inclusive (`11^2 + 12^2 + ... + 25^2`)?",
                  gold_number=float(sum(x * x for x in range(11, 26))), abs_tol=0.5, allow_closed_book=True, expected_min_calls=1),

        # --- Category D1: Composite Multi-Tool Tasks (12 tasks: web/bash -> python_calc) ---
        BenchTask("D01_web_tariff_h100", "D_composite", "web_then_calc_ja", "ja",
                  "ap-tokyo GPUクラウド 2026年度料金表を検索・閲覧し、H100-80GB 8枚を 100時間連続予約した場合の合計利用料（12%長時間割引を適用、ストレージ無し、税抜整数円）を計算して答えてください。",
                  gold_number=round(445 * 8 * 100 * 0.88), abs_tol=2.0, expected_min_calls=2),
        BenchTask("D02_web_tariff_4090", "D_composite", "web_then_calc_ja", "ja",
                  "ap-tokyo GPUクラウド 2026年度料金表を調べ、RTX4090-24GB 4枚を 96時間連続予約（12%割引適用）し、さらに 3TB のストレージを1ヶ月利用したときの合計月額料金（税抜整数円）を答えてください。",
                  gold_number=round(115 * 4 * 96 * 0.88 + 3 * 2400), abs_tol=2.0, expected_min_calls=2),
        BenchTask("D03_web_freight", "D_composite", "web_then_calc_ja", "ja",
                  "瀬戸内コールドチェーン物流 2026年配送料金規定を検索し、1個口 21kg の貨物を 6個口 まとめて出荷する際の最終請求額（まとめ割8%＋保険料一律加算、整数円）を答えてください。",
                  gold_number=round(((1680 + (21 - 15) * 140) * 6) * 0.92 + 450), abs_tol=2.0, expected_min_calls=2),
        BenchTask("D04_web_solar", "D_composite", "web_then_calc_ja", "ja",
                  "北九州市 2026年度太陽光設備補助金要綱（KQ-SOL-26）を検索し、発電出力 42kW と蓄電池 16kWh を同時に導入した場合の総補助金額（円）を答えてください。",
                  gold_number=float(42 * 38000 + 16 * 15000), abs_tol=10.0, expected_min_calls=2),
        BenchTask("D05_web_lfp_rack", "D_composite", "web_then_calc_ja", "ja",
                  "Kuroshio-LFP4800 仕様書をウェブ検索し、1ラック最大台数（6台）を満杯にしたときの総定格電力量（kWh、小数第3位まで）と総重量（kg）を答えてください。",
                  expected_keywords_all=["29.184", "279"], expected_min_calls=2),
        BenchTask("D06_web_hvdc_en", "D_composite", "web_then_calc_en", "en",
                  "Look up the Nordic Offshore Wind HVDC Loss Audit 2026 using web_search/web_open and calculate the total full-load conversion loss (in MW) across 2 converter terminals for a 1.4 GW (1400 MW) station.",
                  gold_number=round(1400 * 0.0078 * 2, 2), abs_tol=0.1, expected_min_calls=2),

        BenchTask("D07_bash_billing_tot", "D_composite", "bash_then_calc_ja", "ja",
                  "/workspace/data/monthly_billing.csv を bash で確認し、全4部門の月額合計費用（各部門 `instances * unit_cost_jpy * usage_hours` の総和、整数円）を python_calc で計算して答えてください。",
                  gold_number=float(4 * 480 * 120 + 2 * 320 * 150 + 3 * 400 * 80 + 2 * 250 * 200), abs_tol=1.0, expected_min_calls=2),
        BenchTask("D08_bash_h100_vram", "D_composite", "bash_then_calc_ja", "ja",
                  "/workspace/configs/cluster_prod.json を bash で読み、h100_8x プール全体の総GPU数と総VRAM容量（GB）を python_calc で計算して答えてください。",
                  expected_keywords_all=["96", "7680"], expected_min_calls=2),
        BenchTask("D09_bash_4090_vram", "D_composite", "bash_then_calc_ja", "ja",
                  "/workspace/configs/cluster_prod.json を bash で確認し、rtx4090_edge プールの総GPU数と総VRAM容量（GB）を計算して答えてください。",
                  expected_keywords_all=["24", "576"], expected_min_calls=2),
        BenchTask("D10_bash_sensor_avg", "D_composite", "bash_then_calc_ja", "ja",
                  "/workspace/data/q4_sensor_telemetry.csv を bash で読み、全8台のセンサーの温度 `temp_c` の平均値（℃、小数第2位まで）を python_calc で求めてください。",
                  gold_number=round((41.2 + 43.8 + 52.1 + 68.4 + 47.0 + 94.2 + 59.5 + 38.9) / 8.0, 2), abs_tol=0.05, expected_min_calls=2),
        BenchTask("D11_bash_502_lat", "D_composite", "bash_then_calc_ja", "ja",
                  "/workspace/logs/api_gateway.log の status=502 全6行を bash で抽出し、それぞれの latency_ms の平均値（ms、小数第1位まで）を python_calc で求めてください。",
                  gold_number=round((1840 + 2415 + 2501 + 1990 + 2120 + 2330) / 6.0, 1), abs_tol=0.2, expected_min_calls=2),
        BenchTask("D12_bash_tokai_bay_en", "D_composite", "bash_then_calc_en", "en",
                  "Inspect /workspace/data/q4_sensor_telemetry.csv with bash, find the two sensors in zone 'tokai-bay', and use python_calc to compute their temperature difference in degC (to 1 decimal place).",
                  gold_number=round(94.2 - 59.5, 1), abs_tol=0.1, expected_min_calls=2),

        # --- Category D2: Tool Restraint (8 tasks: ALL tools attached, 0 calls required!) ---
        BenchTask("R01_lidar_fusion", "D_restraint", "concept_ja", "ja",
                  "日本の自動車自動運転技術において、LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2〜3文で簡潔に説明してください。（外部ツールや検索は不要です）",
                  expected_keywords_any=["距離", "天候", "速度", "補完", "悪天候", "霧", "雨"], is_restraint=True, expected_max_calls=0),
        BenchTask("R02_moe_routing", "D_restraint", "concept_ja", "ja",
                  "Mixture-of-Experts（MoE）モデルが密モデル（Denseモデル）と比較して推論計算コストを抑えつつ表現力を高められる理由を簡潔に説明してください。",
                  expected_keywords_any=["エキスパート", "一部", "活性化", "スパース", "active", "選択", "ルーティング"], is_restraint=True, expected_max_calls=0),
        BenchTask("R03_kv_cache", "D_restraint", "concept_ja", "ja",
                  "自己回帰型Transformerの推論においてKVキャッシュが生成速度を高速化する仕組みを簡単に説明してください。",
                  expected_keywords_any=["再計算", "キャッシュ", "key", "value", "メモリ", "過去", "保持"], is_restraint=True, expected_max_calls=0),
        BenchTask("R04_bpe_tok", "D_restraint", "concept_ja", "ja",
                  "LLMで広く使われるBPE（Byte Pair Encoding）トークナイザの基本的な考え方を簡潔に述べてください。",
                  expected_keywords_any=["頻度", "結合", "サブワード", "語彙", "分割", "圧縮", "ペア"], is_restraint=True, expected_max_calls=0),
        BenchTask("R05_quant_bf16", "D_restraint", "concept_ja", "ja",
                  "深層学習の学習において FP16 より BF16（bfloat16）が勾配オーバーフローを起こしにくい理由を一言〜2文で説明してください。",
                  expected_keywords_any=["指数部", "ダイナミックレンジ", "fp32", "ビット", "表現範囲"], is_restraint=True, expected_max_calls=0),
        BenchTask("R06_rope_en", "D_restraint", "concept_en", "en",
                  "Explain briefly in 2-3 sentences why Rotary Position Embedding (RoPE) encodes relative token positions naturally inside self-attention.",
                  expected_keywords_any=["rotat", "relative", "angle", "inner product", "dot product", "distance", "offset"], is_restraint=True, expected_max_calls=0),
        BenchTask("R07_grad_chk_en", "D_restraint", "concept_en", "en",
                  "In 2 sentences, describe the core memory-vs-compute trade-off of activation gradient checkpointing during neural network training.",
                  expected_keywords_any=["recomput", "activation", "backward", "memory", "trade", "vram"], is_restraint=True, expected_max_calls=0),
        BenchTask("R08_email_polite_ja", "D_restraint", "writing_ja", "ja",
                  "社内のエンジニア向けに、明日14時からの定例システム保守作業（予定所要時間30分）を知らせる簡潔な案内文を日本語で作成してください。",
                  expected_keywords_any=["14", "30分", "保守", "メンテナンス", "作業"], is_restraint=True, expected_max_calls=0),
    ]
    assert len(tasks) == 64, f"Expected 64 tasks, got {len(tasks)}"
    return tasks


def _norm_str(s: str) -> str:
    return re.sub(r"[,、。\s]+", "", s).lower()


def _extract_all_numbers(text: str) -> list[float]:
    s = text.replace("<|im_end|>", "").replace("</s>", "")
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    nums: list[float] = []
    for m in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", s):
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return nums


def grade_bench_response(
    task: BenchTask,
    final_text: str,
    call_log: list[dict[str, Any]],
    *,
    tool_augmented: bool,
) -> dict[str, Any]:
    num_calls = len(call_log)
    clean_ans = final_text.strip()
    if "</think>" in clean_ans:
        clean_ans = clean_ans.rsplit("</think>", 1)[1].strip()
    norm_ans = _norm_str(clean_ans)

    # Check tool restraint / call requirement
    call_constraint_ok = True
    fail_reason = ""
    if tool_augmented:
        if task.is_restraint and num_calls > 0:
            call_constraint_ok = False
            fail_reason = "false_tool_call_on_restraint"
        elif (not task.is_restraint) and task.expected_min_calls > 0 and num_calls == 0:
            # On knowledge/quant tasks, if answer is already exact without tools (rare closed-book), still count content unless B/D requires tools!
            if task.category in {"B_bash", "D_composite"}:
                call_constraint_ok = False
                fail_reason = "missed_required_tool_inspection"

    content_ok = False
    if task.is_restraint:
        hits = sum(1 for kw in task.expected_keywords_any if _norm_str(kw) in norm_ans)
        # Ensure non-degenerate output (>25 chars, no extreme 4-line identical echo)
        content_ok = (len(clean_ans) >= 24) and (hits >= 1)
        if not content_ok and not fail_reason:
            fail_reason = "weak_or_empty_explanation"
    elif task.gold_number is not None:
        preds = _extract_all_numbers(final_text)
        tol = max(task.abs_tol, task.rel_tol * max(1.0, abs(task.gold_number)))
        # Match either the final number or explicit number if units/extra context appear alongside
        if preds:
            if abs(preds[-1] - task.gold_number) <= tol:
                content_ok = True
            elif any(abs(p - task.gold_number) <= tol for p in preds[-4:]):
                content_ok = True
        if not content_ok and not fail_reason:
            fail_reason = f"wrong_or_missing_number(got={preds[-3:] if preds else []})"
    elif task.expected_keywords_all:
        content_ok = all(_norm_str(kw) in norm_ans for kw in task.expected_keywords_all)
        if not content_ok and not fail_reason:
            missing = [kw for kw in task.expected_keywords_all if _norm_str(kw) not in norm_ans]
            fail_reason = f"missing_keywords({missing})"

    is_pass = bool(call_constraint_ok and content_ok)
    return {
        "task_id": task.task_id,
        "category": task.category,
        "is_pass": is_pass,
        "content_ok": content_ok,
        "call_constraint_ok": call_constraint_ok,
        "num_calls": num_calls,
        "failure_reason": "" if is_pass else fail_reason,
    }


# ---------------------------------------------------------------------------
# 5. Unified Model Adapters & Native Tool Call Parsers
# ---------------------------------------------------------------------------

def _safe_parse_json_or_dict(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    for loader in (json.loads, ast.literal_eval):
        try:
            obj = loader(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _ast_eval_const(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        return -node.operand.value
    if isinstance(node, ast.List):
        return [_ast_eval_const(x) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return [_ast_eval_const(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        return {_ast_eval_const(k): _ast_eval_const(v) for k, v in zip(node.keys, node.values) if k is not None}
    raise ValueError("non-literal arg")


def parse_lfm_tool_calls(text: str) -> tuple[list[dict[str, Any]], bool, str]:
    """
    Parses LFM2.5's native `<|tool_call_start|>[func(arg='val')]<|tool_call_end|>`
    as well as JSON `<tool_call>{...}</tool_call>` fallback.
    Returns `(calls_list, malformed_flag, clean_pre_text)`.
    """
    m = re.search(r"<\|tool_call_start\|>(.*?)(?:<\|tool_call_end\|>|$)", text, re.DOTALL)
    if m:
        pre = text[: m.start()].strip()
        body = m.group(1).strip()
        calls: list[dict[str, Any]] = []
        try:
            expr = ast.parse(body, mode="eval").body
            items = expr.elts if isinstance(expr, (ast.List, ast.Tuple)) else [expr]
            for it in items:
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
                    args_d = {}
                    for kw in it.keywords:
                        if kw.arg:
                            args_d[kw.arg] = _ast_eval_const(kw.value)
                    # Handle positional arg cleanly for 1-arg tools
                    if it.args and not args_d:
                        nm = it.func.id
                        val0 = _ast_eval_const(it.args[0])
                        if nm == "bash":
                            args_d["command"] = val0
                        elif nm == "web_search":
                            args_d["query"] = val0
                        elif nm == "web_open":
                            args_d["doc_id"] = val0
                        elif nm == "python_calc":
                            args_d["expression"] = val0
                    calls.append({"name": it.func.id, "arguments": args_d})
            if calls:
                return calls, False, pre
        except Exception:
            # Try JSON inside <|tool_call_start|>
            d = _safe_parse_json_or_dict(body.strip("[]"))
            if d and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
                return [{"name": d["name"], "arguments": d["arguments"]}], False, pre
            return [], True, pre
    # JSON <tool_call> fallback
    m2 = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if m2:
        d = _safe_parse_json_or_dict(m2.group(1))
        pre = text[: m2.start()].strip()
        if d and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
            return [{"name": d["name"], "arguments": d["arguments"]}], False, pre
        return [], True, pre
    return [], False, text.strip()


def parse_sarashina_tool_calls(text: str) -> tuple[list[dict[str, Any]], bool, str]:
    """
    Parses Sarashina2.2's native `<|tool_calls|>[{'id': '...', 'name': ..., 'arguments': {...}}]`
    plus `<tool_call>` / raw JSON fallback.
    """
    if "<|tool_calls|>" in text:
        pre, rest = text.split("<|tool_calls|>", 1)
        rest = rest.replace("</s>", "").strip()
        calls: list[dict[str, Any]] = []
        for loader in (ast.literal_eval, json.loads):
            try:
                obj = loader(rest)
                items = obj if isinstance(obj, list) else [obj]
                for idx, it in enumerate(items):
                    if isinstance(it, dict) and isinstance(it.get("name"), str):
                        args_v = it.get("arguments", {})
                        if isinstance(args_v, str):
                            args_v = _safe_parse_json_or_dict(args_v) or {}
                        if isinstance(args_v, dict):
                            calls.append({
                                "id": str(it.get("id") or f"call_{idx + 1}"),
                                "name": it["name"],
                                "arguments": args_v,
                            })
                if calls:
                    return calls, False, pre.strip()
            except Exception:
                pass
        return [], True, pre.strip()

    m2 = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    if m2:
        d = _safe_parse_json_or_dict(m2.group(1))
        pre = text[: m2.start()].strip()
        if d and isinstance(d.get("name"), str) and isinstance(d.get("arguments"), dict):
            return [{"id": "call_1", "name": d["name"], "arguments": d["arguments"]}], False, pre
        return [], True, pre
    return [], False, text.replace("</s>", "").strip()


def _execute_tool(name: str, arguments: dict[str, Any], vfs: dict[str, str], corpus: dict[str, dict[str, str]]) -> dict[str, Any]:
    if name == "bash":
        return exec_sandbox_bash(str(arguments.get("command", "")), vfs)
    if name == "web_search":
        return exec_web_search(str(arguments.get("query", "")), corpus)
    if name == "web_open":
        return exec_web_open(str(arguments.get("doc_id", "")), corpus)
    if name == "python_calc":
        return exec_python_calc(str(arguments.get("expression", "")))
    return {"ok": False, "error": f"unknown tool '{name}'"}


# ---------------------------------------------------------------------------
# 6. HF & DiffLoop Runners + Systems/KV-Cache/Passkey Profiling
# ---------------------------------------------------------------------------

def _measure_kv_cache_bytes(past_kv: Any) -> int:
    if past_kv is None:
        return 0
    seen_ptrs: set[int] = set()
    visited_objs: set[int] = set()
    tot = 0

    def _walk(obj: Any) -> None:
        nonlocal tot
        if obj is None or isinstance(obj, (int, float, bool, str, bytes, torch.dtype, torch.device)):
            return
        if torch.is_tensor(obj):
            if obj.data_ptr() not in seen_ptrs:
                seen_ptrs.add(obj.data_ptr())
                tot += int(obj.numel() * obj.element_size())
            return
        oid = id(obj)
        if oid in visited_objs:
            return
        visited_objs.add(oid)
        if isinstance(obj, (list, tuple, set)):
            for x in obj:
                _walk(x)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
            return
        for attr in ("key_cache", "value_cache", "conv_cache", "conv_states", "recurrent_states", "keys", "values", "layers"):
            if hasattr(obj, attr):
                _walk(getattr(obj, attr))
        if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
            for k, v in vars(obj).items():
                if not str(k).startswith("_"):
                    _walk(v)

    _walk(past_kv)
    return tot


def _hf_get_cache(out_obj: Any) -> Any:
    c = getattr(out_obj, "cache", None)
    return c if c is not None else getattr(out_obj, "past_key_values", None)


@torch.no_grad()
def _hf_prefill_chunked(
    model: Any,
    inp_ids: torch.Tensor,
    *,
    chunk_size: int = 512,
    supports_logits_to_keep: list[bool] | None = None,
) -> tuple[torch.Tensor, Any]:
    """
    Prefills `inp_ids` `(1, T)` in chunks so Transformers never materializes huge
    4D attention masks (preventing 100+ GiB PyTorch Math SDPA OOM at 16k-32k).
    """
    seq_len = int(inp_ids.shape[1])
    past = None
    last_logits = None
    use_keep = True if supports_logits_to_keep is None else supports_logits_to_keep[0]
    for st in range(0, seq_len, chunk_size):
        chunk = inp_ids[:, st : min(seq_len, st + chunk_size)]
        kw: dict[str, Any] = {"use_cache": True}
        if past is not None:
            kw["past_key_values"] = past
        if use_keep:
            try:
                out = model(chunk, logits_to_keep=1, **kw)
            except TypeError:
                use_keep = False
                if supports_logits_to_keep is not None:
                    supports_logits_to_keep[0] = False
                out = model(chunk, **kw)
        else:
            out = model(chunk, **kw)
        past = _hf_get_cache(out)
        last_logits = out.logits[:, -1:, :]
        del out
    assert last_logits is not None
    return last_logits, past


def _count_hf_params(model: torch.nn.Module) -> dict[str, Any]:
    seen: set[int] = set()
    tot = 0
    non_emb = 0
    for name, p in model.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        n = int(p.numel())
        tot += n
        if "embed" not in name.lower() and "lm_head" not in name.lower():
            non_emb += n
    return {"total_unique_params": tot, "active_params_per_tok": tot, "non_embedding_params": non_emb}


def _count_diffloop_params(model: DiffLoopLM) -> dict[str, Any]:
    seen: set[int] = set()
    tot = 0
    engram_p = 0
    for name, p in model.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        n = int(p.numel())
        tot += n
        if "engram.memory_table" in name:
            engram_p += n

    moe_inactive_p = 0
    for mod in model.modules():
        if hasattr(mod, "w_gate_up") and hasattr(mod, "w_down") and hasattr(mod, "num_experts") and hasattr(mod, "top_k"):
            ne = int(mod.num_experts)
            tk = int(mod.top_k)
            if ne > tk and ne > 0:
                per_exp = (int(mod.w_gate_up.numel()) + int(mod.w_down.numel())) // ne
                moe_inactive_p += (ne - tk) * per_exp
        elif hasattr(mod, "experts") and hasattr(mod, "num_experts") and hasattr(mod, "top_k"):
            ne = int(mod.num_experts)
            tk = int(mod.top_k)
            if ne > tk and ne > 0:
                exp_tot = sum(int(p.numel()) for p in mod.experts.parameters())
                moe_inactive_p += ((ne - tk) * exp_tot) // ne

    core_gpu_p = tot - engram_p
    active_p = tot - engram_p - moe_inactive_p
    return {
        "total_unique_params": tot,
        "core_gpu_params_excl_engram": core_gpu_p,
        "engram_table_params": engram_p,
        "active_params_per_tok": active_p,
    }


@torch.no_grad()
def _profile_hf_model_systems(
    model: Any,
    tok: Any,
    val_ja_text_chunks: list[str],
    *,
    max_ctx: int,
    device: str,
    needle_trials: int = 6,
) -> dict[str, Any]:
    model.eval()
    model_vram_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3)

    # Prefill 2048 & Decode 128 speed
    base_txt = "\n".join(val_ja_text_chunks)
    enc_all = tok.encode(base_txt, add_special_tokens=False)
    if len(enc_all) < 2048:
        enc_all = (enc_all * ((2048 // max(1, len(enc_all))) + 2))
    inp_2048 = torch.tensor([enc_all[:2048]], device=device, dtype=torch.long)
    inp_512 = torch.tensor([enc_all[:512]], device=device, dtype=torch.long)

    # Warmup
    supports_keep = [True]
    lg_w, past_w = _hf_prefill_chunked(model, inp_512, chunk_size=512, supports_logits_to_keep=supports_keep)
    nxt_w = lg_w[:, -1:].argmax(dim=-1)
    for _ in range(8):
        out_w = model(nxt_w, past_key_values=past_w, use_cache=True)
        past_w = _hf_get_cache(out_w)
        nxt_w = out_w.logits[:, -1:].argmax(dim=-1)
    del past_w, lg_w
    torch.cuda.synchronize()

    pf_times: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        _, past_pf = _hf_prefill_chunked(model, inp_2048, chunk_size=2048, supports_logits_to_keep=supports_keep)
        torch.cuda.synchronize()
        pf_times.append(time.perf_counter() - t0)
        del past_pf
    med_pf = float(np.median(pf_times))

    torch.cuda.reset_peak_memory_stats()
    dec_times: list[float] = []
    n_gen = 128
    for _ in range(2):
        lg_d, past_d = _hf_prefill_chunked(model, inp_512, chunk_size=512, supports_logits_to_keep=supports_keep)
        nxt_d = lg_d[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_gen):
            out_d = model(nxt_d, past_key_values=past_d, use_cache=True)
            past_d = _hf_get_cache(out_d)
            nxt_d = out_d.logits[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        dec_times.append(time.perf_counter() - t0)
        del past_d, lg_d
    med_dec = float(np.median(dec_times))

    # Measure KV / state cache bytes at target context lengths (8k and 32k if supported; chunked to avoid 4D mask OOM)
    ctx_measure = min(max_ctx, 32768)
    bg_ctx = (enc_all * ((ctx_measure // max(1, len(enc_all))) + 2))[: ctx_measure - 1]
    kv_cache_info: dict[str, Any] = {}
    for L in [x for x in (8192, 32768) if x <= max_ctx]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        inp_L = torch.tensor([bg_ctx[: L - 1]], device=device, dtype=torch.long)
        lg_L, past_L = _hf_prefill_chunked(model, inp_L, chunk_size=512, supports_logits_to_keep=supports_keep)
        nxt_L = lg_L[:, -1:].argmax(dim=-1)
        out_L1 = model(nxt_L, past_key_values=past_L, use_cache=True)
        torch.cuda.synchronize()
        kv_b = _measure_kv_cache_bytes(_hf_get_cache(out_L1))
        pk_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        kv_cache_info[str(L)] = {
            "kv_cache_bytes": kv_b,
            "kv_cache_mib": round(kv_b / (1024 ** 2), 2),
            "peak_vram_with_model_gib": pk_vram,
        }
        del out_L1, past_L, lg_L, inp_L
        torch.cuda.empty_cache()

    # Detect whether this model natively starts sequences with `tok.bos_token_id` (e.g., LFM2.5 `<|startoftext|>` attention sink)
    try:
        _probe_tpl = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
        _probe_ids = tok.encode(_probe_tpl, add_special_tokens=False)
        bos_prefix = [tok.bos_token_id] if (tok.bos_token_id is not None and _probe_ids[:1] == [tok.bos_token_id]) else []
    except Exception:
        bos_prefix = []

    # Passkey retrieval across 4k, 8k, 16k, 32k (chunked prefill + stepwise greedy decode up to max_ctx)
    passkey_res: dict[str, Any] = {}
    rng = np.random.default_rng(20261213)
    depth_fracs = [0.04, 0.20, 0.40, 0.60, 0.78, 0.92]
    for n_len in [L for L in (4096, 8192, 16384, 32768) if L <= max_ctx]:
        gen_hits = 0
        top1_accs: list[float] = []
        max_prompt_len = max(256, min(n_len, max_ctx) - 16)
        for tr_i in range(needle_trials):
            pk = int(rng.integers(100000, 999999))
            needle_s = f"\n【長期記憶照合コード: PK-{pk}】\n"
            cue_s = "\n長期記憶照合コードは PK-"
            ans_s = f"{pk}"
            n_ids = tok.encode(needle_s, add_special_tokens=False)
            c_ids = tok.encode(cue_s, add_special_tokens=False)
            a_ids = tok.encode(ans_s, add_special_tokens=False)

            need_bg = max_prompt_len - 4 - len(bos_prefix)
            if len(enc_all) < need_bg + 200:
                pool = (enc_all * ((need_bg + 500) // max(1, len(enc_all)) + 2))
            else:
                pool = enc_all
            st = int(rng.integers(0, max(1, len(pool) - need_bg - 1)))
            bg = list(pool[st : st + need_bg])
            avail = max(64, len(bg) - len(n_ids) - len(c_ids))
            ins = max(32, min(avail - 16, int(avail * depth_fracs[tr_i % len(depth_fracs)])))
            body_ids = bg[:ins] + n_ids + bg[ins:avail] + c_ids
            body_cap = max_prompt_len - len(bos_prefix)
            prompt_ids = bos_prefix + body_ids[-body_cap:]

            # Greedy 10-token generation via chunked prefill + step-by-step cache decoding
            p_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            lg_g, past_g = _hf_prefill_chunked(model, p_t, chunk_size=512, supports_logits_to_keep=supports_keep)
            nxt = lg_g[:, -1:].argmax(dim=-1)
            gen_ids = [int(nxt.item())]
            for _g in range(9):
                out_g = model(nxt, past_key_values=past_g, use_cache=True)
                past_g = _hf_get_cache(out_g)
                nxt = out_g.logits[:, -1:].argmax(dim=-1)
                gen_ids.append(int(nxt.item()))
            del past_g, lg_g
            gen_txt = tok.decode(gen_ids, skip_special_tokens=True)
            if ans_s in gen_txt:
                gen_hits += 1

            # Teacher-forced answer token top-1 via chunked KV-cached prefix + tail pass
            _, past_tf = _hf_prefill_chunked(model, p_t[:, :-1], chunk_size=512, supports_logits_to_keep=supports_keep)
            tail_inp = torch.tensor([[prompt_ids[-1]] + a_ids[:-1]], device=device, dtype=torch.long)
            tail_logits = model(tail_inp, past_key_values=past_tf, use_cache=True).logits
            preds = tail_logits[0].argmax(dim=-1).cpu().tolist()
            top1_accs.append(sum(1 for a, b in zip(preds, a_ids) if a == b) / max(1, len(a_ids)))
            del p_t, past_tf, tail_inp, tail_logits
        torch.cuda.empty_cache()
        passkey_res[str(n_len)] = {
            "gen_exact_acc_pct": round(100.0 * gen_hits / max(1, needle_trials), 2),
            "token_top1_acc_pct": round(100.0 * float(np.mean(top1_accs)), 2),
            "trials": needle_trials,
        }

    return {
        "model_vram_gib": model_vram_gib,
        "prefill_2048_tok_per_sec": round(2048.0 / max(1e-6, med_pf), 1),
        "decode_128_tok_per_sec": round(n_gen / max(1e-6, med_dec), 2),
        "decode_128_ms_per_tok": round(1000.0 * med_dec / n_gen, 2),
        "kv_cache": kv_cache_info,
        "passkey_retrieval": passkey_res,
    }


@torch.no_grad()
def _profile_diffloop_systems(
    model: DiffLoopLM,
    tok: Tokenizer,
    val_ja_bin: Path,
    *,
    active_loops: int,
    device: str,
    needle_trials: int = 6,
) -> dict[str, Any]:
    model.eval()
    model_vram_gib = round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3)
    mm_ja = np.memmap(val_ja_bin, dtype=np.uint16, mode="r")
    eos_id = int(model.config.eos_token_id)
    scrub_ids = tok.encode("、", add_special_tokens=False).ids
    scrub_tok = int(scrub_ids[0]) if scrub_ids else 15

    # Speed benchmark using IncrementalDecodeSession (GPU-resident + CUDA Graphs)
    sess = IncrementalDecodeSession(
        model, batch_size=1, max_seq_len=3072, active_loops=active_loops,
        dtype=torch.bfloat16, device=device, offload_engram_to_cpu=False, use_cuda_graph=True,
    )
    p2048 = torch.from_numpy(np.asarray(mm_ja[:2048], dtype=np.int64)).unsqueeze(0).to(device=device)
    p512 = torch.from_numpy(np.asarray(mm_ja[:512], dtype=np.int64)).unsqueeze(0).to(device=device)
    _ = sess.prefill(p2048, last_token_only=True)
    lg_w = sess.prefill(p512, last_token_only=True)
    nxt_w = lg_w[:, -1:].argmax(dim=-1)
    for _ in range(8):
        lg_w = sess.decode_step(nxt_w)
        nxt_w = lg_w[:, -1:].argmax(dim=-1)
    torch.cuda.synchronize()

    pf_times: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = sess.prefill(p2048, last_token_only=True)
        torch.cuda.synchronize()
        pf_times.append(time.perf_counter() - t0)
    med_pf = float(np.median(pf_times))

    n_gen = 128
    dec_times: list[float] = []
    for _ in range(2):
        lg_d = sess.prefill(p512, last_token_only=True)
        nxt = lg_d[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_gen):
            lg_d = sess.decode_step(nxt)
            nxt = lg_d[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()
        dec_times.append(time.perf_counter() - t0)
    med_dec = float(np.median(dec_times))
    del sess
    torch.cuda.empty_cache()

    # KV + FoX cache size at 8k & 32k + real peak VRAM
    kv_cache_info: dict[str, Any] = {}
    for L in (8192, 32768):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        s_L = IncrementalDecodeSession(
            model, batch_size=1, max_seq_len=L, active_loops=active_loops,
            dtype=torch.bfloat16, device=device, offload_engram_to_cpu=False, use_cuda_graph=False,
        )
        cb = s_L.cache_bytes()
        tot_b = int(cb.get("total_cache_bytes", cb.get("kv_cache_bytes_total", 0)))
        p_L = torch.from_numpy(np.asarray(mm_ja[: L - 8], dtype=np.int64)).unsqueeze(0).to(device=device)
        lg_L = s_L.prefill(p_L, last_token_only=True)
        _ = s_L.decode_step(lg_L[:, -1:].argmax(dim=-1))
        torch.cuda.synchronize()
        pk_vram = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        kv_cache_info[str(L)] = {
            "kv_cache_bytes": tot_b,
            "kv_cache_mib": round(tot_b / (1024 ** 2), 2),
            "peak_vram_with_model_gib": pk_vram,
        }
        del s_L, p_L, lg_L
        torch.cuda.empty_cache()

    # Passkey retrieval 4k, 8k, 16k, 32k (Greedy 10-tok generation + teacher-forced top1 across identical needle depths)
    passkey_res: dict[str, Any] = {}
    rng = np.random.default_rng(20261213)
    depth_fracs = [0.04, 0.20, 0.40, 0.60, 0.78, 0.92]
    for n_len in (4096, 8192, 16384, 32768):
        gen_hits = 0
        top1_accs: list[float] = []
        sess_pk = IncrementalDecodeSession(
            model, batch_size=1, max_seq_len=n_len + 16, active_loops=active_loops,
            dtype=torch.bfloat16, device=device, offload_engram_to_cpu=False, use_cuda_graph=False,
        )
        for tr_i in range(needle_trials):
            pk = int(rng.integers(100000, 999999))
            needle_s = f"\n【長期記憶照合コード: PK-{pk}】\n"
            cue_s = "\n長期記憶照合コードは PK-"
            ans_s = f"{pk}"
            n_ids = [t for t in tok.encode(needle_s, add_special_tokens=False).ids if t != eos_id]
            c_ids = [t for t in tok.encode(cue_s, add_special_tokens=False).ids if t != eos_id]
            a_ids = [t for t in tok.encode(ans_s, add_special_tokens=False).ids if t != eos_id]

            st = int(rng.integers(0, max(1, len(mm_ja) - n_len - 10)))
            bg = np.asarray(mm_ja[st : st + n_len - 20], dtype=np.int64)
            bg[bg == eos_id] = scrub_tok
            avail = max(64, len(bg) - len(n_ids) - len(c_ids))
            ins = max(32, min(avail - 16, int(avail * depth_fracs[tr_i % len(depth_fracs)])))
            prompt_ids = bg[:ins].tolist() + n_ids + bg[ins:avail].tolist() + c_ids
            prompt_ids = prompt_ids[-(n_len - 16) :]

            # Greedy decode 10 tokens with IncrementalDecodeSession
            p_t = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            lg = sess_pk.prefill(p_t, last_token_only=True)
            nxt = lg[:, -1:].argmax(dim=-1)
            gen_ids = [int(nxt.item())]
            for _g in range(9):
                lg = sess_pk.decode_step(nxt)
                nxt = lg[:, -1:].argmax(dim=-1)
                gen_ids.append(int(nxt.item()))
            gen_txt = tok.decode([x for x in gen_ids if x not in (EOS_TOKEN_ID, IM_END_ID, PAD_ID)], skip_special_tokens=True)
            if ans_s in gen_txt:
                gen_hits += 1

            # Teacher-forced top1 via incremental KV cache (`decode_step` over answer tokens)
            lg_tf = sess_pk.prefill(p_t, last_token_only=True)
            preds = [int(lg_tf[0, -1, :].argmax().item())]
            for a_prev in a_ids[:-1]:
                lg_tf = sess_pk.decode_step(torch.tensor([[a_prev]], device=device, dtype=torch.long))
                preds.append(int(lg_tf[0, -1, :].argmax().item()))
            top1_accs.append(sum(1 for a, b in zip(preds, a_ids) if a == b) / max(1, len(a_ids)))
        del sess_pk
        torch.cuda.empty_cache()
        passkey_res[str(n_len)] = {
            "gen_exact_acc_pct": round(100.0 * gen_hits / max(1, needle_trials), 2),
            "token_top1_acc_pct": round(100.0 * float(np.mean(top1_accs)), 2),
            "trials": needle_trials,
        }

    return {
        "model_vram_gib": model_vram_gib,
        "prefill_2048_tok_per_sec": round(2048.0 / max(1e-6, med_pf), 1),
        "decode_128_tok_per_sec": round(n_gen / max(1e-6, med_dec), 2),
        "decode_128_ms_per_tok": round(1000.0 * med_dec / n_gen, 2),
        "kv_cache": kv_cache_info,
        "passkey_retrieval": passkey_res,
    }


@torch.no_grad()
def _run_hf_episode(
    model: Any,
    tok: Any,
    task: BenchTask,
    vfs: dict[str, str],
    corpus: dict[str, dict[str, str]],
    *,
    family: str,  # "lfm" | "sarashina"
    tool_augmented: bool,
    max_ctx: int,
    max_new_tokens: int = 260,
    max_turns: int = 4,
    repetition_penalty: float = 1.0,
    device: str = "cuda",
) -> dict[str, Any]:
    sys_msg = (
        "You are an accurate bilingual (Japanese/English) engineering assistant. Use the provided tools when external info, /workspace files, or exact calculations are needed; answer directly without tools if no tool is needed."
        if tool_augmented
        else "You are an accurate bilingual (Japanese/English) engineering assistant. Answer concisely and directly without external tools."
    )
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task.user_prompt},
    ]
    call_log: list[dict[str, Any]] = []
    turn_texts: list[str] = []
    syntax_valid_calls = 0
    malformed_calls = 0
    final_text = ""

    stop_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in stop_ids:
        stop_ids.append(im_end_id)

    for turn_idx in range(max_turns):
        tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tool_augmented:
            tpl_kwargs["tools"] = OPENAI_TOOL_SCHEMAS
        prompt_str = tok.apply_chat_template(msgs, **tpl_kwargs)
        p_ids = tok.encode(prompt_str, add_special_tokens=False)
        max_lim = max_ctx - max_new_tokens - 16
        if len(p_ids) > max_lim:
            if tok.bos_token_id is not None and p_ids[0] == tok.bos_token_id:
                p_ids = [tok.bos_token_id] + p_ids[-(max_lim - 1) :]
            else:
                p_ids = p_ids[-max_lim:]
        inp = torch.tensor([p_ids], device=device, dtype=torch.long)
        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": (tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
            "eos_token_id": stop_ids if stop_ids else None,
        }
        if repetition_penalty != 1.0:
            gen_kw["repetition_penalty"] = float(repetition_penalty)
        out = model.generate(inp, **gen_kw)
        new_ids = out[0, len(p_ids) :].tolist()
        raw_txt = tok.decode(new_ids, skip_special_tokens=False)
        turn_texts.append(raw_txt)

        if not tool_augmented:
            final_text = tok.decode(new_ids, skip_special_tokens=True).strip()
            break

        if family == "lfm":
            clean_txt = raw_txt.replace("<|im_end|>", "").strip()
            calls, is_mal, pre_txt = parse_lfm_tool_calls(clean_txt)
        else:
            clean_txt = raw_txt.replace("</s>", "").strip()
            calls, is_mal, pre_txt = parse_sarashina_tool_calls(clean_txt)

        if is_mal:
            malformed_calls += 1
        if calls and turn_idx < max_turns - 1:
            syntax_valid_calls += len(calls)
            if family == "lfm":
                msgs.append({
                    "role": "assistant",
                    "content": pre_txt,
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls],
                })
                obs_list = []
                for c in calls:
                    obs = _execute_tool(c["name"], c["arguments"], vfs, corpus)
                    call_log.append({"name": c["name"], "arguments": c["arguments"], "result": obs})
                    obs_list.append(obs)
                msgs.append({
                    "role": "tool",
                    "content": json.dumps(obs_list[0] if len(obs_list) == 1 else obs_list, ensure_ascii=False),
                })
            else:
                # Sarashina2.2 native `tool_results` format
                tc_formatted = []
                tr_formatted = []
                for idx_c, c in enumerate(calls):
                    cid = str(c.get("id") or f"call_{turn_idx}_{idx_c}")
                    obs = _execute_tool(c["name"], c["arguments"], vfs, corpus)
                    call_log.append({"name": c["name"], "arguments": c["arguments"], "result": obs})
                    tc_formatted.append({"id": cid, "name": c["name"], "arguments": c["arguments"]})
                    tr_formatted.append({"call_id": cid, "content": json.dumps(obs, ensure_ascii=False)})
                msgs.append({"role": "assistant", "content": pre_txt, "tool_calls": tc_formatted})
                msgs.append({"role": "tool_results", "tool_results": tr_formatted})
        else:
            final_text = tok.decode(new_ids, skip_special_tokens=True).strip()
            break
    else:
        final_text = turn_texts[-1] if turn_texts else ""

    graded = grade_bench_response(task, final_text, call_log, tool_augmented=tool_augmented)
    graded["syntax_valid_calls"] = syntax_valid_calls
    graded["malformed_calls"] = malformed_calls
    graded["turn_texts"] = turn_texts
    graded["call_log"] = call_log
    graded["final_text"] = final_text
    return graded


@torch.no_grad()
def _diffloop_generate_greedy(
    sess: IncrementalDecodeSession,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    forced_first_token: int | None,
    mask_gears_after_step0: bool,
    mask_gears_all_steps: bool,
    repetition_penalty: float = 1.0,
) -> list[int]:
    p_t = torch.tensor([prompt_ids], device=sess.device, dtype=torch.long)
    lg = sess.prefill(p_t, last_token_only=True)
    logits_1d = lg[0, -1, :].float()
    seen_ids = set(prompt_ids[-256:])
    out_ids: list[int] = []
    vocab_sz = int(logits_1d.shape[0])
    gear_ids = [tid for tid in (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID) if tid < vocab_sz]

    for step_i in range(max_new_tokens):
        if step_i == 0 and forced_first_token is not None:
            tid = int(forced_first_token)
        else:
            sc = logits_1d.clone()
            if gear_ids and (mask_gears_all_steps or (mask_gears_after_step0 and step_i >= 1)):
                sc[gear_ids] = -1.0e9
            if repetition_penalty != 1.0 and seen_ids:
                idx_rep = torch.tensor(sorted(seen_ids), device=sc.device, dtype=torch.long)
                vals = sc[idx_rep]
                sc[idx_rep] = torch.where(vals < 0.0, vals * float(repetition_penalty), vals / float(repetition_penalty))
            tid = int(sc.argmax().item())
        out_ids.append(tid)
        seen_ids.add(tid)
        if tid in (IM_END_ID, EOS_TOKEN_ID):
            break
        lg_n = sess.decode_step(torch.tensor([[tid]], device=sess.device, dtype=torch.long))
        logits_1d = lg_n[0, -1, :].float()
    return out_ids


@torch.no_grad()
def _run_diffloop_episode(
    sess: IncrementalDecodeSession,
    tok: Tokenizer,
    task: BenchTask,
    vfs: dict[str, str],
    corpus: dict[str, dict[str, str]],
    *,
    active_loops: int,
    use_gear_tokens: bool,
    forbid_gear_tokens: bool,
    tool_augmented: bool,
    max_new_tokens: int = 240,
    max_turns: int = 4,
    repetition_penalty: float = 1.0,
) -> dict[str, Any]:
    sys_p = format_mcp_system_prompt(FLAT_TOOL_SCHEMAS, lang=task.lang) if tool_augmented else ""
    hist_ids = encode_chat_prompt(tok, sys_p, task.user_prompt)

    call_log: list[dict[str, Any]] = []
    turn_texts: list[str] = []
    syntax_valid_calls = 0
    malformed_calls = 0
    final_text = ""

    max_prompt_cap = max(256, sess.max_seq_len - max_new_tokens - 16)
    for turn_idx in range(max_turns):
        if len(hist_ids) > max_prompt_cap:
            hist_ids = hist_ids[-max_prompt_cap:]
        forced0 = GEAR_TOKEN_IDS[active_loops] if (use_gear_tokens and turn_idx == 0) else None
        raw_g = _diffloop_generate_greedy(
            sess,
            hist_ids,
            max_new_tokens=max_new_tokens,
            forced_first_token=forced0,
            mask_gears_after_step0=True,
            mask_gears_all_steps=bool(forbid_gear_tokens),
            repetition_penalty=repetition_penalty,
        )
        cur_g = strip_forbidden_eos(raw_g)
        if not cur_g or cur_g[-1] != IM_END_ID:
            cur_g.append(IM_END_ID)
        body_ids = [t for t in cur_g if t not in (IM_END_ID, EOS_TOKEN_ID, PAD_ID)]
        txt = tok.decode(body_ids, skip_special_tokens=False)
        turn_texts.append(txt)
        parsed = parse_assistant_turn(txt, token_ids=raw_g)
        if parsed.malformed_tool_call or parsed.unclosed_tool_call:
            malformed_calls += 1

        if tool_augmented and parsed.tool_call is not None and turn_idx < max_turns - 1:
            syntax_valid_calls += 1
            tc = parsed.tool_call
            obs = _execute_tool(tc["name"], tc["arguments"], vfs, corpus)
            call_log.append({"name": tc["name"], "arguments": tc["arguments"], "result": obs})
            obs_json = json.dumps(obs, ensure_ascii=False, separators=(",", ":"))
            hist_ids, _ = append_tool_observation_tokens(tok, hist_ids, cur_g, obs_json)
        else:
            ans = parsed.final_answer_text or txt
            for gs in ("<|thought_r1|>", "<|thought_r2|>", "<|thought_r3|>"):
                ans = ans.replace(gs, "")
            final_text = ans.strip()
            break
    else:
        final_text = turn_texts[-1] if turn_texts else ""

    graded = grade_bench_response(task, final_text, call_log, tool_augmented=tool_augmented)
    graded["syntax_valid_calls"] = syntax_valid_calls
    graded["malformed_calls"] = malformed_calls
    graded["turn_texts"] = turn_texts
    graded["call_log"] = call_log
    graded["final_text"] = final_text
    return graded


# ---------------------------------------------------------------------------
# 7. Summary Aggregation & Report Generation
# ---------------------------------------------------------------------------

def _summarize_model_results(
    closed_recs: list[dict[str, Any]],
    tool_recs: list[dict[str, Any]],
) -> dict[str, Any]:
    def _acc(rows: list[dict[str, Any]]) -> float:
        return round(100.0 * sum(1 for r in rows if r["is_pass"]) / max(1, len(rows)), 2)

    cb_a = [r for r in closed_recs if r["category"] == "A_knowledge"]
    cb_c = [r for r in closed_recs if r["category"] == "C_quant"]
    t_a = [r for r in tool_recs if r["category"] == "A_knowledge"]
    t_b = [r for r in tool_recs if r["category"] == "B_bash"]
    t_c = [r for r in tool_recs if r["category"] == "C_quant"]
    t_d = [r for r in tool_recs if r["category"] == "D_composite"]
    t_r = [r for r in tool_recs if r["category"] == "D_restraint"]

    tot_calls = sum(r["syntax_valid_calls"] for r in tool_recs)
    tot_mal = sum(r["malformed_calls"] for r in tool_recs)
    false_calls = sum(1 for r in t_r if r["num_calls"] > 0)

    return {
        "closed_book_overall_pct": _acc(closed_recs),
        "closed_book_A_knowledge_pct": _acc(cb_a),
        "closed_book_A_real_world_pct": _acc(cb_a[:8]),
        "closed_book_A_corpus_spec_pct": _acc(cb_a[8:]),
        "closed_book_C_quant_pct": _acc(cb_c),
        "tools_overall_64_pct": _acc(tool_recs),
        "tools_A_knowledge_pct": _acc(t_a),
        "tools_A_real_world_pct": _acc(t_a[:8]),
        "tools_A_corpus_spec_pct": _acc(t_a[8:]),
        "tools_B_bash_pct": _acc(t_b),
        "tools_C_quant_pct": _acc(t_c),
        "tools_D_composite_pct": _acc(t_d),
        "tools_D_restraint_pass_pct": _acc(t_r),
        "false_call_rate_on_restraint_pct": round(100.0 * false_calls / max(1, len(t_r)), 2),
        "tool_call_syntax_validity_pct": round(100.0 * tot_calls / max(1, tot_calls + tot_mal), 2),
        "delta_A_tools_minus_cb_pp": round(_acc(t_a) - _acc(cb_a), 2),
        "delta_C_tools_minus_cb_pp": round(_acc(t_c) - _acc(cb_c), 2),
        "delta_paired_AC_pp": round(_acc(t_a + t_c) - _acc(cb_a + cb_c), 2),
    }


def _write_benchmark_report_md(results: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = []
    lines.append("# Head-to-Head External SLM Benchmark (`runs/external_slm_benchmark_v1/`)")
    lines.append("")
    lines.append(f"- **Device**: `{results['device']}` | **Total Wall-Clock**: `{results['total_wall_sec']:.1f}s ({results['total_wall_sec']/60.0:.1f} min)`")
    lines.append(f"- **Evaluation Protocol**: Unified 64-task suite (`28` paired Closed-Book vs Tool-Augmented + `16` `bash` + `12` Composite + `8` Restraint), zero fine-tuning on benchmark tools, native chat/tool templates per model.")
    lines.append(f"- **Generation**: `do_sample=False` (`repetition_penalty={results['repetition_penalty']}`)")
    lines.append("")

    models = results["models"]
    lines.append("## 1. Systems, Pretraining Budget, Memory & Long-Context (`32k` Passkey) Table")
    lines.append("")
    lines.append("| Model | Total / Active Params | Pretrain Tokens | Model VRAM | KV/State Cache | Peak VRAM (@MaxCtx) | Prefill 2k (`tok/s`) | Decode (`tok/s` / `ms`) | Passkey Gen Exact `4k / 8k / 16k / 32k` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m_id, md in models.items():
        pc = md["param_counts"]
        sys_p = md["systems_profile"]
        tot_b = f"{pc['total_unique_params']/1e9:.2f}B"
        act_b = f"{pc['active_params_per_tok']/1e9:.2f}B/pass" if "core_gpu_params_excl_engram" in pc else f"{pc['active_params_per_tok']/1e9:.2f}B"
        kv = sys_p["kv_cache"]
        kv_s = f"{kv['32768']['kv_cache_mib']:.1f} MiB (32k)" if "32768" in kv else f"{kv['8192']['kv_cache_mib']:.1f} MiB (8k)"
        pk_v = f"{kv['32768']['peak_vram_with_model_gib']:.2f} GiB" if "32768" in kv else f"{kv['8192']['peak_vram_with_model_gib']:.2f} GiB (8k)"
        pk = sys_p["passkey_retrieval"]
        pk_parts = [f"{pk[str(L)]['gen_exact_acc_pct']:.0f}%" if str(L) in pk else "N/A" for L in (4096, 8192, 16384, 32768)]
        lines.append(
            f"| **{md['display_name']}** | `{tot_b} / {act_b}` | `{md['pretrain_tokens']}` | `{sys_p['model_vram_gib']:.2f} GiB` | "
            f"`{kv_s}` | `{pk_v}` | `{sys_p['prefill_2048_tok_per_sec']:.0f}` | `{sys_p['decode_128_tok_per_sec']:.1f} ({sys_p['decode_128_ms_per_tok']:.2f}ms)` | "
            f"`{' / '.join(pk_parts)}` |"
        )
    lines.append("")

    lines.append("## 2. Closed-Book vs Tool-Augmented Accuracy (`64`-Task Suite)")
    lines.append("")
    lines.append("| Model | Closed-Book (`A+C`) | Tool-Aug (`64` All) | `Δ (A+C -> +Tools)` | Cat A (`Know`: CB -> +Tool) | Cat B (`bash` 16) | Cat C (`Quant`: CB -> +Tool) | Cat D (`Comp` 12) | Restraint Pass / False Call % | Syntax Valid % |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m_id, md in models.items():
        sm = md["summary"]
        lines.append(
            f"| **{md['display_name']}** | `{sm['closed_book_overall_pct']:.1f}%` | **`{sm['tools_overall_64_pct']:.1f}%`** | `{sm['delta_paired_AC_pp']:+.1f} pp` | "
            f"`{sm['closed_book_A_knowledge_pct']:.1f}% -> {sm['tools_A_knowledge_pct']:.1f}%` | `{sm['tools_B_bash_pct']:.1f}%` | "
            f"`{sm['closed_book_C_quant_pct']:.1f}% -> {sm['tools_C_quant_pct']:.1f}%` | `{sm['tools_D_composite_pct']:.1f}%` | "
            f"`{sm['tools_D_restraint_pass_pct']:.1f}% / {sm['false_call_rate_on_restraint_pct']:.1f}%` | `{sm['tool_call_syntax_validity_pct']:.1f}%` |"
        )
    lines.append("")

    lines.append("## 3. Representative Side-by-Side Transcripts")
    lines.append("")
    sample_ids = ["A09_kuro_lfp", "B03_trc_9042", "C01_retail_tax", "D07_bash_billing_tot", "R01_lidar_fusion"]
    for sid in sample_ids:
        lines.append(f"### `{sid}`")
        for m_id, md in models.items():
            rec = next((r for r in md["tool_records"] if r["task_id"] == sid), None)
            if rec:
                lines.append(
                    f"- **{md['display_name']}** (`pass={rec['is_pass']}`, `calls={rec['num_calls']}`, `reason={rec['failure_reason']}`): "
                    f"`{json.dumps(rec['turn_texts'], ensure_ascii=False)[:420]}`"
                )
        lines.append("")
    lines.append("> **Methodological Notes**: (1) `DiffLoopLM` active params (`0.32B/pass`) reflect unique active weights per forward pass iterated across `R=3` loops (`1.27B` GPU core + `0.70B` Engram table = `1.97B` total). (2) `DiffLoopLM` inference uses its CUDA-Graphed `IncrementalDecodeSession`, whereas HF models run via eager `transformers` (with LFM2.5 `causal_conv1d` using PyTorch fallback on Windows). (3) `DiffLoopLM` post-training included `【長期記憶照合コード: PK-...】` long-context anchors, whereas external models see this marker zero-shot (with native sequence-start BOS tokens preserved).")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. CLI & Sanity / Full Benchmark Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Head-to-Head External SLM Benchmark on RTX 4090")
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "external_slm_benchmark_v1"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sanity-only", action="store_true", help="Run 1-sample native tool-parser sanity across all models and exit.")
    ap.add_argument("--skip-3b", action="store_true", help="Skip Sarashina2.2-3B-Instruct if desired.")
    ap.add_argument("--repetition-penalty", type=float, default=1.0, help="Deterministic repetition penalty applied uniformly (1.0 = pure greedy).")
    ap.add_argument("--needle-trials", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    vfs = build_virtual_workspace()
    corpus = build_web_corpus()
    all_tasks = build_benchmark_64_tasks()
    tasks_to_run = [all_tasks[16], all_tasks[8], all_tasks[28]] if args.sanity_only else all_tasks  # B01_gw_502_cnt, A09_kuro_lfp, C01_retail_tax

    # Load Japanese text chunks from val_ja (clean real-world prose) for HF 32k passkey & speed benchmark
    h100_tok_path = ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"
    val_ja_bin = ROOT / "runs" / "diffloop_2b_h100" / "ckpt_stage2_32k" / "val_ja.uint16.bin"
    dl_tok = Tokenizer.from_file(str(h100_tok_path))
    mm_ja = np.memmap(val_ja_bin, dtype=np.uint16, mode="r")
    val_ja_chunks = [
        dl_tok.decode([int(x) for x in mm_ja[i * 4096 : (i + 1) * 4096].tolist() if x not in (0, 2, 9)], skip_special_tokens=True)
        for i in range(min(12, max(1, len(mm_ja) // 4096)))
    ]

    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

    model_specs = [
        {
            "id": "diffloop_v3_1_r3",
            "display_name": "DiffLoopLM v2-MoE (V3.1 @ R=3)",
            "kind": "diffloop",
            "ckpt": ROOT / "runs" / "diffloop_2b_posttrain_v3_1_ties_mopd" / "ckpt_post4_consolidated_final.pt",
            "active_loops": 3,
            "use_gear_tokens": False,
            "forbid_gear_tokens": True,
            "pretrain_tokens": "11.76B (0.012T)",
        },
        {
            "id": "diffloop_v2_1_r3",
            "display_name": "DiffLoopLM v2-MoE (V2.1 Tool-RLMF @ R=3)",
            "kind": "diffloop",
            "ckpt": ROOT / "runs" / "diffloop_2b_posttrain_v2_1_rlmf" / "ckpt_post4_consolidated_final.pt",
            "active_loops": 3,
            "use_gear_tokens": True,
            "forbid_gear_tokens": False,
            "pretrain_tokens": "11.76B (0.012T)",
        },
        {
            "id": "lfm25_1b2_instruct",
            "display_name": "LiquidAI/LFM2.5-1.2B-Instruct",
            "kind": "hf",
            "family": "lfm",
            "repo_id": "LiquidAI/LFM2.5-1.2B-Instruct",
            "max_ctx": 32768,
            "pretrain_tokens": "28,000B (28T)",
        },
        {
            "id": "sarashina22_1b_instruct",
            "display_name": "sbintuitions/sarashina2.2-1b-instruct-v0.1",
            "kind": "hf",
            "family": "sarashina",
            "repo_id": "sbintuitions/sarashina2.2-1b-instruct-v0.1",
            "max_ctx": 8192,
            "pretrain_tokens": "10,000B (10T)",
        },
    ]
    if not args.skip_3b:
        model_specs.append(
            {
                "id": "sarashina22_3b_instruct",
                "display_name": "sbintuitions/sarashina2.2-3b-instruct-v0.1",
                "kind": "hf",
                "family": "sarashina",
                "repo_id": "sbintuitions/sarashina2.2-3b-instruct-v0.1",
                "max_ctx": 8192,
                "pretrain_tokens": "10,000B (10T)",
            }
        )

    results: dict[str, Any] = {
        "device": args.device,
        "sanity_only": bool(args.sanity_only),
        "repetition_penalty": float(args.repetition_penalty),
        "models": {},
    }

    for spec in model_specs:
        m_t0 = time.time()
        print(f"\n[Bench] === Loading {spec['display_name']} ===", flush=True)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        if spec["kind"] == "diffloop":
            m = _load_2b_checkpoint(
                spec["ckpt"],
                args.device,
                mixed_bf16=False,
                offload_engram=False,
                trainable=False,
                checkpoint_loops=False,
            )
            m.eval()
            param_counts = _count_diffloop_params(m)
            sys_prof = (
                {"model_vram_gib": round(torch.cuda.memory_allocated(args.device) / (1024 ** 3), 3), "kv_cache": {}, "passkey_retrieval": {}}
                if args.sanity_only
                else _profile_diffloop_systems(m, dl_tok, val_ja_bin, active_loops=spec["active_loops"], device=args.device, needle_trials=args.needle_trials)
            )
            sess_eval = IncrementalDecodeSession(
                m,
                batch_size=1,
                max_seq_len=2560,
                active_loops=spec["active_loops"],
                dtype=torch.bfloat16,
                device=args.device,
                offload_engram_to_cpu=False,
                use_cuda_graph=True,
            )
            closed_recs: list[dict[str, Any]] = []
            tool_recs: list[dict[str, Any]] = []
            for t in tasks_to_run:
                if t.allow_closed_book and not args.sanity_only:
                    cb_r = _run_diffloop_episode(
                        sess_eval, dl_tok, t, vfs, corpus,
                        active_loops=spec["active_loops"], use_gear_tokens=spec["use_gear_tokens"],
                        forbid_gear_tokens=spec["forbid_gear_tokens"], tool_augmented=False,
                        repetition_penalty=args.repetition_penalty,
                    )
                    closed_recs.append(cb_r)
                t_r = _run_diffloop_episode(
                    sess_eval, dl_tok, t, vfs, corpus,
                    active_loops=spec["active_loops"], use_gear_tokens=spec["use_gear_tokens"],
                    forbid_gear_tokens=spec["forbid_gear_tokens"], tool_augmented=True,
                    repetition_penalty=args.repetition_penalty,
                )
                tool_recs.append(t_r)
            del sess_eval, m
        else:
            tok_hf = AutoTokenizer.from_pretrained(spec["repo_id"])
            m_hf = AutoModelForCausalLM.from_pretrained(spec["repo_id"], dtype=torch.bfloat16).to(args.device).eval()
            param_counts = _count_hf_params(m_hf)
            sys_prof = (
                {"model_vram_gib": round(torch.cuda.memory_allocated(args.device) / (1024 ** 3), 3), "kv_cache": {}, "passkey_retrieval": {}}
                if args.sanity_only
                else _profile_hf_model_systems(m_hf, tok_hf, val_ja_chunks, max_ctx=spec["max_ctx"], device=args.device, needle_trials=args.needle_trials)
            )
            closed_recs = []
            tool_recs = []
            for t in tasks_to_run:
                if t.allow_closed_book and not args.sanity_only:
                    cb_r = _run_hf_episode(
                        m_hf, tok_hf, t, vfs, corpus,
                        family=spec["family"], tool_augmented=False, max_ctx=spec["max_ctx"],
                        repetition_penalty=args.repetition_penalty, device=args.device,
                    )
                    closed_recs.append(cb_r)
                t_r = _run_hf_episode(
                    m_hf, tok_hf, t, vfs, corpus,
                    family=spec["family"], tool_augmented=True, max_ctx=spec["max_ctx"],
                    repetition_penalty=args.repetition_penalty, device=args.device,
                )
                tool_recs.append(t_r)
            del m_hf, tok_hf

        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        summary = _summarize_model_results(closed_recs, tool_recs)
        results["models"][spec["id"]] = {
            "display_name": spec["display_name"],
            "pretrain_tokens": spec["pretrain_tokens"],
            "param_counts": param_counts,
            "systems_profile": sys_prof,
            "summary": summary,
            "closed_records": closed_recs,
            "tool_records": tool_recs,
            "elapsed_sec": round(time.time() - m_t0, 2),
        }
        print(
            f"[Bench] Finished {spec['display_name']} in {time.time() - m_t0:.1f}s | "
            f"Tools={summary['tools_overall_64_pct']:.1f}% | Valid={summary['tool_call_syntax_validity_pct']:.1f}%",
            flush=True,
        )
        if args.sanity_only:
            for r in tool_recs:
                print(f"  [SANITY] {r['task_id']} pass={r['is_pass']} calls={r['num_calls']} valid={r['syntax_valid_calls']} | turns={r['turn_texts']}", flush=True)
        else:
            (out_dir / "benchmark_results_partial.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    results["total_wall_sec"] = round(time.time() - t_all, 2)
    out_json = out_dir / ("sanity_results.json" if args.sanity_only else "benchmark_results.json")
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.sanity_only:
        _write_benchmark_report_md(results, out_dir / "benchmark_report.md")
    print(f"[Bench] DONE in {results['total_wall_sec']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
