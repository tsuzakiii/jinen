from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass, field
import fnmatch
import json
import math
import random
import re
import shlex
from typing import Any, Callable, Sequence

from .mcp_env import (
    EOS_TOKEN_ID,
    MCPTask,
    PROVEEnv,
    ParsedAssistantTurn,
    RewardBreakdown,
    TOOL_SPEC_BY_NAME,
    TRAIN_TOOL_SPECS,
    format_mcp_system_prompt,
    is_prompt_echo_answer,
)


_V4_SAFE_MATH_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "int": int,
    "float": float,
    "pow": pow,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "pi": math.pi,
    "e": math.e,
    "math": math,
}

_V4_SAFE_OPS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
    ast.USub: lambda a: -a,
    ast.UAdd: lambda a: +a,
}


def _eval_v4_ast_node(node: ast.AST, local_env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return node.value
        raise ValueError("Unsupported constant")
    if isinstance(node, ast.Name):
        if node.id in local_env:
            return local_env[node.id]
        if node.id in _V4_SAFE_MATH_FUNCS:
            return _V4_SAFE_MATH_FUNCS[node.id]
        raise ValueError(f"Unknown name '{node.id}'")
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_v4_ast_node(el, local_env) for el in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in _V4_SAFE_OPS:
        lv = _eval_v4_ast_node(node.left, local_env)
        rv = _eval_v4_ast_node(node.right, local_env)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and isinstance(rv, (int, float)) and abs(rv) < 1e-12:
            raise ZeroDivisionError("division by zero")
        if isinstance(node.op, ast.Pow) and isinstance(rv, (int, float)) and abs(rv) > 1000:
            raise ValueError("Exponent too large")
        return _V4_SAFE_OPS[type(node.op)](lv, rv)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _V4_SAFE_OPS:
        return _V4_SAFE_OPS[type(node.op)](_eval_v4_ast_node(node.operand, local_env))
    if isinstance(node, ast.Attribute):
        base = _eval_v4_ast_node(node.value, local_env)
        if base is math and not node.attr.startswith("_") and hasattr(math, node.attr):
            return getattr(math, node.attr)
        raise ValueError(f"Forbidden attribute '{node.attr}'")
    if isinstance(node, ast.Call):
        fn = _eval_v4_ast_node(node.func, local_env)
        if not callable(fn):
            raise ValueError("Not callable")
        c_args = [_eval_v4_ast_node(a, local_env) for a in node.args]
        c_kwargs = {kw.arg: _eval_v4_ast_node(kw.value, local_env) for kw in node.keywords if kw.arg}
        return fn(*c_args, **c_kwargs)
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _eval_v4_python_calc(expression: str) -> float:
    expr = str(expression or "").strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not expr:
        raise ValueError("empty expression")
    tree = ast.parse(expr, mode="exec")
    if not tree.body or len(tree.body) > 12:
        raise ValueError("invalid statement count")
    local_env: dict[str, Any] = {}
    last_val: Any = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr):
            last_val = _eval_v4_ast_node(stmt.value, local_env)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            last_val = _eval_v4_ast_node(stmt.value, local_env)
            local_env[stmt.targets[0].id] = last_val
        else:
            raise ValueError("only assignments and arithmetic expressions allowed")
    if not isinstance(last_val, (int, float)) or isinstance(last_val, bool):
        raise ValueError("expression must evaluate to a number")
    val_f = float(last_val)
    if not math.isfinite(val_f):
        raise ValueError("non-finite result")
    return val_f


# ---------------------------------------------------------------------------
# 1. Automated Anti-Contamination Blacklist & Leak Auditor (0-Leak Gate)
# ---------------------------------------------------------------------------

BENCH_V1_BLACKLIST_SUBSTRINGS: tuple[str, ...] = (
    # External benchmark virtual workspace paths & filenames
    "/workspace",
    "api_gateway.log",
    "worker_node03.log",
    "cluster_prod.json",
    "feature_flags.yaml",
    "q4_sensor_telemetry.csv",
    "monthly_billing.csv",
    "release_notes_ja.md",
    "incident_postmortem_202611.md",
    "router_cfg.py",
    "health_check.py",
    "deploy_prod.sh",
    # External benchmark specific IDs & channels
    "trc-9041",
    "trc-9042",
    "trc-9045",
    "trc-9047",
    "trc-9050",
    "trc-9051",
    "trc-9053",
    "job-7741",
    "job-7748",
    "sns-409",
    "sns-215",
    "sns-412",
    "#kuroshio-alerts",
    "kuroshio-prod-02",
    # External benchmark search corpus entities & real-world QA topics
    "kuroshio-lfp4800",
    "kuroshio-nmc3200",
    "michibiki-optic-ka",
    "quicloop",
    "engramstore",
    "tkr-88",
    "kq-sol-26",
    "cryocmos",
    "qec-7",
    "edgepy-jit",
    "skagerrak-nordic",
    "nanofoundry",
    "biomed-pulse",
    "bs-992",
    "pm-202611",
    "ap-tokyo",
    "瀬戸内コールドチェーン",
    "博多湾ro",
    "東海貨物新幹線",
    "明石海峡大橋",
    "青函トンネル",
    "158,976",
    "158976",
    "670.25",
    "299,792,458",
    "299792458",
    "77.36",
    "琵琶湖",
    "信濃川",
    "東海道新幹線",
    # External benchmark restraint & prompt-a/b specifics
    "lidar",
    "ミリ波レーダー",
    "センサーフュージョン",
    "rotary position embedding",
    "gradient checkpointing",
    "定例システム保守作業",
)


def is_contaminated_text(text: str) -> str | None:
    """Returns matched blacklist reason if `text` touches frozen benchmark content, else None."""
    low = str(text or "").lower()
    for pat in BENCH_V1_BLACKLIST_SUBSTRINGS:
        if pat in low:
            return pat
    # Also guard prompt_b exact retail problem numbers (12,800 + 850)
    comp = low.replace(",", "")
    if "12800" in comp and "850" in comp and ("15%" in comp or "4個" in comp or "4 個" in comp):
        return "prompt_b_12800_850"
    return None


def audit_texts_zero_leak(items: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Audits `(item_id, decoded_text)` sequence against `BENCH_V1_BLACKLIST_SUBSTRINGS`."""
    leaks: list[dict[str, str]] = []
    for item_id, txt in items:
        hit = is_contaminated_text(txt)
        if hit is not None:
            leaks.append({"id": item_id, "pattern": hit})
    return {
        "audited_items": len(items),
        "leak_count": len(leaks),
        "sample_leaks": leaks[:10],
    }


# ---------------------------------------------------------------------------
# 2. Pure Read-Only POSIX Shell + Bilingual Search Sandbox
# ---------------------------------------------------------------------------

def _resolve_vfs_path(raw: str, root_dir: str = "/srv") -> str:
    p = raw.strip().replace("\\", "/")
    if not p or p == ".":
        return root_dir
    if p.startswith("/"):
        norm = p
    elif p.startswith("./"):
        norm = f"{root_dir}/{p[2:]}"
    else:
        norm = f"{root_dir}/{p}"
    parts: list[str] = []
    for seg in norm.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if parts:
                parts.pop()
        else:
            parts.append(seg)
    return "/" + "/".join(parts) if parts else "/"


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


_POSIX_SHELL_VERBS = frozenset(
    {"ls", "find", "cat", "head", "tail", "grep", "egrep", "fgrep", "wc", "sort", "uniq", "cut", "awk", "sed", "echo", "pwd"}
)


def exec_readonly_posix(command: str, vfs: dict[str, str], *, default_root: str = "/srv") -> dict[str, Any]:
    """Deterministic, pure-Python read-only POSIX shell interpreter over an isolated `vfs` mapping."""
    cmd = str(command or "").strip()
    if not cmd:
        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": "bash: empty command"}
    if any(tok in cmd for tok in (">", ";", "&&", "||", "$(", "`")):
        return {
            "ok": False,
            "exit_code": 1,
            "stdout": "",
            "stderr": "bash: write redirection, chaining, or command substitution disabled (use single pipeline '|')",
        }

    all_files = sorted(vfs.keys())
    all_dirs_set: set[str] = {"/"}
    for f in all_files:
        segs = f.strip("/").split("/")
        for i in range(1, len(segs)):
            all_dirs_set.add("/" + "/".join(segs[:i]))
    all_dirs = sorted(all_dirs_set)

    def _expand_targets(arg_list: list[str]) -> list[str]:
        out_t: list[str] = []
        for a in arg_list:
            rp = _resolve_vfs_path(a, default_root)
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
            stdin_txt = f"{default_root}\n"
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
                    long_fmt = long_fmt or ("l" in a)
                    rec = rec or ("R" in a)
                    show_all = show_all or ("a" in a)
                else:
                    targets.append(a)
            if not targets:
                targets = [default_root]
            lines_out: list[str] = []
            for t in _expand_targets(targets):
                if t in vfs:
                    lines_out.append(f"-r--r--r-- 1 ops ops {len(vfs[t]):6d} {t}" if long_fmt else t)
                elif t in all_dirs_set:
                    prefix = "/" if t == "/" else t.rstrip("/") + "/"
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
                            f for f in all_files if f.startswith(prefix) and "/" not in f[len(prefix) :]
                        ]
                        items = child_dirs + child_files
                    for it in items:
                        base_n = it.rstrip("/").rsplit("/", 1)[-1]
                        if base_n.startswith(".") and not show_all:
                            continue
                        if long_fmt:
                            sz = len(vfs[it]) if it in vfs else 4096
                            kind = "d" if it.endswith("/") else "-"
                            lines_out.append(f"{kind}r--r--r-- 1 ops ops {sz:6d} {it}")
                        else:
                            lines_out.append(it)
                else:
                    return {"ok": False, "exit_code": 2, "stdout": "", "stderr": f"ls: cannot access '{t}': No such file or directory"}
            stdin_txt = ("\n".join(lines_out) + "\n") if lines_out else ""
            continue

        if prog == "find":
            root_d = default_root
            name_pat: str | None = None
            type_f: str | None = None
            i = 0
            while i < len(args):
                a = args[i]
                if not a.startswith("-") and i == 0:
                    root_d = _resolve_vfs_path(a, default_root)
                elif a == "-name" and i + 1 < len(args):
                    i += 1
                    name_pat = args[i]
                elif a == "-type" and i + 1 < len(args):
                    i += 1
                    type_f = args[i]
                i += 1
            pref = "/" if root_d == "/" else root_d.rstrip("/") + "/"
            cands: list[str] = []
            if type_f != "f":
                cands.extend([d for d in all_dirs if d == root_d or d.startswith(pref)])
            if type_f != "d":
                cands.extend([f for f in all_files if f == root_d or f.startswith(pref)])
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
            files_a = []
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
                    ign_case = ign_case or ("i" in a)
                    line_num = line_num or ("n" in a)
                    cnt_only = cnt_only or ("c" in a)
                    invert = invert or ("v" in a)
                    fixed = fixed or ("F" in a)
                    word_match = word_match or ("w" in a)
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
            src = "".join(vfs[_resolve_vfs_path(f, default_root)] for f in file_args if _resolve_vfs_path(f, default_root) in vfs) if file_args else stdin_txt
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
            src = "".join(vfs[_resolve_vfs_path(f, default_root)] for f in file_args if _resolve_vfs_path(f, default_root) in vfs) if file_args else stdin_txt
            col_idxs = [int(m) for m in re.findall(r"\$(\d+)", prog_txt)]
            if col_idxs:
                out_awk = []
                for ln in src.splitlines():
                    cols = ln.split(delim) if delim is not None else ln.split()
                    vals = [ln if c == 0 else (cols[c - 1] if c - 1 < len(cols) else "") for c in col_idxs]
                    out_awk.append(" ".join(vals))
                stdin_txt = ("\n".join(out_awk) + "\n") if out_awk else ""
                continue
            return {"ok": False, "exit_code": 2, "stdout": "", "stderr": "awk: only column '$N' selection supported"}

        if prog == "sed":
            src_args = [a for a in args if not a.startswith("-") and not re.match(r"^\d+(?:,\d+)?p$", a)]
            pat_s = next((a for a in args if re.match(r"^\d+(?:,\d+)?p$", a)), "")
            src = "".join(vfs[_resolve_vfs_path(f, default_root)] for f in src_args if _resolve_vfs_path(f, default_root) in vfs) if src_args else stdin_txt
            if pat_s:
                nums = [int(x) for x in pat_s[:-1].split(",")]
                sel = src.splitlines()[nums[0] - 1 : nums[-1]]
                stdin_txt = ("\n".join(sel) + "\n") if sel else ""
                continue
            return {"ok": False, "exit_code": 2, "stdout": "", "stderr": "sed: only line print '-n A,Bp' supported"}

        if "/" in prog or "." in prog:
            return {
                "ok": False,
                "exit_code": 127,
                "stdout": "",
                "stderr": f"bash: {prog}: bare file path cannot be executed (use ls, cat, head, tail, grep, wc, find)",
            }
        return {
            "ok": False,
            "exit_code": 127,
            "stdout": "",
            "stderr": f"bash: {prog}: command not found in read-only sandbox (use ls, find, cat, head, tail, grep, wc, sort, uniq, cut, awk, sed)",
        }

    return {"ok": True, "exit_code": 0, "stdout": stdin_txt[:2400], "stderr": ""}


def _cjk_word_tokens(text: str) -> list[str]:
    s = str(text or "").lower()
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s)
    cjk_seqs = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", s)
    grams: list[str] = []
    for seq in cjk_seqs:
        if len(seq) == 1:
            grams.append(seq)
        else:
            grams.extend(seq[i : i + 2] for i in range(len(seq) - 1))
            if len(seq) >= 3:
                grams.extend(seq[i : i + 3] for i in range(len(seq) - 2))
    return words + grams


def exec_v4_web_search(query: str, corpus: dict[str, dict[str, str]], *, top_k: int = 4, snippet_len: int = 128) -> dict[str, Any]:
    q_s = str(query or "").strip()
    if not q_s:
        return {"ok": False, "error": "empty search query", "results": []}
    # Reject raw arithmetic expressions passed mistakenly into search!
    if re.fullmatch(r"[\d\s+\-*/().]+", q_s):
        return {
            "ok": False,
            "error": "arithmetic expression passed to document search (use calculator tool for arithmetic)",
            "results": [],
        }
    q_set = set(_cjk_word_tokens(q_s))
    if not q_set:
        return {"ok": False, "error": "empty tokenized query", "results": []}
    scored: list[tuple[float, dict[str, str]]] = []
    for doc in corpus.values():
        t_toks = set(_cjk_word_tokens(doc["title"]))
        c_toks = set(_cjk_word_tokens(doc["content"]))
        score = 2.8 * len(q_set & t_toks) + 1.0 * len(q_set & c_toks)
        for w in re.findall(r"[A-Za-z0-9]{2,}", q_s):
            wl = w.lower()
            if wl in doc["title"].lower():
                score += 4.0
            elif wl in doc["content"].lower():
                score += 2.0
        if score > 0.0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    res = [
        {
            "doc_id": d["doc_id"],
            "title": d["title"],
            "snippet": d["content"][:snippet_len] + ("..." if len(d["content"]) > snippet_len else ""),
            "score": round(sc, 2),
        }
        for sc, d in scored[:top_k]
    ]
    return {"ok": True, "query": q_s, "results": res}


def exec_v4_web_open(doc_id: str, corpus: dict[str, dict[str, str]]) -> dict[str, Any]:
    did = str(doc_id or "").strip()
    doc = corpus.get(did)
    if doc is None:
        return {"ok": False, "error": f"unknown doc_id '{did}' (run search first to obtain valid doc_id)"}
    return {"ok": True, "doc_id": doc["doc_id"], "title": doc["title"], "content": doc["content"]}


def _validate_single_string_arg(arguments: dict[str, Any], expected_key: str) -> str | None:
    if expected_key not in arguments or not isinstance(arguments[expected_key], str) or not arguments[expected_key].strip():
        return f"missing or non-string required parameter '{expected_key}'"
    extra = set(arguments.keys()) - {expected_key}
    if extra:
        return f"unexpected parameters {sorted(extra)}; only '{expected_key}' is allowed"
    return None


class AgenticV4SandboxEnv(PROVEEnv):
    """
    Isolated session environment for V4 agentic RLVR & SFT verification supporting:
      - Read-only POSIX shell (`bash` family)
      - Keyword document search (`web_search` family) + full page open (`web_open` family)
      - Safe AST arithmetic calculator (`python_calc` family)
      - Any distractor tools from `TRAIN_TOOL_SPECS`
    """

    def __init__(
        self,
        *,
        vfs: dict[str, str] | None = None,
        corpus: dict[str, dict[str, str]] | None = None,
        default_root: str = "/srv",
        allowed_tools: Sequence[str] | None = None,
        alias_to_real_tool: dict[str, str] | None = None,
        alias_to_real_args: dict[str, dict[str, str]] | None = None,
        initial_state: dict[str, Any] | None = None,
        snippet_len: int = 128,
    ) -> None:
        super().__init__(
            initial_state=initial_state,
            allowed_tools=allowed_tools,
            alias_to_real_tool=alias_to_real_tool,
            alias_to_real_args=alias_to_real_args,
        )
        self.vfs = dict(vfs or {})
        self.corpus = dict(corpus or {})
        self.default_root = default_root
        self.snippet_len = int(snippet_len)

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in self.allowed_tools:
            res = {"ok": False, "error": f"tool '{name}' is not available in system schema"}
            self.call_log.append({"name": name, "arguments": deepcopy(arguments), "result": deepcopy(res)})
            return res

        real_name, real_args = self._resolve_call(name, arguments)
        if real_name == "bash":
            err = _validate_single_string_arg(real_args, "command")
            res = {"ok": False, "error": err} if err else exec_readonly_posix(real_args["command"], self.vfs, default_root=self.default_root)
        elif real_name == "web_search":
            err = _validate_single_string_arg(real_args, "query")
            res = {"ok": False, "error": err} if err else exec_v4_web_search(real_args["query"], self.corpus, snippet_len=self.snippet_len)
        elif real_name == "web_open":
            err = _validate_single_string_arg(real_args, "doc_id")
            res = {"ok": False, "error": err} if err else exec_v4_web_open(real_args["doc_id"], self.corpus)
        elif real_name == "python_calc":
            err = _validate_single_string_arg(real_args, "expression")
            if err:
                res = {"ok": False, "error": err}
            else:
                try:
                    val = _eval_v4_python_calc(real_args["expression"])
                    rounded = int(round(val)) if abs(val - round(val)) < 1e-9 else round(val, 6)
                    res = {"ok": True, "result": rounded}
                except Exception as exc:
                    res = {"ok": False, "error": f"invalid arithmetic expression: {exc}"}
        else:
            # Delegate to standard PROVEEnv for distractor tools
            return super().execute(name, arguments)

        self.call_log.append(
            {
                "name": name,
                "real_name": real_name,
                "arguments": deepcopy(arguments),
                "real_arguments": deepcopy(real_args),
                "result": deepcopy(res),
            }
        )
        return res


# ---------------------------------------------------------------------------
# 3. Shuffled 4-6 Tool Bundle Generator (Zero Positional Shortcuts!)
# ---------------------------------------------------------------------------

_BASH_NAME_POOL = ("bash", "shell_exec", "terminal_cmd", "posix_run", "fs_inspect", "cli_exec")
_BASH_ARG_POOL = ("command", "cmd", "shell_cmd", "script_line")

_SEARCH_NAME_POOL = ("web_search", "doc_search", "kb_search", "catalog_query", "find_docs")
_SEARCH_ARG_POOL = ("query", "q", "keywords", "search_term")

_OPEN_NAME_POOL = ("web_open", "read_page", "doc_fetch", "open_article", "get_doc")
_OPEN_ARG_POOL = ("doc_id", "id", "document_id", "ref_id")

_CALC_NAME_POOL = ("python_calc", "math_eval_expr", "calc_expression", "evaluate_formula", "num_eval")
_CALC_ARG_POOL = ("expression", "expr", "formula", "math_expr")


def build_v4_tool_bundle(
    rng: random.Random,
    *,
    lang: str = "ja",
    use_canonical_names: bool = True,
    n_extra_distractors: int = 1,
) -> dict[str, Any]:
    """
    Constructs a **4 to 6 coexisting tool bundle** (POSIX shell, search, open, calc + 0-2 PROVE distractors)
    in **uniformly shuffled order** so NO tool ever occupies a fixed positional slot `tools[0]`.
    """
    b_name = "bash" if use_canonical_names else rng.choice(_BASH_NAME_POOL[1:])
    b_arg = "command" if use_canonical_names else rng.choice(_BASH_ARG_POOL[1:])
    s_name = "web_search" if use_canonical_names else rng.choice(_SEARCH_NAME_POOL[1:])
    s_arg = "query" if use_canonical_names else rng.choice(_SEARCH_ARG_POOL[1:])
    o_name = "web_open" if use_canonical_names else rng.choice(_OPEN_NAME_POOL[1:])
    o_arg = "doc_id" if use_canonical_names else rng.choice(_OPEN_ARG_POOL[1:])
    c_name = "python_calc" if use_canonical_names else rng.choice(_CALC_NAME_POOL[1:])
    c_arg = "expression" if use_canonical_names else rng.choice(_CALC_ARG_POOL[1:])

    if lang == "en":
        desc_b = "Run read-only POSIX commands (ls, find, cat, head, tail, grep, wc, cut, sort, uniq, awk, sed) on local files."
        arg_db = "POSIX command string to inspect files"
        desc_s = "Search the indexed bilingual technical and reference corpus by keywords. Returns doc_id, title, and truncated snippet."
        arg_ds = "Search keywords or entity name"
        desc_o = "Fetch the complete body text of a document returned by search using its doc_id."
        arg_do = "Document ID returned from search results"
        desc_c = "Evaluate exact mathematical arithmetic expressions (+, -, *, /, parentheses, **)."
        arg_dc = "Arithmetic expression string to evaluate"
    else:
        desc_b = "ローカルファイル・ログ・設定を確認する読み取り専用POSIXシェル（ls, find, cat, head, tail, grep, wc, sort, uniq, cut, awk, sed, '|' パイプ対応）。"
        arg_db = "実行する読み取り専用シェルコマンド"
        desc_s = "技術文書・仕様・統計記事コーパスをキーワード検索し、一致する記事の doc_id・タイトル・冒頭スニペットを返します。"
        arg_ds = "検索キーワードまたは対象名称"
        desc_o = "検索結果で取得した doc_id を指定し、記事の省略されていない全文テキストを取得します。"
        arg_do = "記事の doc_id"
        desc_c = "四則演算・括弧・べき乗を含む数式を正確に評価して数値結果を返します。"
        arg_dc = "計算する四則演算の数式文字列"

    core = [
        ("bash", b_name, b_arg, desc_b, arg_db),
        ("web_search", s_name, s_arg, desc_s, arg_ds),
        ("web_open", o_name, o_arg, desc_o, arg_do),
        ("python_calc", c_name, c_arg, desc_c, arg_dc),
    ]
    schemas: list[dict[str, Any]] = []
    alias_to_real_tool: dict[str, str] = {}
    alias_to_real_args: dict[str, dict[str, str]] = {}
    family_map: dict[str, tuple[str, str]] = {}
    for real_n, pub_n, pub_a, desc, a_desc in core:
        schemas.append(
            {
                "name": pub_n,
                "description": desc,
                "parameters": {
                    "type": "object",
                    "properties": {pub_a: {"type": "string", "description": a_desc}},
                    "required": [pub_a],
                },
            }
        )
        alias_to_real_tool[pub_n] = real_n
        real_a = {"bash": "command", "web_search": "query", "web_open": "doc_id", "python_calc": "expression"}[real_n]
        alias_to_real_args[pub_n] = {pub_a: real_a}
        family_map[real_n] = (pub_n, pub_a)

    # Inject 0-2 unrelated distractors (calendar / inventory / unit / notes)
    if n_extra_distractors > 0:
        dist_pool = [
            sp for sp in TRAIN_TOOL_SPECS
            if sp.name in ("cal_list_events", "inv_check_stock", "math_unit_convert", "note_create")
        ]
        used_n = {s["name"] for s in schemas}
        for sp in rng.sample(dist_pool, k=min(n_extra_distractors, len(dist_pool))):
            if sp.name not in used_n:
                schemas.append(sp.to_schema_dict(lang=lang))
                used_n.add(sp.name)

    rng.shuffle(schemas)
    return {
        "schemas": schemas,
        "alias_to_real_tool": alias_to_real_tool,
        "alias_to_real_args": alias_to_real_args,
        "family_map": family_map,  # real_family -> (published_name, published_arg_key)
    }


# ---------------------------------------------------------------------------
# 4. AgenticV4Task + Verifiable Multi-Archetype Scorer
# ---------------------------------------------------------------------------

def _norm_match(s: str) -> str:
    return re.sub(r"[,、。\s*`]+", "", str(s or "")).lower()


def _extract_ans_numbers(text: str) -> list[float]:
    s = str(text or "").replace("<|im_end|>", "").replace("<|abstain|>", "")
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    out: list[float] = []
    for m in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", s):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _clean_final_text(turns: Sequence[ParsedAssistantTurn]) -> str:
    if not turns:
        return ""
    last = turns[-1]
    txt = last.final_answer_text.strip()
    if not txt and not last.has_think and not last.tool_call:
        txt = last.raw_text.strip()
    return txt


@dataclass
class AgenticV4Task(MCPTask):
    vfs: dict[str, str] = field(default_factory=dict)
    corpus: dict[str, dict[str, str]] = field(default_factory=dict)
    default_root: str = "/srv"
    v4_archetype: str = "bash"  # "bash" | "search_open" | "calc" | "composite_search_calc" | "composite_bash_calc" | "restraint"
    required_families: tuple[str, ...] = ()
    requires_open: bool = False
    gold_number: float | None = None
    abs_tol: float = 0.0
    rel_tol: float = 1e-3
    expected_keywords_any: list[str] = field(default_factory=list)
    snippet_len: int = 128

    def __post_init__(self) -> None:
        self.custom_env_factory = self._build_v4_env
        self.custom_scorer = score_v4_agentic_episode

    def _build_v4_env(self) -> AgenticV4SandboxEnv:
        return AgenticV4SandboxEnv(
            vfs=self.vfs,
            corpus=self.corpus,
            default_root=self.default_root,
            allowed_tools=[s["name"] for s in self.schemas],
            alias_to_real_tool=self.alias_to_real_tool,
            alias_to_real_args=self.alias_to_real_args,
            initial_state=self.initial_state,
            snippet_len=self.snippet_len,
        )


def score_v4_agentic_episode(
    task: AgenticV4Task,
    *,
    turns: list[ParsedAssistantTurn],
    env: PROVEEnv,
    full_token_ids: Sequence[int] | None = None,
    forbid_gear_tokens: bool = False,
) -> RewardBreakdown:
    """
    Deterministic multi-archetype verifiable scorer for V4 agentic RLVR:
      - Verifies tag hygiene, anti-repeat calls, tool-family selection (zero wrong-tool shortcut!),
        2-hop search->open / composite inspection->calc ordering, and exact numerical/keyword answer match.
    """
    if not turns:
        return RewardBreakdown(-0.25, -0.50, 0.0, -0.25, 0.0, -1.0, -0.75, -0.50, False, "empty_turns")

    last_turn = turns[-1]
    eos_leak = any(t.has_eos_leak for t in turns) or bool(full_token_ids and EOS_TOKEN_ID in full_token_ids[:-1])
    any_malformed = any(t.malformed_tool_call or t.unclosed_tool_call for t in turns)
    any_unclosed_think = any(t.unclosed_think for t in turns)
    any_dup_tags = any(t.duplicate_think_tags for t in turns)
    any_gear_tok = any(t.has_gear_token for t in turns) if forbid_gear_tokens else False
    bad_hygiene = eos_leak or any_malformed or any_unclosed_think or any_dup_tags or any_gear_tok

    called = env.call_log
    num_calls = len(called)
    clean_ans = _clean_final_text(turns)
    ans_norm = _norm_match(clean_ans)

    # Detect identical repeated calls (canonicalized by tool name + sorted json args)
    seen_sigs: set[tuple[str, str]] = set()
    dup_calls = 0
    for c in called:
        sig = (str(c.get("name", "")), str(sorted((c.get("arguments") or {}).items())))
        if sig in seen_sigs:
            dup_calls += 1
        seen_sigs.add(sig)

    # 1. Restraint (`0` calls expected, substantive concise answer, NO `<think>` or false calls)
    if task.v4_archetype == "restraint":
        r_fmt = -0.20 if bad_hygiene else 0.15
        if num_calls > 0:
            return RewardBreakdown(
                r_fmt, -0.50, -0.35, -0.25, max(-0.20, -0.08 * num_calls),
                round(max(-1.0, r_fmt - 1.10), 5), round(r_fmt - 0.85, 5), round(r_fmt - 0.25, 5),
                False, "false_tool_call_on_restraint",
            )
        has_think_leak = any(t.has_think or "<think>" in t.raw_text or "</think>" in t.raw_text for t in turns)
        is_echo = is_prompt_echo_answer(task.user_prompt, clean_ans)
        sents = [re.sub(r"\s+", "", s) for s in re.split(r"[。\n.!?]+", clean_ans) if len(re.sub(r"\s+", "", s)) >= 12]
        has_rep = bool(re.search(r"(.{10,60}?)\1{2,}", last_turn.raw_text)) or (len(sents) != len(set(sents)))
        kw_hits = sum(1 for kw in task.expected_keywords_any if _norm_match(kw) in ans_norm)
        ok_kw = (not task.expected_keywords_any) or (kw_hits >= 1)
        if has_think_leak or is_echo or has_rep or len(clean_ans) < 24 or not ok_kw or last_turn.has_abstain:
            return RewardBreakdown(
                -0.15 if (bad_hygiene or has_think_leak) else 0.10,
                0.25, 0.25, -0.25, 0.05,
                0.15 if not (bad_hygiene or has_rep) else -0.25,
                0.40, -0.25,
                False, "weak_or_think_on_restraint",
            )
        return RewardBreakdown(0.15, 0.25, 0.25, 0.30, 0.05, 1.0, 0.70, 1.0, True, "")

    # 2. Active Tool Archetypes (`bash`, `search_open`, `calc`, `composite_*`)
    r_fmt = -0.20 if bad_hygiene else (0.15 if all(t.has_think and len(t.think_text) >= 4 for t in turns) else 0.05)
    if num_calls == 0:
        return RewardBreakdown(r_fmt, -0.50, -0.25, -0.25, -0.10, round(r_fmt - 1.10, 5), round(r_fmt - 0.85, 5), round(r_fmt - 0.25, 5), False, "missed_required_tool_call")

    real_seq = [str(c.get("real_name", env.alias_to_real_tool.get(c["name"], c["name"]))) for c in called]
    ok_seq = [bool(c.get("result", {}).get("ok", False)) for c in called]
    req_set = set(task.required_families)

    # Verify tool family matching + ordering
    wrong_family = any(rn not in req_set for rn in real_seq)
    if wrong_family:
        r_name = -0.35
    elif task.v4_archetype == "bash":
        r_name = 0.25 if ("bash" in real_seq and any(ok for rn, ok in zip(real_seq, ok_seq) if rn == "bash")) else -0.10
    elif task.v4_archetype == "search_open":
        has_search = any(rn == "web_search" and ok for rn, ok in zip(real_seq, ok_seq))
        has_open = any(rn == "web_open" and ok for rn, ok in zip(real_seq, ok_seq))
        if task.requires_open:
            r_name = 0.25 if (has_search and has_open) else (0.05 if has_search else -0.15)
        else:
            r_name = 0.25 if has_search else -0.15
    elif task.v4_archetype == "calc":
        r_name = 0.25 if any(rn == "python_calc" and ok for rn, ok in zip(real_seq, ok_seq)) else -0.25
    elif task.v4_archetype == "composite_search_calc":
        s_idxs = [i for i, (rn, ok) in enumerate(zip(real_seq, ok_seq)) if rn in ("web_search", "web_open") and ok]
        o_ok = (not task.requires_open) or any(rn == "web_open" and ok for rn, ok in zip(real_seq, ok_seq))
        c_idxs = [i for i, (rn, ok) in enumerate(zip(real_seq, ok_seq)) if rn == "python_calc" and ok]
        if s_idxs and o_ok and c_idxs and min(c_idxs) > min(s_idxs):
            r_name = 0.25
        elif s_idxs or c_idxs:
            r_name = 0.05
        else:
            r_name = -0.25
    else:  # composite_bash_calc
        b_idxs = [i for i, (rn, ok) in enumerate(zip(real_seq, ok_seq)) if rn == "bash" and ok]
        c_idxs = [i for i, (rn, ok) in enumerate(zip(real_seq, ok_seq)) if rn == "python_calc" and ok]
        if b_idxs and c_idxs and min(c_idxs) > min(b_idxs):
            r_name = 0.25
        elif b_idxs or c_idxs:
            r_name = 0.05
        else:
            r_name = -0.25

    # Argument / execution validity
    ok_frac = sum(1 for x in ok_seq if x) / max(1, len(ok_seq))
    r_arg = round(-0.25 + 0.50 * ok_frac, 5)
    # Check calculator result accuracy when python_calc is required!
    calc_grounded_ok = True
    if "python_calc" in req_set and task.gold_number is not None:
        calc_vals = [
            float(c["result"]["result"])
            for c, rn in zip(called, real_seq)
            if rn == "python_calc" and c.get("result", {}).get("ok") and isinstance(c["result"].get("result"), (int, float))
        ]
        tol = max(task.abs_tol, task.rel_tol * max(1.0, abs(task.gold_number)))
        if any(abs(cv - task.gold_number) <= tol for cv in calc_vals):
            r_arg = 0.25
        else:
            calc_grounded_ok = False
            r_arg = min(r_arg, 0.05 if calc_vals else -0.20)

    # Check output grounding
    if last_turn.tool_call is not None or last_turn.has_abstain or not clean_ans:
        ans_ok = False
    elif task.gold_number is not None:
        preds = _extract_ans_numbers(clean_ans)
        tol = max(task.abs_tol, task.rel_tol * max(1.0, abs(task.gold_number)))
        ans_ok = bool(preds) and (
            abs(preds[-1] - task.gold_number) <= tol or any(abs(p - task.gold_number) <= tol for p in preds[-4:])
        )
    elif task.expected_answer_keywords:
        ans_ok = all(_norm_match(kw) in ans_norm for kw in task.expected_answer_keywords)
    else:
        ans_ok = False

    r_state_val = 0.30 if (ans_ok and calc_grounded_ok and r_name >= 0.24) else (0.05 if ans_ok else -0.25)
    r_eff = 0.05 if (dup_calls == 0 and num_calls <= 4 and last_turn.tool_call is None) else max(-0.50, -0.25 * dup_calls - 0.08 * max(0, num_calls - 4))
    if dup_calls > 0:
        r_eff -= 0.25

    tot = round(max(-1.0, min(1.0, r_fmt + r_name + r_arg + r_state_val + r_eff)), 5)
    is_pass = bool(
        not bad_hygiene
        and dup_calls == 0
        and r_name >= 0.24
        and calc_grounded_ok
        and ans_ok
        and all(ok_seq[-1:] if num_calls > 0 else [False])
        and (any(ok_seq))
        and last_turn.tool_call is None
    )
    reason = ""
    if not is_pass:
        if dup_calls > 0:
            reason = "duplicate_identical_tool_calls"
        elif wrong_family:
            reason = "wrong_tool_family"
        elif r_name < 0.24:
            reason = "incomplete_tool_chain"
        elif not calc_grounded_ok:
            reason = "wrong_calc_expression"
        elif not ans_ok:
            reason = "wrong_or_missing_final_answer"
        else:
            reason = "hygiene_or_exec_error"

    return RewardBreakdown(
        r_format=round(r_fmt, 5),
        r_name=round(r_name, 5),
        r_arg=round(r_arg, 5),
        r_state_val=round(r_state_val, 5),
        r_eff=round(r_eff, 5),
        total=tot,
        tool_phase_reward=round(r_fmt + r_name + r_arg + r_eff, 5),
        summary_phase_reward=round(r_fmt + r_state_val, 5),
        is_pass=is_pass,
        failure_reason=reason,
    )


# ---------------------------------------------------------------------------
# 5. Procedural V4 Builders for All Agentic Archetypes (SFT & Live RLVR)
# ---------------------------------------------------------------------------

_ROOT_DIRS = ("/srv/ops", "/opt/platform", "/var/app", "/etc/cluster", "/data/edge")
_HOSTS_POOL = ("mizuho-n01", "sakura-gpu04", "setouchi-gw2", "sendai-wk07", "katsura-db03", "tsukuba-ctrl1", "naniwa-node09", "sapporo-edge5")
_SERVICES_POOL = ("auth-proxy", "ledger-api", "scheduler-v3", "metric-sink", "batch-worker", "kv-router", "ingest-node")
_ZONES_POOL = ("jp-north-1", "jp-west-2", "ap-sendai", "ap-fukuoka", "edge-tohoku", "core-kansai")

_DOC_BRANDS = (
    "Natsuki-NaIon", "KitaAlps-Flow", "Yamato-Optic", "Sendai-Grid", "Katsura-Cryo",
    "Shinano-Photon", "Tsukuba-RISC", "Kanazawa-HVDC", "Tsuruga-RPC", "Aso-Thermal",
    "Ise-Subsea", "Dewa-Hydro", "Noto-Microgrid", "Hida-Alloy", "Beppu-GeoGen",
)


def _fmt_val(v: float | int) -> str:
    if isinstance(v, int) or abs(float(v) - round(float(v))) < 1e-6:
        return str(int(round(float(v))))
    return str(round(float(v), 4)).rstrip("0").rstrip(".")


def _make_vfs_episode_fixture(rng: random.Random, idx: int) -> tuple[str, dict[str, str], dict[str, Any]]:
    root = _ROOT_DIRS[idx % len(_ROOT_DIRS)]
    kind = idx % 6
    target_dir = f"{root}/{'logs' if kind in (0, 1) else ('conf' if kind in (2, 3) else 'data')}"

    if kind == 0:
        # Log line count for specific status or severity
        log_name = rng.choice(["ingress.log", "service_err.log", "edge_proxy.log", "dispatch.log"])
        fpath = f"{target_dir}/{log_name}"
        code_target = rng.choice([500, 503, 504, 429])
        n_target = rng.randint(3, 9)
        n_tot = n_target + rng.randint(6, 12)
        rows: list[str] = []
        for i in range(n_tot):
            tid = f"rid-{4100 + idx % 500}-{i:02d}"
            svc = rng.choice(_SERVICES_POOL)
            lat = rng.randint(15, 2900)
            st = code_target if i < n_target else rng.choice([200, 204, 302, 400])
            lvl = "ERROR" if st >= 500 else ("WARN" if st >= 400 else "INFO")
            rows.append(f"2026-10-{10 + (i % 18):02d}T0{(i % 9)}:12:00Z {lvl} req={tid} status={st} svc={svc} lat_ms={lat}")
        rng.shuffle(rows)
        vfs = {
            f"{root}/README.txt": f"Service root {root}\n",
            fpath: "\n".join(rows) + "\n",
            f"{target_dir}/other_daemon.log": "2026-10-01T00:00:00Z INFO ok\n",
        }
        return root, vfs, {
            "subkind": "log_count",
            "fpath": fpath,
            "cmd_hint": f"grep -c 'status={code_target}' {fpath}",
            "alt_cmd": f"grep 'status={code_target}' {fpath} | wc -l",
            "ask_ja": f"{fpath} をシェルツールで確認し、status={code_target} の行は合計何件あるか正確な整数で答えてください。",
            "ask_en": f"Use the shell tool to count how many lines in {fpath} have status={code_target}. Answer with the exact integer.",
            "gold_number": float(n_target),
            "kws": [str(n_target)],
            "ans_ja": f"{fpath} 内の status={code_target} のログは合計 {n_target} 件です。",
            "ans_en": f"There are {n_target} lines matching status={code_target} in {fpath}.",
            "needs_discovery": False,
        }

    if kind == 1:
        # Log record lookup by request/job ID -> 2 keywords
        log_name = rng.choice(["worker_pool.log", "router_events.log", "gateway_trace.log"])
        fpath = f"{target_dir}/{log_name}"
        rid = f"evt-{rng.randint(1200, 8999)}"
        host = rng.choice(_HOSTS_POOL)
        mem = rng.randrange(4096, 32768, 256)
        rows = [
            f"2026-10-05T04:10:0{i}Z INFO req=evt-{1000 + i} host={rng.choice(_HOSTS_POOL)} alloc_mib={rng.randrange(1024, 8192, 128)}"
            for i in range(rng.randint(5, 9))
        ]
        rows.append(f"2026-10-05T04:11:22Z ERROR req={rid} host={host} alloc_mib={mem}")
        rng.shuffle(rows)
        vfs = {f"{root}/README.txt": "Runtime telemetry\n", fpath: "\n".join(rows) + "\n"}
        return root, vfs, {
            "subkind": "log_lookup",
            "fpath": fpath,
            "cmd_hint": f"grep {rid} {fpath}",
            "alt_cmd": f"cat {fpath}",
            "ask_ja": f"{fpath} から {rid} の行をシェルで確認し、host 名と alloc_mib の数値を答えてください。",
            "ask_en": f"Inspect {fpath} via the shell tool for record {rid}, and report its host and alloc_mib value.",
            "gold_number": None,
            "kws": [host, str(mem)],
            "ans_ja": f"{rid} のレコードは host={host}、alloc_mib={mem} です。",
            "ans_en": f"Record {rid} has host={host} and alloc_mib={mem}.",
            "needs_discovery": False,
        }

    if kind == 2:
        # JSON / YAML config inspection (optionally 2-turn discovery `ls` -> `cat`!)
        needs_disc = (idx % 3 == 0)
        fname = rng.choice(["runtime_cfg.json", "service_mesh.json", "node_spec.json"])
        fpath = f"{target_dir}/{fname}"
        port = rng.randrange(7000, 19900, 10)
        zone = rng.choice(_ZONES_POOL)
        rps = rng.randrange(150, 950, 10)
        cfg = {"cluster": f"mesh-{idx % 90}", "listen_port": port, "backup_zone": zone, "max_rps": rps}
        import json
        vfs = {
            f"{root}/README.txt": f"Config folder: {target_dir}\n",
            fpath: json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
            f"{target_dir}/notes.txt": "ignore this readme\n",
        }
        return root, vfs, {
            "subkind": "json_disc" if needs_disc else "json_cfg",
            "fpath": fpath,
            "disc_cmd": f"ls {target_dir}",
            "cmd_hint": f"cat {fpath}",
            "alt_cmd": f"grep -E 'listen_port|backup_zone' {fpath}",
            "ask_ja": (
                f"{target_dir} 配下にある設定ファイル名を確認したうえで中身を読み、listen_port と backup_zone を答えてください。"
                if needs_disc
                else f"{fpath} をシェルで確認し、listen_port と backup_zone の設定値を答えてください。"
            ),
            "ask_en": (
                f"List {target_dir} to find the JSON config file, read it, and report listen_port and backup_zone."
                if needs_disc
                else f"Inspect {fpath} via shell and report listen_port and backup_zone."
            ),
            "gold_number": None,
            "kws": [str(port), zone],
            "ans_ja": f"設定値は listen_port={port}、backup_zone={zone} です。",
            "ans_en": f"The configuration specifies listen_port={port} and backup_zone={zone}.",
            "needs_discovery": needs_disc,
        }

    if kind == 3:
        # YAML / ENV settings lookup
        fpath = f"{target_dir}/rollout_policy.yaml"
        canary = round(rng.choice([0.05, 0.12, 0.25, 0.35, 0.45]), 2)
        chan = f"#ops-alert-{rng.randint(10, 99)}"
        yaml_txt = f"policy:\n  mode: strict\n  canary_weight: {canary}\n  notify_channel: '{chan}'\n"
        vfs = {fpath: yaml_txt, f"{root}/README.txt": "Policies\n"}
        return root, vfs, {
            "subkind": "yaml_cfg",
            "fpath": fpath,
            "cmd_hint": f"cat {fpath}",
            "alt_cmd": f"grep canary {fpath}",
            "ask_ja": f"{fpath} をシェルで読み、canary_weight と notify_channel の値を答えてください。",
            "ask_en": f"Read {fpath} with the shell tool and report canary_weight and notify_channel.",
            "gold_number": None,
            "kws": [str(canary), chan],
            "ans_ja": f"canary_weight は {canary}、notify_channel は {chan} です。",
            "ans_en": f"canary_weight is {canary} and notify_channel is {chan}.",
            "needs_discovery": False,
        }

    if kind == 4:
        # CSV alert row filter
        fpath = f"{target_dir}/rack_sensors.csv"
        crit_id = f"MET-{rng.randint(200, 899)}"
        crit_val = round(rng.uniform(86.0, 99.5), 1)
        lines = ["unit_id,region,reading_c,state"]
        for k in range(rng.randint(4, 7)):
            uid = f"MET-{100 + k}"
            val = round(rng.uniform(35.0, 62.0), 1)
            lines.append(f"{uid},{rng.choice(_ZONES_POOL)},{val},NORMAL")
        lines.append(f"{crit_id},{rng.choice(_ZONES_POOL)},{crit_val},ALERT")
        rng.shuffle(lines[1:])
        vfs = {fpath: "\n".join(lines) + "\n", f"{root}/README.txt": "Sensor CSV\n"}
        return root, vfs, {
            "subkind": "csv_alert",
            "fpath": fpath,
            "cmd_hint": f"grep ALERT {fpath}",
            "alt_cmd": f"cat {fpath}",
            "ask_ja": f"{fpath} をシェルで確認し、state が ALERT の unit_id と reading_c の値を答えてください。",
            "ask_en": f"Inspect {fpath} with shell and report the unit_id and reading_c where state is ALERT.",
            "gold_number": None,
            "kws": [crit_id, str(crit_val)],
            "ans_ja": f"state=ALERT のレコードは {crit_id}（reading_c={crit_val}）です。",
            "ans_en": f"The ALERT row is {crit_id} with reading_c={crit_val}.",
            "needs_discovery": False,
        }

    # kind == 5: Python config / Markdown doc
    fpath = f"{root}/src/daemon_limits.py"
    cap_port = rng.randrange(12000, 29000, 10)
    hb_sec = rng.choice([12, 18, 25, 30, 45])
    py_txt = f"RETRY_CAP = 5\nADMIN_PORT = {cap_port}\nHEARTBEAT_INTERVAL = {hb_sec}\n"
    vfs = {fpath: py_txt, f"{root}/README.txt": "Source\n"}
    return root, vfs, {
        "subkind": "py_const",
        "fpath": fpath,
        "cmd_hint": f"cat {fpath}",
        "alt_cmd": f"head -n 10 {fpath}",
        "ask_ja": f"{fpath} をシェルで確認し、ADMIN_PORT と HEARTBEAT_INTERVAL の値を答えてください。",
        "ask_en": f"Check {fpath} using shell and report ADMIN_PORT and HEARTBEAT_INTERVAL.",
        "gold_number": None,
        "kws": [str(cap_port), str(hb_sec)],
        "ans_ja": f"ADMIN_PORT は {cap_port}、HEARTBEAT_INTERVAL は {hb_sec} です。",
        "ans_en": f"ADMIN_PORT is {cap_port} and HEARTBEAT_INTERVAL is {hb_sec}.",
        "needs_discovery": False,
    }


def build_posix_cli_v4_task(
    rng: random.Random,
    task_id: str,
    *,
    lang: str = "ja",
    use_canonical_names: bool = True,
) -> AgenticV4Task:
    root, vfs, meta = _make_vfs_episode_fixture(rng, int(rng.randint(0, 1_000_000)))
    bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=use_canonical_names, n_extra_distractors=rng.choice([0, 1, 2]))
    b_name, b_arg = bundle["family_map"]["bash"]
    sys_prompt = format_mcp_system_prompt(bundle["schemas"], lang=lang)
    user_p = meta["ask_en"] if lang == "en" else meta["ask_ja"]

    oracle_turns: list[dict[str, Any]] = []
    if meta["needs_discovery"]:
        c1 = {"name": b_name, "arguments": {b_arg: meta["disc_cmd"]}}
        obs1 = exec_readonly_posix(meta["disc_cmd"], vfs, default_root=root)
        th1 = (
            f"We first list files in the directory via '{b_name}' to locate the exact config filename."
            if lang == "en"
            else f"まず対象ディレクトリのファイル名一覧を確認するため、シェルツール '{b_name}' で `ls` を実行します。"
        )
        oracle_turns.append(
            {
                "assistant": f"<think>{th1}</think>\n<tool_call>{json.dumps(c1, ensure_ascii=False, separators=(',', ':'))}</tool_call>",
                "tool_obs": json.dumps(obs1, ensure_ascii=False, separators=(",", ":")),
            }
        )
        c2 = {"name": b_name, "arguments": {b_arg: meta["cmd_hint"]}}
        obs2 = exec_readonly_posix(meta["cmd_hint"], vfs, default_root=root)
        th2 = (
            f"Found {meta['fpath']} from directory listing; read its full content via '{b_name}'."
            if lang == "en"
            else f"ファイル一覧で {meta['fpath']} を特定できたため、'{b_name}' で中身を読み取ります。"
        )
        oracle_turns.append(
            {
                "assistant": f"<think>{th2}</think>\n<tool_call>{json.dumps(c2, ensure_ascii=False, separators=(',', ':'))}</tool_call>",
                "tool_obs": json.dumps(obs2, ensure_ascii=False, separators=(",", ":")),
            }
        )
    else:
        c1 = {"name": b_name, "arguments": {b_arg: meta["cmd_hint"]}}
        obs1 = exec_readonly_posix(meta["cmd_hint"], vfs, default_root=root)
        th1_pool = (
            [
                f"To inspect local file {meta['fpath']}, execute a read-only POSIX command with '{b_name}'.",
                f"Use shell tool '{b_name}' on {meta['fpath']} to retrieve the requested entries directly.",
            ]
            if lang == "en"
            else [
                f"ローカルファイル {meta['fpath']} の内容を確認する必要があるため、シェル実行ツール '{b_name}' にコマンドを渡して読み取ります。",
                f"ログ・設定ファイルの確認タスクなので、検索や計算ではなく '{b_name}' を使って `{meta['cmd_hint']}` を実行します。",
            ]
        )
        oracle_turns.append(
            {
                "assistant": f"<think>{rng.choice(th1_pool)}</think>\n<tool_call>{json.dumps(c1, ensure_ascii=False, separators=(',', ':'))}</tool_call>",
                "tool_obs": json.dumps(obs1, ensure_ascii=False, separators=(",", ":")),
            }
        )

    th_fin = (
        "Read the stdout returned by the shell tool and answer accurately."
        if lang == "en"
        else "シェルツールの標準出力を確認できたため、要求された正確な値を回答します。"
    )
    ans_txt = meta["ans_en"] if lang == "en" else meta["ans_ja"]
    oracle_turns.append({"assistant": f"<think>{th_fin}</think>\n{ans_txt}", "tool_obs": None})

    return AgenticV4Task(
        task_id=task_id,
        split="train",
        category="executable_2turn" if meta["needs_discovery"] else "executable_1turn",
        subkind=f"v4_bash_{meta['subkind']}",
        lang=lang,
        domain_server="v4_posix",
        triplet_group=task_id,
        user_prompt=user_p,
        system_prompt=sys_prompt,
        schemas=bundle["schemas"],
        initial_state={},
        expected_calls=[{"name": b_name, "arguments": {b_arg: meta["cmd_hint"]}}],
        expected_answer_keywords=meta["kws"],
        alias_to_real_tool=bundle["alias_to_real_tool"],
        alias_to_real_args=bundle["alias_to_real_args"],
        difficulty_gear=3 if meta["needs_discovery"] else 2,
        oracle_turns=oracle_turns,
        vfs=vfs,
        corpus={},
        default_root=root,
        v4_archetype="bash",
        required_families=("bash",),
        gold_number=meta["gold_number"],
        abs_tol=0.1,
    )


def _make_search_corpus_fixture(rng: random.Random, seed_num: int, *, lang: str) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    brand = _DOC_BRANDS[seed_num % len(_DOC_BRANDS)]
    model_tag = f"{brand}-{rng.randint(100, 999)}X"
    did_target = f"art_{seed_num % 10000:04d}_main"
    did_old = f"art_{seed_num % 10000:04d}_legacy"
    rev = f"Rev.{rng.randint(2, 6)}.{rng.randint(1, 5)}"

    spec_p1 = rng.randrange(220, 980, 10)  # e.g. voltage / frequency / capacity
    spec_p2 = round(rng.uniform(12.5, 96.5), 1)
    spec_p3 = rng.randrange(1200, 9600, 50)

    if lang == "en":
        title = f"{model_tag} Hardware Specification ({rev})"
        # Note: intro pads > 135 chars before key metrics `spec_p2` and `spec_p3`!
        intro = (
            f"The {model_tag} ({rev}, released 2026) is an industrial rack unit built for automated regional edge telemetry networks and modular power shelves. "
            f"Architecture overview: rated base input {spec_p1} units under standard enclosure shielding. "
        )
        tail = f"Measured peak conversion efficiency is {spec_p2}%, endurance rating is {spec_p3} cycles, and thermal margin stays under 62 degC."
        content = intro + tail
        old_doc = f"Deprecated {brand}-100 Legacy Note (2023): archived unit with efficiency 71.0% and rating 1500 cycles. Replaced by {model_tag}."
        other1 = "Regional Substation Preventive Checklist: inspect busbars semi-annually and calibrate relay thresholds per grid policy."
        other2 = "Edge Container Runtime Security Advisory: enable read-only rootfs and drop ambient capabilities in production clusters."
        ask = f"Find the {model_tag} ({rev}) specification and report its measured conversion efficiency (%) and endurance rating (cycles)."
        q_kw = f"{model_tag} specification efficiency endurance"
        ans = f"According to the {model_tag} ({rev}) specification, its conversion efficiency is {spec_p2}% and its endurance rating is {spec_p3} cycles."
    else:
        title = f"{model_tag} 産業機器仕様書（{rev}）"
        # Pad >135 chars before `spec_p2` and `spec_p3` so snippet truncates cleanly!
        intro = (
            f"{model_tag}（{rev}・2026年改訂版）は地域分散エッジ局および次世代高信頼インフラ向けに開発された産業用モジュールであり、長期連続運用試験に基づく改訂仕様書として公開されている。"
            f"標準構成における定格基準値は {spec_p1} 単位とされ、耐環境筐体と冗長監視バスを備えている。"
        )
        tail = f"詳細な実測パラメータとして、定格変換効率は {spec_p2}%、メーカー保証耐久回数は {spec_p3} 回（連続高負荷条件）と規定されている。"
        content = intro + tail
        old_doc = f"旧型 {brand}-100 保守アーカイブ（2023年販売終了）: 旧仕様の変換効率は 74.0%、耐久回数は 1,800 回。現行は {model_tag} へ移行済み。"
        other1 = "変電所・冷却設備 定期点検マニュアル（2026年版）: 四半期ごとに一次側遮断器とポンプ圧力を点検記録する。"
        other2 = "分散コンテナ運用セキュリティガイド: 本番環境では読み取り専用ルートファイルシステムを推奨する。"
        ask = f"{model_tag}（{rev}）の仕様書を検索・閲覧し、定格変換効率(%)と保証耐久回数（回）を答えてください。"
        q_kw = f"{model_tag} 定格変換効率 耐久回数"
        ans = f"{model_tag}（{rev}）の定格変換効率は {spec_p2}%、保証耐久回数は {spec_p3} 回です。"

    corpus = {
        did_target: {"doc_id": did_target, "title": title, "content": content},
        did_old: {"doc_id": did_old, "title": f"{brand} Legacy Archive", "content": old_doc},
        f"art_{seed_num % 10000:04d}_d1": {"doc_id": f"art_{seed_num % 10000:04d}_d1", "title": "Infrastructure Checklist", "content": other1},
        f"art_{seed_num % 10000:04d}_d2": {"doc_id": f"art_{seed_num % 10000:04d}_d2", "title": "Container Security Note", "content": other2},
    }
    return corpus, {
        "did": did_target,
        "q_kw": q_kw,
        "ask": ask,
        "ans": ans,
        "kws": [_fmt_val(spec_p2), str(spec_p3)],
        "requires_open": True,
    }


def build_search_open_v4_task(
    rng: random.Random,
    task_id: str,
    *,
    lang: str = "ja",
    use_canonical_names: bool = True,
) -> AgenticV4Task:
    import json

    corpus, meta = _make_search_corpus_fixture(rng, rng.randint(10, 999999), lang=lang)
    bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=use_canonical_names, n_extra_distractors=rng.choice([0, 1, 2]))
    s_name, s_arg = bundle["family_map"]["web_search"]
    o_name, o_arg = bundle["family_map"]["web_open"]
    sys_prompt = format_mcp_system_prompt(bundle["schemas"], lang=lang)

    c1 = {"name": s_name, "arguments": {s_arg: meta["q_kw"]}}
    obs1 = exec_v4_web_search(meta["q_kw"], corpus, snippet_len=128)
    c2 = {"name": o_name, "arguments": {o_arg: meta["did"]}}
    obs2 = exec_v4_web_open(meta["did"], corpus)

    if lang == "en":
        th1 = f"We need external technical specifications, so search with '{s_name}' using entity keywords '{meta['q_kw']}'."
        th2 = f"The search snippet is truncated before the efficiency and cycle figures. Open '{meta['did']}' with '{o_name}' to read the full specification."
        th3 = "Both target specification numbers are confirmed in the opened article; summarize them clearly."
    else:
        th1 = f"未知の機器仕様を調べるため、検索ツール '{s_name}' に名称・キーワード「{meta['q_kw']}」を渡して記事候補を探します。"
        th2 = f"検索結果のスニペットは途中で省略されており効率・耐久回数が載っていないため、記事閲覧ツール '{o_name}' で '{meta['did']}' の本文全文を開きます。"
        th3 = "本文から定格変換効率と保証耐久回数を読み取れたので正確に回答します。"

    oracle_turns = [
        {"assistant": f"<think>{th1}</think>\n<tool_call>{json.dumps(c1, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs1, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th2}</think>\n<tool_call>{json.dumps(c2, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs2, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th3}</think>\n{meta['ans']}", "tool_obs": None},
    ]

    return AgenticV4Task(
        task_id=task_id,
        split="train",
        category="executable_2turn",
        subkind="v4_search_open",
        lang=lang,
        domain_server="v4_web",
        triplet_group=task_id,
        user_prompt=meta["ask"],
        system_prompt=sys_prompt,
        schemas=bundle["schemas"],
        initial_state={},
        expected_calls=[c1, c2],
        expected_answer_keywords=meta["kws"],
        alias_to_real_tool=bundle["alias_to_real_tool"],
        alias_to_real_args=bundle["alias_to_real_args"],
        difficulty_gear=3,
        oracle_turns=oracle_turns,
        vfs={},
        corpus=corpus,
        v4_archetype="search_open",
        required_families=("web_search", "web_open"),
        requires_open=True,
    )


def build_calc_v4_task(
    rng: random.Random,
    task_id: str,
    *,
    lang: str = "ja",
    use_canonical_names: bool = True,
) -> AgenticV4Task:
    import json

    bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=use_canonical_names, n_extra_distractors=rng.choice([0, 1, 2]))
    c_name, c_arg = bundle["family_map"]["python_calc"]
    sys_prompt = format_mcp_system_prompt(bundle["schemas"], lang=lang)

    mode = rng.randrange(5)
    if lang == "en":
        if mode % 2 == 0:
            unit_p = rng.randrange(55, 295, 5)
            qty = rng.randint(3, 9)
            disc = rng.choice([10, 12, 15, 20, 25])
            ship = rng.randrange(14, 52, 2)
            tax = rng.choice([5, 8, 10])
            mult_d = round(1.0 - disc / 100.0, 2)
            expr = f"({unit_p} * {qty} * {mult_d} + {ship}) * {100 + tax} / 100"
            val = round((unit_p * qty * mult_d + ship) * (100 + tax) / 100.0, 2)
            val_s = _fmt_val(int(round(val)) if abs(val - round(val)) < 1e-6 else val)
            q = (
                f"At {unit_p} USD each, {qty} sensor boards qualify for a {disc}% bulk discount, "
                f"then add {ship} USD pre-tax shipping and {tax}% tax on the total. Compute the final amount (rounded to nearest integer if whole or 2 decimals)."
            )
            th1 = (
                f"This is a multi-step arithmetic calculation (not file or web search). Discount factor is 1 - {disc}/100 = {mult_d}, "
                f"plus shipping {ship} and {tax}% tax. Invoke calculator tool '{c_name}' with '{expr}'."
            )
            ans = f"The final total is {val_s} USD."
        else:
            p0 = rng.choice([12000, 25000, 48000, 75000])
            rate = rng.choice([3.5, 4.5, 5.25, 6.0])
            yrs = rng.choice([3, 4, 5])
            expr = f"{p0} * (1 + {rate}/100) ** {yrs}"
            val = round(p0 * ((1.0 + rate / 100.0) ** yrs))
            val_s = str(val)
            q = f"Compute the future value of {p0:,} USD compounded annually for {yrs} years at {rate}% per year, rounded to the nearest integer dollar."
            th1 = f"Compound growth requires exponentiation, so pass `{expr}` to arithmetic calculator '{c_name}'."
            ans = f"The compounded amount is {val_s} USD."
    else:
        if mode == 0:
            while True:
                unit_p = rng.randrange(3200, 24000, 200)
                qty = rng.randint(3, 9)
                disc = rng.choice([10, 12, 15, 18, 20, 25])
                ship = rng.randrange(450, 1950, 50)
                tax = rng.choice([8, 10])
                if not (unit_p == 12800 and ship == 850):
                    break
            disc_f = 100 - disc
            expr = f"({unit_p} * {qty} * {disc_f} / 100 + {ship}) * {100 + tax} / 100"
            val = round((unit_p * qty * disc_f / 100.0 + ship) * (100 + tax) / 100.0)
            val_s = str(int(val))
            q = (
                f"単価 {unit_p:,} 円の産業用ユニットを {qty} 個購入すると {disc}% のまとめ買い割引が適用され、"
                f"さらに送料 {ship:,} 円（税抜）と全体の {tax}% の消費税が加算されます。最終請求額（整数円）を答えてください。"
            )
            th1 = (
                f"純粋な数値計算課題であり検索やシェルは不要です。{disc}%割引後の係数は 100 - {disc} = {disc_f}% であり、"
                f"送料 {ship} 円加算後に {tax}% 課税するため、計算ツール '{c_name}' に `{expr}` を渡して計算します。"
            )
            ans = f"最終請求額は {val_s} 円です。"
        elif mode == 1:
            p1, n1 = rng.randrange(1500, 8500, 100), rng.randint(4, 14)
            p2, n2 = rng.randrange(2200, 9800, 200), rng.randint(3, 9)
            coup = rng.randrange(1000, 6000, 500)
            tax = rng.choice([8, 10])
            expr = f"(({p1} * {n1}) + ({p2} * {n2}) - {coup}) * {100 + tax} / 100"
            val = round(((p1 * n1) + (p2 * n2) - coup) * (100 + tax) / 100.0)
            val_s = str(int(val))
            q = f"単価 {p1:,} 円の部品 {n1} 個と単価 {p2:,} 円の電源 {n2} 台を購入し、合計から {coup:,} 円引きのあと {tax}% の消費税を加えた総額（整数円）を答えてください。"
            th1 = f"請求明細の金額計算を行うため、電卓ツール '{c_name}' に `{expr}` を渡して厳密に算出します。"
            ans = f"税込合計は {val_s} 円です。"
        elif mode == 2:
            pr = rng.choice([450000, 800000, 1200000, 1500000])
            rate = rng.choice([3.5, 4.5, 5.5, 6.0])
            yrs = rng.choice([3, 4, 5])
            expr = f"{pr} * ((1 + {rate}/100) ** {yrs})"
            val = round(pr * ((1.0 + rate / 100.0) ** yrs))
            val_s = str(int(val))
            q = f"元本 {pr:,} 円を年利 {rate}%（年1回複利）で {yrs} 年間運用した満期金額（整数円、四捨五入）を求めてください。"
            th1 = f"複利乗算は暗算誤差が出やすいため、数値計算ツール '{c_name}' を選んで `{expr}` を評価します。"
            ans = f"満期金額は {val_s} 円です。"
        elif mode == 3:
            w1, v1 = 0.40, round(rng.uniform(1.15, 1.45), 2)
            w2, v2 = 0.35, round(rng.uniform(1.15, 1.45), 2)
            w3, v3 = 0.25, round(rng.uniform(1.15, 1.45), 2)
            expr = f"round({w1} * {v1} + {w2} * {v2} + {w3} * {v3}, 4)"
            val = round(w1 * v1 + w2 * v2 + w3 * v3, 4)
            val_s = _fmt_val(val)
            q = f"重み 40% で {v1}、重み 35% で {v2}、重み 25% で {v3} の加重平均値（小数第4位まで）を答えてください。"
            th1 = f"小数の加重平均を正確に求めるため、数式計算ツール '{c_name}' に `{expr}` を渡します。"
            ans = f"加重平均値は {val_s} です。"
        else:
            w = rng.choice([320, 410, 550, 700])
            cards = rng.choice([4, 8])
            srv = rng.randint(3, 9)
            hrs = rng.randint(18, 60)
            expr = f"round({w} * {cards} * {srv} * {hrs} / 1000, 2)"
            val = round(w * cards * srv * hrs / 1000.0, 2)
            val_s = _fmt_val(val)
            q = f"消費電力 {w}W の計算機カード {cards} 枚を積んだサーバー {srv} 台を {hrs} 時間稼働したときの総電力量（kWh、小数第2位まで）を答えてください。"
            th1 = f"ワット時を1000で割ってkWhを求める計算課題なので、計算ツール '{c_name}' に `{expr}` を指定します。"
            ans = f"総電力量は {val_s} kWh です。"

    call_obj = {"name": c_name, "arguments": {c_arg: expr}}
    val_eval = _eval_v4_python_calc(expr)
    val_num = float(round(val_eval)) if abs(val_eval - round(val_eval)) < 1e-6 else float(round(val_eval, 4))
    obs = {"ok": True, "result": int(round(val_num)) if abs(val_num - round(val_num)) < 1e-6 else val_num}
    th2 = f"計算ツールから {val_s} が返されたため、誤記なく最終回答します。" if lang == "ja" else f"Calculator returned {val_s}; report this verified result."
    oracle_turns = [
        {"assistant": f"<think>{th1}</think>\n<tool_call>{json.dumps(call_obj, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th2}</think>\n{ans}", "tool_obs": None},
    ]

    return AgenticV4Task(
        task_id=task_id,
        split="train",
        category="executable_1turn",
        subkind="v4_calc_deleg",
        lang=lang,
        domain_server="v4_calc",
        triplet_group=task_id,
        user_prompt=q,
        system_prompt=sys_prompt,
        schemas=bundle["schemas"],
        initial_state={},
        expected_calls=[call_obj],
        expected_answer_keywords=[val_s],
        alias_to_real_tool=bundle["alias_to_real_tool"],
        alias_to_real_args=bundle["alias_to_real_args"],
        difficulty_gear=2,
        oracle_turns=oracle_turns,
        vfs={},
        corpus={},
        v4_archetype="calc",
        required_families=("python_calc",),
        gold_number=float(val_s),
        abs_tol=1.5 if mode in (0, 1, 2) else 0.05,
    )


def build_composite_search_calc_v4_task(
    rng: random.Random,
    task_id: str,
    *,
    lang: str = "ja",
    use_canonical_names: bool = True,
) -> AgenticV4Task:
    import json

    bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=use_canonical_names, n_extra_distractors=rng.choice([0, 1]))
    s_name, s_arg = bundle["family_map"]["web_search"]
    o_name, o_arg = bundle["family_map"]["web_open"]
    c_name, c_arg = bundle["family_map"]["python_calc"]
    sys_prompt = format_mcp_system_prompt(bundle["schemas"], lang=lang)

    tag_id = rng.randint(10, 999)
    region = rng.choice(["ap-east-04", "jp-south-02", "hokuriku-cloud", "tohoku-edge"])
    rate_hr = rng.randrange(120, 520, 5)
    disc = rng.choice([10, 12, 15, 20])
    storage_fee = rng.randrange(1500, 3600, 100)
    gpus = rng.choice([4, 8])
    hrs = rng.choice([80, 96, 120])
    tb = rng.choice([0, 2, 4])
    did = f"tariff_{tag_id}_2026"

    if lang == "en":
        content = (
            f"The {region} compute tariff (effective Q4 2026) applies across regional GPU clusters supporting high-bandwidth RDMA training and inference pools. "
            f"Standard cluster billing rules cover uninterrupted reservations over 72 hours. "
            f"Unit hourly price is {rate_hr} USD per accelerator hour, continuous reservations receive a {disc}% long-run discount, and attached storage bills {storage_fee} USD per TB."
        )
        corpus = {
            did: {"doc_id": did, "title": f"{region} Compute Tariff 2026", "content": content},
            f"tariff_{tag_id}_old": {"doc_id": f"tariff_{tag_id}_old", "title": f"{region} Archived 2024 Tariff", "content": "Legacy 2024 pricing discontinued."},
        }
        q = f"Look up the {region} Compute Tariff 2026 using search and page open, then use the calculator to find the exact cost of reserving {gpus} accelerators for {hrs} hours (with the long-run discount applied) plus {tb} TB of storage."
        q_kw = f"{region} Compute Tariff 2026"
        expr = f"round({rate_hr} * {gpus} * {hrs} * (100 - {disc}) / 100 + {tb} * {storage_fee})"
        val = int(round(rate_hr * gpus * hrs * (100 - disc) / 100.0 + tb * storage_fee))
        th1 = f"First search for the {region} 2026 tariff document using '{s_name}'."
        th2 = f"The search snippet does not show the hourly rate and discount percentage; open '{did}' using '{o_name}'."
        th3 = f"Extracted rate={rate_hr}, discount={disc}%, storage={storage_fee}/TB. Pass `{expr}` to '{c_name}' for exact arithmetic."
        th4 = f"Calculator returned {val}; provide the verified final figure."
        ans = f"The total calculated cost is {val} USD."
    else:
        content = (
            f"{region} GPUクラウド 2026年度従量単価表（第2四半期改訂版）は専用高速ネットワーク接続ノードおよび大容量ストレージ課金体系を定義している。"
            f"72時間以上の連続予約にはノード単位の長時間予約割引が自動適用される規定である。"
            f"アクセラレータ単価は 1基毎時 {rate_hr} 円、長時間割引率は {disc}%、ストレージ月額単価は 1TBあたり {storage_fee} 円（税抜）とする。"
        )
        corpus = {
            did: {"doc_id": did, "title": f"{region} GPUクラウド 2026年度料金表", "content": content},
            f"tariff_{tag_id}_old": {"doc_id": f"tariff_{tag_id}_old", "title": f"{region} 2024年度旧料金表", "content": "2024年旧料金表は廃止済み。最新は2026年版を参照。"},
        }
        q = f"{region} GPUクラウド 2026年度料金表を検索・閲覧し、{gpus}基を {hrs}時間連続予約（長時間割引適用）し、さらに {tb}TB のストレージを加えた合計料金（整数円）を計算ツールで求めて答えてください。"
        q_kw = f"{region} GPUクラウド 2026"
        expr = f"round({rate_hr} * {gpus} * {hrs} * (100 - {disc}) / 100 + {tb} * {storage_fee})"
        val = int(round(rate_hr * gpus * hrs * (100 - disc) / 100.0 + tb * storage_fee))
        th1 = f"まず料金表の数値を得るため検索ツール '{s_name}' で「{q_kw}」を検索します。"
        th2 = f"検索スニペットの末尾が切れて単価・割引率が見えないため、'{o_name}' で記事 '{did}' の全文を読みます。"
        th3 = f"単価 {rate_hr} 円・割引 {disc}%・ストレージ {storage_fee} 円を確認できたため、計算ツール '{c_name}' に `{expr}` を渡して計算します。"
        th4 = f"計算ツールから {val} 円が得られたので最終回答を返します。"
        ans = f"合計料金は {val} 円です。"

    c1 = {"name": s_name, "arguments": {s_arg: q_kw}}
    obs1 = exec_v4_web_search(q_kw, corpus, snippet_len=128)
    c2 = {"name": o_name, "arguments": {o_arg: did}}
    obs2 = exec_v4_web_open(did, corpus)
    c3 = {"name": c_name, "arguments": {c_arg: expr}}
    obs3 = {"ok": True, "result": val}
    oracle_turns = [
        {"assistant": f"<think>{th1}</think>\n<tool_call>{json.dumps(c1, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs1, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th2}</think>\n<tool_call>{json.dumps(c2, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs2, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th3}</think>\n<tool_call>{json.dumps(c3, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs3, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th4}</think>\n{ans}", "tool_obs": None},
    ]

    return AgenticV4Task(
        task_id=task_id,
        split="train",
        category="executable_2turn",
        subkind="v4_comp_search_calc",
        lang=lang,
        domain_server="v4_composite",
        triplet_group=task_id,
        user_prompt=q,
        system_prompt=sys_prompt,
        schemas=bundle["schemas"],
        initial_state={},
        expected_calls=[c1, c2, c3],
        expected_answer_keywords=[str(val)],
        alias_to_real_tool=bundle["alias_to_real_tool"],
        alias_to_real_args=bundle["alias_to_real_args"],
        difficulty_gear=3,
        oracle_turns=oracle_turns,
        vfs={},
        corpus=corpus,
        v4_archetype="composite_search_calc",
        required_families=("web_search", "web_open", "python_calc"),
        requires_open=True,
        gold_number=float(val),
        abs_tol=2.0,
    )


def build_composite_bash_calc_v4_task(
    rng: random.Random,
    task_id: str,
    *,
    lang: str = "ja",
    use_canonical_names: bool = True,
) -> AgenticV4Task:
    import json

    bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=use_canonical_names, n_extra_distractors=rng.choice([0, 1]))
    b_name, b_arg = bundle["family_map"]["bash"]
    c_name, c_arg = bundle["family_map"]["python_calc"]
    sys_prompt = format_mcp_system_prompt(bundle["schemas"], lang=lang)

    root = rng.choice(_ROOT_DIRS)
    mode = rng.randrange(3)
    if mode == 0:
        fpath = f"{root}/data/dept_usage.csv"
        rows = ["team,nodes,rate_jpy,hours"]
        terms = []
        tot = 0
        for tname in ("core-nlp", "vision-ops", "infra-dev", "eval-lab"):
            nd = rng.randint(2, 6)
            rt = rng.randrange(200, 600, 40)
            hr = rng.randrange(50, 200, 10)
            rows.append(f"{tname},{nd},{rt},{hr}")
            terms.append(f"{nd} * {rt} * {hr}")
            tot += nd * rt * hr
        vfs = {fpath: "\n".join(rows) + "\n"}
        expr = " + ".join(terms)
        q = (
            f"Inspect {fpath} via shell and use the calculator tool to compute the total cost sum(nodes * rate_jpy * hours) across all 4 teams."
            if lang == "en"
            else f"{fpath} をシェルで確認し、全4チームの合計利用料（各行 `nodes * rate_jpy * hours` の総和、整数円）を計算ツールで算出してください。"
        )
        ans = f"The total cost across all 4 teams is {tot}." if lang == "en" else f"全4チームの合計利用料は {tot} 円です。"
        val = float(tot)
        tol = 2.0
    elif mode == 1:
        fpath = f"{root}/data/zone_temps.csv"
        rows = ["probe,zone,temp_c"]
        vals = [round(rng.uniform(36.0, 92.0), 1) for _ in range(5)]
        for i, v in enumerate(vals):
            rows.append(f"PRB-{i+1},zone-a,{v}")
        vfs = {fpath: "\n".join(rows) + "\n"}
        sum_s = " + ".join(str(v) for v in vals)
        expr = f"round(({sum_s}) / 5, 2)"
        avg = round(sum(vals) / 5.0, 2)
        q = (
            f"Read {fpath} via shell and use calculator to compute the mean temp_c across all 5 probes (rounded to 2 decimals)."
            if lang == "en"
            else f"{fpath} をシェルで確認し、5台の計測値 temp_c の平均値（小数第2位まで）を計算ツールで求めてください。"
        )
        val_s = _fmt_val(avg)
        ans = f"The average temperature is {val_s} degC." if lang == "en" else f"平均温度は {val_s} ℃ です。"
        val = float(avg)
        tol = 0.05
    else:
        fpath = f"{root}/conf/gpu_pools.json"
        n1, g1, v1 = rng.randint(4, 12), rng.choice([4, 8]), rng.choice([48, 80])
        cfg = {"primary_pool": {"nodes": n1, "gpus_per_node": g1, "vram_gb": v1}}
        vfs = {fpath: json.dumps(cfg, indent=2) + "\n"}
        expr = f"{n1} * {g1} * {v1}"
        tot_gb = n1 * g1 * v1
        q = (
            f"Read {fpath} with the shell tool and use calculator to compute total VRAM in GB (`nodes * gpus_per_node * vram_gb`)."
            if lang == "en"
            else f"{fpath} をシェルで確認し、primary_pool の総VRAM容量 GB（nodes * gpus_per_node * vram_gb）を計算ツールで答えてください。"
        )
        ans = f"Total VRAM capacity is {tot_gb} GB." if lang == "en" else f"総VRAM容量は {tot_gb} GB です。"
        val = float(tot_gb)
        tol = 1.0

    c1 = {"name": b_name, "arguments": {b_arg: f"cat {fpath}"}}
    obs1 = exec_readonly_posix(f"cat {fpath}", vfs, default_root=root)
    c2 = {"name": c_name, "arguments": {c_arg: expr}}
    v_eval = _eval_v4_python_calc(expr)
    obs2_res = int(round(v_eval)) if abs(v_eval - round(v_eval)) < 1e-6 else round(v_eval, 4)
    obs2 = {"ok": True, "result": obs2_res}

    if lang == "en":
        th1 = f"First read local file {fpath} using shell tool '{b_name}'."
        th2 = f"Now pass the extracted arithmetic `{expr}` into calculator tool '{c_name}'."
        th3 = f"Calculator returned {obs2_res}; report the verified final answer."
    else:
        th1 = f"まず対象ファイル {fpath} の中身を確認するため、シェルツール '{b_name}' で `cat {fpath}` を実行します。"
        th2 = f"取得したデータから式 `{expr}` を組み、計算ツール '{c_name}' に渡して厳密に計算します。"
        th3 = f"計算ツールから {obs2_res} が返されたため、正確な最終値を回答します。"

    oracle_turns = [
        {"assistant": f"<think>{th1}</think>\n<tool_call>{json.dumps(c1, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs1, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th2}</think>\n<tool_call>{json.dumps(c2, ensure_ascii=False, separators=(',', ':'))}</tool_call>", "tool_obs": json.dumps(obs2, ensure_ascii=False, separators=(",", ":"))},
        {"assistant": f"<think>{th3}</think>\n{ans}", "tool_obs": None},
    ]

    return AgenticV4Task(
        task_id=task_id,
        split="train",
        category="executable_2turn",
        subkind="v4_comp_bash_calc",
        lang=lang,
        domain_server="v4_composite",
        triplet_group=task_id,
        user_prompt=q,
        system_prompt=sys_prompt,
        schemas=bundle["schemas"],
        initial_state={},
        expected_calls=[c1, c2],
        expected_answer_keywords=[_fmt_val(val)],
        alias_to_real_tool=bundle["alias_to_real_tool"],
        alias_to_real_args=bundle["alias_to_real_args"],
        difficulty_gear=3,
        oracle_turns=oracle_turns,
        vfs=vfs,
        corpus={},
        default_root=root,
        v4_archetype="composite_bash_calc",
        required_families=("bash", "python_calc"),
        gold_number=val,
        abs_tol=tol,
    )


def build_restraint_v4_tasks(
    prompts_and_keywords: Sequence[tuple[str, str, list[str]]],
    *,
    seed: int = 20261450,
) -> list[AgenticV4Task]:
    """
    Creates live RLVR restraint tasks where all 4-6 tools (`bash`, `search`, `open`, `calc` + distractors)
    are present in shuffled order, but 0 tool calls and concise non-repetitive explanation are required.
    """
    rng = random.Random(seed)
    out: list[AgenticV4Task] = []
    for idx, (lang, user_p, kws) in enumerate(prompts_and_keywords):
        if is_contaminated_text(user_p):
            continue
        bundle = build_v4_tool_bundle(rng, lang=lang, use_canonical_names=(idx % 2 == 0), n_extra_distractors=1)
        out.append(
            AgenticV4Task(
                task_id=f"v4_restraint_rl_{idx:04d}",
                split="train",
                category="direct_qa",
                subkind="instant_tech_explain",
                lang=lang,
                domain_server="v4_restraint",
                triplet_group=f"v4_rest_{idx}",
                user_prompt=user_p,
                system_prompt=format_mcp_system_prompt(bundle["schemas"], lang=lang),
                schemas=bundle["schemas"],
                initial_state={},
                expected_calls=[],
                expected_answer_keywords=list(kws),
                alias_to_real_tool=bundle["alias_to_real_tool"],
                alias_to_real_args=bundle["alias_to_real_args"],
                difficulty_gear=2,
                oracle_turns=[],
                v4_archetype="restraint",
                required_families=(),
                expected_keywords_any=list(kws),
            )
        )
    return out


def build_v4_rlvr_agentic_pool(
    *,
    num_total: int = 600,
    seed: int = 20261490,
    restraint_pairs: Sequence[tuple[str, str, list[str]]] = (),
) -> list[AgenticV4Task]:
    """
    Balanced live RLVR agentic sandbox pool strictly disjoint from SFT seeds and benchmark fixtures:
      25% bash, 25% 2-hop search->open, 20% calc, 15% composite (`search->open->calc` / `bash->calc`), 15% restraint.
    """
    rng = random.Random(seed)
    rest_pool = build_restraint_v4_tasks(restraint_pairs, seed=seed + 17)
    out: list[AgenticV4Task] = []
    for idx in range(num_total):
        lang = "en" if (idx % 6 == 0) else "ja"
        canon = (idx % 2 == 0)
        slot = idx % 20
        if slot < 5:
            out.append(build_posix_cli_v4_task(rng, f"rl_v4_bash_{idx:04d}", lang=lang, use_canonical_names=canon))
        elif slot < 10:
            out.append(build_search_open_v4_task(rng, f"rl_v4_srch_{idx:04d}", lang=lang, use_canonical_names=canon))
        elif slot < 14:
            out.append(build_calc_v4_task(rng, f"rl_v4_calc_{idx:04d}", lang=lang, use_canonical_names=canon))
        elif slot < 17:
            if idx % 2 == 0:
                out.append(build_composite_search_calc_v4_task(rng, f"rl_v4_csc_{idx:04d}", lang=lang, use_canonical_names=canon))
            else:
                out.append(build_composite_bash_calc_v4_task(rng, f"rl_v4_cbc_{idx:04d}", lang=lang, use_canonical_names=canon))
        else:
            if rest_pool:
                out.append(rest_pool[idx % len(rest_pool)])
            else:
                out.append(build_calc_v4_task(rng, f"rl_v4_calc_fb_{idx:04d}", lang=lang, use_canonical_names=canon))
    return out
