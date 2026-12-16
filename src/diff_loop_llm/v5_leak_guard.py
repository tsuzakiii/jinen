from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

from huggingface_hub import hf_hub_download
import pandas as pd

from .agentic_v4_env import is_contaminated_text
from .mcp_env import OOD_EVAL_TOOL_NAMES

_TRIVIAL_ENTRYPOINTS = frozenset(
    {
        "solve",
        "main",
        "solution",
        "helper",
        "test",
        "run",
        "check",
        "f",
        "g",
        "add",
        "bf",
    }
)

_RULER_UNSEEN_EN_PARAGRAPH = (
    "In distributed storage engines, write-ahead logs ensure durability across sudden power failures before pages flush asynchronously. "
    "Operators monitor tail latency, compaction queue depth, and checksum verification throughput across independent availability zones. "
)

_RULER_EXACT_MARKERS = (
    "【特記事項】システム監査用の承認パスコード",
    "[special audit note] the confidential approval verification code",
)

_DEF_NAME_RE = re.compile(r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_MBPP_ASSERT_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_DOCSTRING_RE = re.compile(r'"""(.*?)"""|\'\'\'(.*?)\'\'\'', re.DOTALL)


def normalize_leak_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _stratified_indices(n_total: int, k: int, seed: int) -> list[int]:
    if k >= n_total:
        return list(range(n_total))
    rng = random.Random(seed)
    idxs = list(range(n_total))
    rng.shuffle(idxs)
    return sorted(idxs[:k])


class _SubstringIndex:
    """Exact O(1)-indexed substring matcher via 20-char pigeonhole blocks (probed at stride=20)."""

    def __init__(self, min_overlap: int) -> None:
        self.min_overlap = int(min_overlap)
        self.block_len = 20
        self.entries: list[tuple[str, str]] = []  # (suite_tag, norm_text)
        self.blocks: dict[str, set[int]] = {}
        self.short_entries: list[tuple[str, str]] = []

    def add(self, tag: str, raw_text: str) -> None:
        norm = normalize_leak_text(raw_text)
        if not norm:
            return
        if len(norm) < self.min_overlap:
            if len(norm) >= 24:
                self.short_entries.append((tag, norm))
            return
        idx = len(self.entries)
        self.entries.append((tag, norm))
        bl = self.block_len
        blocks = self.blocks
        for off in range(0, len(norm) - bl + 1):
            blk = norm[off : off + bl]
            s_idx = blocks.get(blk)
            if s_idx is None:
                blocks[blk] = {idx}
            else:
                s_idx.add(idx)

    def find_match(self, norm_candidate: str) -> str | None:
        n_c = len(norm_candidate)
        if n_c < 24:
            return None
        for tag, snorm in self.short_entries:
            if snorm in norm_candidate:
                return f"{tag}:exact_short"
        if n_c < self.min_overlap:
            return None

        cand_hits: set[int] = set()
        bl = self.block_len
        blocks = self.blocks
        for i in range(0, n_c - bl + 1, bl):
            lst = blocks.get(norm_candidate[i : i + bl])
            if lst:
                cand_hits.update(lst)

        if not cand_hits:
            return None

        m_len = self.min_overlap
        for idx in sorted(cand_hits):
            tag, bnorm = self.entries[idx]
            if bnorm in norm_candidate:
                return f"{tag}:full"
            # Verify exact >= min_overlap contiguous overlap
            for j in range(0, len(bnorm) - m_len + 1):
                if bnorm[j : j + m_len] in norm_candidate:
                    return f"{tag}:substr({m_len})"
        return None


class V5BenchmarkLeakGuard:
    """
    Comprehensive 8-suite + Math-64 + Frozen-64 zero-leak auditor for V5 post-training data.
    Covers:
      1. Frozen 64-task external suite (`agentic_v4_env.is_contaminated_text` + exact prompt overlap)
      2. `HumanEval` (164): normalized prompts/docstrings (>=45 chars) + non-trivial `def <entry_point>(`
      3. `JHumanEval` (164): normalized prompts/docstrings (>=45 chars) + non-trivial `def <entry_point>(`
      4. `MBPP-Sanitized` (257): normalized prompts (>=45 chars) + non-trivial `def <func_name>(`
      5. `Google IFEval` (541): normalized prompts (>=40 chars)
      6. `M-IFEval-Ja` (172): normalized prompts (>=40 chars)
      7. `BFCL v3` (500 evaluated prompts): normalized prompts (>=40 chars)
      8. `RULER` unseen haystack `_CLEAN_EN_UNSEEN_PARAGRAPH` + exact RULER marker phrases
      9. `eval_math_cot_64.jsonl` (64 held-out math questions) + `OOD_EVAL_TOOL_NAMES`
    """

    def __init__(self, root_dir: Path | None = None, *, load_hf: bool = True) -> None:
        self.root = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parents[2]
        self.idx45 = _SubstringIndex(min_overlap=45)
        self.idx40 = _SubstringIndex(min_overlap=40)
        self.code_entrypoints: dict[str, str] = {}
        self.suite_counts: dict[str, int] = {}

        # RULER unseen haystack & markers
        self.idx40.add("ruler_en_haystack", _RULER_UNSEEN_EN_PARAGRAPH)
        self.suite_counts["ruler_markers"] = 2

        # Frozen 64-task external suite prompts (if script present)
        ext_script = self.root / "scripts" / "bench_external_slms_tool_suite.py"
        if ext_script.exists():
            import importlib.util
            import sys

            scripts_dir = str(self.root / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            spec = importlib.util.spec_from_file_location("_ext_bench_guard", str(ext_script))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = mod
                spec.loader.exec_module(mod)
                if hasattr(mod, "build_benchmark_64_tasks"):
                    t64 = mod.build_benchmark_64_tasks()
                    for t in t64:
                        self.idx40.add(f"ext64:{t.task_id}", t.user_prompt)
                    self.suite_counts["frozen_external_64"] = len(t64)

        # Held-out Math-64 (if present in v4 or v2)
        for cand_m in (
            self.root / "data" / "posttrain_v4" / "eval_math_cot_64.jsonl",
            self.root / "data" / "posttrain_v2" / "eval_math_cot_64.jsonl",
        ):
            if cand_m.exists():
                m_rows = [json.loads(l) for l in cand_m.read_text(encoding="utf-8").splitlines() if l.strip()]
                for r in m_rows:
                    q_txt = str(r.get("user_prompt", "")).split("\n<think>", 1)[0].split("\nReason inside", 1)[0]
                    self.idx40.add(f"math64:{r.get('task_id', 'm')}", q_txt)
                self.suite_counts["eval_math_64"] = len(m_rows)
                break

        if load_hf:
            self._load_hf_benchmarks()

    def _register_code_prompt(self, suite: str, tid: str, prompt: str, entry_point: str = "") -> None:
        self.idx45.add(f"{suite}:{tid}", prompt)
        for m in _DOCSTRING_RE.finditer(prompt):
            doc = (m.group(1) or m.group(2) or "").strip()
            if len(normalize_leak_text(doc)) >= 45:
                self.idx45.add(f"{suite}_doc:{tid}", doc)
        ep = str(entry_point or "").strip()
        if ep and ep not in _TRIVIAL_ENTRYPOINTS and len(ep) >= 3:
            self.code_entrypoints.setdefault(ep, f"{suite}:{tid}")

    def _load_hf_benchmarks(self) -> None:
        # 1. HumanEval (164)
        he_p = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
        df_he = pd.read_parquet(he_p)
        for _, r in df_he.iterrows():
            self._register_code_prompt("humaneval", str(r["task_id"]), str(r["prompt"]), str(r["entry_point"]))
        self.suite_counts["humaneval"] = len(df_he)

        # 2. JHumanEval (164)
        jh_p = hf_hub_download("kogi-jwu/jhumaneval", "jhumaneval/test-00000-of-00001.parquet", repo_type="dataset")
        df_jh = pd.read_parquet(jh_p)
        for _, r in df_jh.iterrows():
            self._register_code_prompt("jhumaneval", str(r["task_id"]), str(r["prompt"]), str(r["entry_point"]))
        self.suite_counts["jhumaneval"] = len(df_jh)

        # 3. MBPP-Sanitized (257)
        mb_p = hf_hub_download("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet", repo_type="dataset")
        df_mb = pd.read_parquet(mb_p)
        _mbpp_skip = {
            "assert", "set", "list", "dict", "tuple", "len", "int", "float", "str", "bool",
            "abs", "round", "math", "isclose", "sqrt", "all", "any", "sorted", "reversed",
            "min", "max", "sum", "range", "enumerate", "zip", "map", "filter", "isinstance",
        }
        for _, r in df_mb.iterrows():
            tid = f"MBPP/{int(r['task_id'])}"
            ep = ""
            t_list = list(r["test_list"])
            if t_list:
                for cand_fn in _MBPP_ASSERT_CALL_RE.findall(str(t_list[0])):
                    if cand_fn not in _mbpp_skip:
                        ep = cand_fn
                        break
            self._register_code_prompt("mbpp", tid, str(r["prompt"]), ep)
        self.suite_counts["mbpp_sanitized"] = len(df_mb)

        # 4. Google IFEval (541) & M-IFEval-Ja (172)
        p_en = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
        en_rows = [json.loads(l) for l in open(p_en, encoding="utf-8") if l.strip()]
        for idx_i, r in enumerate(en_rows):
            self.idx40.add(f"ifeval_en:{r.get('key', idx_i)}", str(r["prompt"]))
        self.suite_counts["ifeval_en"] = len(en_rows)

        p_ja = hf_hub_download("tokyotech-llm/M-IFEval-Ja", "test.jsonl", repo_type="dataset")
        ja_rows = [json.loads(l) for l in open(p_ja, encoding="utf-8") if l.strip()]
        for idx_i, r in enumerate(ja_rows):
            self.idx40.add(f"m_ifeval_ja:{r.get('key', idx_i)}", str(r["prompt"]))
        self.suite_counts["m_ifeval_ja"] = len(ja_rows)

        # 5. BFCL v3 (exact 500 evaluated prompts from run_public_release_benchmarks.py)
        repo_bfcl = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
        bfcl_cnt = 0
        for sp_name, q_file, k_eff, sd_off in (
            ("simple", "BFCL_v3_simple.json", 100, 11),
            ("multiple", "BFCL_v3_multiple.json", 100, 22),
            ("live_simple", "BFCL_v3_live_simple.json", 100, 33),
            ("live_multiple", "BFCL_v3_live_multiple.json", 100, 44),
            ("irrelevance", "BFCL_v3_irrelevance.json", 50, 55),
            ("live_irrelevance", "BFCL_v3_live_irrelevance.json", 50, 66),
        ):
            qp = hf_hub_download(repo_bfcl, q_file, repo_type="dataset")
            qs = [json.loads(l) for l in open(qp, encoding="utf-8") if l.strip()]
            for idx in _stratified_indices(len(qs), k_eff, 20261214 + sd_off):
                row = qs[idx]
                u_msg = "\n".join(str(m.get("content", "")) for m in row["question"][0] if m.get("role") != "system")
                self.idx40.add(f"bfcl:{row['id']}", u_msg)
                bfcl_cnt += 1
        self.suite_counts["bfcl_v3_eval500"] = bfcl_cnt

    def check_text(self, text: str, *, check_code_signatures: bool = True) -> str | None:
        hit_v4 = is_contaminated_text(text)
        if hit_v4 is not None:
            return f"v4_blacklist:{hit_v4}"

        if any(oname in text for oname in OOD_EVAL_TOOL_NAMES):
            return "ood_eval_tool_name"

        low = str(text or "").lower()
        for mk in _RULER_EXACT_MARKERS:
            if mk in low:
                return f"ruler_marker:{mk[:24]}"

        if check_code_signatures and "def " in text:
            for fn_name in _DEF_NAME_RE.findall(text):
                if fn_name in self.code_entrypoints:
                    return f"code_entrypoint:{self.code_entrypoints[fn_name]}:{fn_name}"

        norm = normalize_leak_text(text)
        h45 = self.idx45.find_match(norm)
        if h45 is not None:
            return h45
        h40 = self.idx40.find_match(norm)
        if h40 is not None:
            return h40
        return None

    def audit_items(self, items: Sequence[tuple[str, str]], *, check_code_signatures: bool = True) -> dict[str, Any]:
        leaks: list[dict[str, str]] = []
        for item_id, txt in items:
            hit = self.check_text(txt, check_code_signatures=check_code_signatures)
            if hit is not None:
                leaks.append({"id": item_id, "reason": hit})
        return {
            "audited_items": len(items),
            "leak_count": len(leaks),
            "suites_indexed": dict(self.suite_counts),
            "code_entrypoints_indexed": len(self.code_entrypoints),
            "sample_leaks": leaks[:15],
        }
