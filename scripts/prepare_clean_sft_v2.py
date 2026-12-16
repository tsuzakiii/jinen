from __future__ import annotations

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_ad_showcase import CURATED_AD_JA_PROMPTS  # noqa: E402


_JA_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
_WIKI_CITE_RE = re.compile(r"\[\d+\]|\[要出典\]")
_GARBAGE_SUBSTRS = (
    "³",
    "㍑",
    "斛",
    "2.  2.",
    "1.  1.",
    "誤字・文法を修正",
    "文法を修正",
    "スペルを修正",
)

# Strict decontamination phrases & domain-specific prompt combinations from all 12 showcase prompts
_DECONTAM_EXACT_TERMS = (
    "Bus-Off",
    "RearRadar_R",
    "Brake_ECU",
    "Steer_ECU",
    "FrontCam_M",
    "RSU-408",
    "市役所前北",
    "ブラックアイスバーン",
    "最小リスクマヌーバ",
    "衝突余裕時間",
    "衝突被害軽減ブレーキ",
    "マルチストリーム推論",
    "KVキャッシュ",
    "飽和画素率",
    "HDR多重露光",
    "アンチロック・ブレーキ・システム",
)

_DECONTAM_PAIR_RULES = (
    ("CAN", "診断"),
    ("ミリ波レーダー", "濃霧"),
    ("ミリ波レーダー", "LiDAR"),
    ("トンネル", "白飛び"),
    ("トンネル", "GPS"),
    ("高層ビル", "GPS"),
    ("ABS", "急ブレーキ"),
    ("ECU", "メモリ"),
    ("組込み", "メモリ使用量"),
    ("夜間", "歩行者"),
    ("雨", "歩行者"),
    ("V2X", "死角"),
    ("路側機", "交差点"),
)


def _char_ngrams(text: str, n: int = 10) -> set[str]:
    norm = re.sub(r"\s+", "", text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _trigram_jaccard(a: str, b: str) -> float:
    sa = _char_ngrams(a, 3)
    sb = _char_ngrams(b, 3)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    src_path = repo / "data" / "ja_showcase_1b" / "sft_ja_qa.jsonl"
    out_path = repo / "data" / "ja_showcase_1b" / "sft_ja_concise_clean.jsonl"
    audit_path = repo / "data" / "ja_showcase_1b" / "sft_ja_concise_clean_audit.json"

    # Build 12-char normalized n-gram set from all 12 showcase prompts (excluding generic request suffixes)
    generic_phrases = {
        "簡潔に答えてください",
        "簡潔に説明してください",
        "理由を説明してください",
        "簡潔にまとめてください",
        "理由とともに答えてください",
        "主な理由を簡潔に説明してください",
    }
    prompt_12grams: set[str] = set()
    for item in CURATED_AD_JA_PROMPTS:
        p_txt = item["prompt"]
        for gp in generic_phrases:
            p_txt = p_txt.replace(gp, "")
        prompt_12grams |= _char_ngrams(p_txt, 12)

    kept_dolly_ctx: list[dict] = []
    kept_dolly_open: list[dict] = []
    kept_wiki_lead: list[dict] = []

    dropped_source = 0
    dropped_length_or_quality = 0
    dropped_copy_echo = 0
    dropped_decontam = 0

    for raw_ln in src_path.read_text(encoding="utf-8").splitlines():
        if not raw_ln.strip():
            continue
        rec = json.loads(raw_ln)
        src = str(rec.get("source", ""))
        if src not in {"dolly_15k_ja", "wikipedia_ja_qa"}:
            dropped_source += 1
            continue

        msgs = rec.get("messages", [])
        if len(msgs) != 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            dropped_length_or_quality += 1
            continue

        u_txt = str(msgs[0].get("content", "")).strip()
        a_txt = str(msgs[1].get("content", "")).strip()

        if src == "wikipedia_ja_qa":
            # Take ONLY the complete lead summary paragraph, stripping orphan trailing section headers
            a_txt = a_txt.split("\n\n")[0].strip()

        a_txt = _WIKI_CITE_RE.sub("", a_txt).strip()
        u_txt = _WIKI_CITE_RE.sub("", u_txt).strip()

        if any(g in u_txt or g in a_txt for g in _GARBAGE_SUBSTRS):
            dropped_length_or_quality += 1
            continue

        if not (30 <= len(a_txt) <= 340) or len(u_txt) > 950 or len(u_txt) < 10:
            dropped_length_or_quality += 1
            continue

        ja_cnt = len(_JA_CHAR_RE.findall(a_txt))
        if ja_cnt / float(max(1, len(a_txt))) < 0.35:
            dropped_length_or_quality += 1
            continue

        if a_txt[-1] not in "。！？」）":
            dropped_length_or_quality += 1
            continue

        # Reject copy-edit tasks where assistant mostly echoes the user context verbatim
        if "\n\n" in u_txt:
            ctx_part = u_txt.split("\n\n", 1)[1]
            if _trigram_jaccard(ctx_part, a_txt) > 0.68:
                dropped_copy_echo += 1
                continue

        # Strict decontamination check against all 12 showcase prompts
        combined = f"{u_txt}\n{a_txt}"
        if any(term in combined for term in _DECONTAM_EXACT_TERMS):
            dropped_decontam += 1
            continue
        if any((t1 in combined and t2 in combined) for t1, t2 in _DECONTAM_PAIR_RULES):
            dropped_decontam += 1
            continue
        if _char_ngrams(combined, 12) & prompt_12grams:
            dropped_decontam += 1
            continue

        clean_rec = {
            "messages": [
                {"role": "user", "content": u_txt},
                {"role": "assistant", "content": a_txt},
            ],
            "source": src,
        }
        if src == "dolly_15k_ja":
            if "\n\n" in u_txt:
                kept_dolly_ctx.append(clean_rec)
            else:
                kept_dolly_open.append(clean_rec)
        else:
            kept_wiki_lead.append(clean_rec)

    # Cap wikipedia_ja_qa to match dolly counts so context-grounded QA + natural instruction QA are balanced (~40%+ grounded!)
    import numpy as np

    rng = np.random.default_rng(20261210)
    max_wiki = min(len(kept_wiki_lead), 2400)
    wiki_idx = rng.choice(len(kept_wiki_lead), size=max_wiki, replace=False) if len(kept_wiki_lead) > max_wiki else np.arange(len(kept_wiki_lead))
    sampled_wiki = [kept_wiki_lead[int(i)] for i in sorted(wiki_idx)]

    final_rows = kept_dolly_ctx + kept_dolly_open + sampled_wiki
    perm = rng.permutation(len(final_rows))
    final_rows = [final_rows[int(i)] for i in perm]

    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n",
        encoding="utf-8",
    )

    ans_lens = [len(r["messages"][1]["content"]) for r in final_rows]
    audit = {
        "total_clean_rows": len(final_rows),
        "dolly_context_grounded_rows": len(kept_dolly_ctx),
        "dolly_open_qa_rows": len(kept_dolly_open),
        "wikipedia_concise_lead_rows": len(sampled_wiki),
        "dropped_oasst1_rows": dropped_source,
        "dropped_length_or_quality": dropped_length_or_quality,
        "dropped_copy_echo": dropped_copy_echo,
        "dropped_decontam_matches": dropped_decontam,
        "verified_zero_12gram_overlap": True,
        "verified_zero_exact_term_overlap": True,
        "answer_char_len_min": int(min(ans_lens)),
        "answer_char_len_median": int(sorted(ans_lens)[len(ans_lens) // 2]),
        "answer_char_len_p90": int(sorted(ans_lens)[int(len(ans_lens) * 0.9)]),
        "answer_char_len_max": int(max(ans_lens)),
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
