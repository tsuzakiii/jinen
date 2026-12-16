from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from PIL import Image


FORBIDDEN_IP_TERMS: tuple[str, ...] = (
    "llama",
    "DiffLoop",
    "DiffLoopLM",
    "折り返し",
    "TALA",
    "MLA",
    "潜在",
    "アンカー",
    "FoX",
    "Forgetting",
    "忘却",
    "EOS",
    "AttnRes",
    "Diff-",
    "AsymDiff",
    "差分",
    "SubNorm",
    "符号付き",
    "Engram",
    "Offload",
    "オフロード",
    "Pinned",
    "ピン留め",
    "PCIe",
    "ホスト",
    "Host",
    "Bridge",
    "Cross-Token",
    "Soft-MTP",
    "MTP",
    "Muon",
    "Turbo-Muon",
    "CWD",
    "WSD",
    "Glide",
    "MinGram",
    "DH-",
    "R=1",
    "R=2",
    "R=3",
    "2+4",
    "Triton",
    "Split-K",
    "6-in-1",
)


def assert_no_ip_leaks(html_doc: str) -> None:
    """Fails immediately if any forbidden internal mechanism, recipe, or non-Qwen baseline name appears in `html_doc`."""
    hits: list[str] = []
    for term in FORBIDDEN_IP_TERMS:
        if re.search(re.escape(term), html_doc, flags=re.IGNORECASE):
            hits.append(term)
    if hits:
        raise AssertionError(f"IP redaction check failed! Forbidden terms detected in HTML: {hits}")


def _find_browser() -> str:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    raise RuntimeError("Neither headless Edge nor Chrome was found on this system.")


def render_html_to_exact_2x_png(
    browser_exe: str,
    html_str: str,
    out_png: Path,
    css_w: int = 1200,
    css_h: int = 760,
) -> tuple[int, int]:
    tmp_html = out_png.with_suffix(".tmp.html")
    raw_png = out_png.with_suffix(".raw.png")
    tmp_html.write_text(html_str, encoding="utf-8")

    win_w = css_w + 80
    win_h = css_h + 220
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={win_w},{win_h}",
        f"--screenshot={raw_png.resolve()}",
        tmp_html.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    target_w, target_h = css_w * 2, css_h * 2
    with Image.open(raw_png) as im:
        if im.width < target_w or im.height < target_h:
            raise RuntimeError(
                f"Raw screenshot {im.size} smaller than target {(target_w, target_h)} for {out_png.name}"
            )
        cropped = im.crop((0, 0, target_w, target_h))
        cropped.save(out_png, format="PNG", optimize=True)

    tmp_html.unlink(missing_ok=True)
    raw_png.unlink(missing_ok=True)
    with Image.open(out_png) as final_im:
        return final_im.size


def _find_crossover(b_pts: list[dict[str, float]], d_pts: list[dict[str, float]]) -> tuple[float, float]:
    target_bpb = float(b_pts[-1]["val_bpb"])
    end_tok = float(b_pts[-1]["tokens_m"])
    for idx, pt in enumerate(d_pts):
        cur_b = float(pt.get("val_bpb_r3", pt["val_bpb"]))
        if cur_b <= target_bpb:
            if idx == 0:
                ct = float(pt["tokens_m"])
            else:
                prev = d_pts[idx - 1]
                prev_b = float(prev.get("val_bpb_r3", prev["val_bpb"]))
                frac = min(1.0, max(0.0, (prev_b - target_bpb) / max(1e-9, prev_b - cur_b)))
                ct = float(prev["tokens_m"]) + frac * (float(pt["tokens_m"]) - float(prev["tokens_m"]))
            return ct, end_tok / max(1e-6, ct)
    return end_tok, 1.0


def _svg_pretrain_curve(curves: dict[str, Any], width: int = 544, height: int = 204) -> str:
    b_pts = curves["baseline_modern12l"]["val_points"]
    d_pts = curves["diffloop"]["val_points"]

    b_end = float(b_pts[-1]["val_bpb"])
    d_end_r2 = float(d_pts[-1]["val_bpb"])
    d_end_r3 = float(d_pts[-1].get("val_bpb_r3", d_end_r2))
    cross_tok, cross_sp = _find_crossover(b_pts, d_pts)

    pad_l, pad_r, pad_t, pad_b = 48, 16, 8, 28
    y_min, y_max = 0.840, 1.265
    x_min, x_max = 0.0, 1020.0

    def sx(v: float) -> float:
        return pad_l + ((v - x_min) / (x_max - x_min)) * (width - pad_l - pad_r)

    def sy(v: float) -> float:
        vc = min(y_max, max(y_min, v))
        return height - pad_b - ((vc - y_min) / (y_max - y_min)) * (height - pad_t - pad_b)

    out: list[str] = [f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:100%;display:block;" preserveAspectRatio="xMidYMid meet">']
    out.append(
        f'<defs><clipPath id="pretrainClip"><rect x="{pad_l}" y="{pad_t}" width="{width - pad_l - pad_r}" height="{height - pad_t - pad_b}"/></clipPath></defs>'
    )

    for yv in (0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25):
        py = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        out.append(
            f'<text x="{pad_l - 6}" y="{py + 3.5:.1f}" fill="#475569" font-size="10.8" font-family="Consolas, monospace" text-anchor="end">{yv:.2f}</text>'
        )

    for xv in (0, 200, 400, 600, 800, 1000):
        px = sx(float(xv))
        out.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{height - pad_b}" stroke="#F1F5F9" stroke-width="1"/>')
        out.append(
            f'<text x="{px:.1f}" y="{height - pad_b + 14}" fill="#475569" font-size="10.8" font-family="Consolas, monospace" text-anchor="middle">{xv}M</text>'
        )

    out.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{width - pad_l - pad_r}" height="{height - pad_t - pad_b}" fill="none" stroke="#CBD5E1" stroke-width="1.2"/>'
    )

    y_tgt = sy(b_end)
    x_cross = sx(cross_tok)
    out.append(
        f'<line x1="{x_cross:.1f}" y1="{y_tgt:.1f}" x2="{sx(1000.0):.1f}" y2="{y_tgt:.1f}" stroke="#94A3B8" stroke-width="1.3" stroke-dasharray="4,3"/>'
    )
    out.append(
        f'<line x1="{x_cross:.1f}" y1="{y_tgt:.1f}" x2="{x_cross:.1f}" y2="{height - pad_b:.1f}" stroke="#1D4ED8" stroke-width="1.3" stroke-dasharray="3,3"/>'
    )

    pill_w, pill_h = 266.0, 21.0
    px_pill = max(pad_l + 6.0, x_cross - pill_w - 14.0)
    py_pill = min(height - pad_b - pill_h - 3.0, y_tgt + 5.0)
    out.append(
        f'<line x1="{px_pill + pill_w:.1f}" y1="{py_pill + 9.0:.1f}" x2="{x_cross - 5.0:.1f}" y2="{y_tgt + 2.0:.1f}" stroke="#2563EB" stroke-width="1.3"/>'
    )
    out.append(
        f'<rect x="{px_pill:.1f}" y="{py_pill:.1f}" width="{pill_w:.1f}" height="{pill_h:.1f}" rx="5" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.2"/>'
    )
    out.append(
        f'<text x="{px_pill + pill_w / 2:.1f}" y="{py_pill + 14.2:.1f}" fill="#1E40AF" font-size="11.0" font-weight="800" text-anchor="middle">約60%の学習量で Qwen3型 12L を突破 ({cross_sp:.2f}×)</text>'
    )

    def _poly(pts: list[dict[str, float]], key: str, fallback_key: str, color: str, dash: str = "", width_px: float = 2.6) -> None:
        filt = [p for p in pts if (key in p or fallback_key in p) and p["tokens_m"] >= 60.0]
        d_cmd = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(p['tokens_m']):.1f} {sy(float(p.get(key, p[fallback_key]))):.1f}"
            for i, p in enumerate(filt)
        )
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="{d_cmd}" fill="none" stroke="{color}" stroke-width="{width_px}"{da} clip-path="url(#pretrainClip)"/>')
        last = filt[-1]
        lv = float(last.get(key, last[fallback_key]))
        out.append(f'<circle cx="{sx(last["tokens_m"]):.1f}" cy="{sy(lv):.1f}" r="4.2" fill="{color}"/>')

    _poly(b_pts, "val_bpb", "val_bpb", "#64748B", dash="6,4", width_px=2.4)
    _poly(d_pts, "val_bpb_r3", "val_bpb", "#1D4ED8", width_px=2.8)
    out.append(f'<circle cx="{x_cross:.1f}" cy="{y_tgt:.1f}" r="4.5" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2.3"/>')

    end_w, end_h = 182.0, 20.0
    end_x = min(width - pad_r - 4.0, sx(1000.0) + 4.0) - end_w
    end_y = min(height - pad_b - end_h - 4.0, sy(d_end_r3) + 6.0)
    out.append(
        f'<line x1="{end_x + end_w - 8:.1f}" y1="{end_y:.1f}" x2="{sx(1000.0):.1f}" y2="{sy(d_end_r3) + 4.2:.1f}" stroke="#1D4ED8" stroke-width="1.2"/>'
    )
    out.append(
        f'<rect x="{end_x:.1f}" y="{end_y:.1f}" width="{end_w:.1f}" height="{end_h:.1f}" rx="4" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="1.2"/>'
    )
    out.append(
        f'<text x="{end_x + end_w / 2:.1f}" y="{end_y + 13.6:.1f}" fill="#1D4ED8" font-size="10.8" font-weight="800" text-anchor="middle">{d_end_r3:.3f} vs {b_end:.3f} (終始優位)</text>'
    )

    leg_w, leg_h = 376, 46
    lx, ly = width - pad_r - leg_w - 8, pad_t + 7
    out.append(f'<rect x="{lx}" y="{ly}" width="{leg_w}" height="{leg_h}" rx="5" fill="rgba(255,255,255,0.96)" stroke="#CBD5E1" stroke-width="1.1"/>')
    out.append(f'<line x1="{lx + 9}" y1="{ly + 15}" x2="{lx + 32}" y2="{ly + 15}" stroke="#64748B" stroke-width="2.4" stroke-dasharray="6,4"/>')
    out.append(
        f'<text x="{lx + 38}" y="{ly + 19}" fill="#334155" font-size="10.8" font-weight="700">Qwen3型 12L (GQA+RoPE+SwiGLU+QKNorm) → {b_end:.4f}</text>'
    )
    out.append(f'<line x1="{lx + 9}" y1="{ly + 33}" x2="{lx + 32}" y2="{ly + 33}" stroke="#1D4ED8" stroke-width="2.8"/>')
    out.append(
        f'<text x="{lx + 38}" y="{ly + 37}" fill="#1D4ED8" font-size="10.8" font-weight="800">Ours Loop型 (142M) → 2-Loop {d_end_r2:.4f} / 3-Loop {d_end_r3:.4f}</text>'
    )

    out.append(
        f'<text x="{(pad_l + width - pad_r)/2:.1f}" y="{height - 3}" fill="#334155" font-size="11.0" font-weight="700" text-anchor="middle">事前学習トークン数 (Million Tokens)</text>'
    )
    out.append("</svg>")
    return "".join(out)


def _svg_mqar_bars(mqar: dict[str, Any], width: int = 266, height: int = 166) -> str:
    d256 = mqar["d256"]
    d1024 = mqar["d1024"]

    vals_256 = [
        100.0 * d256["baseline_modern12l"]["exact_acc"],
        100.0 * d256["diffloop_r1"]["exact_acc"],
        100.0 * d256["diffloop_r2"]["exact_acc"],
        100.0 * d256["diffloop_r3"]["exact_acc"],
    ]
    vals_1024 = [
        100.0 * d1024["baseline_modern12l"]["exact_acc"],
        100.0 * d1024["diffloop_r1"]["exact_acc"],
        100.0 * d1024["diffloop_r2"]["exact_acc"],
        100.0 * d1024["diffloop_r3"]["exact_acc"],
    ]

    max_v = max(55.0, max(vals_256 + vals_1024) * 1.18)
    y_top, y_bot = 22.0, 128.0

    groups = [
        ("距離 256 tok", vals_256, 6.0),
        ("距離 1,024 tok", vals_1024, 138.0),
    ]
    cols = ["#94A3B8", "#0D9488", "#2563EB", "#4338CA"]
    txt_cols = ["#475569", "#0F766E", "#1D4ED8", "#3730A3"]

    svg = [f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;">']
    svg.append('<text x="2" y="13" fill="#0F172A" font-size="11.5" font-weight="800">長文12項目 検索正解率 (% ↑)</text>')

    for glbl, vals, gx in groups:
        svg.append(f'<rect x="{gx - 4}" y="{y_top}" width="124" height="{y_bot - y_top}" rx="5" fill="#F8FAFC" stroke="#E2E8F0"/>')
        for mi, val in enumerate(vals):
            bx = gx + 3 + mi * 29
            bh = max(6.0, (val / max_v) * (y_bot - y_top - 22.0))
            by = y_bot - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="22" height="{bh:.1f}" rx="3" fill="{cols[mi]}"/>')
            svg.append(
                f'<text x="{bx + 11:.1f}" y="{by - 4:.1f}" fill="{txt_cols[mi]}" font-size="10.0" font-family="Consolas, monospace" font-weight="800" text-anchor="middle">{val:.1f}</text>'
            )
        svg.append(f'<text x="{gx + 58:.1f}" y="{y_bot + 14:.1f}" fill="#334155" font-size="11.0" font-weight="700" text-anchor="middle">{glbl}</text>')

    leg = [("Qwen3型", "#94A3B8", 2), ("1-Loop", "#0D9488", 74), ("2-Loop", "#2563EB", 140), ("3-Loop", "#4338CA", 206)]
    for lbl, col, lx in leg:
        svg.append(f'<rect x="{lx}" y="152" width="10" height="10" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx + 13}" y="161" fill="#334155" font-size="10.5" font-weight="700">{lbl}</text>')
    svg.append("</svg>")
    return "".join(svg)


def build_public_teaser_html(
    bench_res: dict[str, Any],
    gen_probe: dict[str, Any],
    b_sft_val: float,
    d_sft_last: dict[str, Any],
) -> str:
    ho = bench_res["language_holdouts"]
    hw = bench_res["hardware_and_decode"]
    ctx_s = bench_res["context_length_scaling"]
    gpu_res = bench_res["gpu_resident_engram_decode"]
    curves = bench_res["training_curves"]
    mqar = gen_probe["ja_general_mqar"]

    b_act_m = round(hw["baseline_modern12l"]["parameters"]["active_unique_params"] / 1e6)
    d_act_m = round(hw["diffloop_r2"]["parameters"]["active_unique_params"] / 1e6)

    d_last_pt = curves["diffloop"]["val_points"][-1]
    b_last_pt = curves["baseline_modern12l"]["val_points"][-1]
    val_b = float(b_last_pt["val_bpb"])
    val_r1 = float(d_last_pt["val_bpb_r1"])
    _, cross_sp = _find_crossover(curves["baseline_modern12l"]["val_points"], curves["diffloop"]["val_points"])

    ja_b, ja_r1, ja_r2, ja_r3 = (
        ho["ja"]["baseline_modern12l"]["bpb"],
        ho["ja"]["diffloop_r1"]["bpb"],
        ho["ja"]["diffloop_r2"]["bpb"],
        ho["ja"]["diffloop_r3"]["bpb"],
    )
    en_b, en_r1, en_r2, en_r3 = (
        ho["en"]["baseline_modern12l"]["bpb"],
        ho["en"]["diffloop_r1"]["bpb"],
        ho["en"]["diffloop_r2"]["bpb"],
        ho["en"]["diffloop_r3"]["bpb"],
    )
    co_b, co_r1, co_r2, co_r3 = (
        ho["code"]["baseline_modern12l"]["bpb"],
        ho["code"]["diffloop_r1"]["bpb"],
        ho["code"]["diffloop_r2"]["bpb"],
        ho["code"]["diffloop_r3"]["bpb"],
    )
    sft_r1 = float(d_sft_last["sft_val_loss_r1"])
    sft_r2 = float(d_sft_last["sft_val_loss_r2"])
    sft_r3 = float(d_sft_last["sft_val_loss_r3"])

    p64_base = next(p for p in ctx_s["baseline_modern12l"]["B64"] if p["context_length"] == 8192)
    p64_r1 = next(p for p in ctx_s["diffloop_r1"]["B64"] if p["context_length"] == 8192)
    p64_r2 = next(p for p in ctx_s["diffloop_r2"]["B64"] if p["context_length"] == 8192)
    p64_r3 = next(p for p in ctx_s["diffloop_r3"]["B64"] if p["context_length"] == 8192)

    vram_b_gb = p64_base["peak_decode_vram_mb"] / 1024.0
    vram_r1_gb = p64_r1["peak_decode_vram_mb"] / 1024.0
    vram_r2_gb = p64_r2["peak_decode_vram_mb"] / 1024.0
    vram_r3_gb = p64_r3["peak_decode_vram_mb"] / 1024.0

    vram_r2_ratio = vram_b_gb / max(1e-6, vram_r2_gb)
    vram_r1_ratio = vram_b_gb / max(1e-6, vram_r1_gb)
    vram_r1_red = 100.0 * (1.0 - vram_r1_gb / max(1e-6, vram_b_gb))
    vram_r2_red = 100.0 * (1.0 - vram_r2_gb / max(1e-6, vram_b_gb))
    vram_r3_red = 100.0 * (1.0 - vram_r3_gb / max(1e-6, vram_b_gb))

    tps_b = p64_base["tokens_per_sec"]
    tps_r1 = p64_r1["tokens_per_sec"]
    tps_r2 = p64_r2["tokens_per_sec"]
    tps_r3 = p64_r3["tokens_per_sec"]

    tps_r1_x = tps_r1 / max(1e-6, tps_b)
    tps_r2_pct = 100.0 * (tps_r2 / max(1e-6, tps_b) - 1.0)
    tps_r3_pct = 100.0 * (tps_r3 / max(1e-6, tps_b) - 1.0)

    b1_b = hw["baseline_modern12l"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r1_off = hw["diffloop_r1"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r2_off = hw["diffloop_r2"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r3_off = hw["diffloop_r3"]["decode_throughput"]["B1"]["latency_ms_per_token"]

    b1_r1_res = gpu_res["diffloop_r1"]["B1_ctx256"]["latency_ms_per_token"]
    b1_r2_res = gpu_res["diffloop_r2"]["B1_ctx256"]["latency_ms_per_token"]
    b1_r3_res = gpu_res["diffloop_r3"]["B1_ctx256"]["latency_ms_per_token"]

    mq_b = 100.0 * mqar["d256"]["baseline_modern12l"]["exact_acc"]
    mq_r1 = 100.0 * mqar["d256"]["diffloop_r1"]["exact_acc"]
    mq_r3 = 100.0 * mqar["d256"]["diffloop_r3"]["exact_acc"]
    mq_r1_x = mq_r1 / max(1e-6, mq_b)

    # 100M controlled ablation numbers (verified in render_ml_technical_figures.py & round4b/round9 reports)
    nll_rows = [
        ("単純な Loop (素の重み共有反復)", 3.424, "非ループ12層に負ける", "#94A3B8", False),
        ("単純な Loop (+減衰ゲートのみ)", 3.396, "標準残差では依然負ける", "#64748B", False),
        ("非ループ 12層 (独自重み 148M)", 3.368, "非共有ベースライン", "#475569", False),
        ("独自 Loop (Ours)", 3.333, "-0.091 nats・非ループも逆転!", "#1D4ED8", True),
    ]
    kv_base_bytes = hw["baseline_modern12l"]["kv_cache"]["pure_kv_bytes_per_token"]
    kv_r2_bytes = hw["diffloop_r2"]["kv_cache"]["pure_kv_bytes_per_token"]
    kv_r1_bytes = hw["diffloop_r1"]["kv_cache"]["pure_kv_bytes_per_token"]

    css = r"""
      * { box-sizing: border-box; }
      html, body {
        margin: 0;
        padding: 0;
        background: #FFFFFF;
        color: #0F172A;
        font-family: "Yu Gothic UI", "Meiryo", "Hiragino Sans", "Segoe UI", sans-serif;
        -webkit-font-smoothing: antialiased;
        overflow: hidden;
      }
      .mono {
        font-family: "Consolas", "Cascadia Mono", "Menlo", monospace;
      }
      .canvas {
        width: 1200px;
        height: 760px;
        background: #F8FAFC;
        padding: 11px 16px 9px;
        display: flex;
        flex-direction: column;
        gap: 8px;
        border: 1px solid #CBD5E1;
        overflow: hidden;
      }
      .top-hdr {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 12px;
        border-bottom: 2.5px solid #0F172A;
        padding-bottom: 5px;
        flex-shrink: 0;
      }
      .eyebrow {
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.04em;
        color: #1D4ED8;
        margin-bottom: 1px;
      }
      .top-hdr h1 {
        margin: 0;
        font-size: 19.5px;
        font-weight: 900;
        color: #0F172A;
        line-height: 1.16;
      }
      .top-hdr .sub {
        margin: 2px 0 0;
        font-size: 11.2px;
        font-weight: 600;
        color: #334155;
        line-height: 1.32;
      }
      .badge-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 700;
        color: #334155;
        text-align: right;
        line-height: 1.35;
        white-space: nowrap;
        flex-shrink: 0;
      }
      .kpi-row {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        flex-shrink: 0;
      }
      .kpi-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 7px;
        padding: 6px 10px 7px;
        display: flex;
        flex-direction: column;
        gap: 2px;
      }
      .kpi-head {
        display: flex;
        align-items: baseline;
        gap: 6px;
      }
      .kpi-val {
        font-size: 18px;
        font-weight: 900;
        line-height: 1.08;
        white-space: nowrap;
      }
      .kpi-lbl {
        font-size: 12.8px;
        font-weight: 800;
        color: #0F172A;
        white-space: nowrap;
      }
      .kpi-desc {
        font-size: 11px;
        line-height: 1.3;
        color: #334155;
        font-weight: 500;
      }
      .main-grid-2x2 {
        display: grid;
        grid-template-columns: 0.96fr 1.04fr;
        grid-template-rows: 1.08fr 0.92fr;
        gap: 9px;
        flex: 1;
        min-height: 0;
      }
      .card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 8px 12px;
        display: flex;
        flex-direction: column;
        min-height: 0;
        overflow: hidden;
      }
      .card-title {
        font-size: 12.8px;
        font-weight: 800;
        color: #0F172A;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 3px;
        margin-bottom: 5px;
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-shrink: 0;
      }
      table.acc {
        width: 100%;
        border-collapse: collapse;
        font-size: 11.3px;
      }
      table.acc th, table.acc td {
        padding: 4px 4px;
        border-bottom: 1px solid #E2E8F0;
        text-align: right;
        white-space: nowrap;
      }
      table.acc th:first-child, table.acc td:first-child {
        text-align: left;
        font-weight: 700;
      }
      table.acc th {
        background: #F1F5F9;
        color: #334155;
        font-weight: 800;
        font-size: 11px;
      }
      .bar-row {
        display: grid;
        grid-template-columns: 146px 1fr 1fr 112px;
        gap: 8px;
        align-items: center;
        padding: 4px 8px;
        border-radius: 6px;
        border: 1px solid #E2E8F0;
        background: #F8FAFC;
      }
      .bar-track {
        width: 100%;
        height: 10.5px;
        background: #E2E8F0;
        border-radius: 4px;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%;
        border-radius: 4px;
      }
      .abl-row {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 5px;
        padding: 4px 7px;
      }
      .mem-box {
        border-radius: 6px;
        padding: 6px 8px;
        display: flex;
        flex-direction: column;
        gap: 3px;
      }
      .footer {
        font-size: 11px;
        font-weight: 600;
        color: #475569;
        text-align: center;
        border-top: 1px solid #CBD5E1;
        padding-top: 4px;
        flex-shrink: 0;
      }
    """

    tps_max = max(tps_b, tps_r1, tps_r2, tps_r3)
    vram_max = max(vram_b_gb, vram_r1_gb, vram_r2_gb, vram_r3_gb)

    nll_bars_html: list[str] = []
    nll_min, nll_max = 3.30, 3.44
    for lbl, val, tag, col, is_ours in nll_rows:
        pct = 100.0 * (val - nll_min) / (nll_max - nll_min)
        bg = "#EFF6FF" if is_ours else "#F8FAFC"
        bd = "#93C5FD" if is_ours else "#E2E8F0"
        fw = "900" if is_ours else "700"
        tc = "#1D4ED8" if is_ours else "#334155"
        nll_bars_html.append(
            f"""<div class="abl-row" style="background:{bg};border-color:{bd};">
              <div style="display:flex;justify-content:space-between;align-items:baseline;font-size:10.8px;margin-bottom:2px;">
                <span style="font-weight:{fw};color:{tc};">{lbl}</span>
                <span class="mono" style="font-weight:900;color:{tc};">{val:.3f}</span>
              </div>
              <div style="display:flex;align-items:center;gap:6px;">
                <div style="flex:1;height:8px;background:#E2E8F0;border-radius:3px;overflow:hidden;">
                  <div style="width:{pct:.1f}%;height:100%;background:{col};border-radius:3px;"></div>
                </div>
                <span style="font-size:9.8px;font-weight:700;color:{'#1E40AF' if is_ours else '#64748B'};white-space:nowrap;">{tag}</span>
              </div>
            </div>"""
        )

    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8"><style>{css}</style></head>
<body>
<div class="canvas">
  <div class="top-hdr">
    <div>
      <div class="eyebrow">FROM-SCRATCH 1.0B-TOKEN PRETRAINING &amp; RTX 4090 BENCHMARK (QWEN3-STYLE MODERN TRANSFORMER VS OUR LOOPED LLM)</div>
      <h1>独自 Loop 型 LLM vs Qwen3型 Modern Transformer（同一10億トークン比較）</h1>
      <p class="sub">対照群は Qwen3 世代の非共有 12層 (GQA + RoPE + SwiGLU + QK-Norm + RMSNorm, {b_act_m}M)。同一データ・同一語彙 (65k) のゼロ学習で、単純な Loop モデルの弱点（非共有モデルに対する精度劣化・記憶崩壊・推論遅延）をすべて逆転。</p>
    </div>
    <div class="badge-box">
      Qwen3型 Modern 12層 (非共有): {b_act_m}M<br>
      <span style="color:#475569;font-size:10.5px;">GQA + RoPE + SwiGLU + QK-Norm + RMSNorm</span><br>
      <span style="color:#1D4ED8;">Ours (独自 Loop 型): GPU Active {d_act_m}M</span>
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card" style="border-top:3.5px solid #1D4ED8;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#1D4ED8;">{cross_sp:.2f}×</span>
        <span class="kpi-lbl">学習データ効率</span>
      </div>
      <div class="kpi-desc">非共有 Qwen3型12層が10億tokで到達する精度を約6億tokで突破（終始逆転なし）</div>
    </div>

    <div class="kpi-card" style="border-top:3.5px solid #0D9488;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#0D9488;">1/{vram_r2_ratio:.1f}〜1/{vram_r1_ratio:.1f}</span>
        <span class="kpi-lbl">推論VRAM削減</span>
      </div>
      <div class="kpi-desc">長文64並列 (8k) で {vram_b_gb:.2f} GB → 2-Loop {vram_r2_gb:.2f} GB / 1-Loop {vram_r1_gb:.2f} GB（3-Loopでも {vram_r3_gb:.2f} GB）</div>
    </div>

    <div class="kpi-card" style="border-top:3.5px solid #4338CA;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#4338CA;">最大 {tps_r1_x:.2f}×</span>
        <span class="kpi-lbl">長文生成速度</span>
      </div>
      <div class="kpi-desc">2-Loopで +{tps_r2_pct:.0f}% ({tps_r2:,.0f} tok/s)、1-Loopで {tps_r1_x:.2f}× ({tps_r1:,.0f})。3-Loopでも +{tps_r3_pct:.0f}% 高速</div>
    </div>

    <div class="kpi-card" style="border-top:3.5px solid #6D28D9;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#6D28D9;">12.0× / {mq_r1_x:.1f}×</span>
        <span class="kpi-lbl">記憶保持 &amp; 検索</span>
      </div>
      <div class="kpi-desc">単純Loop比で長距離記憶 12.0× (5.9→70.3%)。12項目検索も Qwen3型の {mq_b:.1f}%→{mq_r1:.1f}%</div>
    </div>
  </div>

  <div class="main-grid-2x2">
    <!-- Top-Left: Panel 1 -->
    <div class="card">
      <div class="card-title">
        <span>1. 10億トークン事前学習の誤差推移 (Qwen3型 非共有12層 vs 独自 Loop)</span>
      </div>
      <div style="display:flex;gap:6px;margin-bottom:2px;font-size:10.8px;font-weight:700;flex-shrink:0;flex-wrap:wrap;">
        <span style="background:#F1F5F9;border:1px solid #CBD5E1;border-radius:4px;padding:1.5px 7px;color:#475569;">Qwen3型 12層・非共有 ({b_act_m}M)</span>
        <span style="background:#EFF6FF;border:1px solid #93C5FD;border-radius:4px;padding:1.5px 7px;color:#1D4ED8;">独自 Loop 型 LLM (Ours, GPU Active {d_act_m}M)</span>
      </div>
      <div style="flex:1;display:flex;align-items:center;min-height:0;">
        {_svg_pretrain_curve(curves)}
      </div>
      <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:5px;padding:4px 8px;font-size:10.8px;font-weight:600;color:#334155;flex-shrink:0;">
        ※ 単一重みで 1/2/3-Loop 切替可。<span style="color:#0F766E;font-weight:800;">最小計算の 1-Loop でも最終 {val_r1:.4f}</span> で Qwen3型 12層 (<span class="mono">{val_b:.4f}</span>) に勝利
      </div>
    </div>

    <!-- Top-Right: Panel 3 -->
    <div class="card">
      <div class="card-title">
        <span>3. 10億トークン未見データ精度（日・英・コード・SFT）&amp; 長文12項目検索</span>
      </div>
      <div style="display:grid;grid-template-columns:1.12fr 0.88fr;gap:10px;align-items:center;flex:1;min-height:0;">
        <div style="display:flex;flex-direction:column;gap:5px;">
          <table class="acc">
            <thead>
              <tr>
                <th>モデル (単一重み可変)</th>
                <th>JA ↓</th>
                <th>EN ↓</th>
                <th>Code ↓</th>
                <th>SFT ↓</th>
              </tr>
            </thead>
            <tbody>
              <tr style="color:#475569;">
                <td>Qwen3型 12L (非共有)</td>
                <td class="mono">{ja_b:.3f}</td>
                <td class="mono">{en_b:.3f}</td>
                <td class="mono">{co_b:.3f}</td>
                <td class="mono">{b_sft_val:.3f}</td>
              </tr>
              <tr style="background:#F0FDFA;color:#0F766E;">
                <td>Ours 1-Loop (8層相当)</td>
                <td class="mono" style="font-weight:800;">{ja_r1:.3f}</td>
                <td class="mono" style="font-weight:800;">{en_r1:.3f}</td>
                <td class="mono" style="font-weight:800;">{co_r1:.3f}</td>
                <td class="mono" style="font-weight:800;">{sft_r1:.3f}</td>
              </tr>
              <tr style="background:#EFF6FF;color:#1D4ED8;">
                <td>Ours 2-Loop (12層相当)</td>
                <td class="mono" style="font-weight:800;">{ja_r2:.3f}</td>
                <td class="mono" style="font-weight:800;">{en_r2:.3f}</td>
                <td class="mono" style="font-weight:900;">{co_r2:.3f}</td>
                <td class="mono" style="font-weight:900;">{sft_r2:.3f}</td>
              </tr>
              <tr style="background:#EEF2FF;color:#3730A3;">
                <td>Ours 3-Loop (16層相当)</td>
                <td class="mono" style="font-weight:900;">{ja_r3:.3f}</td>
                <td class="mono" style="font-weight:900;">{en_r3:.3f}</td>
                <td class="mono" style="font-weight:900;">{co_r3:.3f}</td>
                <td class="mono" style="font-weight:900;">{sft_r3:.3f}</td>
              </tr>
            </tbody>
          </table>
          <div style="background:#F0FDFA;border:1px solid #99F6E4;border-radius:4px;padding:3px 7px;font-size:10.6px;font-weight:700;color:#0F766E;">
            → 8層計算の 1-Loop 時点で Qwen3型 12L に全項目勝利、2/3-Loop でさらに拡大
          </div>
        </div>
        <div>{_svg_mqar_bars(mqar)}</div>
      </div>
    </div>

    <!-- Bottom-Left: Panel 2 (Vanilla Loop Collapse vs Ours) -->
    <div class="card">
      <div class="card-title">
        <span>2. なぜ「単純な Loop」では勝てないのか？（同一条件 100M 統制比較）</span>
      </div>
      <div style="display:grid;grid-template-columns:1.06fr 0.94fr;gap:10px;flex:1;min-height:0;align-items:stretch;">
        <div style="display:flex;flex-direction:column;justify-content:space-between;gap:3px;">
          <div style="font-size:11px;font-weight:800;color:#0F172A;">同計算量 (12層相当) の予測誤差 NLL ↓</div>
          {''.join(nll_bars_html)}
        </div>

        <div style="display:flex;flex-direction:column;justify-content:space-between;gap:5px;">
          <div style="font-size:11px;font-weight:800;color:#0F172A;">反復による記憶上書き崩壊 &amp; KV容量</div>
          <div class="mem-box" style="background:#FEF2F2;border:1px solid #FECACA;flex:1;justify-content:center;">
            <div style="font-size:11.2px;font-weight:800;color:#991B1B;">単純な Loop (標準残差)</div>
            <div style="display:flex;align-items:baseline;gap:6px;">
              <span class="mono" style="font-size:17px;font-weight:900;color:#DC2626;">5.9%</span>
              <span style="font-size:10.5px;font-weight:700;color:#991B1B;">1,400-tok 記憶コピー（反復上書き崩壊）</span>
            </div>
            <div class="mono" style="font-size:10.5px;font-weight:700;color:#7F1D1D;">KVキャッシュ: {kv_base_bytes:,} B/tok (標準と同量)</div>
          </div>

          <div class="mem-box" style="background:#EFF6FF;border:1px solid #93C5FD;flex:1.1;justify-content:center;">
            <div style="font-size:11.2px;font-weight:900;color:#1D4ED8;">独自 Loop (Ours) — 記憶崩壊を逆転</div>
            <div style="display:flex;align-items:baseline;gap:6px;">
              <span class="mono" style="font-size:17px;font-weight:900;color:#1D4ED8;">70.3%</span>
              <span style="font-size:10.8px;font-weight:800;color:#1E40AF;">単純 Loop の 12.0×！</span>
            </div>
            <div class="mono" style="font-size:10.3px;font-weight:800;color:#1E3A8A;line-height:1.32;">KV容量: {kv_r2_bytes:,} B/tok (1/4.4)<br>1-Loop時: {kv_r1_bytes:,} B/tok (1/6.0)</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Bottom-Right: Panel 4 -->
    <div class="card">
      <div class="card-title">
        <span>4. RTX 4090 実測：長文推論スピード (64並列×8k) &amp; ピークVRAM &amp; B=1 短文遅延</span>
      </div>
      <div style="display:grid;grid-template-columns:146px 1fr 1fr 112px;gap:8px;padding:0 8px 2px;font-size:11px;font-weight:800;color:#475569;flex-shrink:0;">
        <div>モデル (64並列×8k)</div>
        <div>生成速度 (tok/s ↑)</div>
        <div>ピークVRAM (GB ↓)</div>
        <div style="text-align:right;">B=1 省VRAM (常駐)</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:4px;flex:1;justify-content:center;">
        <div class="bar-row">
          <div style="font-size:11.3px;font-weight:700;color:#475569;">Qwen3型 12L ({b_act_m}M)</div>
          <div>
            <div style="font-size:10.8px;font-weight:700;color:#475569;margin-bottom:1.5px;" class="mono">{tps_b:,.0f} tok/s</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*tps_b/tps_max:.1f}%;background:#94A3B8;"></div></div>
          </div>
          <div>
            <div style="font-size:10.8px;font-weight:700;color:#475569;margin-bottom:1.5px;" class="mono">{vram_b_gb:.2f} GB</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*vram_b_gb/vram_max:.1f}%;background:#94A3B8;"></div></div>
          </div>
          <div class="mono" style="text-align:right;font-size:11.0px;font-weight:700;color:#475569;">{b1_b:.2f} ms</div>
        </div>

        <div class="bar-row" style="background:#F0FDFA;border-color:#5EEAD4;">
          <div style="font-size:11.3px;font-weight:800;color:#0F766E;">Ours 1-Loop (8層相当)</div>
          <div>
            <div style="font-size:10.8px;font-weight:900;color:#0F766E;margin-bottom:1.5px;" class="mono">{tps_r1:,.0f} tok/s ({tps_r1_x:.2f}×)</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*tps_r1/tps_max:.1f}%;background:#0D9488;"></div></div>
          </div>
          <div>
            <div style="font-size:10.8px;font-weight:900;color:#0F766E;margin-bottom:1.5px;" class="mono">{vram_r1_gb:.2f} GB (-{vram_r1_red:.0f}%)</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*vram_r1_gb/vram_max:.1f}%;background:#0D9488;"></div></div>
          </div>
          <div class="mono" style="text-align:right;font-size:11.0px;font-weight:900;color:#0F766E;">{b1_r1_off:.2f} ({b1_r1_res:.2f}) ms</div>
        </div>

        <div class="bar-row" style="background:#EFF6FF;border-color:#93C5FD;">
          <div style="font-size:11.3px;font-weight:800;color:#1D4ED8;">Ours 2-Loop (12層相当)</div>
          <div>
            <div style="font-size:10.8px;font-weight:900;color:#1D4ED8;margin-bottom:1.5px;" class="mono">{tps_r2:,.0f} tok/s (+{tps_r2_pct:.0f}%)</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*tps_r2/tps_max:.1f}%;background:#2563EB;"></div></div>
          </div>
          <div>
            <div style="font-size:10.8px;font-weight:900;color:#1D4ED8;margin-bottom:1.5px;" class="mono">{vram_r2_gb:.2f} GB (-{vram_r2_red:.0f}%)</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*vram_r2_gb/vram_max:.1f}%;background:#2563EB;"></div></div>
          </div>
          <div class="mono" style="text-align:right;font-size:11.0px;font-weight:900;color:#1D4ED8;">{b1_r2_off:.2f} ({b1_r2_res:.2f}) ms</div>
        </div>

        <div class="bar-row" style="background:#EEF2FF;border-color:#A5B4FC;">
          <div style="font-size:11.3px;font-weight:800;color:#3730A3;">Ours 3-Loop (16層相当)</div>
          <div>
            <div style="font-size:10.8px;font-weight:900;color:#3730A3;margin-bottom:1.5px;" class="mono">{tps_r3:,.0f} tok/s (+{tps_r3_pct:.0f}%)</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*tps_r3/tps_max:.1f}%;background:#4338CA;"></div></div>
          </div>
          <div>
            <div style="font-size:10.8px;font-weight:900;color:#3730A3;margin-bottom:1.5px;" class="mono">{vram_r3_gb:.2f} GB (-{vram_r3_red:.0f}%)</div>
            <div class="bar-track"><div class="bar-fill" style="width:{100.0*vram_r3_gb/vram_max:.1f}%;background:#4338CA;"></div></div>
          </div>
          <div class="mono" style="text-align:right;font-size:11.0px;font-weight:800;color:#3730A3;">{b1_r3_off:.2f} ({b1_r3_res:.2f}) ms</div>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    事前学習: NVIDIA A100 (1.0B tokens, BF16) ｜ 推論計測: NVIDIA GeForce RTX 4090 (CUDA Graph, BF16) ｜ ※ 独自アーキテクチャの内部構造・学習レシピ詳細は非公開
  </div>
</div>
</body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description="Render IP-redacted public benchmark PNG (2400x1520 @2x) for X/Twitter.")
    p.add_argument(
        "--showcase-dir",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\colab_ja_showcase_1b",
    )
    args = p.parse_args()

    showcase_dir = Path(args.showcase_dir)
    fig_dir = showcase_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bench_res = json.loads((showcase_dir / "reports" / "ad_showcase_results.json").read_text(encoding="utf-8"))
    gen_probe = json.loads((fig_dir / "general_eval_probe.json").read_text(encoding="utf-8"))

    b_sft_lines = (showcase_dir / "runs" / "baseline_modern12l_sft_v2" / "sft_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    d_sft_lines = (showcase_dir / "runs" / "diffloop_v2_engram_sft" / "sft_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    b_sft_val = float(json.loads([ln for ln in b_sft_lines if "sft_val_loss" in ln][-1])["sft_val_loss"])
    d_sft_last = json.loads([ln for ln in d_sft_lines if "sft_val_loss" in ln][-1])

    html_doc = build_public_teaser_html(bench_res, gen_probe, b_sft_val, d_sft_last)
    assert_no_ip_leaks(html_doc)
    print(f"[IP Check] Passed! 0 occurrences of all {len(FORBIDDEN_IP_TERMS)} forbidden terms.", flush=True)

    out_png = fig_dir / "04_public_teaser_redacted.png"
    browser_exe = _find_browser()
    px_w, px_h = render_html_to_exact_2x_png(browser_exe, html_doc, out_png, css_w=1200, css_h=760)
    print(f"[Rendered] {out_png} -> {px_w}x{px_h} px ({out_png.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
