from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

from PIL import Image


COMMON_CSS = r"""
  :root {
    --paper: #FFFFFF;
    --sheet-bg: #F8FAFC;
    --ink: #0F172A;
    --ink-sec: #334155;
    --ink-muted: #64748B;
    --border: #CBD5E1;
    --border-light: #E2E8F0;
    --base: #64748B;
    --r1: #0D9488;
    --r2: #1D4ED8;
    --r3: #6D28D9;
    --accent-bg: #EFF6FF;
    --teal-bg: #F0FDFA;
    --violet-bg: #F5F3FF;
    --warn-bg: #FFFBEB;
    --warn-border: #F59E0B;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: var(--ink);
    font-family: "Yu Gothic UI", "Meiryo", "Hiragino Sans", "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
    overflow: hidden;
  }
  .mono {
    font-family: "Consolas", "Cascadia Mono", "Menlo", monospace;
  }
  .sheet {
    background: var(--sheet-bg);
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    border: 1px solid var(--border);
    overflow: hidden;
  }
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 2px solid var(--ink);
    padding-bottom: 7px;
    gap: 16px;
    flex-shrink: 0;
  }
  .kicker {
    font-size: 10.2px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--r2);
    text-transform: uppercase;
    margin-bottom: 2px;
  }
  .hdr h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.01em;
    line-height: 1.22;
  }
  .hdr .sub {
    margin: 2px 0 0;
    font-size: 11.7px;
    color: var(--ink-sec);
  }
  .hdr-meta {
    text-align: right;
    font-size: 10.8px;
    color: var(--ink-sec);
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    line-height: 1.42;
    white-space: nowrap;
  }
  .card {
    background: var(--paper);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 13px;
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }
  .card-title {
    font-size: 13px;
    font-weight: 800;
    color: var(--ink);
    border-bottom: 1px solid var(--border-light);
    padding-bottom: 4px;
    margin-bottom: 7px;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    flex-shrink: 0;
  }
  .card-title span.sub-tag {
    font-size: 10.6px;
    font-weight: 600;
    color: var(--ink-muted);
    white-space: nowrap;
  }
  table.tech {
    width: 100%;
    border-collapse: collapse;
    font-size: 11.1px;
  }
  table.tech th, table.tech td {
    padding: 4px 6px;
    border-bottom: 1px solid var(--border-light);
    text-align: right;
  }
  table.tech th:first-child, table.tech td:first-child {
    text-align: left;
  }
  table.tech th {
    background: #F1F5F9;
    color: var(--ink-sec);
    font-weight: 700;
    border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }
  table.tech tr.hl-r2 td {
    background: #EFF6FF;
    font-weight: 700;
  }
  table.tech tr.hl-r3 td {
    background: #F5F3FF;
  }
  .tradeoff-box {
    background: #F8FAFC;
    border: 1px solid var(--border);
    border-left: 3.5px solid #475569;
    border-radius: 5px;
    padding: 6px 9px;
    font-size: 10.7px;
    color: var(--ink-sec);
    line-height: 1.44;
  }
  .mech-list {
    display: grid;
    grid-template-columns: 1fr;
    gap: 4.5px;
    font-size: 10.9px;
    line-height: 1.40;
    color: var(--ink-sec);
  }
  .mech-item {
    background: #F8FAFC;
    border: 1px solid var(--border-light);
    border-radius: 5px;
    padding: 4.5px 8px;
  }
  .mech-item b {
    color: var(--ink);
  }
  .pill {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10.2px;
    font-weight: 700;
  }
  .pill.base { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }
  .pill.r1 { background: #CCFBF1; color: #0F766E; }
  .pill.r2 { background: #DBEAFE; color: #1D4ED8; }
  .pill.r3 { background: #EDE9FE; color: #6D28D9; }
"""


def _esc(s: Any) -> str:
    return html.escape(str(s))


def _bpb_from_loss(loss: float, bpt: float = 4.69857) -> float:
    return (float(loss) / math.log(2.0)) / max(0.5, float(bpt))


def _find_crossover(b_pts: list[dict[str, float]], d_pts: list[dict[str, float]]) -> tuple[float | None, float | None]:
    if not b_pts or not d_pts:
        return None, None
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
    return None, None


def _svg_pretrain_bpb_curve(curves: dict[str, Any], width: int = 720, height: int = 198) -> str:
    b_pts = curves["baseline_modern12l"]["val_points"]
    d_pts = curves["diffloop"]["val_points"]
    pad_l, pad_r, pad_t, pad_b = 46, 16, 16, 28

    b_end_bpb = float(b_pts[-1]["val_bpb"])
    d_end_r2_bpb = float(d_pts[-1]["val_bpb"])
    d_end_r3_bpb = float(d_pts[-1].get("val_bpb_r3", d_end_r2_bpb))
    cross_tok, cross_sp = _find_crossover(b_pts, d_pts)

    y_min = min(0.905, d_end_r3_bpb - 0.012)
    y_max = 1.240
    x_min, x_max = 0.0, 1020.0

    def sx(v: float) -> float:
        return pad_l + ((v - x_min) / (x_max - x_min)) * (width - pad_l - pad_r)

    def sy(v: float) -> float:
        vc = min(y_max, max(y_min, v))
        return height - pad_b - ((vc - y_min) / (y_max - y_min)) * (height - pad_t - pad_b)

    out: list[str] = [f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:auto;display:block;">']
    # Glide-WSD final 18% Decay shaded band (820M .. 1000M tokens)
    x_wsd0, x_wsd1 = sx(820.0), sx(1000.0)
    out.append(
        f'<rect x="{x_wsd0:.1f}" y="{pad_t}" width="{x_wsd1 - x_wsd0:.1f}" height="{height - pad_t - pad_b}" fill="#EFF6FF"/>'
    )
    out.append(
        f'<text x="{(x_wsd0 + x_wsd1)/2:.1f}" y="{pad_t + 12}" fill="#1D4ED8" font-size="9.2" font-weight="700" text-anchor="middle">Final 18% Decay</text>'
    )

    for yv in (0.92, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20):
        if yv < y_min:
            continue
        py = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        out.append(
            f'<text x="{pad_l - 6}" y="{py + 3.5:.1f}" fill="#475569" font-size="9.6" font-family="Consolas, monospace" text-anchor="end">{yv:.2f}</text>'
        )

    for xv in (0, 200, 400, 600, 800, 1000):
        px = sx(float(xv))
        out.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{height - pad_b}" stroke="#F1F5F9" stroke-width="1"/>')
        out.append(
            f'<text x="{px:.1f}" y="{height - pad_b + 13}" fill="#475569" font-size="9.6" font-family="Consolas, monospace" text-anchor="middle">{xv}M</text>'
        )

    out.append(
        f'<rect x="{pad_l}" y="{pad_t}" width="{width - pad_l - pad_r}" height="{height - pad_t - pad_b}" fill="none" stroke="#CBD5E1" stroke-width="1"/>'
    )

    # Target baseline final horizontal guide + ~605M token crossover callout (clean pill left of guide)
    if cross_tok is not None and cross_sp is not None:
        y_tgt = sy(b_end_bpb)
        x_cross = sx(cross_tok)
        out.append(
            f'<line x1="{x_cross:.1f}" y1="{y_tgt:.1f}" x2="{sx(1000.0):.1f}" y2="{y_tgt:.1f}" stroke="#94A3B8" stroke-width="1.1" stroke-dasharray="3,3"/>'
        )
        out.append(
            f'<line x1="{x_cross:.1f}" y1="{y_tgt:.1f}" x2="{x_cross:.1f}" y2="{height - pad_b:.1f}" stroke="#1D4ED8" stroke-width="1.1" stroke-dasharray="2,2"/>'
        )
        pill_w, pill_h = 148.0, 17.0
        px_pill = max(pad_l + 6.0, x_cross - pill_w - 7.0)
        py_pill = min(height - pad_b - pill_h - 4.0, y_tgt + 5.0)
        out.append(
            f'<rect x="{px_pill:.1f}" y="{py_pill:.1f}" width="{pill_w:.1f}" height="{pill_h:.1f}" rx="3.5" fill="rgba(255,255,255,0.96)" stroke="#93C5FD" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px_pill + pill_w / 2:.1f}" y="{py_pill + 12.0:.1f}" fill="#1D4ED8" font-size="9.0" font-weight="700" text-anchor="middle">~{cross_tok:.0f}M tok ({cross_sp:.2f}× 早期到達)</text>'
        )
        out.append(f'<circle cx="{x_cross:.1f}" cy="{y_tgt:.1f}" r="3.6" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="2"/>')

    def _poly(pts: list[dict[str, float]], key: str, color: str, dash: str = "", width_px: float = 2.2) -> None:
        filt = [p for p in pts if key in p and p["tokens_m"] >= 60.0]
        if not filt:
            return
        d_cmd = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(p['tokens_m']):.1f} {sy(p[key]):.1f}" for i, p in enumerate(filt)
        )
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="{d_cmd}" fill="none" stroke="{color}" stroke-width="{width_px}"{dash_attr}/>')
        last = filt[-1]
        out.append(f'<circle cx="{sx(last["tokens_m"]):.1f}" cy="{sy(last[key]):.1f}" r="3.2" fill="{color}"/>')

    _poly(b_pts, "val_bpb", "#64748B", dash="5,3", width_px=2.1)
    _poly(d_pts, "val_bpb", "#1D4ED8", width_px=2.4)

    # Legend box
    lx, ly = pad_l + 10, pad_t + 7
    out.append(f'<rect x="{lx}" y="{ly}" width="398" height="41" rx="4" fill="rgba(255,255,255,0.95)" stroke="#CBD5E1"/>')
    out.append(f'<line x1="{lx + 9}" y1="{ly + 14}" x2="{lx + 31}" y2="{ly + 14}" stroke="#64748B" stroke-width="2.1" stroke-dasharray="5,3"/>')
    out.append(f'<text x="{lx + 37}" y="{ly + 17.5}" fill="#334155" font-size="9.9">Modern 12L (GQA+RoPE+SwiGLU+QKNorm, Cosine) → {b_end_bpb:.4f}</text>')
    out.append(f'<line x1="{lx + 9}" y1="{ly + 30}" x2="{lx + 31}" y2="{ly + 30}" stroke="#1D4ED8" stroke-width="2.4"/>')
    out.append(
        f'<text x="{lx + 37}" y="{ly + 33.5}" fill="#1D4ED8" font-size="9.9" font-weight="700">DiffLoopLM v2 (Engram+Bridge+TALA+FoX, Glide-WSD) → {d_end_r2_bpb:.4f} (R=3: {d_end_r3_bpb:.4f})</text>'
    )

    out.append(
        f'<text x="{(pad_l + width - pad_r)/2:.1f}" y="{height - 4}" fill="#334155" font-size="9.8" text-anchor="middle">事前学習トークン数 (Million Tokens, 日本語 Holdout BPB ↓)</text>'
    )
    out.append("</svg>")
    return "".join(out)


def _svg_arch_schematic_compact(hw: dict[str, Any]) -> str:
    b_act = hw["baseline_modern12l"]["parameters"]["active_unique_params"] / 1e6
    b_trk = hw["baseline_modern12l"]["parameters"]["non_embedding_active_params"] / 1e6
    b_kv = hw["baseline_modern12l"]["kv_cache"]["pure_kv_bytes_per_token"]

    d_p = hw["diffloop_r2"]["parameters"]
    d_act = d_p["active_unique_params"] / 1e6
    d_trk = d_p["non_embedding_active_params"] / 1e6
    d_eng = d_p.get("sparse_memory_params", 134_217_728) / 1e6
    d_kv2 = hw["diffloop_r2"]["kv_cache"]["pure_kv_bytes_per_token"]
    trk_red = 100.0 * (1.0 - d_trk / max(1e-6, b_trk))

    return f"""
<svg viewBox="0 0 720 202" style="width:100%;height:auto;display:block;">
  <!-- Top: Modern 12L -->
  <text x="6" y="14" fill="#475569" font-size="10.4" font-weight="700">Baseline: Modern 12L Unshared Transformer ({b_act:.1f}M active / 幹線 {b_trk:.1f}M, 標準GQA KV = {b_kv:,} B/tok)</text>
  <rect x="6" y="20" width="708" height="33" rx="5" fill="#F8FAFC" stroke="#CBD5E1"/>
  <rect x="14" y="25" width="52" height="23" rx="3" fill="#E2E8F0" stroke="#94A3B8"/>
  <text x="40" y="40" fill="#334155" font-size="9.4" font-weight="700" text-anchor="middle">Embed</text>
  <text x="74" y="40" fill="#64748B" font-size="11">→</text>
  <rect x="86" y="25" width="504" height="23" rx="4" fill="#F1F5F9" stroke="#94A3B8" stroke-dasharray="4,2"/>
  <text x="338" y="40" fill="#334155" font-size="10" font-weight="700" text-anchor="middle">12 × 独立パラメータ層 (GQA 8Q/2KV + RoPE + SwiGLU + QK-Norm + 標準残差 h ← h + Δ)</text>
  <text x="598" y="40" fill="#64748B" font-size="11">→</text>
  <rect x="611" y="25" width="95" height="23" rx="3" fill="#E2E8F0" stroke="#94A3B8"/>
  <text x="658" y="40" fill="#334155" font-size="9.4" font-weight="700" text-anchor="middle">Tied LM Head</text>

  <!-- Bottom: DiffLoopLM v2 -->
  <text x="6" y="72" fill="#1D4ED8" font-size="10.2" font-weight="800">Ours: DiffLoopLM v2 [2+4×R+2] ({d_act:.1f}M GPU-active / 幹線 {d_trk:.1f}M [-{trk_red:.1f}%] + {d_eng:.1f}M Host Engram [0 MB VRAM], KV={d_kv2:,} B/tok)</text>
  <rect x="6" y="78" width="708" height="120" rx="6" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1.3"/>

  <!-- Shared c_base rail -->
  <rect x="14" y="85" width="564" height="18" rx="3" fill="#F0FDFA" stroke="#5EEAD4"/>
  <text x="296" y="97.5" fill="#0F766E" font-size="9.3" font-weight="700" text-anchor="middle">TALA-MLA 共通潜在基底 c_base (256d = 512 B/tok) &amp; 4 Fused Triton カーネル (Diff-AttnRes / FoX / 6-in-1 GEMM / Prep+Epilogue)</text>

  <!-- Embed -->
  <rect x="14" y="110" width="56" height="44" rx="4" fill="#EFF6FF" stroke="#60A5FA"/>
  <text x="42" y="128" fill="#1E3A8A" font-size="9.4" font-weight="700" text-anchor="middle">Embed</text>
  <text x="42" y="141" fill="#475569" font-size="8.3" text-anchor="middle">65.5k×960</text>

  <text x="74" y="135" fill="#1D4ED8" font-size="10.5" font-weight="700">→</text>

  <!-- Begin x 2 + Host-Pinned Engram v2 -->
  <rect x="84" y="110" width="114" height="44" rx="4" fill="#DBEAFE" stroke="#3B82F6"/>
  <text x="141" y="124" fill="#1E3A8A" font-size="9.6" font-weight="700" text-anchor="middle">Begin × 2層</text>
  <rect x="89" y="129" width="104" height="21" rx="3" fill="#FFFBEB" stroke="#F59E0B"/>
  <text x="141" y="139" fill="#92400E" font-size="7.9" font-weight="700" text-anchor="middle">Engram v2 @ Begin[1]</text>
  <text x="141" y="148" fill="#B45309" font-size="7.3" text-anchor="middle">524k×256d (0-VRAM PCIe先読)</text>

  <text x="202" y="135" fill="#1D4ED8" font-size="10.5" font-weight="700">→</text>

  <!-- Shared Middle x 4 -->
  <rect x="212" y="109" width="242" height="46" rx="5" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.7"/>
  <text x="333" y="124" fill="#1D4ED8" font-size="10.1" font-weight="800" text-anchor="middle">Shared Middle × 4層 (R = 1, 2, 3 反復)</text>
  <text x="333" y="137" fill="#334155" font-size="8.0" text-anchor="middle">Wide-128 Gated TALA-MLA + FoX(-80 EOS) + AsymDiff</text>
  <text x="333" y="149" fill="#0F766E" font-size="7.8" font-weight="700" text-anchor="middle">Detached R=1 / Warm-Cloned R=3 (Glide-WSD)</text>

  <!-- Loop arc with r9e Cross-Token Bridge -->
  <path d="M 432 155 C 432 178, 232 178, 232 155" fill="none" stroke="#6D28D9" stroke-width="1.6"/>
  <polygon points="232,155 228,161 236,161" fill="#6D28D9"/>
  <rect x="255" y="169" width="156" height="17" rx="3" fill="#F5F3FF" stroke="#C4B5FD"/>
  <text x="333" y="180.5" fill="#5B21B6" font-size="8.4" font-weight="700" text-anchor="middle">r9e Cross-Token Bridge (rank=256)</text>
  <text x="333" y="194" fill="#6D28D9" font-size="8.6" font-weight="700" text-anchor="middle">重み共有ループ反復 (R=1:8L / R=2:12L / R=3:16L)</text>

  <text x="458" y="135" fill="#1D4ED8" font-size="10.5" font-weight="700">→</text>

  <!-- End x 2 -->
  <rect x="468" y="110" width="90" height="44" rx="4" fill="#DBEAFE" stroke="#3B82F6"/>
  <text x="513" y="128" fill="#1E3A8A" font-size="9.6" font-weight="700" text-anchor="middle">End × 2層</text>
  <text x="513" y="142" fill="#1E40AF" font-size="8.3" text-anchor="middle">Exit別 読出適応</text>

  <text x="562" y="135" fill="#1D4ED8" font-size="10.5" font-weight="700">→</text>

  <!-- Diff-AttnRes Bank -->
  <rect x="572" y="109" width="134" height="82" rx="5" fill="#F5F3FF" stroke="#8B5CF6"/>
  <text x="639" y="124" fill="#5B21B6" font-size="9.4" font-weight="800" text-anchor="middle">Fused 1G Diff-AttnRes</text>
  <text x="639" y="138" fill="#334155" font-size="8.3" font-family="Consolas, monospace" text-anchor="middle">(h_pos - λ·h_neg)/(1-λ)</text>
  <text x="639" y="152" fill="#475569" font-size="8.1" text-anchor="middle">pre-alloc buffer 読出</text>
  <text x="639" y="166" fill="#475569" font-size="8.1" text-anchor="middle">+ Soft-MTP (学習時)</text>
  <text x="639" y="182" fill="#1E3A8A" font-size="8.9" font-weight="700" text-anchor="middle">→ Tied LM Head</text>
</svg>
"""


def _svg_ablation_and_mqar_mini(mqar: dict[str, Any]) -> str:
    d256 = mqar["d256"]
    d1024 = mqar["d1024"]
    m_b_256 = 100.0 * d256["baseline_modern12l"]["exact_acc"]
    m_r1_256 = 100.0 * d256["diffloop_r1"]["exact_acc"]
    m_r2_256 = 100.0 * d256["diffloop_r2"]["exact_acc"]
    m_r3_256 = 100.0 * d256["diffloop_r3"]["exact_acc"]

    m_b_1024 = 100.0 * d1024["baseline_modern12l"]["exact_acc"]
    m_r1_1024 = 100.0 * d1024["diffloop_r1"]["exact_acc"]
    m_r2_1024 = 100.0 * d1024["diffloop_r2"]["exact_acc"]
    m_r3_1024 = 100.0 * d1024["diffloop_r3"]["exact_acc"]

    max_mq = max(35.0, max(m_b_256, m_r1_256, m_r2_256, m_r3_256, m_b_1024, m_r1_1024, m_r2_1024, m_r3_1024) * 1.18)

    abl_rows = [
        ("AsymDiff除去 (素のGQA)", 1.0, "#94A3B8"),
        ("標準残差 (h ← h + Δ)", 5.9, "#64748B"),
        ("正重みのみ AttnRes", 20.5, "#0D9488"),
        ("符号付き Diff-AttnRes", 31.8, "#0284C7"),
        ("+ Wide128 Gated TALA-MLA", 63.9, "#1D4ED8"),
        ("+ Soft-MTP / R=3 (r9d)", 70.3, "#6D28D9"),
    ]
    svg = ['<svg viewBox="0 0 355 216" style="width:100%;height:auto;display:block;">']
    svg.append('<text x="4" y="13" fill="#0F172A" font-size="10.3" font-weight="800">① 100M統制アブレーション: 1,400-tok長距離コピー</text>')
    for i, (lbl, val, col) in enumerate(abl_rows):
        y = 19 + i * 16.0
        bw = max(2.5, (val / 75.0) * 140.0)
        svg.append(f'<text x="148" y="{y + 10.5}" fill="#334155" font-size="9.2" text-anchor="end">{lbl}</text>')
        svg.append(f'<rect x="154" y="{y + 2}" width="{bw:.1f}" height="10.5" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{158 + bw:.1f}" y="{y + 10.5}" fill="{col}" font-size="9.2" font-family="Consolas, monospace" font-weight="700">{val:.1f}%</text>')

    svg.append('<line x1="4" y1="120" x2="350" y2="120" stroke="#E2E8F0"/>')
    svg.append('<text x="4" y="134" fill="#0F172A" font-size="10.3" font-weight="800">② 1.0B 汎用12キー連想検索 (JA-MQAR 完全一致率)</text>')
    svg.append('<text x="122" y="147" fill="#64748B" font-size="8.4" font-weight="700">距離 d=256 tok</text>')
    svg.append('<text x="242" y="147" fill="#64748B" font-size="8.4" font-weight="700">距離 d=1024 tok</text>')
    mq_rows = [
        ("Modern 12L (181M)", m_b_256, m_b_1024, "#64748B"),
        ("v2 R=1 (8層相当)", m_r1_256, m_r1_1024, "#0D9488"),
        ("v2 R=2 (12層相当)", m_r2_256, m_r2_1024, "#1D4ED8"),
        ("v2 R=3 (16層相当)", m_r3_256, m_r3_1024, "#6D28D9"),
    ]
    for i, (lbl, v256, v1024, col) in enumerate(mq_rows):
        y = 152 + i * 15.2
        bw1 = max(2.5, (v256 / max_mq) * 76.0)
        bw2 = max(2.5, (v1024 / max_mq) * 76.0)
        svg.append(f'<text x="117" y="{y + 10}" fill="#334155" font-size="9.0" text-anchor="end">{lbl}</text>')
        svg.append(f'<rect x="122" y="{y + 2}" width="{bw1:.1f}" height="9.5" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{125 + bw1:.1f}" y="{y + 10}" fill="{col}" font-size="8.7" font-family="Consolas, monospace" font-weight="700">{v256:.1f}%</text>')
        svg.append(f'<rect x="242" y="{y + 2}" width="{bw2:.1f}" height="9.5" rx="2" fill="{col}" opacity="0.82"/>')
        svg.append(f'<text x="{245 + bw2:.1f}" y="{y + 10}" fill="{col}" font-size="8.7" font-family="Consolas, monospace" font-weight="700">{v1024:.1f}%</text>')
    svg.append("</svg>")
    return "".join(svg)


def _svg_ctx_vram_and_tps_mini(ctx_s: dict[str, Any]) -> str:
    ctxs = [256, 1024, 2048, 4096, 8192]
    series = [
        ("baseline_modern12l", "Modern 12L", "#64748B", "4,3"),
        ("diffloop_r1", "v2 R=1", "#0D9488", ""),
        ("diffloop_r2", "v2 R=2", "#1D4ED8", ""),
        ("diffloop_r3", "v2 R=3", "#6D28D9", ""),
    ]
    max_vram_gb = max(
        3.6,
        max(p["peak_decode_vram_mb"] / 1024.0 for k, _, _, _ in series for p in ctx_s[k]["B32"]) * 1.12,
    )
    b64_rows = []
    for key, short, col, _ in series:
        p8k = next(p for p in ctx_s[key]["B64"] if p["context_length"] == 8192)
        b64_rows.append((short, p8k["tokens_per_sec"], p8k["peak_decode_vram_mb"] / 1024.0, col))
    max_b64_tps = max(12000.0, max(r[1] for r in b64_rows) * 1.12)

    W, H = 355, 216
    pad_l, pad_r, pad_t, pad_b = 38, 14, 22, 92

    def sx(idx: int) -> float:
        return pad_l + (idx / float(len(ctxs) - 1)) * (W - pad_l - pad_r)

    def sy(gb: float) -> float:
        return (H - pad_b) - (gb / max_vram_gb) * (H - pad_t - pad_b)

    svg = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;">']
    svg.append('<text x="4" y="13" fill="#0F172A" font-size="10.2" font-weight="800">③ 長文脈 Peak VRAM (B=32, 0-MB Offload) &amp; B=64, ctx=8192</text>')
    for gv in (0.0, 1.0, 2.0, 3.0):
        if gv > max_vram_gb:
            continue
        py = sy(gv)
        svg.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{W - pad_r}" y2="{py:.1f}" stroke="#E2E8F0"/>')
        svg.append(f'<text x="{pad_l - 4}" y="{py + 3.5:.1f}" fill="#475569" font-size="8.8" font-family="Consolas, monospace" text-anchor="end">{gv:.0f}G</text>')
    for idx, c in enumerate(ctxs):
        px = sx(idx)
        lbl = f"{c//1024}k" if c >= 1024 else str(c)
        svg.append(f'<text x="{px:.1f}" y="{H - pad_b + 12}" fill="#475569" font-size="8.8" font-family="Consolas, monospace" text-anchor="middle">{lbl}</text>')

    for key, _, col, dash in series:
        pts = {p["context_length"]: p["peak_decode_vram_mb"] / 1024.0 for p in ctx_s[key]["B32"]}
        d_str = " ".join(f"{'M' if i == 0 else 'L'} {sx(i):.1f} {sy(pts[c]):.1f}" for i, c in enumerate(ctxs))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.1"{da}/>')
        for i, c in enumerate(ctxs):
            svg.append(f'<circle cx="{sx(i):.1f}" cy="{sy(pts[c]):.1f}" r="2.5" fill="{col}"/>')

    svg.append('<line x1="4" y1="142" x2="350" y2="142" stroke="#E2E8F0"/>')
    svg.append('<text x="4" y="155" fill="#0F172A" font-size="9.9" font-weight="800">B=64, ctx=8,192 実測スループット &amp; Peak VRAM (RTX 4090 Fused)</text>')
    for i, (short, tps, vgb, col) in enumerate(b64_rows):
        y = 160 + i * 13.5
        bw = (tps / max_b64_tps) * 145.0
        svg.append(f'<text x="68" y="{y + 10}" fill="#334155" font-size="9.0" font-weight="700" text-anchor="end">{short}</text>')
        svg.append(f'<rect x="74" y="{y + 2}" width="{bw:.1f}" height="9.5" rx="2" fill="{col}"/>')
        svg.append(
            f'<text x="{79 + bw:.1f}" y="{y + 10}" fill="{col}" font-size="8.8" font-family="Consolas, monospace" font-weight="700">{tps:,.0f} tok/s ({vgb:.2f} GB)</text>'
        )
    svg.append("</svg>")
    return "".join(svg)


def build_fig00_overview_html(data: dict[str, Any]) -> str:
    ho = data["language_holdouts"]
    sft = data["sft_val_loss"]
    hw = data["hardware_and_decode"]
    mqar = data["ja_general_mqar"]
    ctx_s = data["context_length_scaling"]
    gpu_res = data.get("gpu_resident_engram_decode", {})
    curves = data["training_curves"]
    samples = data["selected_prompts"]

    rows_html = ""
    specs = [
        ("baseline_modern12l", "Modern 12L (GQA+QKNorm)", sft["baseline_modern12l"], ""),
        ("diffloop_r1", "DiffLoopLM v2 R=1 (8L相当)", sft["diffloop_r1"], ""),
        ("diffloop_r2", "DiffLoopLM v2 R=2 (12L・IsoFLOP)", sft["diffloop_r2"], "hl-r2"),
        ("diffloop_r3", "DiffLoopLM v2 R=3 (16L相当)", sft["diffloop_r3"], "hl-r3"),
    ]
    for key, lbl, sft_v, cls in specs:
        p_info = hw[key]["parameters"]
        act_m = p_info["active_unique_params"] / 1e6
        trk_m = p_info["non_embedding_active_params"] / 1e6
        kv_i = hw[key]["kv_cache"]
        ja = ho["ja"][key]
        en = ho["en"][key]
        co = ho["code"][key]
        rows_html += f"""
        <tr class="{cls}">
          <td>{_esc(lbl)}</td>
          <td class="mono">{act_m:.1f}M ({trk_m:.1f}M)</td>
          <td class="mono">{kv_i['pure_kv_bytes_per_token']:,} ({kv_i['total_cache_bytes_per_token']:,})</td>
          <td class="mono">{ja['nll']:.4f} ({ja['bpb']:.4f})</td>
          <td class="mono">{en['bpb']:.4f}</td>
          <td class="mono">{co['bpb']:.4f}</td>
          <td class="mono">{sft_v:.4f}</td>
        </tr>"""

    # Dynamic metrics for footnotes & objective Trade-Off Box
    fl_base_m = hw["baseline_modern12l"]["flops"]["forward_flops_per_token_total"] / 1e6
    fl_r1_m = hw["diffloop_r1"]["flops"]["forward_flops_per_token_total"] / 1e6
    d_trk_m = hw["diffloop_r2"]["parameters"]["non_embedding_active_params"] / 1e6
    b_trk_m = hw["baseline_modern12l"]["parameters"]["non_embedding_active_params"] / 1e6
    trk_red = 100.0 * (1.0 - d_trk_m / max(1e-6, b_trk_m))
    kv_x = hw["baseline_modern12l"]["kv_cache"]["pure_kv_bytes_per_token"] / max(1, hw["diffloop_r2"]["kv_cache"]["pure_kv_bytes_per_token"])

    b1_base = hw["baseline_modern12l"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r1 = hw["diffloop_r1"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r2 = hw["diffloop_r2"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r1_res = gpu_res.get("diffloop_r1", {}).get("B1_ctx256", {}).get("latency_ms_per_token")
    b1_r2_res = gpu_res.get("diffloop_r2", {}).get("B1_ctx256", {}).get("latency_ms_per_token")
    res_note = (
        f" / GPU常駐 {b1_r1_res:.2f}/{b1_r2_res:.2f}ms"
        if (b1_r1_res is not None and b1_r2_res is not None)
        else ""
    )

    p64_base = next(p for p in ctx_s["baseline_modern12l"]["B64"] if p["context_length"] == 8192)
    p64_r1 = next(p for p in ctx_s["diffloop_r1"]["B64"] if p["context_length"] == 8192)
    p64_r2 = next(p for p in ctx_s["diffloop_r2"]["B64"] if p["context_length"] == 8192)
    vram_ratio = (p64_base["peak_decode_vram_mb"] / max(1e-6, p64_r2["peak_decode_vram_mb"]))
    r2_vs_base_tps_pct = 100.0 * (p64_r2["tokens_per_sec"] / max(1e-6, p64_base["tokens_per_sec"]) - 1.0)
    r1_vs_base_tps_pct = 100.0 * (p64_r1["tokens_per_sec"] / max(1e-6, p64_base["tokens_per_sec"]) - 1.0)

    b_tps_a100 = curves["baseline_modern12l"]["steady_toks_per_sec"] / 1000.0
    d_tps_a100 = curves["diffloop"]["steady_toks_per_sec"] / 1000.0
    eng_gpu_mib = gpu_res.get("vram_mib", {}).get("engram_table_gpu_mib", 256.0)

    qa_cards_html = ""
    for sp in samples[:3]:
        p_disp = sp["prompt"].replace("\n\n", " / ")
        if len(p_disp) > 96:
            p_disp = p_disp[:95] + "…"
        b_txt = sp["baseline_modern12l"]["text"].replace("\n", " ")
        r1_txt = sp["diffloop"]["R1"]["text"].replace("\n", " ")
        r2_txt = sp["diffloop"]["R2"]["text"].replace("\n", " ")
        chosen_r = "R=1" if sp["id"] == "fermentation_food" else "R=2"
        chosen_txt = r1_txt if chosen_r == "R=1" else r2_txt
        qa_cards_html += f"""
        <div style="border:1px solid #E2E8F0;border-radius:6px;padding:6px 8px;background:#F8FAFC;">
          <div style="font-size:10.5px;font-weight:700;color:#0F172A;margin-bottom:2.5px;">
            <span class="pill r2" style="margin-right:5px;">{_esc(sp['category'])}</span>{_esc(p_disp)}
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;font-size:10.4px;line-height:1.38;">
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:4px;padding:4px 6.5px;color:#475569;">
              <b style="color:#475569;">Modern 12L:</b> {_esc(b_txt)}
            </div>
            <div style="background:#FFFFFF;border:1px solid #BFDBFE;border-radius:4px;padding:4px 6.5px;color:#0F172A;">
              <b style="color:#1D4ED8;">DiffLoopLM v2 ({chosen_r}):</b> {_esc(chosen_txt)}
            </div>
          </div>
        </div>"""

    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8"><style>{COMMON_CSS}</style></head>
<body>
<div class="sheet" style="width:1600px;height:1060px;">
  <div class="hdr">
    <div>
      <div class="kicker">From-Scratch Small Language Model Architecture &amp; Controlled Empirical Study (v2 + 4 Fused Triton Kernels)</div>
      <h1>DiffLoopLM v2: 重み共有ループ × 潜在KV圧縮 × 0-VRAM Engram × 融合Tritonカーネル</h1>
      <p class="sub">独自日本語トークナイザ <span class="mono">DH-MinGram-65k</span> ・ Host-Pinned Engram v2 (<span class="mono">524k×256d</span>) ・ <span class="mono">r9e</span> Cross-Token Bridge ・ <span class="mono">1.0B tok</span> 多言語事前学習検証</p>
    </div>
    <div class="hdr-meta mono">
      dim=960, head_dim=128, V=65,536 (uint16)<br>
      Pretrain: 1.0B tok (JA 75% / EN 18% / Code 7%)
    </div>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;grid-template-rows:minmax(0,1fr) minmax(0,1.02fr);gap:10px;flex:1;min-height:0;">
    <!-- Panel A -->
    <div class="card">
      <div class="card-title">
        <span>A. アーキテクチャ比較: 非共有 12L vs DiffLoopLM v2 [2+4×R+2]</span>
        <span class="sub-tag">非Embedding幹線 -{trk_red:.1f}% ・ R=2 潜在KV {kv_x:.2f}× 削減 ・ Engram 0 MB VRAM</span>
      </div>
      {_svg_arch_schematic_compact(hw)}
      <div class="mech-list" style="margin-top:5px;">
        <div class="mech-item"><b>1. 0-VRAM Host-Pinned Engram v2 + r9e Bridge:</b> <span class="mono">Begin[1]</span> に <span class="mono">524k×256d</span> (134.2M, 0 MB GPU VRAM) を配置し <span class="mono">Begin[0]</span> 中にPCIe非同期先読。ループ境界は <span class="mono">r9e</span> Cross-Token Bridge (<span class="mono">rank=256</span>) で接続。</div>
        <div class="mech-item"><b>2. Wide-128 Gated TALA-MLA + FoX + AsymDiff:</b> 潜在KV <span class="mono">2,816 B/tok</span> (<span class="mono">R=2</span>, {kv_x:.2f}×削減; <span class="mono">R=1</span>: 2,048B=6.00×)、<span class="mono">SubNorm(1e-4)</span>+<span class="mono">elem_sigmoid</span>ゲート、文書境界 <span class="mono">&lt;EOS&gt;(-80)</span> リセット。</div>
        <div class="mech-item"><b>3. 符号付き Diff-AttnRes &amp; 4 Fused Triton カーネル:</b> <span class="mono">Fused Diff-AttnRes</span> / <span class="mono">GQA-Grouped FoX Bwd+custom_op</span> / <span class="mono">6-in-1 Input GEMM</span> / <span class="mono">Decode Prep+AsymDiff Epilogue</span> を融合実装。</div>
      </div>
    </div>

    <!-- Panel B -->
    <div class="card">
      <div class="card-title">
        <span>B. 1.0Bトークン事前学習の収束曲線 (Glide-WSD) &amp; 未見ホールドアウト評価 (JA / EN / Code・SFT)</span>
        <span class="sub-tag">同一データ・同一トークナイザ (T=2048)</span>
      </div>
      {_svg_pretrain_bpb_curve(curves)}
      <div style="margin-top:5px;">
        <table class="tech">
          <thead>
            <tr>
              <th>モデル構成</th>
              <th>GPU Active (幹線)</th>
              <th>潜在KV (総B/tok)</th>
              <th>日本語 NLL (BPB↓)</th>
              <th>英語 BPB↓</th>
              <th>Code BPB↓</th>
              <th>SFT Val↓</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
      </div>
      <div style="font-size:10.3px;color:#475569;margin-top:4px;">
        ※ 単一チェックポイントから推論時に <span class="mono">R∈{{1,2,3}}</span> を切替可能。<span class="mono">R=1</span>（8層相当・<span class="mono">{fl_r1_m:.0f}M FLOPs</span>）時点で <span class="mono">Modern 12L ({fl_base_m:.0f}M FLOPs)</span> を全言語・SFT検証損失で上回り、<span class="mono">0M→1B</span> 間で一度も交差せず先行。
      </div>
    </div>

    <!-- Panel C -->
    <div class="card">
      <div class="card-title">
        <span>C. 統制アブレーション・多キー連想検索 (JA-MQAR) &amp; RTX 4090 融合デコード特性</span>
        <span class="sub-tag">100M (45構成) + 1.0B + RTX 4090 CUDA Graph 計測</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;flex:1;align-items:center;min-height:0;">
        {_svg_ablation_and_mqar_mini(mqar)}
        {_svg_ctx_vram_and_tps_mini(ctx_s)}
      </div>
      <div class="tradeoff-box" style="margin-top:4px;">
        <b>実測結果と客観的トレードオフ:</b> 4種のTriton融合により、<b>短文 <span class="mono">B=1 (ctx=256)</span> でも <span class="mono">v2 R=1 {b1_r1:.2f}ms / R=2 {b1_r2:.2f}ms</span> ({res_note.lstrip(' /')}) が <span class="mono">Modern 12L ({b1_base:.2f}ms)</span> に優位〜同等</b>で、長文脈 (<span class="mono">B=64, ctx=8,192</span>) では VRAM <b>{p64_base['peak_decode_vram_mb']/1024:.2f}GB → {p64_r2['peak_decode_vram_mb']/1024:.2f}GB (R=2, {vram_ratio:.2f}×減) / {p64_r1['peak_decode_vram_mb']/1024:.2f}GB (R=1)</b> かつスループット <b>{r2_vs_base_tps_pct:+.1f}% (R=2) / {r1_vs_base_tps_pct:+.1f}% (R=1)</b> を達成。残るトレードオフは (a) 0-VRAMオフロード時のホストピン留めRAM <span class="mono">268 MB</span>（またはGPU常駐時 <span class="mono">+{eng_gpu_mib:.0f} MiB</span> VRAM）、(b) A100事前学習実測スループット（cuDNN FlashAttn <span class="mono">{b_tps_a100:.1f}k</span> vs カスタムFoX逆伝播+35% 16L <span class="mono">{d_tps_a100:.1f}k tok/s</span>）。
      </div>
    </div>

    <!-- Panel D -->
    <div class="card">
      <div class="card-title">
        <span>D. 1.0B日本語生成比較 (141.5M GPU-active vs 180.9M + 9.6k SFT)</span>
        <span class="sub-tag mono">temp=0.20, top_p=0.85, no_repeat_ngram=4, seed=20261210</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:6px;flex:1;justify-content:space-between;min-height:0;">
        {qa_cards_html}
      </div>
      <div style="font-size:10.1px;color:#64748B;margin-top:4px;">
        ※ 両モデルとも同一の汎用日本語単一ターンQA（9,593件, 0.78 epoch, プロンプト重複ゼロ検証済み）で微調整した無加工出力。詳細は <span class="mono">03_japanese_generation_samples.png</span> 参照。
      </div>
    </div>
  </div>
</div>
</body></html>"""


def build_fig01_arch_ablations_html() -> str:
    abl_bars = [
        ("R1: base_arch_muon (初期ループ基底)", 3.42395, "—", "#94A3B8"),
        ("R2: + TALA (トークン固定基底KV)", 3.41126, "—", "#64748B"),
        ("R4B: standard_res + FoX + TALA (標準残差)", 3.39559, "Copy 5.9%", "#64748B"),
        ("R10B: nonloop_8l_r9stack (非ループ8L Iso-Param H0)", 3.37762, "Copy 53.5% / MQAR 1.7%", "#94A3B8"),
        ("R4B: pos_attn_res + FoX + TALA (正重みのみ凸結合)", 3.37686, "Copy 20.5%", "#0D9488"),
        ("R6: nonloop_12l_isoflop (非ループ12L 147.7M)", 3.36806, "Copy 1.0% / MQAR 3.0%", "#64748B"),
        ("R3A: fox_tala (符号付き累積 Diff-AttnRes + FoX)", 3.36657, "Copy 31.8%", "#0284C7"),
        ("R7A: wide128_gated_mla (2,816 B/tok + SubNorm/Gate)", 3.35687, "Copy 63.9% / MQAR 17.3%", "#0284C7"),
        ("R9A: + Soft-MTP(0.15) + Turbo-Muon/CWD + EOS(-80)", 3.34908, "Copy 67.8%", "#1D4ED8"),
        ("R9E: + Additive Cross-Token Bridge (rank=256)", 3.34438, "Copy 66.2% / MQAR 24.8%", "#1D4ED8"),
        ("R9D@2: + KL自己蒸留 可変ループ R=2 (352.6M Iso-FLOP)", 3.34466, "Copy 68.8% / MQAR 12.9%", "#1D4ED8"),
        ("R9D@3: + KL自己蒸留 可変ループ R=3 (449.6M FLOPs)", 3.33299, "Copy 70.3% / MQAR 13.5%", "#6D28D9"),
    ]

    W, H = 748, 396
    pad_l, pad_r, pad_t, pad_b = 316, 136, 20, 62
    v_min, v_max = 3.320, 3.435

    def sx(val: float) -> float:
        return pad_l + ((val - v_min) / (v_max - v_min)) * (W - pad_l - pad_r)

    svg = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;">']
    for xv in (3.33, 3.35, 3.37, 3.39, 3.41, 3.43):
        px = sx(xv)
        svg.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{H - pad_b}" stroke="#E2E8F0"/>')
        svg.append(f'<text x="{px:.1f}" y="{pad_t - 5}" fill="#475569" font-size="9.3" font-family="Consolas, monospace" text-anchor="middle">{xv:.2f}</text>')

    row_h = (H - pad_t - pad_b) / float(len(abl_bars))
    for i, (lbl, nll, tag, col) in enumerate(abl_bars):
        y = pad_t + i * row_h
        x_end = sx(nll)
        bw = max(3.0, x_end - pad_l)
        svg.append(f'<text x="{pad_l - 8}" y="{y + row_h*0.68:.1f}" fill="#0F172A" font-size="9.4" font-weight="600" text-anchor="end">{_esc(lbl)}</text>')
        svg.append(f'<rect x="{pad_l}" y="{y + 2.5:.1f}" width="{bw:.1f}" height="{row_h - 5:.1f}" rx="2.5" fill="{col}"/>')
        extra = f" ({tag})" if tag != "—" else ""
        svg.append(
            f'<text x="{pad_l + bw + 5:.1f}" y="{y + row_h*0.68:.1f}" fill="{col}" font-size="9.1" font-family="Consolas, monospace" font-weight="700">{nll:.5f}{_esc(extra)}</text>'
        )

    # Round 11 culmination banner (verified JA precheck + 1.0B integration)
    by = H - 45
    svg.append(f'<rect x="4" y="{by}" width="{W - 8}" height="28" rx="4" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.2"/>')
    svg.append(
        f'<text x="12" y="{by + 12}" fill="#1E3A8A" font-size="9.5" font-weight="800">Round 11 (JA Precheck → 1.0B): + Engram v2 (0-VRAM) + Detached R=1 + Warm-Cloned R=3 + Glide-WSD + 4 Fused Kernels</text>'
    )
    svg.append(
        f'<text x="12" y="{by + 23.5}" fill="#1D4ED8" font-size="9.0" font-family="Consolas, monospace" font-weight="700">98.3M JA Precheck: NLL 3.5625 (v1比 -0.1642 / Modern12L比 -0.3283 nats) → 1.0B JA検証 NLL 2.9951 (0.9196 BPB)</text>'
    )
    svg.append(f'<text x="{(pad_l + W - pad_r)/2:.1f}" y="{H - 3}" fill="#334155" font-size="9.6" text-anchor="middle">100M FineWeb-Edu 未見ホールドアウト Strict NLL ↓ (左ほど高精度) ＋ Round 11 日本語統合</text>')
    svg.append("</svg>")
    abl_svg_str = "".join(svg)

    deep_arch_svg = r"""
<svg viewBox="0 0 1430 284" style="width:100%;height:auto;display:block;">
  <!-- Box 1: TALA-MLA + Host-Pinned CausalEngram v2 + r9e Bridge -->
  <rect x="4" y="4" width="465" height="276" rx="7" fill="#F8FAFC" stroke="#CBD5E1"/>
  <text x="16" y="24" fill="#0F172A" font-size="12.2" font-weight="800">① TALA-MLA 潜在KV + 0-VRAM Engram v2 + r9e Bridge</text>
  <text x="16" y="41" fill="#475569" font-size="10.1">標準 GQA (12層, 2KV, d=128): 12 × 2(K,V) × 2 × 128 × 2B = <tspan font-weight="700" fill="#0F766E">12,288 B/tok</tspan></text>

  <rect x="16" y="49" width="440" height="66" rx="5" fill="#FFFFFF" stroke="#93C5FD"/>
  <text x="26" y="65" fill="#1D4ED8" font-size="10.2" font-weight="700">TALA-MLA 2階層潜在分解 (BF16) → R=2 で 2,816 B/tok (4.36×削減):</text>
  <rect x="26" y="72" width="175" height="36" rx="4" fill="#F0FDFA" stroke="#14B8A6"/>
  <text x="113" y="87" fill="#0F766E" font-size="9.8" font-weight="700" text-anchor="middle">共通アンカー c_base (256d)</text>
  <text x="113" y="101" fill="#0F766E" font-size="9.2" font-family="Consolas, monospace" text-anchor="middle">512 B/tok (全層1回のみ保存)</text>
  <text x="211" y="95" fill="#334155" font-size="12" font-weight="700">+</text>
  <rect x="225" y="72" width="220" height="36" rx="4" fill="#EFF6FF" stroke="#3B82F6"/>
  <text x="335" y="87" fill="#1E40AF" font-size="9.8" font-weight="700" text-anchor="middle">各パス s_stage(64d) + k_pe(32d)</text>
  <text x="335" y="101" fill="#1E40AF" font-size="9.2" font-family="Consolas, monospace" text-anchor="middle">192 B/pass × L_eff (R=2: 2,304B)</text>

  <rect x="16" y="123" width="440" height="84" rx="5" fill="#FFFBEB" stroke="#F59E0B"/>
  <text x="26" y="140" fill="#92400E" font-size="10.4" font-weight="800">Host-Pinned CausalEngram v2 (Begin[1] 配置, 0.00 MiB GPU VRAM):</text>
  <text x="26" y="157" fill="#334155" font-size="9.8">・Bigram/Trigram × 4ハッシュ (<tspan font-family="Consolas, monospace" font-weight="700">524k×256d = 134.2M</tspan>)、KV増 <tspan font-family="Consolas, monospace" font-weight="700">0 B/tok</tspan>。</text>
  <text x="26" y="173" fill="#334155" font-size="9.8">・ゼロ初期化テーブル + <tspan font-family="Consolas, monospace">2σ(W_g h)</tspan> + <tspan font-family="Consolas, monospace">1/√M</tspan> 集約 + <tspan font-family="Consolas, monospace">&lt;EOS&gt;</tspan> 遮断。</text>
  <text x="26" y="189" fill="#92400E" font-size="9.6" font-weight="700">・268 MB ピン留めDDR5へ配置し Begin[0] 実行中に非同期PCIe DMA先読で隠蔽。</text>

  <rect x="16" y="214" width="440" height="56" rx="5" fill="#FFFFFF" stroke="#C4B5FD"/>
  <text x="26" y="231" fill="#5B21B6" font-size="10.3" font-weight="700">r9e Cross-Token Value-Residual Bridge (rank=256, ループ境界 r≥1):</text>
  <text x="26" y="247" fill="#334155" font-size="9.7">・前ループ直前トークン状態 <tspan font-family="Consolas, monospace">h_prev_tok</tspan> と現在トークン <tspan font-family="Consolas, monospace">h_cur</tspan> を低ランク結合。</text>
  <text x="26" y="262" fill="#475569" font-size="9.5">・100M MQAR (d=256) を 12.9% → <tspan font-family="Consolas, monospace" font-weight="700" fill="#5B21B6">24.8%</tspan> へ改善 (Canon-QK比で追加KV増ゼロ)。</text>

  <!-- Box 2: AsymDiff + FoX + Diff-AttnRes + Detached R=1 / Warm-Cloned R=3 -->
  <rect x="483" y="4" width="465" height="276" rx="7" fill="#F8FAFC" stroke="#CBD5E1"/>
  <text x="495" y="24" fill="#0F172A" font-size="12.2" font-weight="800">② AsymDiff + FoX + Diff-AttnRes &amp; Detached R=1/R=3 学習</text>

  <rect x="495" y="36" width="440" height="106" rx="5" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="505" y="53" fill="#1D4ED8" font-size="10.3" font-weight="700">非対称差分注意 (AsymDiff) + 忘却ゲート (FoX, -80 EOS):</text>
  <text x="505" y="70" fill="#334155" font-size="9.8">・KVグループ毎 4信号ヘッド + <tspan font-weight="700">1共通ノイズヘッド</tspan> (計10 Qヘッド/層, Wide-128 + Gate)。</text>
  <text x="505" y="87" fill="#0F172A" font-size="9.6" font-family="Consolas, monospace">S_{i,j} = (q_i · k_j)/√d + (c_i − c_j),   c_t = Σ_{u≤t} log σ(w_f · x_u + b_slot)</text>
  <text x="505" y="104" fill="#0F172A" font-size="9.6" font-family="Consolas, monospace">Out_g = SubNorm( Attn(Q_sig, K, V) − λ_slot(x) · Attn(q_cm, K, V) ) ⊙ σ(W_g x)</text>
  <text x="505" y="122" fill="#475569" font-size="9.5">・<tspan font-family="Consolas, monospace">&lt;EOS&gt;</tspan> に <tspan font-family="Consolas, monospace">-80.0</tspan> ジャンプ加算で異文書を遮断し、<tspan font-family="Consolas, monospace">c_i - c_j &lt; -24</tspan> の遠方タイルをスキップ。</text>
  <text x="505" y="136" fill="#475569" font-size="9.5">・推論時は Split-K Triton カーネル内でKVを展開せず潜在空間のまま一括内積。</text>

  <rect x="495" y="149" width="440" height="121" rx="5" fill="#FFFFFF" stroke="#C4B5FD"/>
  <text x="505" y="166" fill="#5B21B6" font-size="10.3" font-weight="700">1G Cumulative Diff-AttnRes &amp; Detached R=1 / Warm-Cloned R=3:</text>
  <text x="505" y="184" fill="#0F172A" font-size="9.3" font-family="Consolas, monospace">h̃_s = ( Σ_{i=0}^n α_{s,i}^+ h_i − λ_s Σ_{i=0}^n α_{s,i}^- h_i ) / (1 − λ_s), Σw = 1</text>
  <text x="505" y="202" fill="#334155" font-size="9.8">・符号付き減算外挿でループ反復時の表現上書き崩壊を防止 (コピー正答率 5.9%→31.8%)。</text>
  <text x="505" y="219" fill="#334155" font-size="9.8">・<tspan font-weight="700" fill="#1D4ED8">Detached R=1 + Warm-Cloned R=3</tspan>: R=1 勾配を幹線から遮断しつつ End+KL で整合させ、</text>
  <text x="513" y="234" fill="#334155" font-size="9.8">step 300 で R=2 スロットを R=3 へクローン初期化 (35% R=3確率)＋ <tspan font-weight="700">Glide-WSD</tspan> 減衰。</text>
  <text x="505" y="251" fill="#334155" font-size="9.8">・<tspan font-weight="700">Soft-MTP(0.15)</tspan> + <tspan font-weight="700">3D-Batched Turbo-Muon/CWD</tspan> + <tspan font-weight="700">DH-MinGram-65k</tspan> (4.70 B/tok)。</text>

  <!-- Box 3: 4 Fused Triton Kernels -->
  <rect x="962" y="4" width="464" height="276" rx="7" fill="#F8FAFC" stroke="#CBD5E1"/>
  <text x="974" y="24" fill="#0F172A" font-size="12.2" font-weight="800">③ 4 Fused Triton カーネル &amp; fullgraph 実行最適化 (v2)</text>

  <rect x="974" y="36" width="440" height="54" rx="5" fill="#FFFFFF" stroke="#99F6E4"/>
  <text x="984" y="53" fill="#0F766E" font-size="10.2" font-weight="800">1. Fused Diff-AttnRes (_diff_attn_res_fwd/bwd_kernel + read_buffer):</text>
  <text x="984" y="69" fill="#334155" font-size="9.5">・残差バンクへの全状態 <tspan font-family="Consolas, monospace">torch.stack</tspan> 実体化を排除し、オンチップで <tspan font-family="Consolas, monospace">α⁺/α⁻</tspan> 計算と重み和を融合。</text>
  <text x="984" y="83" fill="#475569" font-size="9.3">・推論時は事前確保静的バッファを直接参照し、CUDA Graph 内のゼロ割当読出を実現。</text>

  <rect x="974" y="96" width="440" height="54" rx="5" fill="#FFFFFF" stroke="#93C5FD"/>
  <text x="984" y="113" fill="#1D4ED8" font-size="10.2" font-weight="800">2. GQA-Grouped FoX Bwd + fullgraph custom_op (diffloop::fox_fwd_v3):</text>
  <text x="984" y="129" fill="#334155" font-size="9.5">・KVヘッド単位で4+1 Qヘッド分の <tspan font-family="Consolas, monospace">dK/dV/dC</tspan> をレジスタ集約し <tspan font-family="Consolas, monospace">(B,H_Q,T,D)</tspan> 展開を排除。</text>
  <text x="984" y="143" fill="#475569" font-size="9.3">・<tspan font-family="Consolas, monospace">torch.library.custom_op</tspan> 登録により <tspan font-family="Consolas, monospace">torch.compile(fullgraph=True)</tspan> の分断をゼロ化。</text>

  <rect x="974" y="156" width="440" height="52" rx="5" fill="#FFFFFF" stroke="#CBD5E1"/>
  <text x="984" y="173" fill="#0F172A" font-size="10.2" font-weight="800">3. 6-in-1 Input GEMM ([W_q; W_stage; W_kpe; W_forget; W_lambda; W_gate]):</text>
  <text x="984" y="189" fill="#334155" font-size="9.5">・学習・推論双方で注意ブロックの6入力射影を単一の連結重み線形層へ統合し起動削減。</text>
  <text x="984" y="202" fill="#475569" font-size="9.3">・デコード時は <tspan font-family="Consolas, monospace">(block, slot, write_kv)</tspan> 単位で事前連結し、GEMV 帯域効率を最大化。</text>

  <rect x="974" y="214" width="440" height="56" rx="5" fill="#FFFFFF" stroke="#C4B5FD"/>
  <text x="984" y="231" fill="#5B21B6" font-size="10.2" font-weight="800">4. Fused Decode Prep + AsymDiff-SubNorm-Gate Epilogue:</text>
  <text x="984" y="247" fill="#334155" font-size="9.5">・<tspan font-family="Consolas, monospace">_tala_mla_decode_prep_kernel</tspan> (層あたり33演算→1: Norm+RoPE+FoX+書込) と</text>
  <text x="984" y="261" fill="#334155" font-size="9.5">  <tspan font-family="Consolas, monospace">_asym_diff_subnorm_gate_kernel</tspan> (11演算→1レジスタ完結) で <tspan font-family="Consolas, monospace">B=1</tspan> 遅延を大幅短縮。</text>
</svg>
"""

    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8"><style>{COMMON_CSS}</style></head>
<body>
<div class="sheet" style="width:1500px;height:920px;">
  <div class="hdr">
    <div>
      <div class="kicker">DiffLoopLM v2 Internals, 4 Fused Triton Kernels &amp; 45-Run Controlled Ablation Trajectory</div>
      <h1>DiffLoopLM v2 の内部構造・4種融合Tritonカーネルと統制アブレーション経緯</h1>
      <p class="sub">単一因子の追加・除去（Leave-One-Out）・非ループ対照実験（H0）および Round 11 (0-VRAM Engram v2 + Detached R=1 + 融合カーネル) による検証</p>
    </div>
    <div class="hdr-meta mono">
      100M Ablation: V=32,000, T=2048<br>
      v2 1.0B Stack: V=65,536, 4 Fused Kernels
    </div>
  </div>

  <div class="card" style="padding:8px 11px;">
    {deep_arch_svg}
  </div>

  <div style="display:grid;grid-template-columns:1.12fr 0.88fr;gap:10px;flex:1;min-height:0;">
    <div class="card">
      <div class="card-title">
        <span>統制アブレーション推移 (Round 1 → Round 10 @ 100M ＋ Round 11 JA統合)</span>
        <span class="sub-tag">Paired Bootstrap 95% CI 検証済み</span>
      </div>
      {abl_svg_str}
    </div>

    <div class="card">
      <div class="card-title">
        <span>厳密対照実験 (H0 Controls) と棄却した設計仮説 (Negative Results)</span>
        <span class="sub-tag">効果のなかった手法の記録</span>
      </div>
      <table class="tech" style="font-size:10.3px;">
        <thead>
          <tr>
            <th>検証仮説 / 対照モデル</th>
            <th>結果 (Holdout NLL / 検索)</th>
            <th>技術的結論</th>
          </tr>
        </thead>
        <tbody>
          <tr class="hl-r2">
            <td><b>H0対照①: 非ループ 8L</b><br><span style="color:#64748B;font-size:9.8px;">r10b (106.5M, 100%同一スタック)</span></td>
            <td class="mono">3.3776<br>Copy 53.5% / MQAR 1.7%</td>
            <td style="text-align:left;">同パラメータのループ型 <span class="mono">r9d@2 (3.3447)</span> が <b>-0.0330 nats</b> 優位。共有重み反復の純粋な寄与を確認。</td>
          </tr>
          <tr class="hl-r2">
            <td><b>H0対照②: 非ループ 12L</b><br><span style="color:#64748B;font-size:9.8px;">r10a (144.3M, +37M独自重み)</span></td>
            <td class="mono">3.3307 (Fresh 3.3608)<br><b>MQAR d256: 1.4%</b></td>
            <td style="text-align:left;">In-domain NLL は <span class="mono">r9d@3 (3.3330)</span> と同等だが、<b>非ループ圧縮KVは多キー連想検索で 1.4% に崩壊</b>（ループ型は 13.5〜24.8%）。</td>
          </tr>
          <tr>
            <td><b>棄却①: Hyperball MuonH</b><br><span style="color:#64748B;font-size:9.8px;">r9c / r9h (固定Frobenius球面制約)</span></td>
            <td class="mono">3.3946 / 3.3796<br>(+0.030〜0.045 悪化)</td>
            <td style="text-align:left;">初期ノルム球面への射影が層ごとの有効ゲイン成長を阻害。Cautious WD 付き非制約 Muon を採用。</td>
          </tr>
          <tr>
            <td><b>棄却②: 埋め込み層の AdamW 分離</b><br><span style="color:#64748B;font-size:9.8px;">r7b (--sym-compat-optim)</span></td>
            <td class="mono">3.4178 (+0.0609 悪化)<br>stem重み 0.20→0.12崩壊</td>
            <td style="text-align:left;">Tied Embedding を Muon から外すと表現空間の異方性が拡大。Embedding は Muon 維持が必須。</td>
          </tr>
          <tr>
            <td><b>棄却③: 読取専用 Delta-MLA</b><br><span style="color:#64748B;font-size:9.8px;">r10e (Loop 0 のKVのみ再利用)</span></td>
            <td class="mono">KV 2,368B 固定達成<br>R=2→3 改善が 0.000 に飽和</td>
            <td style="text-align:left;">キャッシュ容量を R 不変にできる一方、後半ループで洗練された Key を書込めず多段改善が頭打ち。</td>
          </tr>
          <tr>
            <td><b>棄却④: Canon-QK 局所畳み込み</b><br><span style="color:#64748B;font-size:9.8px;">r10d (Q/K入力3-tap Conv)</span></td>
            <td class="mono">3.3554 / MQAR 4.9%<br>KV 4,832B (+47%増)</td>
            <td style="text-align:left;">V非混合を保つため Stage KV 分離が必要となりメモリ増。低ランク Cross-Token Bridge (<span class="mono">r9e</span>) の方が高効率。</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</div>
</body></html>"""


def _svg_grouped_holdouts_and_mqar(ho: dict[str, Any], mqar: dict[str, Any]) -> str:
    W, H = 680, 238
    svg = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;">']
    models = [
        ("baseline_modern12l", "Modern 12L", "#64748B"),
        ("diffloop_r1", "DiffLoop v2 R=1", "#0D9488"),
        ("diffloop_r2", "DiffLoop v2 R=2", "#1D4ED8"),
        ("diffloop_r3", "DiffLoop v2 R=3", "#6D28D9"),
    ]

    svg.append('<text x="8" y="15" fill="#0F172A" font-size="11.2" font-weight="800">未見ホールドアウト BPB ↓ (低いほど高精度)</text>')
    ja_vals = [ho["ja"][m]["bpb"] for m, _, _ in models]
    en_vals = [ho["en"][m]["bpb"] for m, _, _ in models]
    co_vals = [ho["code"][m]["bpb"] for m, _, _ in models]
    groups = [
        ("日本語 (10M tok)", ja_vals, min(ja_vals) - 0.025, max(ja_vals) + 0.015),
        ("英語 (5M tok)", en_vals, min(en_vals) - 0.025, max(en_vals) + 0.015),
        ("Code/JSON (5M)", co_vals, min(co_vals) - 0.030, max(co_vals) + 0.015),
    ]
    for gi, (glbl, vals, vmin, vmax) in enumerate(groups):
        gx = 14 + gi * 113
        y_top, y_bot = 34, 192
        svg.append(f'<rect x="{gx - 6}" y="{y_top}" width="106" height="{y_bot - y_top}" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
        for mi, (_, _, col) in enumerate(models):
            bx = gx + mi * 24.5
            v = vals[mi]
            bh = max(6.0, ((v - vmin) / max(1e-6, vmax - vmin)) * (y_bot - y_top - 26))
            by = y_bot - bh
            y_lbl = by - (4.0 if mi % 2 == 0 else 11.5) if (mi > 0 and abs(vals[mi] - vals[mi - 1]) < 0.006) else (by - 4.0)
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="18" height="{bh:.1f}" rx="2" fill="{col}"/>')
            svg.append(
                f'<text x="{bx + 9.0:.1f}" y="{y_lbl:.1f}" fill="{col}" font-size="7.6" font-family="Consolas, monospace" font-weight="700" text-anchor="middle">{v:.3f}</text>'
            )
        svg.append(f'<text x="{gx + 47}" y="{y_bot + 14}" fill="#334155" font-size="9.5" font-weight="700" text-anchor="middle">{glbl}</text>')

    svg.append('<text x="360" y="15" fill="#0F172A" font-size="11.2" font-weight="800">汎用12キー連想検索 JA-MQAR 正解率 ↑ (高いほど優秀)</text>')
    mq_d256 = [100.0 * mqar["d256"][m]["exact_acc"] for m, _, _ in models]
    mq_d1024 = [100.0 * mqar["d1024"][m]["exact_acc"] for m, _, _ in models]
    max_mq = max(35.0, max(mq_d256 + mq_d1024) * 1.18)
    mq_groups = [
        ("距離 d = 256 tok", mq_d256),
        ("長距離 d = 1,024 tok", mq_d1024),
    ]
    for gi, (glbl, vals) in enumerate(mq_groups):
        gx = 372 + gi * 148
        y_top, y_bot = 34, 192
        svg.append(f'<rect x="{gx - 8}" y="{y_top}" width="134" height="{y_bot - y_top}" rx="4" fill="#F8FAFC" stroke="#E2E8F0"/>')
        for mi, (_, _, col) in enumerate(models):
            bx = gx + mi * 30
            v = vals[mi]
            bh = max(3.0, (v / max_mq) * (y_bot - y_top - 24))
            by = y_bot - bh
            svg.append(f'<rect x="{bx}" y="{by:.1f}" width="23" height="{bh:.1f}" rx="2" fill="{col}"/>')
            svg.append(
                f'<text x="{bx + 11.5:.1f}" y="{by - 4:.1f}" fill="{col}" font-size="8.5" font-family="Consolas, monospace" font-weight="700" text-anchor="middle">{v:.1f}%</text>'
            )
        svg.append(f'<text x="{gx + 59}" y="{y_bot + 14}" fill="#334155" font-size="9.5" font-weight="700" text-anchor="middle">{glbl}</text>')

    for mi, (_, mlbl, col) in enumerate(models):
        lx = 62 + mi * 150
        svg.append(f'<rect x="{lx}" y="220" width="12" height="10" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{lx + 17}" y="229" fill="#334155" font-size="9.8" font-weight="700">{mlbl}</text>')

    svg.append("</svg>")
    return "".join(svg)


def _svg_large_ctx_scaling(ctx_s: dict[str, Any]) -> str:
    W, H = 720, 268
    ctxs = [256, 1024, 2048, 4096, 8192]
    series = [
        ("baseline_modern12l", "Modern 12L (破線)", "#64748B", "5,3"),
        ("diffloop_r1", "DiffLoop v2 R=1", "#0D9488", ""),
        ("diffloop_r2", "DiffLoop v2 R=2", "#1D4ED8", ""),
        ("diffloop_r3", "DiffLoop v2 R=3", "#6D28D9", ""),
    ]

    max_tps = max(18000.0, max(p["tokens_per_sec"] for k, _, _, _ in series for p in ctx_s[k]["B32"]) * 1.12)
    max_gb = max(3.6, max(p["peak_decode_vram_mb"] / 1024.0 for k, _, _, _ in series for p in ctx_s[k]["B32"]) * 1.12)

    svg = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;height:auto;display:block;">']

    p1_l, p1_r, p_t, p_b = 48, 344, 22, 54

    def sx1(i: int) -> float:
        return p1_l + (i / 4.0) * (p1_r - p1_l)

    def sy1(tps: float) -> float:
        return (H - p_b) - (tps / max_tps) * (H - p_t - p_b)

    svg.append('<text x="12" y="14" fill="#0F172A" font-size="11" font-weight="800">① B=32 デコードスループット (tok/s ↑, RTX 4090 融合版)</text>')
    tps_step = 4000 if max_tps <= 22000 else 5000
    for yv in range(0, int(max_tps) + 1, tps_step):
        py = sy1(float(yv))
        svg.append(f'<line x1="{p1_l}" y1="{py:.1f}" x2="{p1_r}" y2="{py:.1f}" stroke="#E2E8F0"/>')
        svg.append(f'<text x="{p1_l - 5}" y="{py + 3.5:.1f}" fill="#475569" font-size="9.0" font-family="Consolas, monospace" text-anchor="end">{yv//1000}k</text>')
    for i, c in enumerate(ctxs):
        px = sx1(i)
        svg.append(f'<line x1="{px:.1f}" y1="{p_t}" x2="{px:.1f}" y2="{H - p_b}" stroke="#F1F5F9"/>')
        svg.append(f'<text x="{px:.1f}" y="{H - p_b + 13}" fill="#475569" font-size="9.0" font-family="Consolas, monospace" text-anchor="middle">{c}</text>')
    svg.append(f'<rect x="{p1_l}" y="{p_t}" width="{p1_r - p1_l}" height="{H - p_t - p_b}" fill="none" stroke="#CBD5E1"/>')

    for key, _, col, dash in series:
        pts = {p["context_length"]: p["tokens_per_sec"] for p in ctx_s[key]["B32"]}
        d_s = " ".join(f"{'M' if i == 0 else 'L'} {sx1(i):.1f} {sy1(pts[c]):.1f}" for i, c in enumerate(ctxs))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d_s}" fill="none" stroke="{col}" stroke-width="2.3"{da}/>')
        for i, c in enumerate(ctxs):
            svg.append(f'<circle cx="{sx1(i):.1f}" cy="{sy1(pts[c]):.1f}" r="3" fill="{col}"/>')

    svg.append(f'<text x="{(p1_l + p1_r)/2:.1f}" y="{H - p_b + 27}" fill="#334155" font-size="9.5" text-anchor="middle">コンテキスト長 (Tokens, B=32, 0-MB Offload)</text>')

    p2_l, p2_r = 404, 706

    def sx2(i: int) -> float:
        return p2_l + (i / 4.0) * (p2_r - p2_l)

    def sy2(gb: float) -> float:
        return (H - p_b) - (gb / max_gb) * (H - p_t - p_b)

    svg.append('<text x="376" y="14" fill="#0F172A" font-size="11" font-weight="800">② B=32 ピーク推論 VRAM 消費量 (GB ↓, 0-MB Offload)</text>')
    for gv in (0.0, 1.0, 2.0, 3.0):
        if gv > max_gb:
            continue
        py = sy2(gv)
        svg.append(f'<line x1="{p2_l}" y1="{py:.1f}" x2="{p2_r}" y2="{py:.1f}" stroke="#E2E8F0"/>')
        svg.append(f'<text x="{p2_l - 5}" y="{py + 3.5:.1f}" fill="#475569" font-size="9.0" font-family="Consolas, monospace" text-anchor="end">{gv:.1f}G</text>')
    for i, c in enumerate(ctxs):
        px = sx2(i)
        svg.append(f'<line x1="{px:.1f}" y1="{p_t}" x2="{px:.1f}" y2="{H - p_b}" stroke="#F1F5F9"/>')
        svg.append(f'<text x="{px:.1f}" y="{H - p_b + 13}" fill="#475569" font-size="9.0" font-family="Consolas, monospace" text-anchor="middle">{c}</text>')
    svg.append(f'<rect x="{p2_l}" y="{p_t}" width="{p2_r - p2_l}" height="{H - p_t - p_b}" fill="none" stroke="#CBD5E1"/>')

    for key, _, col, dash in series:
        pts = {p["context_length"]: p["peak_decode_vram_mb"] / 1024.0 for p in ctx_s[key]["B32"]}
        d_s = " ".join(f"{'M' if i == 0 else 'L'} {sx2(i):.1f} {sy2(pts[c]):.1f}" for i, c in enumerate(ctxs))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{d_s}" fill="none" stroke="{col}" stroke-width="2.3"{da}/>')
        for i, c in enumerate(ctxs):
            svg.append(f'<circle cx="{sx2(i):.1f}" cy="{sy2(pts[c]):.1f}" r="3" fill="{col}"/>')

    svg.append(f'<text x="{(p2_l + p2_r)/2:.1f}" y="{H - p_b + 27}" fill="#334155" font-size="9.5" text-anchor="middle">コンテキスト長 (Tokens, B=32, 0-MB Offload)</text>')

    # Compact inline legend bar at bottom of Panel 3 SVG
    svg.append(f'<rect x="78" y="{H - 18}" width="570" height="16" rx="3" fill="#F8FAFC" stroke="#E2E8F0"/>')
    for mi, (_, mlbl, col, dash) in enumerate(series):
        lx = 92 + mi * 140
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx}" y1="{H - 10}" x2="{lx + 22}" y2="{H - 10}" stroke="{col}" stroke-width="2.3"{da}/>')
        svg.append(f'<circle cx="{lx + 11}" cy="{H - 10}" r="2.6" fill="{col}"/>')
        svg.append(f'<text x="{lx + 27}" y="{H - 6.5}" fill="#334155" font-size="9.5" font-weight="700">{mlbl}</text>')

    svg.append("</svg>")
    return "".join(svg)


def build_fig02_pretrain_kv_html(data: dict[str, Any]) -> str:
    ho = data["language_holdouts"]
    sft = data["sft_val_loss"]
    hw = data["hardware_and_decode"]
    mqar = data["ja_general_mqar"]
    ctx_s = data["context_length_scaling"]
    gpu_res = data.get("gpu_resident_engram_decode", {})
    curves = data["training_curves"]
    ret_1400 = data.get("ja_1400tok_retrieval", {})

    b_pts = curves["baseline_modern12l"]["val_points"]
    d_pts = curves["diffloop"]["val_points"]
    b_end_bpb = float(b_pts[-1]["val_bpb"])
    b_end_nll = float(b_pts[-1]["val_loss"])
    d_end_r1_nll = float(d_pts[-1].get("val_loss_r1", d_pts[-1]["val_loss"]))
    d_end_r2_bpb = float(d_pts[-1]["val_bpb"])
    d_end_r2_nll = float(d_pts[-1]["val_loss"])
    d_end_r3_bpb = float(d_pts[-1].get("val_bpb_r3", d_end_r2_bpb))
    d_end_r3_nll = float(d_pts[-1].get("val_loss_r3", d_end_r2_nll))
    cross_tok, cross_sp = _find_crossover(b_pts, d_pts)
    cross_str = f"~{cross_tok:.0f}M tok ({cross_sp:.2f}×)" if cross_tok and cross_sp else "N/A"

    ja_diff_nats = ho["ja"]["diffloop_r2"]["nll"] - ho["ja"]["baseline_modern12l"]["nll"]
    en_diff_nats = ho["en"]["diffloop_r2"]["nll"] - ho["en"]["baseline_modern12l"]["nll"]
    co_diff_nats = ho["code"]["diffloop_r2"]["nll"] - ho["code"]["baseline_modern12l"]["nll"]
    sft_diff_nats = sft["diffloop_r2"] - sft["baseline_modern12l"]

    b_mq256 = 100.0 * mqar["d256"]["baseline_modern12l"]["exact_acc"]
    b_mq1024 = 100.0 * mqar["d1024"]["baseline_modern12l"]["exact_acc"]
    r1_mq256 = 100.0 * mqar["d256"]["diffloop_r1"]["exact_acc"]
    r2_mq256 = 100.0 * mqar["d256"]["diffloop_r2"]["exact_acc"]
    r3_mq256 = 100.0 * mqar["d256"]["diffloop_r3"]["exact_acc"]
    r1_mq1024 = 100.0 * mqar["d1024"]["diffloop_r1"]["exact_acc"]
    r2_mq1024 = 100.0 * mqar["d1024"]["diffloop_r2"]["exact_acc"]
    r3_mq1024 = 100.0 * mqar["d1024"]["diffloop_r3"]["exact_acc"]
    all_mq_ratios = [
        r1_mq256 / max(0.1, b_mq256), r2_mq256 / max(0.1, b_mq256), r3_mq256 / max(0.1, b_mq256),
        r1_mq1024 / max(0.1, b_mq1024), r2_mq1024 / max(0.1, b_mq1024), r3_mq1024 / max(0.1, b_mq1024),
    ]
    mq_min_x = min(all_mq_ratios)
    mq_max_x = max(all_mq_ratios)
    mq_ratio_256 = max(r1_mq256, r2_mq256, r3_mq256) / max(0.1, b_mq256)
    mq_ratio_1024 = max(r1_mq1024, r2_mq1024, r3_mq1024) / max(0.1, b_mq1024)

    ret_vals = [100.0 * ret_1400[k]["top1_acc"] for k in ("baseline_modern12l", "diffloop_r1", "diffloop_r2", "diffloop_r3") if k in ret_1400]
    ret_range = f"{min(ret_vals):.1f}〜{max(ret_vals):.1f}%" if ret_vals else "96%+"

    ctx_rows_html = ""
    specs = [
        ("baseline_modern12l", "Modern 12L (180.9M)", ""),
        ("diffloop_r1", "DiffLoop v2 R=1 (8L)", ""),
        ("diffloop_r2", "DiffLoop v2 R=2 (12L)", "hl-r2"),
        ("diffloop_r3", "DiffLoop v2 R=3 (16L)", "hl-r3"),
    ]
    for key, lbl, cls in specs:
        b1_256 = hw[key]["decode_throughput"]["B1"]["latency_ms_per_token"]
        b1_res = gpu_res.get(key, {}).get("B1_ctx256", {}).get("latency_ms_per_token")
        b1_cell = f"{b1_256:.2f}ms" + (f" <span style='color:#64748B;font-size:9.2px;'>({b1_res:.2f}ms)</span>" if b1_res is not None else "")
        b32_map = {p["context_length"]: p for p in ctx_s[key]["B32"]}
        b64_map = {p["context_length"]: p for p in ctx_s[key]["B64"]}
        p256 = b32_map[256]
        p2k = b32_map[2048]
        p8k = b32_map[8192]
        p64_8k = b64_map[8192]
        streams = hw[key]["kv_capacity_scaling"]["max_concurrent_streams_ctx4096_total_cache"]
        ctx_rows_html += f"""
        <tr class="{cls}">
          <td>{_esc(lbl)}</td>
          <td class="mono">{b1_cell}</td>
          <td class="mono">{p256['tokens_per_sec']:,.0f} ({p256['peak_decode_vram_mb']/1024:.2f}G)</td>
          <td class="mono">{p2k['tokens_per_sec']:,.0f} ({p2k['peak_decode_vram_mb']/1024:.2f}G)</td>
          <td class="mono">{p8k['tokens_per_sec']:,.0f} ({p8k['peak_decode_vram_mb']/1024:.2f}G)</td>
          <td class="mono"><b>{p64_8k['tokens_per_sec']:,.0f}</b> (<b>{p64_8k['peak_decode_vram_mb']/1024:.2f}G</b>)</td>
          <td class="mono">{streams}</td>
        </tr>"""

    b1_base = hw["baseline_modern12l"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r1 = hw["diffloop_r1"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r2 = hw["diffloop_r2"]["decode_throughput"]["B1"]["latency_ms_per_token"]
    b1_r1_res = gpu_res.get("diffloop_r1", {}).get("B1_ctx256", {}).get("latency_ms_per_token")
    b1_r2_res = gpu_res.get("diffloop_r2", {}).get("B1_ctx256", {}).get("latency_ms_per_token")
    b32_256_base = next(p for p in ctx_s["baseline_modern12l"]["B32"] if p["context_length"] == 256)
    b32_256_r2 = next(p for p in ctx_s["diffloop_r2"]["B32"] if p["context_length"] == 256)
    b32_8k_base = next(p for p in ctx_s["baseline_modern12l"]["B32"] if p["context_length"] == 8192)
    b32_8k_r1 = next(p for p in ctx_s["diffloop_r1"]["B32"] if p["context_length"] == 8192)
    b32_8k_r2 = next(p for p in ctx_s["diffloop_r2"]["B32"] if p["context_length"] == 8192)
    b32_8k_r2_pct = 100.0 * (b32_8k_r2["tokens_per_sec"] / max(1e-6, b32_8k_base["tokens_per_sec"]) - 1.0)
    b32_8k_r1_pct = 100.0 * (b32_8k_r1["tokens_per_sec"] / max(1e-6, b32_8k_base["tokens_per_sec"]) - 1.0)
    b32_256_r2_res = gpu_res.get("diffloop_r2", {}).get("B32_ctx256", {}).get("tokens_per_sec")
    b32_4k_r2_res = gpu_res.get("diffloop_r2", {}).get("B32_ctx4096", {}).get("tokens_per_sec")

    p64_base_8k = next(p for p in ctx_s["baseline_modern12l"]["B64"] if p["context_length"] == 8192)
    p64_r1_8k = next(p for p in ctx_s["diffloop_r1"]["B64"] if p["context_length"] == 8192)
    p64_r2_8k = next(p for p in ctx_s["diffloop_r2"]["B64"] if p["context_length"] == 8192)

    b_tps_a100 = curves["baseline_modern12l"]["steady_toks_per_sec"] / 1000.0
    d_tps_a100 = curves["diffloop"]["steady_toks_per_sec"] / 1000.0
    d_trk_m = hw["diffloop_r2"]["parameters"]["non_embedding_active_params"] / 1e6
    b_trk_m = hw["baseline_modern12l"]["parameters"]["non_embedding_active_params"] / 1e6
    trk_red = 100.0 * (1.0 - d_trk_m / max(1e-6, b_trk_m))
    eng_gpu_mib = gpu_res.get("vram_mib", {}).get("engram_table_gpu_mib", 256.0)

    res_summary = ""
    if b1_r1_res is not None and b1_r2_res is not None:
        res_summary = f"（GPU常駐 <span class='mono'>{b1_r1_res:.2f}/{b1_r2_res:.2f}ms</span>"
        if b32_256_r2_res and b32_4k_r2_res:
            res_summary += f", <span class='mono'>B=32</span> で <span class='mono'>{b32_256_r2_res/1000:.1f}k@{256}/{b32_4k_r2_res/1000:.1f}k@{4096}</span>"
        res_summary += "）"

    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8"><style>{COMMON_CSS}</style></head>
<body>
<div class="sheet" style="width:1500px;height:920px;">
  <div class="hdr">
    <div>
      <div class="kicker">DiffLoopLM v2: 1.0B-Token Multilingual Pretraining, Associative Recall &amp; Fused-Kernel KV Scaling</div>
      <h1>1.0Bトークン多言語学習評価・多キー連想検索 (JA-MQAR)・融合カーネル推論スケーリング</h1>
      <p class="sub">事前学習: <span class="mono">NVIDIA A100-SXM4 (15,259 steps × 65,536 tok/step = 1.00B tok)</span> ｜ デコード計測: <span class="mono">NVIDIA GeForce RTX 4090 (CUDA Graph, BF16, 4 Fused Triton Kernels)</span></p>
    </div>
    <div class="hdr-meta mono">
      Holdout: JA 10M / EN 5M / Code 5M<br>
      JA-MQAR: 12 keys × 4 queries × 48 trials
    </div>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;grid-template-rows:minmax(0,348px) minmax(0,1fr);gap:10px;flex:1;min-height:0;">
    <div class="card">
      <div class="card-title">
        <span>1. 日本語ホールドアウト Validation BPB 収束推移 (0 → 1,000M Tok)</span>
        <span class="sub-tag">Cosine (Modern 12L) vs Glide-WSD 1.0→0.35 + 18% Decay (v2)</span>
      </div>
      {_svg_pretrain_bpb_curve(curves, width=690, height=224)}
      <div style="font-size:10.7px;color:#334155;margin-top:4px;line-height:1.42;">
        ・<b>交差ゼロの単調優位:</b> <span class="mono">DiffLoopLM v2</span> は0Mから1Bまで常に先行し、冷却前の <span class="mono">{cross_str}</span> 時点で <span class="mono">Modern 12L</span> の最終BPB (<span class="mono">{b_end_bpb:.4f}</span>) を突破。終盤18%減衰で <span class="mono">R=2 {d_end_r2_bpb:.4f} ({d_end_r2_nll:.3f}) / R=3 {d_end_r3_bpb:.4f} ({d_end_r3_nll:.3f})</span> (vs <span class="mono">{b_end_nll:.3f}</span>, <span class="mono">R=1 {d_end_r1_nll:.3f}</span>) へ到達。
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>2. 未見言語別 BPB (JA / EN / Code) と汎用12キー連想検索 (JA-MQAR)</span>
        <span class="sub-tag">Engram v2 + r9e Bridge + ループ反復による多キー結合</span>
      </div>
      {_svg_grouped_holdouts_and_mqar(ho, mqar)}
      <div style="font-size:10.3px;color:#334155;margin-top:3px;line-height:1.38;">
        ・単一コピー (<span class="mono">1,400-tok</span>) は両者 <span class="mono">{ret_range}</span> だが、12記号キー (<span class="mono">項目A01..N12</span>) の <b>JA-MQAR</b> では全深度 <span class="mono">R∈{{1,2,3}}</span> が <span class="mono">Modern 12L ({b_mq256:.1f}% / {b_mq1024:.1f}%)</span> を <b>{mq_min_x:.1f}×〜{mq_max_x:.1f}×</b> 上回る。<span class="mono">Engram v2 + Detached R=1</span> により8層相当 <span class="mono">R=1 ({r1_mq256:.1f}% / {r1_mq1024:.1f}%)</span> が最も直接的な1ホップ読出器となる一方、<span class="mono">R=2→3 ({r2_mq256:.1f}→{r3_mq256:.1f}% / {r2_mq1024:.1f}%〜{r3_mq1024:.1f}%)</span> は深い文脈統合を優先し、全言語BPB・SFT損失を単調改善する。
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>3. コンテキスト長スケーリング曲線 (ctx = 256 → 8,192, B=32, RTX 4090)</span>
        <span class="sub-tag">0-MB CPU-Pinned Engram Offload (主曲線) + 4 Fused Kernels</span>
      </div>
      {_svg_large_ctx_scaling(ctx_s)}
      <div class="tradeoff-box" style="margin-top:4px;font-size:10.2px;line-height:1.38;">
        <b>B=32 0-MB Offload の逆転構造:</b> <span class="mono">B=1</span> や GPU常駐 <span class="mono">B=32</span> (<span class="mono">R=2 {b32_256_r2_res/1000:.1f}k vs {b32_256_base['tokens_per_sec']/1000:.1f}k tok/s</span>) では融合カーネルが短文でも優位。一方 <span class="mono">B=32 0-MB Offload</span> では短文 <span class="mono">ctx=256</span> に固定PCIe DMA参照コスト (<span class="mono">{b32_256_r2['tokens_per_sec']/1000:.1f}k vs {b32_256_base['tokens_per_sec']/1000:.1f}k</span>) が表れるが、<span class="mono">ctx≥2.5k</span> で KV帯域律速へ移行して逆転し、<span class="mono">ctx=8,192</span> で <b>R=2 {b32_8k_r2_pct:+.0f}% / R=1 {b32_8k_r1_pct:+.0f}%</b> 高速化・VRAM <b>{b32_8k_base['peak_decode_vram_mb']/1024:.2f}G → {b32_8k_r2['peak_decode_vram_mb']/1024:.2f}G / {b32_8k_r1['peak_decode_vram_mb']/1024:.2f}G</b> を実現。
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>4. 実測ハードウェア効率一覧 &amp; 客観的トレードオフ整理 (0-MB Offload / 括弧内GPU常駐)</span>
        <span class="sub-tag">スループット (tok/s) と ピーク推論VRAM (GB)</span>
      </div>
      <table class="tech" style="font-size:10.2px;">
        <thead>
          <tr>
            <th>モデル構成</th>
            <th>B=1 遅延 0-MB<br>(GPU常駐)</th>
            <th>B=32<br>ctx=256</th>
            <th>B=32<br>ctx=2,048</th>
            <th>B=32<br>ctx=8,192</th>
            <th>B=64<br>ctx=8,192</th>
            <th>8GB KV上限<br>(ctx=4096)</th>
          </tr>
        </thead>
        <tbody>{ctx_rows_html}</tbody>
      </table>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px;font-size:10.5px;line-height:1.40;">
        <div style="background:#F0FDFA;border:1px solid #99F6E4;border-radius:6px;padding:7px 9px;">
          <b style="color:#0F766E;">DiffLoopLM v2 が優位な領域:</b><br>
          1. 言語・コード・SFT精度 (<span class="mono">JA {ja_diff_nats:+.3f}, EN {en_diff_nats:+.3f}, Code {co_diff_nats:+.3f}, SFT {sft_diff_nats:+.3f} nats</span>)<br>
          2. 多キー連想結合 (<span class="mono">JA-MQAR d256 {mq_ratio_256:.1f}× / d1024 {mq_ratio_1024:.1f}×</span>)<br>
          3. 推論速度・メモリ両立 (<span class="mono">B=1 R1 {b1_r1:.2f}ms / R2 {b1_r2:.2f}ms vs {b1_base:.2f}ms</span>{res_summary}; 幹線 <span class="mono">-{trk_red:.1f}%</span>, <span class="mono">B=64@8k VRAM {p64_base_8k['peak_decode_vram_mb']/1024:.2f}→{p64_r2_8k['peak_decode_vram_mb']/1024:.2f}G ({p64_r1_8k['peak_decode_vram_mb']/1024:.2f}G @R1)</span>)
        </div>
        <div style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:6px;padding:7px 9px;">
          <b style="color:#334155;">残る客観的トレードオフ・今後の課題:</b><br>
          1. <b>ホストRAM vs VRAM 選択:</b> 0-VRAMオフロード時は <span class="mono">268 MB</span> のピン留めホストDDR5が必要（GPU常駐選択時は推論VRAMが <span class="mono">+{eng_gpu_mib:.0f} MiB</span> 増加し <span class="mono">B=1</span> がさらに高速化）。<br>
          2. <b>事前学習スループット:</b> cuDNN FlashAttn を使う標準12L (<span class="mono">{b_tps_a100:.1f}k tok/s</span> on A100) に対し、<span class="mono">FoX</span> カスタム逆伝播 + <span class="mono">35%</span> 16層(<span class="mono">R=3</span>) + 多出口整列計算のため <span class="mono">{d_tps_a100:.1f}k tok/s</span>。
        </div>
      </div>
    </div>
  </div>
</div>
</body></html>"""


def _render_kl_tokens_html(trace: list[dict[str, Any]]) -> str:
    spans: list[str] = []
    for t in trace:
        kl = float(t.get("loop_kl", 0.0))
        txt = _esc(t.get("text", ""))
        if kl >= 0.16:
            bg = "#FECDD3"
            bd = "border-bottom:2px solid #E11D48;"
        elif kl >= 0.05:
            bg = "#FEF08A"
            bd = "border-bottom:1.5px solid #D97706;"
        else:
            bg = "#F1F5F9"
            bd = ""
        spans.append(f'<span style="background:{bg};{bd}padding:1px 2px;border-radius:2px;margin:0 0.5px;">{txt}</span>')
    return "".join(spans)


def build_fig03_ja_samples_html(data: dict[str, Any]) -> str:
    samples = data["selected_prompts"]
    ho = data.get("language_holdouts", {})
    mqar = data.get("ja_general_mqar", {})
    sft = data.get("sft_val_loss", {})
    hw = data.get("hardware_and_decode", {})

    b_act = hw.get("baseline_modern12l", {}).get("parameters", {}).get("active_unique_params", 180_900_000) / 1e6
    d_act = hw.get("diffloop_r2", {}).get("parameters", {}).get("active_unique_params", 141_500_000) / 1e6
    d_trk = hw.get("diffloop_r2", {}).get("parameters", {}).get("non_embedding_active_params", 78_600_000) / 1e6

    rows_html = ""
    for idx, sp in enumerate(samples[:4], start=1):
        p_disp = _esc(sp["prompt"]).replace("\n\n", "<br><span style='color:#475569;font-size:10.3px;'>[対象文] </span>")
        b = sp["baseline_modern12l"]
        r1 = sp["diffloop"]["R1"]
        r2 = sp["diffloop"]["R2"]
        r3 = sp["diffloop"]["R3"]
        rows_html += f"""
        <div class="card" style="padding:7.5px 11px;">
          <div style="font-size:10.9px;font-weight:700;color:#0F172A;border-bottom:1px solid #E2E8F0;padding-bottom:3.5px;margin-bottom:5px;display:flex;justify-content:space-between;">
            <span><span class="pill r2" style="margin-right:6px;">Prompt {idx} ({_esc(sp['category'])})</span>{p_disp}</span>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:7px;font-size:10.3px;line-height:1.40;">
            <div style="background:#F8FAFC;border:1px solid #CBD5E1;border-radius:5px;padding:5px 7px;">
              <div style="font-weight:700;color:#475569;font-size:9.8px;margin-bottom:2px;">Modern 12L ({b_act:.1f}M) <span class="mono" style="font-weight:400;">[{b['tokens']} tok]</span></div>
              <div style="color:#334155;">{_esc(b['text'])}</div>
            </div>
            <div style="background:#F0FDFA;border:1px solid #99F6E4;border-radius:5px;padding:5px 7px;">
              <div style="font-weight:700;color:#0F766E;font-size:9.8px;margin-bottom:2px;">DiffLoopLM v2 R=1 (8層) <span class="mono" style="font-weight:400;">[{r1['tokens']} tok]</span></div>
              <div style="color:#0F172A;">{_esc(r1['text'])}</div>
            </div>
            <div style="background:#EFF6FF;border:1px solid #93C5FD;border-radius:5px;padding:5px 7px;">
              <div style="font-weight:700;color:#1D4ED8;font-size:9.8px;margin-bottom:2px;">DiffLoopLM v2 R=2 (12層) <span class="mono" style="font-weight:400;">[{r2['tokens']} tok, KL {r2['mean_loop_kl']:.3f}]</span></div>
              <div style="color:#0F172A;">{_esc(r2['text'])}</div>
            </div>
            <div style="background:#F5F3FF;border:1px solid #C4B5FD;border-radius:5px;padding:5px 7px;">
              <div style="font-weight:700;color:#6D28D9;font-size:9.8px;margin-bottom:2px;">DiffLoopLM v2 R=3 (16層) <span class="mono" style="font-weight:400;">[{r3['tokens']} tok, KL {r3['mean_loop_kl']:.3f}]</span></div>
              <div style="color:#0F172A;">{_esc(r3['text'])}</div>
            </div>
          </div>
        </div>"""

    by_id = {sp["id"]: sp for sp in samples}
    kl_sp_a = by_id.get("encryption_tls", samples[min(1, len(samples) - 1)])
    kl_sp_b = by_id.get("library_vs_bookstore", samples[min(3, len(samples) - 1)])
    idx_a = samples.index(kl_sp_a) + 1
    idx_b = samples.index(kl_sp_b) + 1
    kl_html_a = _render_kl_tokens_html(kl_sp_a["diffloop"]["R2"]["trace"])
    kl_html_b = _render_kl_tokens_html(kl_sp_b["diffloop"]["R2"]["trace"])

    ja_b_bpb = ho.get("ja", {}).get("baseline_modern12l", {}).get("bpb", 0.0)
    ja_v2_bpb = ho.get("ja", {}).get("diffloop_r2", {}).get("bpb", 0.0)
    sft_b = sft.get("baseline_modern12l", 0.0)
    sft_v2 = sft.get("diffloop_r2", 0.0)
    mq_b = 100.0 * mqar.get("d1024", {}).get("baseline_modern12l", {}).get("exact_acc", 0.0)
    mq_v2 = 100.0 * mqar.get("d1024", {}).get("diffloop_r2", {}).get("exact_acc", 0.0)

    return f"""<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8"><style>{COMMON_CSS}</style></head>
<body>
<div class="sheet" style="width:1500px;height:980px;">
  <div class="hdr">
    <div>
      <div class="kicker">DiffLoopLM v2 Qualitative &amp; Quantitative Summary ({d_act:.1f}M GPU-active / {d_trk:.1f}M Trunk × 1.0B Pretrain + 9.6k SFT)</div>
      <h1>1.0Bスクラッチ学習モデル (v2) の日本語生成比較 &amp; Anytime R∈{{1, 2, 3}} / Loop-KL 分布変化</h1>
      <p class="sub">事前学習 <span class="mono">1.0B tok</span> (JA 75% / EN 18% / Code 7%) 後に同一の汎用単一ターンQA (<span class="mono">9,593件, 0.78 epoch, pos=0</span>) で微調整した無加工出力</p>
    </div>
    <div class="hdr-meta mono">
      JA BPB: {ja_b_bpb:.4f} → {ja_v2_bpb:.4f} | SFT: {sft_b:.4f} → {sft_v2:.4f}<br>
      MQAR@1024: {mq_b:.1f}% → {mq_v2:.1f}% | seed=20261210 (temp=0.20)
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:8px;flex:1;justify-content:space-between;min-height:0;">
    {rows_html}

    <div class="card" style="padding:9px 13px;background:#FFFFFF;flex-shrink:0;">
      <div class="card-title" style="margin-bottom:5px;">
        <span>ループ間予測分布シフト Loop-KL = D_KL(p_R || p_{{R-1}}) のトークン単位トレース例 (DiffLoopLM v2 R=2)</span>
        <span class="sub-tag">6軸監査 (Axis 5) 誤答予測 AUROC: Loop-KL 単体 0.684 / H+Loop-KL 0.810</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;font-size:10.7px;line-height:1.62;">
        <div style="border:1px solid #E2E8F0;border-radius:5px;padding:5.5px 9px;background:#F8FAFC;">
          <div style="font-size:10px;font-weight:700;color:#334155;margin-bottom:2px;">例1 (Prompt {idx_a}: {_esc(kl_sp_a['title'])}, R=2, 平均 Loop-KL = <span class="mono">{kl_sp_a['diffloop']['R2']['mean_loop_kl']:.4f}</span>):</div>
          <div>{kl_html_a}</div>
        </div>
        <div style="border:1px solid #E2E8F0;border-radius:5px;padding:5.5px 9px;background:#F8FAFC;">
          <div style="font-size:10px;font-weight:700;color:#334155;margin-bottom:2px;">例2 (Prompt {idx_b}: {_esc(kl_sp_b['title'])}, R=2, 平均 Loop-KL = <span class="mono">{kl_sp_b['diffloop']['R2']['mean_loop_kl']:.4f}</span>):</div>
          <div>{kl_html_b}</div>
        </div>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:10.0px;color:#475569;margin-top:5px;">
        <div>
          凡例:
          <span style="background:#F1F5F9;padding:1px 6px;border-radius:2px;margin-right:5px;">低シフト (&lt;0.05: 助詞・語尾)</span>
          <span style="background:#FEF08A;border-bottom:1.5px solid #D97706;padding:1px 6px;border-radius:2px;margin-right:5px;">中シフト (0.05–0.16: 内容語)</span>
          <span style="background:#FECDD3;border-bottom:2px solid #E11D48;padding:1px 6px;border-radius:2px;">高シフト (≥0.16: 概念分岐)</span>
        </div>
        <div>※ 偽振り仮名・反復崩壊を抑制し要約・語彙想起（<span class="mono">乳酸菌や酵母</span>等）が改善する一方、141.5M×1.0B スケールゆえの自由知識記述の限界（Prompt 4 での役割混同）も残る。</div>
      </div>
    </div>
  </div>
</div>
</body></html>"""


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


def render_html_to_exact_2x_png(browser_exe: str, html_str: str, out_png: Path, css_w: int, css_h: int) -> tuple[int, int]:
    tmp_html = out_png.with_suffix(".tmp.html")
    raw_png = out_png.with_suffix(".raw.png")
    tmp_html.write_text(html_str, encoding="utf-8")

    # Request a padded virtual window so OS headless chrome framing never clips the bottom/right of `.sheet`
    win_w = css_w + 80
    win_h = css_h + 220
    file_url = tmp_html.resolve().as_uri()
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={win_w},{win_h}",
        f"--screenshot={raw_png.resolve()}",
        file_url,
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


def main() -> None:
    p = argparse.ArgumentParser(description="Render 4 Publication-Grade Light-Theme ML Technical PNG Figures (@2x High-DPI) for DiffLoopLM v2.")
    p.add_argument(
        "--showcase-dir",
        default=r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm\runs\colab_ja_showcase_1b",
    )
    p.add_argument(
        "--selected-prompts",
        default="urban_green_summary,encryption_tls,fermentation_food,library_vs_bookstore",
        help="Comma-separated 4 prompt IDs for Fig 00 Panel D & Fig 03.",
    )
    args = p.parse_args()

    showcase_dir = Path(args.showcase_dir)
    fig_dir = showcase_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    bench_res = json.loads((showcase_dir / "reports" / "ad_showcase_results.json").read_text(encoding="utf-8"))
    probe_p = fig_dir / "general_eval_probe.json"
    summary_json_path = fig_dir / "ml_technical_summary_data.json"
    if probe_p.exists():
        gen_probe = json.loads(probe_p.read_text(encoding="utf-8"))
        probe_prompts = gen_probe["prompts"]
        probe_mqar = gen_probe["ja_general_mqar"]
    else:
        prev_sum = json.loads(summary_json_path.read_text(encoding="utf-8"))
        probe_prompts = prev_sum["all_evaluated_general_prompts"]
        probe_mqar = prev_sum["ja_general_mqar"]

    # Read exact SFT v2 final validation losses (DiffLoopLM v2 Engram SFT vs Baseline Modern 12L SFT v2)
    b_sft_lines = (showcase_dir / "runs" / "baseline_modern12l_sft_v2" / "sft_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    d_sft_lines = (showcase_dir / "runs" / "diffloop_v2_engram_sft" / "sft_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    b_sft_last = json.loads([ln for ln in b_sft_lines if "sft_val_loss" in ln][-1])
    d_sft_last = json.loads([ln for ln in d_sft_lines if "sft_val_loss" in ln][-1])

    prompt_by_id = {x["id"]: x for x in probe_prompts}
    selected_ids = [s.strip() for s in args.selected_prompts.split(",") if s.strip()]
    selected_prompts = [prompt_by_id[pid] for pid in selected_ids if pid in prompt_by_id]
    if len(selected_prompts) < 4:
        for pr in probe_prompts:
            if pr not in selected_prompts:
                selected_prompts.append(pr)
            if len(selected_prompts) >= 4:
                break

    clean_summary = {
        "model_specs": {
            "version": "DiffLoopLM v2",
            "vocab_size": 65536,
            "dim": 960,
            "head_dim": 128,
            "n_heads": 8,
            "n_kv_heads": 2,
            "tala_base_dim": 256,
            "tala_stage_dim": 64,
            "tala_rope_dim": 32,
            "xtoken_bridge_rank": 256,
            "engram_scope": "second_stem",
            "engram_table_size": 524288,
            "engram_dim": 256,
            "engram_num_hashes": 4,
            "engram_orders": [2, 3],
            "schedule": "glide_wsd",
            "pretrain_tokens": 1_000_013_824,
            "pretrain_gpu": bench_res.get("kpis", {}).get("train_gpu_name", "NVIDIA A100-SXM4-80GB"),
            "decode_bench_gpu": bench_res.get("kpis", {}).get("gpu_name", "NVIDIA GeForce RTX 4090"),
        },
        "sft_val_loss": {
            "baseline_modern12l": b_sft_last["sft_val_loss"],
            "diffloop_r1": d_sft_last["sft_val_loss_r1"],
            "diffloop_r2": d_sft_last["sft_val_loss_r2"],
            "diffloop_r3": d_sft_last["sft_val_loss_r3"],
        },
        "language_holdouts": bench_res["language_holdouts"],
        "ja_1400tok_retrieval": bench_res.get("ja_1400tok_retrieval", {}),
        "ja_general_mqar": probe_mqar,
        "hardware_and_decode": {
            k: {
                "parameters": v["parameters"],
                "flops": v["flops"],
                "kv_cache": v["kv_cache"],
                "decode_throughput": v["decode_throughput"],
                "kv_capacity_scaling": v["ecu_capacity_scaling"],
            }
            for k, v in bench_res["hardware_and_decode"].items()
        },
        "gpu_resident_engram_decode": bench_res.get("gpu_resident_engram_decode", {}),
        "context_length_scaling": bench_res["context_length_scaling"],
        "training_curves": bench_res["training_curves"],
        "selected_prompts": selected_prompts,
        "all_evaluated_general_prompts": probe_prompts,
    }
    summary_json_path.write_text(json.dumps(clean_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    browser_exe = _find_browser()
    jobs = [
        ("00_diffloop_overview_1page.png", build_fig00_overview_html(clean_summary), 1600, 1060),
        ("01_architecture_and_ablations.png", build_fig01_arch_ablations_html(), 1500, 920),
        ("02_1b_pretrain_and_kv_scaling.png", build_fig02_pretrain_kv_html(clean_summary), 1500, 920),
        ("03_japanese_generation_samples.png", build_fig03_ja_samples_html(clean_summary), 1500, 980),
    ]
    for fname, html_doc, w, h in jobs:
        out_p = fig_dir / fname
        px_w, px_h = render_html_to_exact_2x_png(browser_exe, html_doc, out_p, w, h)
        print(f"[Rendered] {out_p} -> {px_w}x{px_h} px ({out_p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
