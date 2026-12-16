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

ROOT = Path(__file__).resolve().parents[1]

# Strict automated IP-redaction guard for `teaser_2b_v5_ip_redacted.png`.
FORBIDDEN_IP_TERMS_V5: tuple[str, ...] = (
    "TALA",
    "MLA",
    "FoX",
    "Forgetting",
    "Engram",
    "MiMiMo",
    "AsymDiff",
    "SubNorm",
    "AttnRes",
    "Diff-AttnRes",
    "Muon",
    "Soft-MTP",
    "Split-K",
    "DiffLoop",
    "MinGram",
    "DH-",
    "Cross-Token",
    "Offload",
    "Pinned",
    "TIES",
    "MOPD",
    "RLVR",
    "FTPO",
    "ASE",
    "RSHD",
    "R=1",
    "R=2",
    "R=3",
    "2+4",
    "Triton",
    "6-in-1",
    "llama",
    "gemma",
    "Ouro",
)


def assert_no_ip_leaks_v5(html_doc: str) -> None:
    hits: list[str] = []
    for term in FORBIDDEN_IP_TERMS_V5:
        pat = r"\bASE\b" if term == "ASE" else re.escape(term)
        if re.search(pat, html_doc, flags=re.IGNORECASE):
            hits.append(term)
    if hits:
        raise AssertionError(f"IP redaction check failed! Forbidden terms detected: {hits}")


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
    raise RuntimeError("Neither Microsoft Edge nor Chrome was found for headless rendering.")


def render_html_to_exact_2x_png(
    browser_exe: str,
    html_str: str,
    out_png: Path,
    *,
    css_w: int = 1200,
    css_h: int = 760,
) -> tuple[int, int]:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_html = out_png.with_suffix(".tmp.html")
    raw_png = out_png.with_suffix(".raw.png")
    tmp_html.write_text(html_str, encoding="utf-8")

    win_w = css_w + 80
    win_h = css_h + 200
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
            raise RuntimeError(f"Screenshot {im.size} smaller than expected {(target_w, target_h)}")
        cropped = im.crop((0, 0, target_w, target_h))
        cropped.save(out_png, format="PNG", optimize=True)

    tmp_html.unlink(missing_ok=True)
    raw_png.unlink(missing_ok=True)
    with Image.open(out_png) as final_im:
        return final_im.size


def _base_css() -> str:
    return r"""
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
        padding: 12px 16px 10px;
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
        padding-bottom: 6px;
        flex-shrink: 0;
      }
      .eyebrow {
        font-size: 10.6px;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: #1D4ED8;
        margin-bottom: 2px;
      }
      .top-hdr h1 {
        margin: 0;
        font-size: 19px;
        font-weight: 900;
        color: #0F172A;
        line-height: 1.18;
      }
      .top-hdr .sub {
        margin: 2px 0 0;
        font-size: 11px;
        font-weight: 600;
        color: #334155;
        line-height: 1.32;
      }
      .badge-box {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 5px 10px;
        font-size: 10.6px;
        font-weight: 700;
        color: #334155;
        text-align: right;
        line-height: 1.36;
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
        padding: 6px 10px;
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
        font-size: 17.5px;
        font-weight: 900;
        line-height: 1.1;
        white-space: nowrap;
      }
      .kpi-lbl {
        font-size: 12.2px;
        font-weight: 800;
        color: #0F172A;
        white-space: nowrap;
      }
      .kpi-desc {
        font-size: 10.6px;
        line-height: 1.32;
        color: #334155;
        font-weight: 500;
      }
      .grid-2x2 {
        display: grid;
        grid-template-columns: 1fr 1fr;
        grid-template-rows: 1fr 1fr;
        gap: 9px;
        flex: 1;
        min-height: 0;
      }
      .card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 8px 11px;
        display: flex;
        flex-direction: column;
        min-height: 0;
        overflow: hidden;
      }
      .card-title {
        font-size: 12.4px;
        font-weight: 800;
        color: #0F172A;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 4px;
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-shrink: 0;
      }
      .card-tag {
        font-size: 10.0px;
        font-weight: 700;
        color: #475569;
        white-space: nowrap;
        flex-shrink: 0;
      }
      table.tbl {
        width: 100%;
        border-collapse: collapse;
        font-size: 10.6px;
      }
      table.tbl th, table.tbl td {
        padding: 4px 5px;
        border-bottom: 1px solid #E2E8F0;
        text-align: right;
        white-space: nowrap;
      }
      table.tbl th:first-child, table.tbl td:first-child {
        text-align: left;
        font-weight: 700;
      }
      table.tbl th {
        background: #F1F5F9;
        color: #334155;
        font-weight: 800;
        font-size: 10.2px;
      }
      .bar-row {
        display: flex;
        flex-direction: column;
        gap: 2px;
        padding: 4px 8px;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
      }
      .bar-hdr {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        font-size: 10.6px;
        font-weight: 700;
      }
      .bar-track {
        width: 100%;
        height: 9px;
        background: #E2E8F0;
        border-radius: 4px;
        overflow: hidden;
      }
      .bar-fill {
        height: 100%;
        border-radius: 4px;
      }
      .note-pill {
        border-radius: 5px;
        padding: 4px 8px;
        font-size: 10.3px;
        font-weight: 600;
        line-height: 1.32;
        flex-shrink: 0;
      }
      .footer {
        font-size: 10.5px;
        font-weight: 600;
        color: #475569;
        text-align: center;
        border-top: 1px solid #CBD5E1;
        padding-top: 4px;
        flex-shrink: 0;
      }
    """


def build_ip_redacted_teaser_html(pub: dict[str, Any], eval_v5: dict[str, Any], ext: dict[str, Any]) -> str:
    colab = pub["colab_1b_isocompute_summary"]
    ja_1b_base = colab["ja"]["baseline_modern12l"]["bpb"]
    ja_1b_p2 = colab["ja"]["diffloop_r2"]["bpb"]
    ja_1b_p3 = colab["ja"]["diffloop_r3"]["bpb"]
    en_1b_base = colab["en"]["baseline_modern12l"]["bpb"]
    en_1b_p3 = colab["en"]["diffloop_r3"]["bpb"]

    h_rows = {r["label"]: r["holdouts"]["holdout_ja"] for r in eval_v5["holdout_table"]}
    s2_ja = h_rows["Stage-2 (32k) Base"]
    v5_ja = h_rows["Post-4 V5 Consolidated Final"]
    s2_gain = s2_ja["r3"]["bpb_manifest_bpt"] - s2_ja["r1"]["bpb_manifest_bpt"]
    v5_gain = v5_ja["r3"]["bpb_manifest_bpt"] - v5_ja["r1"]["bpb_manifest_bpt"]

    ms = pub["models"]
    v4_3 = ms["diffloop_v4_r3"]
    v5_2 = ms["diffloop_v5_r2"]
    v5_3 = ms["diffloop_v5_r3"]
    sar1 = ms["sarashina22_1b_instruct"]
    sar3 = ms["sarashina22_3b_instruct"]
    lfm = ms["lfm25_1b2_instruct"]

    kv_v5_2_mib = v5_2["systems_profile"]["kv_cache"]["32768"]["kv_cache_mib"]
    kv_v5_3_mib = v5_3["systems_profile"]["kv_cache"]["32768"]["kv_cache_mib"]
    kv_lfm_mib = lfm["systems_profile"]["kv_cache"]["32768"]["kv_cache_mib"]
    kv_sar1_8k_mib = sar1["systems_profile"]["kv_cache"]["8192"]["kv_cache_mib"]
    kv_v5_2_8k_mib = v5_2["systems_profile"]["kv_cache"]["8192"]["kv_cache_mib"]
    ratio_lfm = kv_lfm_mib / kv_v5_2_mib
    ratio_sar1_tok = kv_sar1_8k_mib / kv_v5_2_8k_mib

    # Standard 4-loop 1.4B theoretical 32k KV cache (24 layers x 4 loops x 16 KV heads x 128d x 4B x 32768)
    std_loop_32k_mib = 24576.0
    ratio_std_loop = std_loop_32k_mib / kv_v5_2_mib

    dec_s2 = ms["diffloop_stage2_base"]["systems_profile"]["decode_128_tok_per_sec"]
    dec_v4 = ms["diffloop_v4_r2"]["systems_profile"]["decode_128_tok_per_sec"]
    dec_v5_h100 = v5_2["systems_profile"]["decode_128_tok_per_sec"]
    dec_lfm = lfm["systems_profile"]["decode_128_tok_per_sec"]
    dec_sar1 = sar1["systems_profile"]["decode_128_tok_per_sec"]

    ext_v4 = ext["models"]["diffloop_v4_r3"]["summary"]
    ext_v5_2 = ext["models"]["diffloop_v5_r2"]["summary"]

    def _code_mean(m: dict[str, Any]) -> float:
        c = m["coding"]
        return (c["humaneval"]["pass_at_1_pct"] + c["jhumaneval"]["pass_at_1_pct"] + c["mbpp"]["pass_at_1_pct"]) / 3.0

    cm_v4 = _code_mean(v4_3)
    cm_v5_2 = _code_mean(v5_2)

    html_doc = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8"><style>{_base_css()}</style></head>
<body>
<div class="canvas">
  <div class="top-hdr">
    <div>
      <div class="eyebrow">0.012T (11.8B) TOKENS PRETRAINING + MULTI-SOURCE POST-TRAINING · ARCHITECTURE EFFICIENCY PROOF</div>
      <h1>新型 Loop SLM（Total 1.97B / Active 0.32B）— 省メモリ・反復深化・0.012T 学習の実測</h1>
      <p class="sub">事前学習わずか 11.8B tokens（約 $339）+ 事後学習（約 $10）の検証機を、10T〜28T 事前学習済みの同級オープンモデルと同一ローカル評価基盤で直接比較。</p>
    </div>
    <div class="badge-box">
      総パラメータ <span class="mono" style="color:#0F172A;">1.97B</span>（GPU常駐 <span class="mono">1.27B</span> / Active <span class="mono" style="color:#1D4ED8;">0.32B</span>）<br>
      事前学習量: <span class="mono">11.8B tokens (0.012T)</span> ｜ 費用: 約<span class="mono">$349</span><br>
      <span style="color:#64748B;">※ 独自アーキテクチャの内部構造・学習レシピ詳細は非公開</span>
    </div>
  </div>

  <div class="kpi-row">
    <div class="kpi-card" style="border-top:3.5px solid #1D4ED8;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#1D4ED8;">0.917 BPB</span>
        <span class="kpi-lbl">同計算量 1B 比較</span>
      </div>
      <div class="kpi-desc">10億tok同一比較で Qwen型 Dense 12層 (<span class="mono">{ja_1b_base:.3f}</span>) を突破。2B単一重み内の反復深化で <span class="mono" style="color:#1D4ED8;font-weight:800;">{s2_gain:+.3f} BPB</span></div>
    </div>

    <div class="kpi-card" style="border-top:3.5px solid #0D9488;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#0D9488;">{kv_v5_2_mib:.0f} MiB</span>
        <span class="kpi-lbl">32k 文脈 KV/状態</span>
      </div>
      <div class="kpi-desc">LFM2.5 (<span class="mono">384 MiB</span>) の <span class="mono" style="font-weight:800;">1/{ratio_lfm:.1f}</span>、Sarashina-1B (<span class="mono">8kで672 MiB</span>) のトークン比 <span class="mono" style="font-weight:800;">1/{ratio_sar1_tok:.0f}</span>。標準4周Loop比 <span class="mono">1/{ratio_std_loop:.0f}</span></div>
    </div>

    <div class="kpi-card" style="border-top:3.5px solid #4338CA;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#4338CA;">36.0% / 25.1%</span>
        <span class="kpi-lbl">BFCL / IFEval</span>
      </div>
      <div class="kpi-desc"><span class="mono">0.012T</span> 学習で BFCL v3 (<span class="mono">36.0%</span>) と Google IFEval (<span class="mono">25.1%</span>) とも 10T級 Sarashina-1B (<span class="mono">20.0% / 21.6%</span>) 超え</div>
    </div>

    <div class="kpi-card" style="border-top:3.5px solid #6D28D9;">
      <div class="kpi-head">
        <span class="kpi-val mono" style="color:#6D28D9;">100/100/80%</span>
        <span class="kpi-lbl">未知 RULER 4k-16k</span>
      </div>
      <div class="kpi-desc">未知マーカー長文検索で <span class="mono">32k</span> まで <span class="mono">100/100/80/30%</span> を回復（前版 <span class="mono">30/20/10/10%</span>・Sarashina-1B 8k上限）</div>
    </div>
  </div>

  <div class="grid-2x2">
    <div class="card">
      <div class="card-title">
        <span>1. 同計算量 1B 事前学習比較 &amp; 2B 同一重み内の反復深化ゲイン</span>
        <span class="card-tag">追加パラメータ 0 で思考深化</span>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;flex:1;min-height:0;align-items:stretch;">
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:7px 9px;display:flex;flex-direction:column;justify-content:space-between;">
          <div style="font-size:11px;font-weight:800;color:#0F172A;">1.0B tok 同一データ・同計算量 (未見 BPB ↓)</div>
          <table class="tbl">
            <thead><tr><th>モデル</th><th>JA ↓</th><th>EN ↓</th></tr></thead>
            <tbody>
              <tr><td>Qwen型 Dense 12層</td><td class="mono">{ja_1b_base:.3f}</td><td class="mono">{en_1b_base:.3f}</td></tr>
              <tr style="background:#EFF6FF;color:#1D4ED8;"><td>本モデル (2周実行)</td><td class="mono" style="font-weight:800;">{ja_1b_p2:.3f}</td><td class="mono" style="font-weight:800;">{colab['en']['diffloop_r2']['bpb']:.3f}</td></tr>
              <tr style="background:#EEF2FF;color:#3730A3;"><td>本モデル (3周実行)</td><td class="mono" style="font-weight:900;">{ja_1b_p3:.3f}</td><td class="mono" style="font-weight:900;">{en_1b_p3:.3f}</td></tr>
            </tbody>
          </table>
          <div class="note-pill" style="background:#EFF6FF;border:1px solid #93C5FD;color:#1E40AF;">
            → Qwen型 12層が 10億tok で届く精度を約 <b>60%</b> の学習量で突破
          </div>
        </div>

        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:6px;padding:7px 9px;display:flex;flex-direction:column;justify-content:space-between;">
          <div style="font-size:11px;font-weight:800;color:#0F172A;">2B (1.97B) 単一重みの反復深化効果 (holdout_ja ↓)</div>
          <table class="tbl">
            <thead><tr><th>反復回数</th><th>Base (32k)</th><th>V5 事後学習</th></tr></thead>
            <tbody>
              <tr><td>1周 (浅層高速)</td><td class="mono">{s2_ja['r1']['bpb_manifest_bpt']:.3f} BPB</td><td class="mono">{v5_ja['r1']['bpb_manifest_bpt']:.3f} BPB</td></tr>
              <tr style="background:#EFF6FF;color:#1D4ED8;"><td>2周 (標準運用)</td><td class="mono" style="font-weight:900;">{s2_ja['r2']['bpb_manifest_bpt']:.3f} BPB</td><td class="mono" style="font-weight:900;">{v5_ja['r2']['bpb_manifest_bpt']:.3f} BPB</td></tr>
              <tr style="background:#EEF2FF;color:#3730A3;"><td>3周 (深思考)</td><td class="mono" style="font-weight:900;">{s2_ja['r3']['bpb_manifest_bpt']:.3f} BPB</td><td class="mono" style="font-weight:900;">{v5_ja['r3']['bpb_manifest_bpt']:.3f} BPB</td></tr>
            </tbody>
          </table>
          <div class="note-pill" style="background:#F0FDFA;border:1px solid #5EEAD4;color:#0F766E;">
            → 同一重みのループ深化で <b>{s2_gain:+.3f} BPB</b>（事後後も <b>{v5_gain:+.3f} BPB</b>）
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>2. 超省メモリ KV/状態キャッシュ (32k) &amp; 単機推論速度</span>
        <span class="card-tag">標準 Loop の長文メモリ爆発を解消</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;flex:1;justify-content:space-between;">
        <div class="note-pill" style="background:#FEF2F2;border:1px solid #FECACA;color:#991B1B;display:flex;justify-content:space-between;align-items:center;white-space:nowrap;">
          <span>標準 4-Loop型 1.4B 理論試算 (24層×4周 @ 32k)</span>
          <span class="mono" style="color:#DC2626;font-weight:900;">24,576 MiB (24.0 GiB · 論文~25GB · {ratio_std_loop:.0f}×)</span>
        </div>
        <div class="bar-row">
          <div class="bar-hdr"><span style="color:#334155;">Sarashina2.2-1B (10T · 8k上限 672 MiB → 32kトークン比換算)</span><span class="mono" style="color:#475569;">~2,688 MiB 相当 (100%基準 · 17.0×)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:100.0%;background:#64748B;"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-hdr"><span style="color:#334155;">LFM2.5-1.2B-Instruct (28T · 32k実測)</span><span class="mono" style="color:#475569;">{kv_lfm_mib:.1f} MiB (2.43×) · {dec_lfm:.1f} tok/s</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{100.0 * kv_lfm_mib / 2688.0:.1f}%;background:#94A3B8;"></div></div>
        </div>
        <div class="bar-row" style="background:#EFF6FF;border-color:#93C5FD;">
          <div class="bar-hdr"><span style="color:#1D4ED8;font-weight:900;">新型 Loop SLM V5 (2周: {kv_v5_2_mib:.0f} MiB / 3周: {kv_v5_3_mib:.0f} MiB @ 32k)</span><span class="mono" style="color:#1D4ED8;font-weight:900;">{kv_v5_2_mib:.1f} MiB (LFM比 1/{ratio_lfm:.1f}, Sarashina比 1/{ratio_sar1_tok:.0f})</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{100.0 * kv_v5_2_mib / 2688.0:.1f}%;background:#1D4ED8;"></div></div>
        </div>
        <div class="note-pill" style="background:#EFF6FF;border:1px solid #BFDBFE;color:#1E3A8A;">
          単機生成速度: RTX 4090 (<span class="mono">{dec_v4:.0f}〜{dec_s2:.0f} tok/s</span>, Base/V4実測) ｜ H100 Eager <span class="mono">{dec_v5_h100:.0f} tok/s</span> (vs LFM2.5 <span class="mono">{dec_lfm:.1f}</span> / Sarashina <span class="mono">{dec_sar1:.1f}</span>)
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>3. 0.012T (11.8B) 事前学習での公式ベンチマーク到達点</span>
        <span class="card-tag">10T〜28T 学習モデルと同条件比較</span>
      </div>
      <div style="display:flex;flex-direction:column;justify-content:space-between;flex:1;min-height:0;">
        <table class="tbl">
          <thead>
            <tr>
              <th>モデル (事前学習トークン量)</th>
              <th>BFCL v3 (500)</th>
              <th>IFEval EN (541)</th>
              <th>RULER NIAH (4k/8k/16k/32k)</th>
              <th>HumanEval / MBPP</th>
            </tr>
          </thead>
          <tbody>
            <tr style="color:#475569;">
              <td>Sarashina2.2-1B (10T · 約850×)</td>
              <td class="mono">20.0%</td>
              <td class="mono">21.6% <span style="font-size:9px;">(23.3)</span></td>
              <td class="mono">10 / 50 / N/A / N/A</td>
              <td class="mono">21.3% / 20.6%</td>
            </tr>
            <tr style="color:#475569;">
              <td>Sarashina2.2-3B (10T · 約850×)</td>
              <td class="mono">20.0%</td>
              <td class="mono">33.8% <span style="font-size:9px;">(37.5)</span></td>
              <td class="mono">100 / 100 / N/A / N/A</td>
              <td class="mono">48.8% / 37.4%</td>
            </tr>
            <tr style="background:#EFF6FF;color:#1D4ED8;">
              <td><b>本モデル V5 (2周)</b> <span class="mono">[0.012T]</span></td>
              <td class="mono" style="font-weight:900;">35.0%</td>
              <td class="mono" style="font-weight:800;">24.8% <span style="font-size:9px;">(26.6)</span></td>
              <td class="mono" style="font-weight:900;">100 / 100 / 80 / 30%</td>
              <td class="mono" style="font-weight:800;">7.9% / 13.2%</td>
            </tr>
            <tr style="background:#EEF2FF;color:#3730A3;">
              <td><b>本モデル V5 (3周)</b> <span class="mono">[0.012T]</span></td>
              <td class="mono" style="font-weight:900;">36.0%</td>
              <td class="mono" style="font-weight:900;">25.1% <span style="font-size:9px;">(26.6)</span></td>
              <td class="mono" style="font-weight:900;">100 / 100 / 80 / 30%</td>
              <td class="mono">6.7% / 12.8%</td>
            </tr>
            <tr style="color:#64748B;background:#F8FAFC;">
              <td><i>参考: LFM2.5-1.2B (28T · 約2,380×)</i></td>
              <td class="mono">79.0%</td>
              <td class="mono">79.7% <span style="font-size:9px;">(81.5)</span></td>
              <td class="mono">100 / 90 / 100 / 90%</td>
              <td class="mono">54.9% / 42.0%</td>
            </tr>
          </tbody>
        </table>
        <div class="note-pill" style="background:#F8FAFC;border:1px solid #CBD5E1;color:#334155;">
          <b>1/850〜1/2,380 の事前学習量</b>のためコード・知識絶対値では 10T〜28T 機に及ばないが、関数呼出・英語IFEval・長文保持では同級10T機を突破。
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>4. V4 → V5 事後学習刷新の成果と課題（ゼロリーク監査済み）</span>
        <span class="card-tag">58,566 eps · leak_count = 0</span>
      </div>
      <div style="display:flex;flex-direction:column;justify-content:space-between;flex:1;min-height:0;gap:5px;">
        <table class="tbl">
          <thead>
            <tr><th>評価項目</th><th>V4 (前版)</th><th>V5 (刷新版)</th><th>変化</th></tr>
          </thead>
          <tbody>
            <tr><td>BFCL v3 公式関数呼出 (500問)</td><td class="mono">26.6%</td><td class="mono" style="color:#1D4ED8;font-weight:900;">36.0% (3周)</td><td class="mono" style="color:#0D9488;font-weight:800;">+9.4 pt</td></tr>
            <tr><td>Code 平均 pass@1 (HE / JHE / MBPP)</td><td class="mono">{cm_v4:.1f}%</td><td class="mono" style="color:#1D4ED8;font-weight:900;">{cm_v5_2:.1f}% (2周)</td><td class="mono" style="color:#0D9488;font-weight:800;">3.6×</td></tr>
            <tr><td>Google IFEval (Strict 指示追従)</td><td class="mono">14.8%</td><td class="mono" style="color:#1D4ED8;font-weight:900;">25.1% (3周)</td><td class="mono" style="color:#0D9488;font-weight:800;">+10.3 pt</td></tr>
            <tr><td>未知マーカー RULER NIAH (4k→32k)</td><td class="mono">30/20/10/10%</td><td class="mono" style="color:#1D4ED8;font-weight:900;">100/100/80/30%</td><td class="mono" style="color:#0D9488;font-weight:800;">+70 pt</td></tr>
            <tr><td>64問外部 Sandbox 不要ツール誤発火率</td><td class="mono">{ext_v4['false_call_rate_on_restraint_pct']:.1f}%</td><td class="mono" style="color:#0D9488;font-weight:900;">{ext_v5_2['false_call_rate_on_restraint_pct']:.1f}%</td><td class="mono" style="color:#0D9488;font-weight:800;">誤呼出 0%</td></tr>
          </tbody>
        </table>
        <div class="note-pill" style="background:#FFFBEB;border:1px solid #F59E0B;color:#92400E;">
          <b>誠実な課題開示</b>: 日本語自然文のメタ拒否や番号崩壊は解消したが、M-IFEval-Ja (<span class="mono">11.6%</span>)・Math-64 (<span class="mono">3.1%</span>)・メール固有名詞ハルシネーションには課題を残す。
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    同一ローカル評価ハーネス (do_sample=False, rep_pen=1.0, 全8ベンチマークゼロリーク監査済) ｜ 独自回路・学習手法の詳細は非公開
  </div>
</div>
</body></html>"""
    return html_doc


def build_full_technical_html(pub: dict[str, Any], eval_v5: dict[str, Any], ext: dict[str, Any]) -> str:
    ms = pub["models"]
    v4_2 = ms["diffloop_v4_r2"]
    v4_3 = ms["diffloop_v4_r3"]
    v5_sft = ms["diffloop_v5_sft"]
    v5_2 = ms["diffloop_v5_r2"]
    v5_3 = ms["diffloop_v5_r3"]
    s2b = ms["diffloop_stage2_base"]
    sar1 = ms["sarashina22_1b_instruct"]
    sar3 = ms["sarashina22_3b_instruct"]
    lfm = ms["lfm25_1b2_instruct"]

    def _cm(m: dict[str, Any]) -> float:
        c = m["coding"]
        return (c["humaneval"]["pass_at_1_pct"] + c["jhumaneval"]["pass_at_1_pct"] + c["mbpp"]["pass_at_1_pct"]) / 3.0

    prog_rows = [
        ("BFCL v3 Overall (500)", 26.6, 33.2, 35.0, 36.0, 100.0),
        ("BFCL Simple (100)", 34.0, 44.0, 50.0, 51.0, 100.0),
        ("BFCL Multiple (100)", 29.0, 42.0, 49.0, 52.0, 100.0),
        ("Coding Mean pass@1", _cm(v4_2), _cm(v5_sft), _cm(v5_2), _cm(v5_3), 25.0),
        ("Google IFEval Prompt Strict", 12.8, 23.1, 24.8, 25.1, 40.0),
        ("RULER 8k Unseen NIAH", 10.0, 100.0, 100.0, 100.0, 100.0),
    ]

    prog_html: list[str] = []
    for title, val4, valsft, val2, val3, scale_max in prog_rows:
        w4 = min(100.0, 100.0 * val4 / scale_max)
        w2 = min(100.0, 100.0 * val2 / scale_max)
        w3 = min(100.0, 100.0 * val3 / scale_max)
        prog_html.append(
            f"""<div class="bar-row">
              <div class="bar-hdr">
                <span>{html.escape(title)}</span>
                <span class="mono" style="color:#1D4ED8;">V4 {val4:.1f}% → SFT {valsft:.1f}% → V5 R=2 {val2:.1f}% / R=3 {val3:.1f}%</span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
                <div class="bar-track" title="V4"><div class="bar-fill" style="width:{w4:.1f}%;background:#94A3B8;"></div></div>
                <div class="bar-track" title="V5"><div class="bar-fill" style="width:{max(w2, w3):.1f}%;background:#1D4ED8;"></div></div>
              </div>
            </div>"""
        )

    h_rows = {r["label"]: r["holdouts"] for r in eval_v5["holdout_table"]}
    s2_ja = h_rows["Stage-2 (32k) Base"]["holdout_ja"]
    v5_ja = h_rows["Post-4 V5 Consolidated Final"]["holdout_ja"]
    s2_pk = eval_v5["long_context_32k"]["Stage-2 (32k) Base"]["passkey_retrieval"]["32768"]["token_top1_acc_pct"]
    v5_pk = eval_v5["long_context_32k"]["Post-4 V5 Consolidated Final"]["passkey_retrieval"]["32768"]["token_top1_acc_pct"]

    ext_v4 = ext["models"]["diffloop_v4_r3"]["summary"]
    ext_v5_2 = ext["models"]["diffloop_v5_r2"]["summary"]
    ext_v5_3 = ext["models"]["diffloop_v5_r3"]["summary"]

    m_r2 = eval_v5["math_cot_comparison"]["V5 Post-4 (@ R=2)"]
    m_r3 = eval_v5["math_cot_comparison"]["V5 Post-4 (@ R=3)"]

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8"><style>{_base_css()}</style></head>
<body>
<div class="canvas">
  <div class="top-hdr">
    <div>
      <div class="eyebrow">DIFFLOOPLM V2-MOE (1.970B) · POST-TRAINING V5 MULTI-LLM TECHNICAL REPORT &amp; MODEL CARD SUMMARY</div>
      <h1>DiffLoopLM v2-MoE (V5 Multi-LLM) — Complete Ablation &amp; Public Benchmark Suite</h1>
      <p class="sub">AsymDiff + Wide-128 Gated TALA-MLA + FoX (-80 EOS Reset) | 2 Stem (+CausalEngram v2 0.699B) + 4 MoE Core (24E Top-2+Shared) × R∈{{1,2,3}} + 2 Tail | Diff-AttnRes</p>
    </div>
    <div class="badge-box">
      Total: <span class="mono">1,969.7M</span> | GPU Core: <span class="mono">1,270.6M</span> | Active/pass: <span class="mono" style="color:#1D4ED8;">319.0M</span><br>
      Pretrain: <span class="mono">11.76B (0.012T, $339)</span> | V5 PostTrain: <span class="mono">15.18M sup tok ($10)</span><br>
      Zero-Leak Audit: <span class="mono" style="color:#0D9488;">0 leaks / 58,003 SFT + 640 RLVR</span>
    </div>
  </div>

  <div class="grid-2x2">
    <div class="card">
      <div class="card-title">
        <span>1. V4 → V5 SFT → V5 Final (Balanced TIES + MOPD)</span>
        <span class="card-tag">Gray=V4 | Blue=V5</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;flex:1;justify-content:space-between;">
        {''.join(prog_html)}
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>2. Official Public Standard Benchmarks (Identical Local Greedy Eval)</span>
        <span class="card-tag">do_sample=False, rep_pen=1.0</span>
      </div>
      <div style="display:flex;flex-direction:column;justify-content:space-between;flex:1;min-height:0;">
        <table class="tbl">
          <thead>
            <tr>
              <th>Model (Pretrain Tokens)</th>
              <th>BFCL v3</th>
              <th>HE / JHE / MBPP</th>
              <th>IFEval EN</th>
              <th>M-IFEval-Ja</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Stage-2 32k Base (0.012T)</td><td class="mono">—</td><td class="mono">{s2b['coding']['humaneval']['pass_at_1_pct']:.1f}% / — / —</td><td class="mono">—</td><td class="mono">—</td></tr>
            <tr><td>V4 Agentic @ R=2 (0.012T)</td><td class="mono">26.6%</td><td class="mono">1.2 / 1.2 / 4.3%</td><td class="mono">12.8% (13.9)</td><td class="mono">11.6% (14.5)</td></tr>
            <tr><td>V4 Agentic @ R=3 (0.012T)</td><td class="mono">26.6%</td><td class="mono">1.8 / 1.2 / 4.3%</td><td class="mono">14.8% (15.2)</td><td class="mono">12.2% (15.7)</td></tr>
            <tr><td>V5 SFT @ R=2 (0.012T)</td><td class="mono">33.2%</td><td class="mono">6.7 / 3.7 / 10.9%</td><td class="mono">23.1% (25.7)</td><td class="mono">10.5% (12.2)</td></tr>
            <tr style="background:#EFF6FF;color:#1D4ED8;"><td><b>V5 Final @ R=2</b> (0.012T)</td><td class="mono" style="font-weight:900;">35.0%</td><td class="mono" style="font-weight:900;">7.9 / 4.9 / 13.2%</td><td class="mono" style="font-weight:800;">24.8% (26.6)</td><td class="mono" style="font-weight:800;">11.6% (13.4)</td></tr>
            <tr style="background:#EEF2FF;color:#3730A3;"><td><b>V5 Final @ R=3</b> (0.012T)</td><td class="mono" style="font-weight:900;">36.0%</td><td class="mono" style="font-weight:800;">6.7 / 3.7 / 12.8%</td><td class="mono" style="font-weight:900;">25.1% (26.6)</td><td class="mono">10.5% (12.2)</td></tr>
            <tr style="color:#475569;"><td>Sarashina2.2-1B (10T)</td><td class="mono">20.0%</td><td class="mono">21.3 / 18.9 / 20.6%</td><td class="mono">21.6% (23.3)</td><td class="mono">15.7% (18.6)</td></tr>
            <tr style="color:#475569;"><td>Sarashina2.2-3B (10T)</td><td class="mono">20.0%</td><td class="mono">48.8 / 42.1 / 37.4%</td><td class="mono">33.8% (37.5)</td><td class="mono">19.2% (25.0)</td></tr>
            <tr style="color:#475569;"><td>LFM2.5-1.2B (28T)</td><td class="mono">79.0%</td><td class="mono">54.9 / 39.0 / 42.0%</td><td class="mono">79.7% (81.5)</td><td class="mono">35.5% (39.0)</td></tr>
          </tbody>
        </table>
        <div class="note-pill" style="background:#EFF6FF;border:1px solid #93C5FD;color:#1E40AF;">
          Stage 2+3 RLVR+MOPD lifted <b>V5 SFT → V5 Final</b> across BFCL (<span class="mono">33.2→36.0%</span>), Code Mean (<span class="mono">7.1→8.7%</span>), and IFEval EN (<span class="mono">23.1→25.1%</span>).
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>3. Zero-Shot Unseen RULER NIAH &amp; 32k KV Footprint</span>
        <span class="card-tag">12-Format 8k Anchors</span>
      </div>
      <div style="display:flex;flex-direction:column;justify-content:space-between;flex:1;min-height:0;">
        <table class="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th>4k</th>
              <th>8k</th>
              <th>16k</th>
              <th>32k</th>
              <th>32k KV/State Cache</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Stage-2 Base (@ R=2)</td><td class="mono">90%</td><td class="mono">40%</td><td class="mono">60%</td><td class="mono">20%</td><td class="mono">158.0 MiB</td></tr>
            <tr><td>V4 Agentic (@ R=2 / R=3)</td><td class="mono">30%</td><td class="mono">10/20%</td><td class="mono">10%</td><td class="mono">10%</td><td class="mono">158.0 / 204.0 MiB</td></tr>
            <tr style="background:#EFF6FF;color:#1D4ED8;"><td><b>V5 SFT &amp; Final (@ R=2/R=3)</b></td><td class="mono" style="font-weight:900;">100%</td><td class="mono" style="font-weight:900;">100%</td><td class="mono" style="font-weight:900;">80%</td><td class="mono" style="font-weight:900;">30%</td><td class="mono" style="font-weight:900;">158.0 / 204.0 MiB</td></tr>
            <tr style="color:#475569;"><td>Sarashina2.2-1B (8k max)</td><td class="mono">10%</td><td class="mono">50%</td><td class="mono">N/A</td><td class="mono">N/A</td><td class="mono">672.0 MiB (@8k)</td></tr>
            <tr style="color:#475569;"><td>LFM2.5-1.2B (32k)</td><td class="mono">100%</td><td class="mono">90%</td><td class="mono">100%</td><td class="mono">90%</td><td class="mono">384.1 MiB</td></tr>
          </tbody>
        </table>
        <div class="note-pill" style="background:#F0FDFA;border:1px solid #5EEAD4;color:#0F766E;">
          V5 Split at R=2/R=3: <b>4k:</b> 100% JA / 100% EN · <b>8k:</b> 100% JA / 100% EN · <b>16k:</b> 60% JA / 100% EN · <b>32k:</b> 20% JA / 40% EN. PK Passkey Top-1: <b>{v5_pk:.1f}%</b> (vs Base {s2_pk:.1f}%).
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>4. Frozen 64-Task External, Internal Holdouts &amp; Honest Trade-Offs</span>
        <span class="card-tag">H100 NVL ($10.06 · 10,754s Train)</span>
      </div>
      <div style="display:flex;flex-direction:column;justify-content:space-between;flex:1;min-height:0;gap:5px;">
        <table class="tbl">
          <thead>
            <tr><th>Metric / Benchmark</th><th>Stage-2 Base</th><th>V4 Final</th><th>V5 @ R=2</th><th>V5 @ R=3</th></tr>
          </thead>
          <tbody>
            <tr><td>holdout_ja BPB (R=1/2/3)</td><td class="mono">{s2_ja['r1']['bpb_manifest_bpt']:.3f}/{s2_ja['r2']['bpb_manifest_bpt']:.3f}/{s2_ja['r3']['bpb_manifest_bpt']:.3f}</td><td class="mono">0.937/0.845/0.844</td><td class="mono" colspan="2" style="text-align:center;">{v5_ja['r1']['bpb_manifest_bpt']:.3f} / {v5_ja['r2']['bpb_manifest_bpt']:.3f} / {v5_ja['r3']['bpb_manifest_bpt']:.3f}</td></tr>
            <tr><td>Frozen-64 Tool-Aug Overall</td><td class="mono">—</td><td class="mono">12.5% / 14.1%</td><td class="mono">{ext_v5_2['tools_overall_64_pct']:.1f}%</td><td class="mono" style="font-weight:800;">{ext_v5_3['tools_overall_64_pct']:.1f}%</td></tr>
            <tr><td>Frozen-64 Restraint / False Call</td><td class="mono">—</td><td class="mono">{ext_v4['tools_D_restraint_pass_pct']:.1f}% / {ext_v4['false_call_rate_on_restraint_pct']:.1f}%</td><td class="mono" style="color:#0D9488;font-weight:800;">{ext_v5_2['tools_D_restraint_pass_pct']:.1f}% / 0.0%</td><td class="mono" style="color:#0D9488;font-weight:800;">{ext_v5_3['tools_D_restraint_pass_pct']:.1f}% / 0.0%</td></tr>
            <tr><td>64-Problem Math CoT (Hygiene)</td><td class="mono">1.6% (100%)</td><td class="mono">15.6% / 18.8%</td><td class="mono">{m_r2['overall_acc_pct']:.1f}% ({m_r2['tag_hygiene_ok_pct']:.0f}%)</td><td class="mono">{m_r3['overall_acc_pct']:.1f}% ({m_r3['tag_hygiene_ok_pct']:.0f}%)</td></tr>
          </tbody>
        </table>
        <div class="note-pill" style="background:#FFFBEB;border:1px solid #F59E0B;color:#92400E;">
          <b>Engineering Trade-offs</b>: Compressing sandbox synthetics &amp; CoT (5.2% tok) lowered Math-64 &amp; Frozen-64 Cat A/D; M-IFEval-Ja (11.6%) lags EN IFEval due to EN-heavy IF data.
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    DiffLoopLM v2-MoE V5 Release Package ｜ H100 Base SHA256 Verified (4/4 Read-Only) ｜ Peak Stage VRAM: 33.47 / 17.94 / 19.50 GiB ｜ Eval: 23.3 min
  </div>
</div>
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 2400x1520 (@2x) V5 release figures via headless Edge (--disable-gpu).")
    ap.add_argument("--pub-json", default=str(ROOT / "runs" / "public_release_benchmarks_v2_v5" / "public_benchmark_results.json"))
    ap.add_argument("--v5-eval-json", default=str(ROOT / "runs" / "diffloop_2b_posttrain_v5_multillm" / "final_2b_evaluation_results.json"))
    ap.add_argument("--ext-json", default=str(ROOT / "runs" / "external_slm_benchmark_v3_v5" / "benchmark_results.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "public_release_package_v1" / "figures"))
    ap.add_argument("--copy-to-dir", default="")
    args = ap.parse_args()

    pub = json.loads(Path(args.pub_json).read_text(encoding="utf-8"))
    eval_v5 = json.loads(Path(args.v5_eval_json).read_text(encoding="utf-8"))
    ext = json.loads(Path(args.ext_json).read_text(encoding="utf-8"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    browser = _find_browser()

    teaser_html = build_ip_redacted_teaser_html(pub, eval_v5, ext)
    assert_no_ip_leaks_v5(teaser_html)
    print(f"[IP Guard] Passed! 0 leaks across {len(FORBIDDEN_IP_TERMS_V5)} protected terms.", flush=True)
    p_teaser = out_dir / "teaser_2b_v5_ip_redacted.png"
    sz1 = render_html_to_exact_2x_png(browser, teaser_html, p_teaser, css_w=1200, css_h=760)
    print(f"[Rendered] {p_teaser} -> {sz1[0]}x{sz1[1]} px ({p_teaser.stat().st_size:,} B)", flush=True)

    tech_html = build_full_technical_html(pub, eval_v5, ext)
    p_tech = out_dir / "benchmark_2b_v5_full_technical.png"
    sz2 = render_html_to_exact_2x_png(browser, tech_html, p_tech, css_w=1200, css_h=760)
    print(f"[Rendered] {p_tech} -> {sz2[0]}x{sz2[1]} px ({p_tech.stat().st_size:,} B)", flush=True)

    if args.copy_to_dir:
        cdir = Path(args.copy_to_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p_teaser, cdir / p_teaser.name)
        shutil.copy2(p_tech, cdir / p_tech.name)
        print(f"[Copied] Both PNGs -> {cdir}", flush=True)


if __name__ == "__main__":
    main()
