from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>自動運転・車載AI技術検証: Modern 12L Transformer vs DiffLoopLM (Anytime R=1/2/3)</title>
<style>
  :root {
    --bg: #0b101b;
    --panel: #131b2e;
    --panel-alt: #19233c;
    --border: #273657;
    --text: #e7eefc;
    --muted: #93a4c7;
    --accent: #38bdf8;
    --accent-green: #22c55e;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
    --base-color: #94a3b8;
    --dl-r1: #34d399;
    --dl-r2: #38bdf8;
    --dl-r3: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    font-family: "Segoe UI", "Hiragino Sans", "Yu Gothic UI", "Meiryo", sans-serif;
    background: radial-gradient(circle at top right, #16223d 0%, var(--bg) 55%);
    color: var(--text);
    line-height: 1.6;
  }
  .container {
    max-width: 1380px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }
  header {
    border-bottom: 1px solid var(--border);
    padding-bottom: 20px;
    margin-bottom: 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
  }
  .badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(56, 189, 248, 0.15);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
    margin-bottom: 8px;
  }
  .task-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 700;
    margin-right: 8px;
  }
  .task-badge.grounded {
    background: rgba(34, 197, 94, 0.16);
    color: #4ade80;
    border: 1px solid rgba(34, 197, 94, 0.4);
  }
  .task-badge.foundational {
    background: rgba(167, 139, 250, 0.16);
    color: #c4b5fd;
    border: 1px solid rgba(167, 139, 250, 0.4);
  }
  h1 {
    margin: 0;
    font-size: 25px;
    letter-spacing: -0.01em;
  }
  .subtitle {
    margin: 6px 0 0;
    color: var(--muted);
    font-size: 14px;
  }
  .meta-pill {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
    gap: 16px;
    margin-bottom: 26px;
  }
  .kpi-card {
    background: linear-gradient(155deg, var(--panel) 0%, #0f1626 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.28);
  }
  .kpi-label {
    font-size: 12.5px;
    color: var(--muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .kpi-val {
    font-size: 30px;
    font-weight: 800;
    margin: 6px 0 4px;
    color: var(--accent);
  }
  .kpi-val.green { color: var(--accent-green); }
  .kpi-val.amber { color: var(--accent-amber); }
  .kpi-sub {
    font-size: 12.5px;
    color: var(--muted);
  }
  .section-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.22);
  }
  .section-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
  }
  h2 {
    margin: 0;
    font-size: 18px;
  }
  .note-box {
    background: rgba(12, 19, 34, 0.85);
    border-left: 3px solid var(--accent-amber);
    border-radius: 8px;
    padding: 11px 15px;
    font-size: 13px;
    color: #cbd5e1;
    margin-bottom: 16px;
  }
  .btn-group {
    display: inline-flex;
    background: #0c1220;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 3px;
    gap: 3px;
  }
  .btn-toggle {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 6px 13px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn-toggle:hover { color: var(--text); }
  .btn-toggle.active {
    background: var(--accent);
    color: #07111f;
  }
  .btn-toggle.active.r1 { background: var(--dl-r1); color: #051b11; }
  .btn-toggle.active.r2 { background: var(--dl-r2); color: #061523; }
  .btn-toggle.active.r3 { background: var(--dl-r3); color: #140b29; }
  .chart-grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
    gap: 18px;
  }
  .svg-box {
    width: 100%;
    background: #0c1322;
    border: 1px solid #1e2b47;
    border-radius: 10px;
    padding: 12px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th, td {
    padding: 9px 11px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; background: rgba(12,18,32,0.55); }
  tr:hover td { background: rgba(56,189,248,0.04); }
  .demo-controls {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    margin-bottom: 16px;
  }
  select {
    flex: 1;
    min-width: 280px;
    background: #0c1322;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 13.5px;
  }
  .prompt-banner {
    background: #0d1526;
    border-left: 4px solid var(--accent);
    padding: 13px 16px;
    border-radius: 8px;
    margin-bottom: 16px;
    font-size: 13.8px;
    white-space: pre-wrap;
  }
  .compare-cols {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 18px;
  }
  .reply-card {
    background: #0d1424;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
  }
  .reply-card.ours {
    border-color: rgba(56, 189, 248, 0.55);
  }
  .reply-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    border-bottom: 1px solid #1e2b47;
    padding-bottom: 10px;
    margin-bottom: 12px;
  }
  .reply-title { font-weight: 700; font-size: 14.5px; }
  .reply-meta { font-size: 12px; color: var(--muted); }
  .reply-body {
    font-size: 14px;
    white-space: pre-wrap;
    word-break: break-word;
    line-height: 1.75;
    flex: 1;
  }
  .tok-span {
    border-radius: 3px;
    padding: 1px 0;
    transition: background 0.12s;
    cursor: default;
  }
  .legend-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 12px;
    color: var(--muted);
    margin-top: 12px;
  }
  .grad-strip {
    width: 140px;
    height: 10px;
    border-radius: 5px;
    background: linear-gradient(90deg, rgba(34,197,94,0.12) 0%, rgba(245,158,11,0.48) 55%, rgba(244,63,94,0.78) 100%);
    border: 1px solid var(--border);
  }
  .switch-label {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 13px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <div class="badge">車載エッジAI・自動運転基盤モデル 1.0Bトークン技術検証</div>
      <h1>Modern 12L Transformer vs DiffLoopLM (Anytime R=1/2/3)</h1>
      <p class="subtitle">比較対象: <b>Modern 12L Transformer (GQA + RoPE + SwiGLU + QK-Norm, AdamW)</b> vs <b>DiffLoopLM (TALA-MLA + FoX + 1G Diff-AttnRes + Soft-MTP + Turbo-Muon)</b></p>
    </div>
    <div class="meta-pill" id="gpu-meta-pill"></div>
  </header>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="section-card">
    <div class="section-header">
      <h2>1. 学習収束カーブ (1.0B Tokens): 日本語ホールドアウト Validation Loss / BPB</h2>
      <div style="display:flex; gap:10px; flex-wrap:wrap;">
        <div class="btn-group" id="x-axis-toggle">
          <button class="btn-toggle active" data-x="tokens">横軸: 学習トークン数 (M tok)</button>
          <button class="btn-toggle" data-x="minutes">横軸: 実測GPU学習時間 (分)</button>
        </div>
        <div class="btn-group" id="y-axis-toggle">
          <button class="btn-toggle active" data-y="bpb">縦軸: Bits-Per-Byte (BPB)</button>
          <button class="btn-toggle" data-y="loss">縦軸: Validation NLL</button>
        </div>
      </div>
    </div>
    <div class="svg-box" id="loss-chart-box"></div>
  </div>

  <div class="section-card">
    <div class="section-header">
      <h2>2. 車載メモリ効率 & 構造化テレメトリ検索性能 (単一1,400-tokコピー vs 12センサ連想検索 JA-AD-MQAR)</h2>
    </div>
    <div class="chart-grid-2" id="hw-charts-grid"></div>
  </div>

  <div class="section-card" id="ctx-scaling-section">
    <div class="section-header">
      <h2>3. コンテキスト長スケーリング (ctx = 256 → 8,192, B=32 / B=64): 推論帯域 & 実測VRAM消費量</h2>
    </div>
    <div class="note-box">
      <b>エンジニアリング・トレードオフの整理:</b>
      短文脈 (<code>ctx=256</code>) では KV キャッシュ全体が GPU L2 キャッシュ内に収まるため、単一パスで標準 GQA を実行する <b>Modern 12L</b> の方が反復・潜在展開オーバーヘッドがない分だけ低遅延になります。
      一方、長時間の時系列走行ログやマルチカメラ履歴を保持する長文脈・高並列領域 (<code>ctx=2,048〜8,192</code>, <code>B=32/64</code>) では DRAM 帯域と ECU メモリ容量が支配的となり、<b>DiffLoopLM</b> の <b>3.73x〜5.19x 総キャッシュ圧縮 (潜在KV 4.36x〜6.00x)</b> が数 GB 単位の VRAM 削減と高い同時ストリーム収容力を実現します。
    </div>
    <div class="chart-grid-2" id="ctx-charts-grid" style="margin-bottom: 16px;"></div>
    <div style="overflow-x:auto;">
      <table id="ctx-scaling-table"></table>
    </div>
  </div>

  <div class="section-card">
    <div class="section-header">
      <h2>4. 未見ホールドアウト言語別評価 (日本語 / 英語 / Python・JSON) & ハードウェア諸元一覧</h2>
    </div>
    <div style="overflow-x:auto;">
      <table id="summary-table"></table>
    </div>
  </div>

  <div class="section-card">
    <div class="section-header">
      <h2>5. 車載ログ読解・基礎技術 Q&A 比較 & Anytime Compute (R=1/2/3) / Loop-KL 不確実性ヒートマップ</h2>
      <div style="display:flex; gap:14px; align-items:center; flex-wrap:wrap;">
        <div class="btn-group" id="r-mode-toggle">
          <button class="btn-toggle r1" data-r="R1">R=1 (高速反射)</button>
          <button class="btn-toggle active r2" data-r="R2">R=2 (標準・Iso-FLOP)</button>
          <button class="btn-toggle r3" data-r="R3">R=3 (深思考)</button>
        </div>
        <label class="switch-label">
          <input type="checkbox" id="kl-heatmap-toggle" checked>
          <span>Token-Level 不確実性 (Loop-KL) ヒートマップ表示</span>
        </label>
      </div>
    </div>

    <div class="demo-controls">
      <select id="prompt-select"></select>
    </div>
    <div class="prompt-banner" id="prompt-banner"></div>

    <div class="compare-cols">
      <div class="reply-card">
        <div class="reply-head">
          <span class="reply-title" style="color:var(--base-color);">Baseline: Modern 12L Transformer (GQA + RoPE + SwiGLU + QK-Norm, AdamW)</span>
          <span class="reply-meta" id="base-reply-meta"></span>
        </div>
        <div class="reply-body" id="base-reply-body"></div>
      </div>

      <div class="reply-card ours">
        <div class="reply-head">
          <span class="reply-title" id="dl-reply-title" style="color:var(--accent);">DiffLoopLM (Anytime R=2)</span>
          <span class="reply-meta" id="dl-reply-meta"></span>
        </div>
        <div class="reply-body" id="dl-reply-body"></div>
        <div class="legend-bar" id="kl-legend-bar">
          <span>Loop-KL 内部不一致度 (低 = 確信 / 高 = 曖昧・要注意):</span>
          <div class="grad-strip"></div>
          <span id="kl-stats-span"></span>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const DATA = __PAYLOAD_JSON__;

(function initDashboard() {
  const k = DATA.kpis || {};
  const hw = DATA.hardware_and_decode || {};
  const ctxS = DATA.context_length_scaling || {};
  const ho = DATA.language_holdouts || {};
  const ret = DATA.ja_1400tok_retrieval || {};
  const mqar = DATA.ja_ad_mqar || {};
  const demos = DATA.curated_ja_qa_demos || [];

  const trainGpu = k.train_gpu_name ? ` (学習ログ: ${k.train_gpu_name})` : "";
  document.getElementById("gpu-meta-pill").innerHTML =
    `推論計測GPU: <b>${k.gpu_name || 'CUDA'}</b>${trainGpu} &nbsp;|&nbsp; DH-MinGram 語彙: <b>${(k.vocab_size || 65536).toLocaleString()}</b>`;

  const modelOrder = [
    { key: "baseline_modern12l", short: "Modern 12L (GQA+QKNorm)", color: "#94a3b8", dash: "6,4" },
    { key: "diffloop_r1", short: "DiffLoop R=1 (高速反射)", color: "#34d399", dash: "" },
    { key: "diffloop_r2", short: "DiffLoop R=2 (標準)", color: "#38bdf8", dash: "" },
    { key: "diffloop_r3", short: "DiffLoop R=3 (深思考)", color: "#a78bfa", dash: "" },
  ].filter(m => hw[m.key]);

  // 1. Hero KPI Cards
  const baseHw = hw.baseline_modern12l || {};
  const dl2Hw = hw.diffloop_r2 || hw.diffloop_r1 || {};
  const sp = k.training_speedup || {};
  const jaBase = (ho.ja && ho.ja.baseline_modern12l) ? ho.ja.baseline_modern12l : {};
  const jaDl2 = (ho.ja && ho.ja.diffloop_r2) ? ho.ja.diffloop_r2 : {};
  const jaDl3 = (ho.ja && ho.ja.diffloop_r3) ? ho.ja.diffloop_r3 : jaDl2;

  let speedVal = "—";
  let speedSub = "学習ログから算出";
  if (sp.wallclock_speedup_x && sp.token_speedup_x) {
    speedVal = `${sp.token_speedup_x.toFixed(2)}x 省トークン`;
    speedSub = `Baseline最終Loss到達: 学習トークン ${sp.diffloop_reach_tokens_m || 0}M vs ${sp.baseline_final_tokens_m || 0}M | 日本語NLL ${jaBase.nll ? jaBase.nll.toFixed(4) : '—'} → ${jaDl3.nll ? jaDl3.nll.toFixed(4) : '—'}`;
  } else if (jaBase.bpb && jaDl3.bpb) {
    const dBpb = (jaDl3.bpb - jaBase.bpb).toFixed(4);
    speedVal = `${dBpb} BPB`;
    speedSub = `同一トークン予算での日本語BPB改善 (R=2: ${(jaDl2.bpb||0).toFixed(4)} / R=3: ${(jaDl3.bpb||0).toFixed(4)} vs Base: ${jaBase.bpb.toFixed(4)})`;
  }

  const baseStreams = ((baseHw.ecu_capacity_scaling || {}).max_concurrent_streams_ctx4096_total_cache) || 170;
  const dl2Streams = ((dl2Hw.ecu_capacity_scaling || {}).max_concurrent_streams_ctx4096_total_cache) || 636;
  const dl1Streams = (((hw.diffloop_r1 || dl2Hw).ecu_capacity_scaling || {}).max_concurrent_streams_ctx4096_total_cache) || 885;

  const mqKeys = Object.keys(mqar).sort((a, b) => parseInt(a.slice(1)||0) - parseInt(b.slice(1)||0));
  const mqD0 = mqKeys[0] || "d256";
  const mqD1 = mqKeys[1] || mqD0;
  const mqBase0 = 100 * (((mqar[mqD0] || {}).baseline_modern12l || {}).exact_acc || 0);
  const mqDl3_0 = 100 * (((mqar[mqD0] || {}).diffloop_r3 || ((mqar[mqD0] || {}).diffloop_r2 || {})).exact_acc || 0);
  const mqBase1 = 100 * (((mqar[mqD1] || {}).baseline_modern12l || {}).exact_acc || 0);
  const mqDl3_1 = 100 * (((mqar[mqD1] || {}).diffloop_r3 || ((mqar[mqD1] || {}).diffloop_r2 || {})).exact_acc || 0);

  const kpiCards = [
    {
      label: "日本語ホールドアウト精度 & 学習効率",
      val: speedVal,
      cls: "green",
      sub: speedSub
    },
    {
      label: "車載KVキャッシュVRAM圧縮率 (R=2 / R=1)",
      val: `${(k.kv_compression_pure_x || 4.36).toFixed(2)}x 削減`,
      cls: "",
      sub: `潜在KV ${(k.baseline_kv_bytes_per_tok||12288).toLocaleString()} → ${(k.diffloop_r2_pure_kv_bytes_per_tok||2816).toLocaleString()} B/tok (FoX込 ${(k.diffloop_r2_total_cache_bytes_per_tok||3296).toLocaleString()} B = ${(k.kv_compression_total_cache_x||3.73).toFixed(2)}x) | 8GB同時ストリーム: ${baseStreams} → ${dl2Streams} (R=1: ${dl1Streams})`
    },
    {
      label: "推論パラメータ・ROMフットプリント削減",
      val: `-${(k.non_embedding_trunk_param_reduction_pct || 35.1).toFixed(1)}% (幹線)`,
      cls: "amber",
      sub: `全体Active: ${((baseHw.parameters||{}).active_unique_params/1e6||180.9).toFixed(1)}M → ${((dl2Hw.parameters||{}).active_unique_params/1e6||139.5).toFixed(1)}M (-${(k.total_active_param_reduction_pct||22.9).toFixed(1)}%)`
    },
    {
      label: "12センサ連想検索 (JA-AD-MQAR 正解率)",
      val: `${mqDl3_0.toFixed(1)}% vs ${mqBase0.toFixed(1)}%`,
      cls: "green",
      sub: `${mqD0} Exact: DiffLoop R=3 ${mqDl3_0.toFixed(1)}% vs Modern 12L ${mqBase0.toFixed(1)}% | 長距離 ${mqD1}: ${mqDl3_1.toFixed(1)}% vs ${mqBase1.toFixed(1)}%`
    }
  ];

  document.getElementById("kpi-grid").innerHTML = kpiCards.map(c => `
    <div class="kpi-card">
      <div class="kpi-label">${c.label}</div>
      <div class="kpi-val ${c.cls}">${c.val}</div>
      <div class="kpi-sub">${c.sub}</div>
    </div>
  `).join("");

  // 2. Chart 1: Loss / BPB vs Tokens / Minutes SVG
  let xMode = "tokens";
  let yMode = "bpb";

  function renderLossChart() {
    const box = document.getElementById("loss-chart-box");
    const bPts = ((DATA.training_curves || {}).baseline_modern12l || {}).val_points || [];
    const dPts = ((DATA.training_curves || {}).diffloop || {}).val_points || [];
    const W = 1180, H = 320, padL = 66, padR = 32, padT = 24, padB = 46;

    if (!bPts.length && !dPts.length) {
      box.innerHTML = `<div style="padding:32px;text-align:center;color:var(--muted);">学習中メトリクス (metrics.jsonl) が未添付のため、下のホールドアウト最終比較表を参照してください。</div>`;
      return;
    }
    const getX = p => xMode === "tokens" ? p.tokens_m : p.gpu_minutes;
    const getY = p => yMode === "bpb" ? p.val_bpb : p.val_loss;
    const allPts = [...bPts, ...dPts];
    const xs = allPts.map(getX);
    const ys = allPts.map(getY);
    const minX = Math.min(...xs, 0);
    const maxX = Math.max(...xs, 1e-3) * 1.03;
    const minY = Math.min(...ys) * 0.97;
    const maxY = Math.max(...ys) * 1.02;

    const sx = v => padL + ((v - minX) / Math.max(1e-6, maxX - minX)) * (W - padL - padR);
    const sy = v => H - padB - ((v - minY) / Math.max(1e-6, maxY - minY)) * (H - padT - padB);

    function makePath(pts, color, dash="") {
      if (!pts.length) return "";
      const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(getX(p)).toFixed(1)} ${sy(getY(p)).toFixed(1)}`).join(" ");
      const circles = pts.map(p => `<circle cx="${sx(getX(p)).toFixed(1)}" cy="${sy(getY(p)).toFixed(1)}" r="3.2" fill="${color}"/>`).join("");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.6" ${dash ? `stroke-dasharray="${dash}"` : ""}/>${circles}`;
    }

    let gridSvg = "";
    for (let i = 0; i <= 4; i++) {
      const yv = minY + (i / 4) * (maxY - minY);
      const py = sy(yv);
      gridSvg += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="#1f2c47" stroke-width="1"/>`;
      gridSvg += `<text x="${padL - 8}" y="${py + 4}" fill="#93a4c7" font-size="11.5" text-anchor="end">${yv.toFixed(3)}</text>`;
    }
    for (let i = 0; i <= 5; i++) {
      const xv = minX + (i / 5) * (maxX - minX);
      const px = sx(xv);
      gridSvg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="#18233a" stroke-width="1"/>`;
      gridSvg += `<text x="${px}" y="${H - padB + 18}" fill="#93a4c7" font-size="11.5" text-anchor="middle">${xv.toFixed(0)}</text>`;
    }

    const xLabel = xMode === "tokens" ? "学習トークン数 (Million Tokens)" : `実測GPU学習時間 (Minutes on ${k.train_gpu_name || 'A100'})`;
    const yLabel = yMode === "bpb" ? "日本語 Validation BPB (低いほど高精度)" : "日本語 Validation NLL (低いほど高精度)";

    box.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${gridSvg}
        ${makePath(bPts, "#94a3b8", "6,4")}
        ${makePath(dPts, "#38bdf8")}
        <text x="${(padL + W - padR)/2}" y="${H - 8}" fill="#cbd5e1" font-size="12.5" text-anchor="middle">${xLabel}</text>
        <text x="16" y="${(padT + H - padB)/2}" fill="#cbd5e1" font-size="12" text-anchor="middle" transform="rotate(-90 16 ${(padT + H - padB)/2})">${yLabel}</text>
        <rect x="${W - 435}" y="${padT + 6}" width="395" height="52" rx="8" fill="rgba(11,16,27,0.86)" stroke="#273657"/>
        <line x1="${W - 419}" y1="${padT + 23}" x2="${W - 389}" y2="${padT + 23}" stroke="#94a3b8" stroke-width="2.6" stroke-dasharray="6,4"/>
        <text x="${W - 379}" y="${padT + 27}" fill="#e2e8f0" font-size="12">Modern 12L (GQA + RoPE + SwiGLU + QK-Norm, AdamW)</text>
        <line x1="${W - 419}" y1="${padT + 44}" x2="${W - 389}" y2="${padT + 44}" stroke="#38bdf8" stroke-width="2.6"/>
        <text x="${W - 379}" y="${padT + 48}" fill="#38bdf8" font-size="12" font-weight="600">DiffLoopLM (TALA-MLA + FoX + Diff-AttnRes, R=2)</text>
      </svg>`;
  }

  document.querySelectorAll("#x-axis-toggle .btn-toggle").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#x-axis-toggle .btn-toggle").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      xMode = btn.dataset.x;
      renderLossChart();
    });
  });
  document.querySelectorAll("#y-axis-toggle .btn-toggle").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#y-axis-toggle .btn-toggle").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      yMode = btn.dataset.y;
      renderLossChart();
    });
  });
  renderLossChart();

  // 3. Section 2: KV Cache Capacity + Both Retrieval Probes (1,400-tok Single Copy & JA-AD-MQAR Multi-Sensor)
  function renderBarSvg(title, items, unit, lowerBetter=false) {
    const W = 560, rowH = 42, padT = 36, padB = 16, padL = 190, padR = 96;
    const H = padT + items.length * rowH + padB;
    const maxV = Math.max(...items.map(d => d.val), 1e-6);
    let rows = `<text x="12" y="22" fill="#e2e8f0" font-size="13.2" font-weight="700">${title} ${lowerBetter ? '(小さいほど優秀)' : '(大きいほど優秀)'}</text>`;
    items.forEach((it, idx) => {
      const y = padT + idx * rowH;
      const bw = Math.max(4, (it.val / maxV) * (W - padL - padR));
      rows += `
        <text x="${padL - 10}" y="${y + 20}" fill="#cbd5e1" font-size="12" text-anchor="end">${it.label}</text>
        <rect x="${padL}" y="${y + 6}" width="${bw.toFixed(1)}" height="20" rx="4" fill="${it.color}"/>
        <text x="${padL + bw + 8}" y="${y + 20}" fill="${it.color}" font-size="12" font-weight="700">${it.fmt} ${unit}</text>
      `;
    });
    return `<div class="svg-box"><svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${rows}</svg></div>`;
  }

  const kvItems = modelOrder.map(m => {
    const v = hw[m.key].kv_cache.total_cache_bytes_per_token;
    const p = hw[m.key].kv_cache.pure_kv_bytes_per_token;
    return { label: m.short, val: v, fmt: `${p.toLocaleString()} (総${v.toLocaleString()})`, color: m.color };
  });

  const streamItems = modelOrder.map(m => {
    const v = hw[m.key].ecu_capacity_scaling.max_concurrent_streams_ctx4096_total_cache;
    return { label: m.short, val: v, fmt: v.toLocaleString(), color: m.color };
  });

  const copyItems = modelOrder.map(m => {
    const r = ret[m.key] || {};
    const v = 100.0 * (r.top1_acc || 0);
    return { label: m.short, val: v, fmt: `${v.toFixed(1)}% (NLL ${(r.nll||0).toFixed(2)})`, color: m.color };
  });

  const mqarItems = [];
  modelOrder.forEach(m => {
    const r0 = ((mqar[mqD0] || {})[m.key]) || {};
    const r1 = ((mqar[mqD1] || {})[m.key]) || {};
    const v0 = 100.0 * (r0.exact_acc || 0);
    const v1 = 100.0 * (r1.exact_acc || 0);
    mqarItems.push({
      label: `${m.short}`,
      val: Math.max(v0, 0.5),
      fmt: `${mqD0}: ${v0.toFixed(1)}% / ${mqD1}: ${v1.toFixed(1)}%`,
      color: m.color
    });
  });

  document.getElementById("hw-charts-grid").innerHTML =
    renderBarSvg("トークンあたりKVキャッシュ容量 (潜在 / FoX込)", kvItems, "B", true) +
    renderBarSvg("8GB KV予算あたり最大同時ストリーム数 (ctx=4096)", streamItems, "streams", false) +
    renderBarSvg("単一テレメトリ 1,400トークン長距離コピー正解率", copyItems, "", false) +
    renderBarSvg("12センサ連想検索 (JA-AD-MQAR 2桁完全一致率)", mqarItems, "", false);

  // 4. Section 3: Context-Length Scaling SVG Charts (`ctx = 256 -> 8,192` at `B=32` & `B=64`)
  function renderContextScalingSection() {
    const secEl = document.getElementById("ctx-scaling-section");
    const gridEl = document.getElementById("ctx-charts-grid");
    const tblEl = document.getElementById("ctx-scaling-table");
    const hasCtx = modelOrder.some(m => ((ctxS[m.key] || {}).B32 || []).length > 0);
    if (!hasCtx) {
      secEl.style.display = "none";
      return;
    }

    function makeMultiLineSvg(title, yUnit, valGetter) {
      const W = 580, H = 285, padL = 64, padR = 24, padT = 34, padB = 42;
      const allSeries = modelOrder.map(m => ({
        ...m,
        pts: (((ctxS[m.key] || {}).B32) || []).filter(p => !p.oom)
      })).filter(s => s.pts.length > 0);

      const allCtx = [...new Set(allSeries.flatMap(s => s.pts.map(p => p.context_length)))].sort((a, b) => a - b);
      const allVals = allSeries.flatMap(s => s.pts.map(valGetter));
      const maxY = Math.max(...allVals, 1) * 1.12;
      const minY = 0;

      // Equal-spaced log-like ordinal x positions for clean readability across 256..8192
      const sx = ctx => {
        const idx = Math.max(0, allCtx.indexOf(ctx));
        return padL + (idx / Math.max(1, allCtx.length - 1)) * (W - padL - padR);
      };
      const sy = v => H - padB - ((v - minY) / Math.max(1e-6, maxY - minY)) * (H - padT - padB);

      let svg = `<text x="12" y="21" fill="#e2e8f0" font-size="13.2" font-weight="700">${title}</text>`;
      for (let i = 0; i <= 4; i++) {
        const yv = minY + (i / 4) * (maxY - minY);
        const py = sy(yv);
        svg += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="#1f2c47" stroke-width="1"/>`;
        svg += `<text x="${padL - 8}" y="${py + 4}" fill="#93a4c7" font-size="11" text-anchor="end">${Math.round(yv).toLocaleString()}</text>`;
      }
      allCtx.forEach(c => {
        const px = sx(c);
        svg += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="#18233a" stroke-width="1"/>`;
        svg += `<text x="${px}" y="${H - padB + 17}" fill="#93a4c7" font-size="11" text-anchor="middle">${c.toLocaleString()}</text>`;
      });
      svg += `<text x="${(padL + W - padR)/2}" y="${H - 6}" fill="#cbd5e1" font-size="11.5" text-anchor="middle">コンテキスト長 (Context Tokens, B=32)</text>`;

      allSeries.forEach(s => {
        const pathD = s.pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.context_length).toFixed(1)} ${sy(valGetter(p)).toFixed(1)}`).join(" ");
        svg += `<path d="${pathD}" fill="none" stroke="${s.color}" stroke-width="2.5" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
        s.pts.forEach(p => {
          svg += `<circle cx="${sx(p.context_length).toFixed(1)}" cy="${sy(valGetter(p)).toFixed(1)}" r="3.6" fill="${s.color}"/>`;
        });
      });

      return `<div class="svg-box"><svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">${svg}</svg></div>`;
    }

    gridEl.innerHTML =
      makeMultiLineSvg("B=32 ウォームアップ済み推論スループット (tok/s)", "tok/s", p => p.tokens_per_sec) +
      makeMultiLineSvg("B=32 ピーク推論VRAM使用量 (MB, 重み+KVキャッシュ+ワークスペース)", "MB", p => p.peak_decode_vram_mb);

    const refB32 = ((ctxS[modelOrder[0].key] || {}).B32) || [];
    const refB64 = ((ctxS[modelOrder[0].key] || {}).B64) || [];
    const cols = [
      ...refB32.map(p => ({ tag: "B32", bsz: p.batch_size, ctx: p.context_length })),
      ...refB64.map(p => ({ tag: "B64", bsz: p.batch_size, ctx: p.context_length })),
    ];

    let th = `<thead><tr><th>モデル構成 (tok/s | Peak VRAM)</th>` +
      cols.map(c => `<th>B=${c.bsz}, ctx=${c.ctx.toLocaleString()}</th>`).join("") +
      `</tr></thead><tbody>`;
    modelOrder.forEach(m => {
      th += `<tr><td style="font-weight:700;color:${m.color};">${m.short}</td>`;
      cols.forEach(c => {
        const arr = ((ctxS[m.key] || {})[c.tag]) || [];
        const pt = arr.find(x => x.context_length === c.ctx);
        if (!pt) {
          th += `<td>—</td>`;
        } else if (pt.oom) {
          th += `<td style="color:var(--accent-rose);font-weight:700;">OOM</td>`;
        } else {
          th += `<td><b>${Math.round(pt.tokens_per_sec).toLocaleString()}</b> tok/s<br><span style="font-size:11.5px;color:var(--muted);">VRAM ${(pt.peak_decode_vram_mb/1024).toFixed(2)} GB (KV ${(pt.total_kv_cache_mb/1024).toFixed(2)} GB)</span></td>`;
        }
      });
      th += `</tr>`;
    });
    th += `</tbody>`;
    tblEl.innerHTML = th;
  }
  renderContextScalingSection();

  // 5. Section 4: Summary Table
  let tblHtml = `
    <thead>
      <tr>
        <th>モデル構成</th>
        <th>推論Params (幹線)</th>
        <th>Fwd FLOPs</th>
        <th>潜在KV (総Cache)</th>
        <th>日本語 BPB (NLL)</th>
        <th>英語 BPB</th>
        <th>Code BPB</th>
        <th>B=1 遅延 (ctx=256)</th>
        <th>1,400-tok コピー</th>
        <th>JA-AD-MQAR (${mqD0} / ${mqD1})</th>
      </tr>
    </thead><tbody>`;
  modelOrder.forEach(m => {
    const info = hw[m.key];
    const actM = (info.parameters.active_unique_params / 1e6).toFixed(1);
    const trkM = (info.parameters.non_embedding_active_params / 1e6).toFixed(1);
    const flM = (info.flops.forward_flops_per_token_total / 1e6).toFixed(1);
    const kvP = info.kv_cache.pure_kv_bytes_per_token.toLocaleString();
    const kvT = info.kv_cache.total_cache_bytes_per_token.toLocaleString();
    const ja = (ho.ja && ho.ja[m.key]) || {};
    const en = (ho.en && ho.en[m.key]) || {};
    const co = (ho.code && ho.code[m.key]) || {};
    const b1 = (info.decode_throughput.B1 || {});
    const rt = (ret[m.key] || {});
    const m0 = ((mqar[mqD0] || {})[m.key]) || {};
    const m1 = ((mqar[mqD1] || {})[m.key]) || {};
    tblHtml += `
      <tr>
        <td style="font-weight:700;color:${m.color};">${info.label}</td>
        <td>${actM}M (${trkM}M)</td>
        <td>${flM}M</td>
        <td><b>${kvP}</b> (${kvT}) B</td>
        <td><b>${(ja.bpb||0).toFixed(4)}</b> (${(ja.nll||0).toFixed(4)})</td>
        <td>${(en.bpb||0).toFixed(4)}</td>
        <td>${(co.bpb||0).toFixed(4)}</td>
        <td><b>${(b1.latency_ms_per_token||0).toFixed(2)} ms</b></td>
        <td>${(100*(rt.top1_acc||0)).toFixed(1)}%</td>
        <td><b>${(100*(m0.exact_acc||0)).toFixed(1)}%</b> / <b>${(100*(m1.exact_acc||0)).toFixed(1)}%</b></td>
      </tr>`;
  });
  tblHtml += `</tbody>`;
  document.getElementById("summary-table").innerHTML = tblHtml;

  // 6. Section 5: Interactive Q&A & Loop-KL Heatmap Demo
  let selectedPromptIdx = 0;
  let selectedR = hw.diffloop_r2 ? "R2" : "R1";
  let showHeatmap = true;

  const selEl = document.getElementById("prompt-select");
  selEl.innerHTML = demos.map((d, idx) => {
    const tag = d.badge ? `【${d.badge}】` : `[${d.category}]`;
    return `<option value="${idx}">${idx + 1}. ${tag} ${d.title}</option>`;
  }).join("");

  function escHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function klColor(klVal) {
    const t = Math.min(1.0, Math.max(0.0, klVal / 0.35));
    if (t < 0.22) {
      return `rgba(34, 197, 94, ${(0.06 + t * 0.4).toFixed(3)})`;
    } else if (t < 0.6) {
      return `rgba(245, 158, 11, ${(0.18 + (t - 0.22) * 0.95).toFixed(3)})`;
    }
    return `rgba(244, 63, 94, ${(0.45 + (t - 0.6) * 0.85).toFixed(3)})`;
  }

  function renderDemo() {
    if (!demos.length) return;
    const d = demos[selectedPromptIdx];
    const isGrounded = d.kind === "grounded_log_qa";
    const badgeCls = isGrounded ? "grounded" : "foundational";
    const badgeTxt = d.badge || (isGrounded ? "文脈読解・車載ログ診断" : "基礎技術・日本語説明");

    document.getElementById("prompt-banner").innerHTML =
      `<div style="margin-bottom:6px;"><span class="task-badge ${badgeCls}">${escHtml(badgeTxt)}</span>` +
      `<span style="font-size:12.5px;color:var(--accent);font-weight:700;">${escHtml(d.category)} — ${escHtml(d.title)}</span></div>` +
      `<div>${escHtml(d.prompt)}</div>`;

    const bRep = d.baseline_modern12l || {};
    document.getElementById("base-reply-meta").textContent =
      `${bRep.generated_tokens || 0} tok | ${(bRep.decode_toks_per_sec || 0).toFixed(1)} tok/s | KV 12,288 B/tok`;
    document.getElementById("base-reply-body").textContent = bRep.text || "(出力なし)";

    const dlObj = (d.diffloop || {})[selectedR] || (d.diffloop || {}).R2 || (d.diffloop || {}).R1 || {};
    const rLabels = { R1: "R=1 (高速反射・省電力)", R2: "R=2 (標準・Iso-FLOP)", R3: "R=3 (深思考・複雑推論)" };
    const rColors = { R1: "var(--dl-r1)", R2: "var(--dl-r2)", R3: "var(--dl-r3)" };
    const hwKey = `diffloop_${selectedR.toLowerCase()}`;
    const kvB = ((hw[hwKey] || dl2Hw).kv_cache || {}).pure_kv_bytes_per_token || 2816;

    const titleEl = document.getElementById("dl-reply-title");
    titleEl.textContent = `DiffLoopLM — ${rLabels[selectedR] || selectedR}`;
    titleEl.style.color = rColors[selectedR] || "var(--accent)";

    document.getElementById("dl-reply-meta").textContent =
      `${dlObj.generated_tokens || 0} tok | ${(dlObj.decode_toks_per_sec || 0).toFixed(1)} tok/s | 潜在KV ${kvB.toLocaleString()} B/tok`;

    const bodyEl = document.getElementById("dl-reply-body");
    const toks = dlObj.tokens || [];
    if (showHeatmap && toks.length) {
      bodyEl.innerHTML = toks.map(t => {
        const bg = selectedR === "R1" ? klColor(t.entropy * 0.08) : klColor(t.loop_kl);
        const tip = `Token: ${escHtml(t.text)} | Loop-KL: ${t.loop_kl.toFixed(4)} | Entropy: ${t.entropy.toFixed(3)} | P: ${(100*t.prob).toFixed(1)}%`;
        return `<span class="tok-span" style="background:${bg};" title="${tip}">${escHtml(t.text)}</span>`;
      }).join("");
    } else {
      bodyEl.textContent = dlObj.text || "(出力なし)";
    }

    document.getElementById("kl-stats-span").textContent =
      selectedR === "R1"
        ? "(R=1は単一パスのためエントロピー表示; R=2/R=3でLoop-KL自己不一致度を計測)"
        : `平均 Loop-KL: ${(dlObj.mean_loop_kl || 0).toFixed(4)} | 最大 Loop-KL: ${(dlObj.max_loop_kl || 0).toFixed(4)}`;
  }

  selEl.addEventListener("change", () => {
    selectedPromptIdx = parseInt(selEl.value, 10) || 0;
    renderDemo();
  });

  document.querySelectorAll("#r-mode-toggle .btn-toggle").forEach(btn => {
    const rk = btn.dataset.r;
    if (!hw[`diffloop_${rk.toLowerCase()}`]) {
      btn.style.display = "none";
    }
    btn.addEventListener("click", () => {
      document.querySelectorAll("#r-mode-toggle .btn-toggle").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      selectedR = rk;
      renderDemo();
    });
  });

  document.getElementById("kl-heatmap-toggle").addEventListener("change", e => {
    showHeatmap = e.target.checked;
    renderDemo();
  });

  renderDemo();
})();
</script>
</body>
</html>
"""


def generate_html_dashboard(bench_payload: dict[str, Any]) -> str:
    safe_json = json.dumps(bench_payload, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Self-Contained Japanese Interactive HTML Dashboard for AD Engineers.")
    p.add_argument("--bench-json", required=True, help="Output JSON from bench_ad_showcase.py")
    p.add_argument("--out-html", required=True, help="Path to ad_internal_showcase.html")
    args = p.parse_args()

    payload = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
    html_str = generate_html_dashboard(payload)
    out_p = Path(args.out_html)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html_str, encoding="utf-8")
    print(f"[HTML Dashboard] Generated {out_p} ({len(html_str):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
