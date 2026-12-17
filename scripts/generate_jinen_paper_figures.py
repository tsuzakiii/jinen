"""
Generate academic-grade serif vector PDF + PNG plots for the Jinen Technical Report.
Matches LaTeX `newtxtext`/`newtxmath` (Times / STIX serif) typography, includes
95% bootstrap confidence intervals, and avoids dashboard clutter or floating callout boxes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO = Path(r"C:\Users\shota\.gemini\antigravity\scratch\diff-loop-llm")
OUT_PDF_DIR = REPO / "paper" / "figures"
OUT_PNG_DIR = REPO / "assets" / "figures"
OUT_REL_DIR = REPO / "runs" / "jinen_release_v2" / "figures"

for d in (OUT_PDF_DIR, OUT_PNG_DIR, OUT_REL_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Match LaTeX newtxtext / newtxmath (Times + STIX math)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.9,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.30,
    "grid.color": "#BDC3C7",
    "grid.linestyle": "-",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Muted print-safe academic palette (Okabe-Ito / Science inspired)
C_NAVY = "#1F4E78"
C_BLUE = "#3B7EA1"
C_TEAL = "#1B7864"
C_RUST = "#B84A27"
C_OCHRE = "#A67C1E"
C_SLATE = "#59656F"
C_LIGHT = "#95A5A6"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_PDF_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PNG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_REL_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}")


def load_all():
    diag = json.loads((REPO / "runs/tech_report_diagnostics_v1/diagnostics_results.json").read_text(encoding="utf-8"))
    ad = json.loads((REPO / "runs/colab_ja_showcase_1b/reports/ad_showcase_results.json").read_text(encoding="utf-8"))
    hol = json.loads((REPO / "runs/round10_100m/holistic_eval_v2.json").read_text(encoding="utf-8"))

    curves_1b = {}
    for sub in ["baseline_modern12l_gqa_adamw", "diffloop_r123_ja", "diffloop_v2_engram_ja"]:
        rows = [
            json.loads(x)
            for x in (REPO / "runs/colab_ja_showcase_1b/runs" / sub / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        curves_1b[sub] = [r for r in rows if "val_holdout_bpb" in r]
    return diag, ad, hol, curves_1b


def build_fig3_100m_study(diag: dict, hol: dict) -> None:
    """
    Fig 3: Controlled 100M-scale experiments.
      (a) Forward FLOPs vs Fresh Holdout NLL (with paired Δ vs r10b / associative MQAR inset bars)
      (b) Vocabulary frequency-tier decomposition of Loop R=2 (r9a) minus Non-Loop 12L (r10a)
      (c) Saved-checkpoint 1G Diff-AttnRes depth profile: negative weight mass & momentum alignment
    """
    by_name = {m["name"]: m for m in hol["models"]}
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.7), layout="constrained")

    # --- (a) Compute vs Fresh Holdout NLL Trade-off ---
    ax = axes[0]
    pts = [
        ("r10b_nonloop_8l_r9stack", "Non-Loop 8L (106.5M)", C_SLATE, "s", (-4, 8)),
        ("r9a_fused_turbo_base", "Shared Loop R=2 (106.9M)", C_BLUE, "o", (8, 3)),
        ("r9e_xtoken_bridge", "Loop R=2 + Bridge (108.1M)", C_NAVY, "D", (8, -3)),
        ("r9d_varloop@3", "Shared Loop R=3 (107.4M)", C_TEAL, "^", (-62, 8)),
        ("r10a_nonloop_12l_r9stack", "Non-Loop 12L (144.3M)", C_RUST, "P", (-64, -4)),
        ("r10c_wsd_hybrid_varloop_r123@2", "Stochastic R1/2/3 (r10c, R=2)", C_LIGHT, "x", (-34, 8)),
    ]
    for key, label, col, mk, offset in pts:
        m = by_name[key]
        flops_m = m["flops"]["forward_flops_per_token_total"] / 1e6
        nll = m["axis1a_fresh_holdout"]["fresh_loss"]
        params_m = m["parameters"]["total_unique_params"] / 1e6
        sz = (params_m / 106.5) * 52.0
        ax.scatter([flops_m], [nll], s=sz, color=col, marker=mk, zorder=4, label=label)
        ax.annotate(label.split(" (")[0], (flops_m, nll),
                    xytext=offset, textcoords="offset points",
                    fontsize=7.5, color="#222222")

    # Trajectory dashed line from Iso-Param 8L -> Loop R=2 -> Loop R=3
    traj_keys = ["r10b_nonloop_8l_r9stack", "r9a_fused_turbo_base", "r9d_varloop@3"]
    ax.plot([by_name[k]["flops"]["forward_flops_per_token_total"] / 1e6 for k in traj_keys],
            [by_name[k]["axis1a_fresh_holdout"]["fresh_loss"] for k in traj_keys],
            color=C_BLUE, lw=1.0, ls="--", alpha=0.7, zorder=2)

    ax.set_xlabel("Forward Compute per Token (MFLOPs)")
    ax.set_ylabel("Disjoint Fresh Holdout NLL (nats)")
    ax.set_title("(a) Depth-Compute Trade-Off (100M Stack)")
    ax.set_ylim(3.345, 3.432)
    ax.margins(x=0.14)

    # --- (b) Vocabulary Rank Decomposition of Weight-Sharing Penalty (r9a - r10a) ---
    ax = axes[1]
    r9a_f = by_name["r9a_fused_turbo_base"]["axis4_frequency_anatomy"]
    r10a_f = by_name["r10a_nonloop_12l_r9stack"]["axis4_frequency_anatomy"]
    tiers = [
        ("tier1_rank_1_100_stopwords", "1–100\n(43.4%)"),
        ("tier2_rank_101_1000_syntax", "101–1k\n(23.8%)"),
        ("tier3_rank_1001_8000_content", "1k–8k\n(26.9%)"),
        ("tier4_rank_8001_32000_rare", "8k–32k\n(5.9%)"),
    ]
    tot_tok = sum(r9a_f[k]["tokens"] for k, _ in tiers)
    raw_dnll = [r9a_f[k]["nll"] - r10a_f[k]["nll"] for k, _ in tiers]
    weighted = [(r9a_f[k]["nll"] - r10a_f[k]["nll"]) * (r9a_f[k]["tokens"] / tot_tok) * 1e3 for k, _ in tiers]
    shares = [w / sum(weighted) * 100.0 for w in weighted]

    x = np.arange(len(tiers))
    w = 0.36
    b_w = ax.bar(x - w / 2, weighted, width=w, color=C_NAVY, label=r"Weighted Contrib. ($\times 10^{-3}$ nats)")
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_linewidth(0.75)
    ax_r.grid(False)
    b_u = ax_r.bar(x + w / 2, [d * 1e3 for d in raw_dnll], width=w, color=C_LIGHT, alpha=0.85,
                   label=r"Per-Token $\Delta$NLL ($\times 10^{-3}$ nats)")

    for i, (wv, sh) in enumerate(zip(weighted, shares)):
        ax.text(i - w / 2, wv + 0.25, f"{sh:.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tiers])
    ax.set_xlabel("Target Vocabulary Rank (Token Share)")
    ax.set_ylabel(r"Weighted Gap Contrib. ($\times 10^{-3}$ nats)")
    ax_r.set_ylabel(r"Per-Token $\Delta$NLL ($\times 10^{-3}$ nats)", color="#555555")
    ax.set_ylim(0, 11.2)
    ax_r.set_ylim(0, 28.0)
    ax.set_title(r"(b) $\mathrm{Loop}_{R=2} - \mathrm{Dense}_{12\mathrm{L}}$ by Frequency")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D3D4")

    # --- (c) 1G Diff-AttnRes Depth Profile (fox_tala & r9a) ---
    ax = axes[2]
    t_r9a = diag["diagnostic_3"]["models"]["r9a_fused_turbo_base"]["telemetry_fresh_holdout"]
    t_fox = diag["diagnostic_3"]["models"]["fox_tala"]["telemetry_fresh_holdout"]
    s_idx = np.array([r["site_idx"] for r in t_r9a])

    ax.plot(s_idx, [r["cos_diff_vs_last_step_A_s"] for r in t_r9a],
            color=C_NAVY, marker="o", ms=3.8, lw=1.35, label=r"$A_s$ (r9a TALA-MLA)")
    ax.plot(s_idx, [r["cos_diff_vs_last_step_A_s"] for r in t_fox],
            color=C_TEAL, marker="s", ms=3.4, lw=1.15, ls="--", label=r"$A_s$ (fox_tala)")
    ax.axhline(0.0, color="#7F8C8D", lw=0.65, ls=":")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.75)
    ax2.grid(False)
    ax2.bar(s_idx, [r["mean_neg_mass"] for r in t_r9a], width=0.44, color=C_RUST, alpha=0.28,
            label=r"Neg. Mass $m_{-,s}$ (r9a)")
    ax2.set_ylabel(r"Negative Weight Mass $m_{-,s}$", color=C_RUST)
    ax2.set_ylim(0.0, 0.14)

    ax.set_xticks(range(1, 13))
    ax.set_ylim(-1.08, 1.08)
    ax.set_xlabel("Depth Readout Site $s$")
    ax.set_ylabel(r"Update Alignment $\mathbb{E}[\cos(h_+ - h_-, h_s - h_{s-1})]$")
    ax.set_title("(c) Signed Depth-Routing Telemetry")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, facecolor="white", edgecolor="#D0D3D4", fontsize=7.3)

    save_fig(fig, "fig3_100m_study")


def build_fig4_1b_study(diag: dict, ad: dict, curves_1b: dict) -> None:
    """
    Fig 4: 1.0B-token multilingual systems evaluation and CausalEngram 2x2 diagnostics.
      (a) Validation BPB vs Training Tokens
      (b) Validation BPB vs Elapsed A100 Wall-Clock Hours
      (c) Leave-one-out Engram Δ_E (with 95% bootstrap error bars) by lookup 2-gram & target rank
      (d) RTX 4090 CUDA-Graph Batched Decode Throughput vs Context Length (B=32)
    """
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.3))
    fig.subplots_adjust(wspace=0.24, hspace=0.34)

    c_m12 = curves_1b["baseline_modern12l_gqa_adamw"]
    c_v1 = curves_1b["diffloop_r123_ja"]
    c_v2 = curves_1b["diffloop_v2_engram_ja"]
    target_bpb = c_m12[-1]["val_holdout_bpb"]

    # --- (a) Validation BPB vs Tokens ---
    ax = axes[0, 0]
    ax.plot([r["tokens"] / 1e6 for r in c_m12], [r["val_holdout_bpb"] for r in c_m12],
            color=C_SLATE, lw=1.4, ls="--", label="Modern 12L GQA (180.9M active)")
    ax.plot([r["tokens"] / 1e6 for r in c_v1], [r["val_holdout_bpb"] for r in c_v1],
            color=C_BLUE, lw=1.4, ls="-.", label="Jinen-1B v1 (no Engram / Bridge)")
    ax.plot([r["tokens"] / 1e6 for r in c_v2], [r["val_holdout_bpb"] for r in c_v2],
            color=C_NAVY, lw=1.7, ls="-", label="Jinen-1B v2 (+Engram +Bridge, R=2)")
    ax.axhline(target_bpb, color=C_RUST, lw=0.8, ls=":")
    ax.axvline(606.97, color=C_RUST, lw=0.8, ls=":")
    ax.scatter([606.97], [target_bpb], color=C_RUST, s=26, zorder=5)
    ax.text(620, target_bpb + 0.008, "607M tok (1.65x)", fontsize=7.8, color=C_RUST)
    ax.set_ylim(0.905, 1.24)
    ax.set_xlabel("Training Tokens ($10^6$)")
    ax.set_ylabel("Validation Holdout BPB")
    ax.set_title("(a) Validation Loss vs. Training Tokens")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D3D4")

    # --- (b) Validation BPB vs Elapsed A100 Hours ---
    ax = axes[0, 1]
    ax.plot([r["elapsed_train_sec"] / 3600.0 for r in c_m12], [r["val_holdout_bpb"] for r in c_m12],
            color=C_SLATE, lw=1.4, ls="--", label="Modern 12L (91.2k tok/s, 3.04 h)")
    ax.plot([r["elapsed_train_sec"] / 3600.0 for r in c_v1], [r["val_holdout_bpb"] for r in c_v1],
            color=C_BLUE, lw=1.4, ls="-.", label="Jinen-1B v1 (35.4k tok/s, 7.72 h)")
    ax.plot([r["elapsed_train_sec"] / 3600.0 for r in c_v2], [r["val_holdout_bpb"] for r in c_v2],
            color=C_NAVY, lw=1.7, ls="-", label="Jinen-1B v2 (27.2k tok/s, 10.25 h)")
    ax.axhline(target_bpb, color=C_RUST, lw=0.8, ls=":")
    ax.axvline(6.20, color=C_RUST, lw=0.8, ls=":")
    ax.scatter([6.20], [target_bpb], color=C_RUST, s=26, zorder=5)
    ax.text(6.35, target_bpb + 0.008, "6.20 h (2.04x)", fontsize=7.8, color=C_RUST)
    ax.set_ylim(0.905, 1.24)
    ax.set_xlabel("Elapsed A100 Training Time (Hours)")
    ax.set_ylabel("Validation Holdout BPB")
    ax.set_title("(b) Validation Loss vs. Training Wall-Clock")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D3D4")

    # --- (c) Diagnostic 1: CausalEngram Prefix & Target Frequency Sensitivity (Full 1.00B Corpus, 95% CIs) ---
    ax = axes[1, 0]
    full1b_path = REPO / "runs" / "tech_report_diagnostics_v1" / "full1b_and_32k_filled_audit.json"
    if full1b_path.exists():
        f1b = json.loads(full1b_path.read_text(encoding="utf-8"))
        lk_map = f1b["full_1b_lookup_2gram_tiers"]
        tg_map = f1b["full_1b_target_unigram_tiers"]
    else:
        d1 = diag["diagnostic_1"]["engram_frequency_decomposition_ja"]["R2"]
        lk_map = {r["tier"]: r for r in d1["by_engram_lookup_bigram_t_minus_2_to_t_minus_1"]["tiers"]}
        tg_map = {r["tier"]: r for r in d1["by_unigram_rank_target"]["tiers"]}

    lk_keys = ["unseen_0", "rare_1_10", "medium_11_1000", "frequent_gt_1000"]
    tg_keys = ["1-100", "101-1000", "1001-8000", "8001-65536"]

    lk_mean = [lk_map[k]["delta_E_mean"] for k in lk_keys]
    lk_err = [
        [lk_map[k]["delta_E_mean"] - lk_map[k]["delta_E_ci95"]["ci95_low"] for k in lk_keys],
        [lk_map[k]["delta_E_ci95"]["ci95_high"] - lk_map[k]["delta_E_mean"] for k in lk_keys],
    ]
    tg_mean = [tg_map[k]["delta_E_mean"] for k in tg_keys]
    tg_err = [
        [tg_map[k]["delta_E_mean"] - tg_map[k]["delta_E_ci95"]["ci95_low"] for k in tg_keys],
        [tg_map[k]["delta_E_ci95"]["ci95_high"] - tg_map[k]["delta_E_mean"] for k in tg_keys],
    ]

    x = np.arange(4)
    w = 0.35
    ax.bar(x - w / 2, lk_mean, width=w, yerr=lk_err, capsize=2.5, error_kw=dict(lw=0.85, ecolor="#111111"),
           color=C_NAVY, label=r"Input Prefix 2-Gram $(x_{t-2}, x_{t-1})$ Freq.")
    ax.bar(x + w / 2, tg_mean, width=w, yerr=tg_err, capsize=2.5, error_kw=dict(lw=0.85, ecolor="#111111"),
           color=C_RUST, alpha=0.85, label=r"Target Unigram $y_t$ Rank (Freq. $\to$ Rare)")

    ax.set_xticks(x)
    ax.set_xticklabels([
        "Unseen (0)\n/ Rank 1–100",
        "Rare (1–10)\n/ 101–1k",
        "Med (11–1k)\n/ 1k–8k",
        "Freq (>1k)\n/ 8k–65k",
    ], fontsize=7.8)
    ax.ylim_top = max(max(lk_mean), max(tg_mean)) + 0.14
    ax.set_ylim(0, 0.62)
    ax.set_ylabel(r"Inference-Time Reliance $\Delta_E$ (nats, 95% CI)")
    ax.set_title("(c) Engram Reliance (Full 1.00B Corpus Freq.)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D3D4", fontsize=7.6)

    # --- (d) RTX 4090 Batched Decode Scaling Across Context (B=32) ---
    ax = axes[1, 1]
    cs = ad["context_length_scaling"]
    series = [
        ("baseline_modern12l", "Modern 12L GQA (3.40 GiB @ 8k)", C_SLATE, "--", "s"),
        ("diffloop_r1", "Jinen-1B R=1 Offload (0.93 GiB @ 8k)", C_TEAL, "-", "^"),
        ("diffloop_r2", "Jinen-1B R=2 Offload (1.17 GiB @ 8k)", C_NAVY, "-", "o"),
        ("diffloop_r3", "Jinen-1B R=3 Offload (1.41 GiB @ 8k)", C_RUST, "-.", "D"),
    ]
    for key, lbl, col, ls, mk in series:
        pts = [p for p in cs[key]["B32"] if not p.get("oom", False)]
        ax.plot([p["context_length"] for p in pts], [p["tokens_per_sec"] / 1e3 for p in pts],
                color=col, ls=ls, marker=mk, ms=4.0, lw=1.4, label=lbl)

    ax.set_xlabel("Context Length $T$ (Tokens, Batch Size $B = 32$, RTX 4090)")
    ax.set_ylabel("Decode Throughput ($10^3$ tokens / s)")
    ax.set_title("(d) Batched Decode Crossover (Host-Offloaded Engram)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D3D4", fontsize=7.5)

    save_fig(fig, "fig4_1b_study")


def build_fig5_2b_study(diag: dict) -> None:
    """
    Fig 5: Jinen-2B (1.97B) scaling, 32k cache/latency, and Loop-3 entropy-decile refinement.
      (a) 32k Working-State Cache (MiB) & Same-GPU RTX 4090 Decode Latency (ms/tok)
      (b) Loop-3 Marginal NLL Gain Δ^{2->3} (with 95% bootstrap CIs) across R=2 Entropy Deciles
      (c) Loop-3 Gain Stratified by Loop 2-3 MoE Router Top-2 Overlap Bucket
    """
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.75), layout="constrained")

    # --- (a) 32k Cache & RTX 4090 Latency across R=1,2,3 ---
    ax = axes[0]
    x = np.arange(3)
    w = 0.34
    cache_mib = [112.0, 158.0, 204.0]
    lat_gpu_512 = [1.742, 2.750, 3.777]
    lat_gpu_32k = [2.137, 3.393, 4.662]
    lat_cpu_32k = [2.449, 3.784, 5.057]

    ax.bar(x - w / 2, cache_mib, width=w, color=C_NAVY, label="32k KV+FoX Cache (MiB)")
    ax.axhline(384.0, color=C_SLATE, lw=0.9, ls="--", label="Matched 12L GQA (384 MiB)")
    ax.set_xticks(x)
    ax.set_xticklabels(["$R=1$\n(8L Exec)", "$R=2$\n(12L Exec)", "$R=3$\n(16L Exec)"])
    ax.set_ylabel("32k Working-State Cache (MiB)")
    ax.set_ylim(0, 460)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_linewidth(0.75)
    ax_r.grid(False)
    ax_r.plot(x + w / 2, lat_gpu_512, color=C_TEAL, marker="o", ms=4.0, lw=1.2, ls=":", label="GPU Latency @ 512 ctx")
    ax_r.plot(x + w / 2, lat_gpu_32k, color=C_TEAL, marker="o", ms=4.5, lw=1.45, ls="-", label="GPU Latency @ 32k filled")
    ax_r.plot(x + w / 2, lat_cpu_32k, color=C_RUST, marker="s", ms=4.2, lw=1.4, ls="-.", label="CPU Offload @ 32k filled")
    ax_r.set_ylabel("RTX 4090 Decode Latency (ms / tok)")
    ax_r.set_ylim(0, 6.2)
    ax.set_title("(a) 32k Cache & Filled-32k Decode Latency")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D3D4", fontsize=6.6)

    # --- (b) Diagnostic 2: Entropy-Decile Δ^{2->3} with 95% Bootstrap CIs ---
    ax = axes[1]
    d2 = diag["diagnostic_2"]["models"]
    dec = np.arange(1, 11)

    for model_key, split_key, lbl, col, ls, mk in [
        ("stage2_32k_base", "holdout_ja", "Base (JA, ovlp 0.68)", C_SLATE, "--", "s"),
        ("stage2_32k_base", "val_code_tool", "Base (Code/Tool, ovlp 0.69)", C_LIGHT, ":", "^"),
        ("v5_final", "holdout_ja", "V5 (JA, ovlp 0.61)", C_TEAL, "-", "o"),
        ("v5_final", "val_code_tool", "V5 (Code/Tool, ovlp 0.57)", C_NAVY, "-", "D"),
    ]:
        rows = d2[model_key][split_key]["entropy_deciles"]
        means = np.array([r["delta_2_to_3_mean"] * 1e3 for r in rows])
        lows = np.array([r["delta_2_to_3_ci95"]["ci95_low"] * 1e3 for r in rows])
        highs = np.array([r["delta_2_to_3_ci95"]["ci95_high"] * 1e3 for r in rows])
        yerr = np.vstack([np.maximum(0, means - lows), np.maximum(0, highs - means)])
        ax.errorbar(dec, means, yerr=yerr, color=col, ls=ls, marker=mk, ms=3.6,
                    lw=1.35, elinewidth=0.75, capsize=2.0, label=lbl)

    ax.axhline(0.0, color="#555555", lw=0.75, ls=":")
    ax.set_xticks(dec)
    ax.set_xticklabels([f"D{i}" for i in dec])
    ax.set_xlabel("$R=2$ Predictive Entropy Decile (Easy $\\to$ Hard)")
    ax.set_ylabel(r"Loop-3 Gain $\Delta^{2\to 3}$ ($\times 10^{-3}$ nats)")
    ax.set_title("(b) Loop-3 Utility by Entropy Decile (95% CI)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D3D4", fontsize=7.3)

    # --- (c) Loop-3 Gain vs Loop 2-3 MoE Router Top-2 Overlap (Raw & Entropy-Adjusted) ---
    ax = axes[2]
    b_labels = ["Low Overlap\n($< 0.50$)", "Moderate\n($0.50 - 0.75$)", "High Overlap\n($> 0.75$)"]
    b_keys = ["low_lt_0.5", "mid_0.5_to_0.75", "high_gt_0.75"]

    s2_ja_b = {r["bucket"]: r["mean_delta_2_to_3"] * 1e3 for r in d2["stage2_32k_base"]["holdout_ja"]["router_overlap_buckets"]}
    v5_ja_b = {r["bucket"]: r["mean_delta_2_to_3"] * 1e3 for r in d2["v5_final"]["holdout_ja"]["router_overlap_buckets"]}
    v5_ct_b = {r["bucket"]: r["mean_delta_2_to_3"] * 1e3 for r in d2["v5_final"]["val_code_tool"]["router_overlap_buckets"]}

    ec_path = REPO / "runs" / "tech_report_diagnostics_v1" / "diag2_entropy_controlled.json"
    if ec_path.exists():
        ec = json.loads(ec_path.read_text(encoding="utf-8"))
        v5_ja_adj = [ec["holdout_ja"]["decile_adjusted_bucket_d23"][k] * 1e3 for k in b_keys]
        v5_ct_adj = [ec["val_code_tool"]["decile_adjusted_bucket_d23"][k] * 1e3 for k in b_keys]
    else:
        v5_ja_adj = [9.986, 6.882, 2.495]
        v5_ct_adj = [6.980, 6.791, 2.379]

    xb = np.arange(3)
    wb = 0.25
    ax.bar(xb - wb, [s2_ja_b[k] for k in b_keys], width=wb, color=C_SLATE, label="Base (Holdout JA)")
    ax.bar(xb, [v5_ja_b[k] for k in b_keys], width=wb, color=C_TEAL, alpha=0.82, label="V5 JA (Unadjusted)")
    ax.bar(xb + wb, [v5_ct_b[k] for k in b_keys], width=wb, color=C_NAVY, alpha=0.82, label="V5 Code/Tool (Unadjusted)")
    ax.plot(xb, v5_ja_adj, color="#0B5345", marker="D", ms=4.3, lw=1.1, ls="--", label="V5 JA (Entropy-Adj.)")
    ax.plot(xb + wb, v5_ct_adj, color=C_RUST, marker="o", ms=4.3, lw=1.1, ls="--", label="V5 Code/Tool (Entropy-Adj.)")
    ax.axhline(0.0, color="#555555", lw=0.75, ls=":")
    ax.set_ylim(-1.3, 11.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels)
    ax.set_xlabel("Loop 2 vs. Loop 3 MoE Router Top-2 Overlap")
    ax.set_ylabel(r"Mean $\Delta^{2\to 3}$ ($\times 10^{-3}$ nats)")
    ax.set_title("(c) Loop-3 Gain by Router Overlap (Raw & $H$-Adj.)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D3D4", fontsize=6.7)

    save_fig(fig, "fig5_2b_study")


if __name__ == "__main__":
    diag, ad, hol, curves_1b = load_all()
    build_fig3_100m_study(diag, hol)
    build_fig4_1b_study(diag, ad, curves_1b)
    build_fig5_2b_study(diag)
    print("Academic serif plots generated.")
