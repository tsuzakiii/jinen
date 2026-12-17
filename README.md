# Jinen: Trading Shared Depth, Sparse Prefix Memory, and Two-Tier Latent KV Cache in Recurrent Language Models

**Technical Report:** [`paper/Jinen_Technical_Report.pdf`](paper/Jinen_Technical_Report.pdf) &nbsp;|&nbsp; **Base Weights (`32k`):** [`tsuza/Jinen-2B-Base`](https://huggingface.co/tsuza/Jinen-2B-Base) &nbsp;|&nbsp; **Instruct Weights:** [`tsuza/Jinen-2B`](https://huggingface.co/tsuza/Jinen-2B)

<p align="center">
  <img src="assets/figures/fig1_architecture_tikz.png" alt="Jinen Architecture Schematic" width="100%"/>
</p>

## Overview

Reusing middle Transformer layers in a recurrent loop increases sequential circuit depth without adding unique layer weights, but naive weight tying introduces two practical costs: (1) key-value (KV) cache memory and decode HBM traffic still grow with every recurrent pass $R$, and (2) repeatedly applying identical weights under standard residual updates overwrites early token representations.

**Jinen** (*jinen*, 自然 — from Shinran's letter on *jinen hōni* [1258], collected in the *Mattōshō* [1333], denoting structural order without forced contrivance) is a recurrent sparse language model architecture and PyTorch/Triton research codebase that decouples **sequential depth**, **persistent sparse memory**, and **sequence working-state cache**:

1. **Two-Tier Query-Absorbed Latent Cache (`TALA-MLA + FoX`):** Adapting Token-Anchored Latent Attention (`TALA`, Zheng et al., 2026) and two-tier query absorption (`GALA`, Yang & Liu, 2026) with untied per-pass stage *and* decoupled rotary projections $(W_{s,(\ell,r)}, W_{\mathrm{kpe},(\ell,r)})$, joint row-L2 weight normalization, and `FoX` (`-80` EOS reset), `Jinen` splits KV storage into a context-free lexical anchor $c_t^{\mathrm{base}} = \phi(x_t) \in \mathbb{R}^{320}$ written once per token (`640 B/tok` materialized for coalesced single-stream HBM reads, or `2 B/tok` `uint16` token IDs + a shared `40.0 MiB` table under multi-stream serving) and compact per-pass contextual residuals $(s_{t,\ell}^{(r)} \in \mathbb{R}^{96}, k_{t,\ell}^{\mathrm{pe},(r)} \in \mathbb{R}^{64})$. At `32,768` tokens, `Jinen-2B` requires **`158.0 MiB`** materialized (`138.1 MiB/stream` ID-indexed) at `R=2` (12 execution blocks, vs. `360.0 MiB` single-tier MLA and `384.0 MiB` matched 12L GQA), sustaining **`294.8 tok/s` (GPU) / `264.3 tok/s` (CPU-offloaded)** on one RTX 4090 even with a **`32,000`-token filled cache** (`363.7 / 280.8 tok/s` at `512` context).
2. **Block-Level Signed Depth Routing (`1G Diff-AttnRes`) and `Cross-Token Bridge`:** Each executed block (plus final pre-norm readout) reads from cumulative block states via an affine-normalized signed combination ($\sum_i w_{s,i} = 1$, $\|w_s\|_1 < 3$) that relaxes the convex-hull restriction to enable depth-wise extrapolation, paired with a rank-`256` sigmoid-gated $O(BD(R-1))$ diagonal state transition from token $t-1$'s pass $r$ to token $t$'s pass $r+1$ (`0 B/tok` sequence cache growth).
3. **Loop-Tied MoE and Host-Offloadable Prefix Memory (`CausalEngram v2`):** Ties `24` SwiGLU routed experts (`Top-2`, `2816d`, `1.038B` params) and `1` shared SwiGLU expert (`2688d`, `41.3M` params; `1.079B` total MoE expert params) across passes via untied per-pass routers, while storing `0.699B` 8-hash 2/3-gram embeddings in tables that can reside in pinned host RAM (`2.81–2.95 GiB` steady GPU VRAM during chunked-prefill RTX 4090 decoding).

<p align="center">
  <img src="assets/figures/fig2_absorbed_decode_tikz.png" alt="TALA-MLA Absorbed Decoding and Cross-Token Bridge" width="96%"/>
</p>

---

## Summary of Experimental Findings

The [Technical Report (`paper/Jinen_Technical_Report.pdf`)](paper/Jinen_Technical_Report.pdf) documents experiments across three scales, including negative results and audited confounds:

### 1. Controlled `100M`-Scale Pretraining (`46+` Runs)

<p align="center">
  <img src="assets/figures/fig3_100m_study.png" alt="Controlled 100M Study" width="100%"/>
</p>

- **Depth vs. Unique Parameters:** On an identical optimization and attention stack (single training seed, disjoint block-bootstrap `95%` CIs), a 12-execution-layer looped model (`R=2`, `106.9M`) improves validation NLL by `-0.0285 nats` (`95% CI [-0.0365, -0.0208]`) over parameter-matched `8L` (`106.5M`), while trailing FLOP-matched non-looped `12L` (`144.3M`) by `+0.0184 nats` (closed at `R=3`, `+27.5%` FLOPs).
- **Locus of the Weight-Sharing Penalty:** Stratifying `Loop R=2` minus `Non-Loop 12L` (`+0.0194 nats` on disjoint Fresh Holdout) across vocabulary frequency tiers shows that **per-token degradation is nearly uniform across ranks and smallest on rare tokens (`8k–32k`, `+0.0092 nats/tok`)**, refuting the assumption that middle-layer tying selectively impairs rare-word memorization.
- **Saved-Checkpoint Intervention on Negative Depth Weights:** Zero-clipping only negative weights ($w_{s,i} < 0$) at inference degrades Fresh Holdout NLL by `+0.0110 nats` and reduces teacher-forced `1,400`-token copy top-1 accuracy from `67.58%` to `59.38%` (`-8.20 pp`). Adding the `Cross-Token Bridge` raises `MQAR` (`d=256`) from `6.54%` to `24.81%` (vs. `1.37%` for non-looped `12L`).
- **Negative Results:** Spherical `MuonH` regressed copy accuracy by `-25.2 pp` on unpinned latent KV projections; sparse tile-pruned Cut Cross-Entropy ran `4.53×` slower than dense FP32-LSE chunked GEMMs on unsorted Japanese distributions; and BF16 backward logit recomputation against FP32 `LogSumExp` reverses target gradient signs on high-confidence tokens.

### 2. `1.0B`-Token Multilingual Evaluation and Decode Crossover

<p align="center">
  <img src="assets/figures/fig4_1b_study.png" alt="1B Multilingual Study" width="100%"/>
</p>

- **Bundled Token Efficiency vs. Wall-Clock Time:** Combining the recurrent architecture with `Turbo-Muon` optimization, `Jinen-1B v2` matches the `1,000M`-token validation loss of an AdamW-trained `4:1` GQA+SwiGLU baseline at `607M` tokens (`1.65×` bundled token efficiency), while requiring `2.04×` elapsed A100 time-to-target (`6.20 h` vs. `3.04 h`) due to custom `FoX` and multi-exit training kernels. Holding `Turbo-Muon` fixed, adding the `v2` bundle (`CausalEngram v2` + `Bridge` + detached-`R=1` Glide-WSD) improves retrained Japanese NLL by `-0.0573 nats` (`3.0203 -> 2.9630`).
- **Inference-Time Reliance on `CausalEngram v2` (Full `1.00B` Corpus):** Counting exact 2-grams across all `1,000,000,000` pretraining tokens and zeroing `CausalEngram v2` on saved `v2` weights reveals a monotonic `13.2×` increase in post-training reliance from truly unseen (`0`-count) input prefix 2-grams (`+0.032 nats`) to frequent (`>1,000`) prefixes (`+0.418 nats`), alongside `2.05×` higher per-token reliance on rare target unigrams.
- **Batched Long-Context Decode Crossover:** With `Engram` offloaded to pinned host RAM (`0 MiB` GPU table VRAM), RTX 4090 decoding pays `+0.20 ms/tok` staging latency at `B=1`, crosses over `Modern 12L` between `2k` and `4k` context, and reaches `8,056 tok/s` vs. `4,850 tok/s` (`+66.1%`) at `3.19×` lower peak VRAM (`2.03` vs. `6.48 GiB`) at `T=8,192, B=64`.

### 3. `Jinen-2B` (`1.966B` Inference / `1.970B` Total, `32k` Context) and Post-Training Drift Compensation

<p align="center">
  <img src="assets/figures/fig5_2b_study.png" alt="Jinen-2B Study" width="100%"/>
</p>

- **Pretraining Saturation vs. Post-Training Loop-3 Compensation:** Trained from scratch on `11.76B` raw tokens (`9.63B` forward positions, `$339.16`), `Jinen-2B-Base` improves Japanese holdout BPB from `0.9312` (`R=1`) to `0.8387` (`R=2`), while `R=3` initially saturates (`0.8383 BPB`, $\Delta^{2\to 3} = -0.0005$ nats; Loop 2–3 router Top-2 overlap `0.688`). After multi-teacher post-training (`Jinen-2B V5`, `$10.06`, `leak_count = 0` verified across 8 suites), Loop 2–3 router overlap drops to `0.566` (code/tool) / `0.608` (Japanese) and overall $\Delta^{2\to 3}$ turns positive (`+0.0069` JA, `+0.0066` code/tool, recovering `~13%` of Japanese post-training NLL drift); low-overlap tokens remain significantly associated with larger Loop-3 gain on Japanese after entropy adjustment (`+0.0075 nats`, `95% CI [+0.0040, +0.0111]`), and sub-stratifying by post-training shift shows that raw-corpus gains concentrate on tokens that degraded during `R=2` post-training (`+0.0170 nats` overlap gap on drifted tokens vs. `+0.0006` on non-drifted tokens).

---

## Released Checkpoints

| Model | Parameters (Excl. MTP / GPU / Active) | Context | Training Compute | Hugging Face | Weights License |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Jinen-2B-Base`** | `1.966B / 1.267B / 0.316B` (`1.970B` w/ MTP) | `32,768` | `11.76B` raw tokens (`8× H100`, `$339.16`) | [`tsuza/Jinen-2B-Base`](https://huggingface.co/tsuza/Jinen-2B-Base) | Llama 3.1 Community License |
| **`Jinen-2B`** (V5) | `1.966B / 1.267B / 0.316B` (`1.970B` w/ MTP) | `32,768` | `+15.18M` SFT/FTPO + RLVR + MOPD (`$10.06`) | [`tsuza/Jinen-2B`](https://huggingface.co/tsuza/Jinen-2B) | Mixed Upstream Research |

### Benchmark Reference (`do_sample=False`)

| Model (Pretrain Budget) | BFCL Subset (500) | IFEval Strict | M-IFEval-Ja | HumanEval / JHumanEval / MBPP | Math-64 | Unseen NIAH (`4k/8k/16k/32k`) | 32k Cache | RTX 4090 (`512` / `32k`-full `tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Jinen-2B-Base` (`11.8B`) | — | — | — | `4.9% / — / —` | — | `90 / 40 / 60 / 20%` | `158 MiB` | `365.6 / —` |
| `Jinen-2B @ R=2` (`11.8B`) | `35.0%` | `24.8%` | `11.6%` | `7.9% / 4.9% / 13.2%` | `1.6%` | `100 / 100 / 80 / 30%` | `158 MiB` | `363.7 / 294.8` (`280.8 / 264.3` CPU-Eng) |
| `Jinen-2B @ R=3` (`11.8B`) | `36.0%` | `25.1%` | `10.5%` | `6.7% / 3.7% / 12.8%` | `3.1%` | `100 / 100 / 80 / 30%` | `204 MiB` | `264.7 / 214.5` (`214.6 / 197.7` CPU-Eng) |
| `Sarashina2.2-1B` (`10T+`) | `20.0%*` | `21.6%` | `15.7%` | `21.3% / 18.9% / 20.6%` | — | `10 / 50 / N/A / N/A%` | `672 MiB (@8k)` | — |
| `LFM2.5-1.2B` (`28T`) | `79.0%` | `79.7%` | `35.5%` | `54.9% / 39.0% / 42.0%` | — | `100 / 90 / 100 / 90%` | `384 MiB` | — |

*\*`Jinen-2B` is pretrained on `11.76B` raw tokens (~`1/850` to `1/2,380` of `10T–28T` reference SLMs), so closed-book knowledge, arithmetic, and general coding remain correspondingly bounded. `Sarashina2.2` has no dedicated tool template (`0%` on call splits, `100%` on Irrelevance). `RTX 4090 (tok/s)` reports `Jinen-2B`'s custom CUDA-Graph `IncrementalDecodeSession` (`B=1`, BF16); external SLMs are omitted from the speed column to avoid unfair cross-runtime comparison against eager Hugging Face `transformers`.*

---

## Quickstart

```bash
git clone https://github.com/tsuzakiii/jinen.git
cd jinen
pip install torch tokenizers huggingface_hub numpy triton
pip install -e .

# Japanese chat @ R=2 (downloads tsuza/Jinen-2B automatically on first run)
python scripts/minimal_infer.py \
  --prompt "データベースにインデックスを貼ると検索が速くなる仕組みとトレードオフを簡潔に説明してください。" \
  --loops 2

# JSON-Schema function calling (<tool_call>) @ R=3
python scripts/minimal_infer.py --tool-demo --loops 3

# Host-offloaded Engram mode (~2.81 GiB steady GPU VRAM on RTX 4090)
python scripts/minimal_infer.py --offload-engram-to-cpu --loops 2
```

---

## Repository Layout

- `src/diff_loop_llm/` — Core architecture and custom Triton kernels (`model.py`, `attention.py`, `fox_triton.py`, `residuals.py`, `moe.py`, `engram.py`, `optim.py`, `vocab_loss_triton.py`, `inference.py`, `engram_edit.py`, `v5_leak_guard.py`).
- `paper/` — LaTeX source (`jinen_technical_report.tex`), TikZ schematics (`figures/`), and compiled [`Jinen_Technical_Report.pdf`](paper/Jinen_Technical_Report.pdf).
- `scripts/` — Pretraining shard streaming, V5 post-training, saved-checkpoint diagnostics (`run_astra_techreport_diagnostics.py`), figure generation (`generate_jinen_paper_figures.py`), and CLI inference (`minimal_infer.py`).
- `tests/` — Unit and numerical parity tests.

## Citation & License

Source code is released under the [Apache License 2.0](LICENSE). Model weights inherit upstream dataset terms documented in [`tsuza/Jinen-2B-Base`](https://huggingface.co/tsuza/Jinen-2B-Base) and [`tsuza/Jinen-2B`](https://huggingface.co/tsuza/Jinen-2B).

```bibtex
@techreport{tsuzaki2026jinen,
  title   = {Jinen Technical Report: Trading Shared Depth, Sparse Prefix Memory, and Two-Tier Latent KV Cache in Recurrent Language Models},
  author  = {tsuzaki},
  year    = {2026},
  month   = {December},
  url     = {https://github.com/tsuzakiii/jinen}
}
```
