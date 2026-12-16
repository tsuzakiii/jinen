from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diff_loop_llm import (  # noqa: E402
    DiffLoopConfig,
    DiffLoopLM,
    HybridMuonAdamW,
    IncrementalDecodeSession,
)
from diff_loop_llm.mcp_env import parse_assistant_turn  # noqa: E402
from diff_loop_llm.model import (  # noqa: E402
    _ChunkedLinearCEFn,
    _ChunkedLinearDualCEFn,
    _ChunkedLinearMCEFn,
    _ChunkedLinearR3R2MTPFn,
)
from diff_loop_llm.moe import SharedExpertTiedMoEFFN  # noqa: E402
from diff_loop_llm.posttrain_rl import FastRolloutEngine  # noqa: E402
from diff_loop_llm.vocab_loss_triton import _should_use_sparse_cce_bwd  # noqa: E402
import prepare_2b_stream_shards as sharder  # noqa: E402
import runpod_2b_watchdog_guard as watchdog  # noqa: E402
import train as train_mod  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_compact_moe_v2_cfg(*, checkpoint_loops: bool = False) -> DiffLoopConfig:
    return DiffLoopConfig(
        vocab_size=256,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        context_length=32,
        begin_layers=1,
        middle_layers=2,
        num_loops=3,
        end_layers=1,
        checkpoint_loops=checkpoint_loops,
        attn_mode="asym_diff",
        use_qk_norm=True,
        rope_theta=100_000.0,
        use_fox=True,
        fox_long_horizon_heads=1,
        use_attn_subnorm=True,
        attn_subnorm_eps=1e-4,
        attn_output_gate="elem_sigmoid",
        kv_mode="tala_mla",
        tala_base_dim=32,
        tala_stage_dim=16,
        tala_rope_dim=8,
        tala_mla_weight_norm=True,
        multi_exit_residuals=True,
        residual_mode="diff_attn_res",
        mlp_hidden_dim_override=128,
        mlp_activation="swiglu",
        moe_middle_only=True,
        moe_num_experts=6,
        moe_top_k=2,
        moe_shared_ffn_dim=64,
        moe_expert_ffn_dim=64,
        moe_router_z_loss=1e-4,
        moe_bias_update_rate=5e-3,
        moe_share_slot0_during_warmup=True,
        use_engram=True,
        engram_scope="all_stem",
        engram_table_size=256,
        engram_dim=32,
        engram_num_hashes=2,
        engram_orders=(2, 3),
        engram_v2_init=True,
        use_xtoken_bridge=True,
        xtoken_bridge_rank=32,
        mtp_mode="soft",
        loop_mtp_weight=0.15,
        use_eos_doc_reset=True,
        eos_token_id=2,
        use_chunked_ce=True,
        ce_chunk_tokens=32,
    )


def _ddp_gloo_worker(rank: int, world_size: int, port: int, tmp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(1234 + rank)
        cfg = _make_compact_moe_v2_cfg(checkpoint_loops=False)
        model = DiffLoopLM(cfg).to(dtype=torch.float32)
        train_mod._sync_model_from_rank0(model)

        opt = HybridMuonAdamW(
            model,
            muon_lr=0.01,
            adamw_lr=3e-4,
            hyperball=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            engram_lr_mult=5.0,
            compile_muon=False,
            dist_shard=True,
        )
        gen = torch.Generator().manual_seed(9001 + rank * 777)

        for step in range(1, 7):
            # Enable gradient checkpointing on step 2 to stress router recompute guard + DDP sync!
            model.config.checkpoint_loops = (step == 2)
            if step == 4:
                cloned = model.warm_clone_loop0_to_all(clone_r1_exit=False)
                opt.reset_param_slices_state(cloned)
                train_mod._sync_model_from_rank0(model)

            opt.zero_grad(set_to_none=True)
            if step == 1:
                raw = torch.randint(3, cfg.vocab_size, (2, 2 * 16 + 2), generator=gen)
                raw[:, 9] = 2
                main_loss, _ = model.forward_tst_losses(raw[:, :32], raw[:, 2:].view(2, 16, 2), bag_size=2, tst_decay=0.65)
                mtp_loss = main_loss.new_zeros(())
            else:
                seq = torch.randint(3, cfg.vocab_size, (2, 17), generator=gen)
                seq[:, 7] = 2
                inp, tgt = seq[:, :-1], seq[:, 1:]
                main_loss, mtp_loss, _ = model.forward_detached_r1_varloop_losses(
                    inp,
                    tgt,
                    run_r3=(step >= 4 and step % 2 == 0),
                    run_r1=(step % 2 == 1),
                    mtp_weight=0.15,
                )
            tot = main_loss + 0.15 * mtp_loss + model.regularizer_loss()
            tot.backward()
            train_mod._all_reduce_coalesced_grads(model, world_size)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Verify rank 0 == rank 1 parameter-by-parameter and buffer-by-buffer
        state = {
            "params": {n: p.detach().cpu() for n, p in model.named_parameters()},
            "buffers": {n: b.detach().cpu() for n, b in model.named_buffers()},
        }
        torch.save(state, Path(tmp_dir) / f"rank_{rank}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class Test2BMoEDDPAndDecode(unittest.TestCase):
    def test_ddp_gloo_variable_loop_checkpoint_and_warm_clone_parity(self) -> None:
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(_ddp_gloo_worker, args=(2, port, tmpdir), nprocs=2, join=True)
            s0 = torch.load(Path(tmpdir) / "rank_0.pt", map_location="cpu", weights_only=False)
            s1 = torch.load(Path(tmpdir) / "rank_1.pt", map_location="cpu", weights_only=False)

            max_p_diff = 0.0
            for name, p0 in s0["params"].items():
                d = float((p0 - s1["params"][name]).abs().max().item())
                max_p_diff = max(max_p_diff, d)
                self.assertLess(d, 1e-5, f"DDP param mismatch on {name}: max_diff={d}")

            for name, b0 in s0["buffers"].items():
                if b0.is_floating_point():
                    d = float((b0 - s1["buffers"][name]).abs().max().item())
                    self.assertLess(d, 1e-5, f"DDP buffer mismatch on {name}: max_diff={d}")
                else:
                    self.assertTrue(torch.equal(b0, s1["buffers"][name]), f"Int buffer mismatch on {name}")

    def test_2b_preset_budget_and_long_horizon_fox(self) -> None:
        cfg = DiffLoopConfig.diffloop_v2_moe_2b()
        self.assertTrue(cfg.moe_middle_only)
        self.assertEqual(cfg.moe_num_experts, 24)
        self.assertEqual(cfg.moe_shared_ffn_dim, 2688)
        self.assertEqual(cfg.moe_expert_ffn_dim, 2816)
        self.assertEqual(cfg.tala_base_dim, 320)
        self.assertEqual(cfg.tala_stage_dim, 96)
        self.assertEqual(cfg.tala_rope_dim, 64)
        self.assertEqual(cfg.fox_long_horizon_heads, 1)

        # Verify long-horizon +2.5 signal head boost vs baseline on tiny TALA-MLA blocks
        cfg_lh = _make_compact_moe_v2_cfg()
        cfg_base = DiffLoopConfig(**{**cfg_lh.__dict__, "fox_long_horizon_heads": 0})
        from diff_loop_llm.attention import UnifiedDiffAttention

        a_lh = UnifiedDiffAttention(cfg_lh, layer_idx=0, num_slots=3)
        a_base = UnifiedDiffAttention(cfg_base, layer_idx=0, num_slots=3)
        assert a_lh.forget_slot_bias is not None and a_base.forget_slot_bias is not None
        diff = a_lh.forget_slot_bias[0] - a_base.forget_slot_bias[0]
        self.assertEqual(int((diff > 2.4).sum().item()), 1)
        self.assertAlmostEqual(float(diff.max().item()), 2.5, places=4)

    def test_moe_cuda_graph_decode_and_rollout_parity_gpu(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for CUDA-Graph IncrementalDecodeSession test")

        torch.manual_seed(20263)
        # Exercise full 2.0B attention widths (tala_base_dim=320, tala_stage_dim=96, k_pe=64, head_dim=128) + MoE!
        cfg = DiffLoopConfig(
            vocab_size=512,
            dim=256,
            n_heads=10,
            n_kv_heads=2,
            head_dim=128,
            context_length=128,
            begin_layers=1,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            use_qk_norm=True,
            rope_theta=100_000.0,
            use_fox=True,
            fox_long_horizon_heads=1,
            use_attn_subnorm=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=320,
            tala_stage_dim=96,
            tala_rope_dim=64,
            tala_mla_weight_norm=True,
            multi_exit_residuals=True,
            residual_mode="diff_attn_res",
            mlp_hidden_dim_override=384,
            mlp_activation="swiglu",
            moe_middle_only=True,
            moe_num_experts=8,
            moe_top_k=2,
            moe_shared_ffn_dim=256,
            moe_expert_ffn_dim=256,
            moe_router_z_loss=1e-4,
            use_engram=True,
            engram_scope="all_stem",
            engram_table_size=512,
            engram_dim=64,
            engram_num_hashes=2,
            engram_orders=(2, 3),
            engram_v2_init=True,
            use_xtoken_bridge=True,
            xtoken_bridge_rank=64,
            mtp_mode="soft",
            use_eos_doc_reset=True,
            eos_token_id=2,
        )
        model = DiffLoopLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        # Ensure Engram v2 memory table has non-zero entries so offload path is meaningfully tested
        for blk in model.begin:
            if blk.engram is not None:
                with torch.no_grad():
                    blk.engram.memory_table.weight.normal_(mean=0.0, std=0.05)

        prompt = torch.randint(3, cfg.vocab_size, (2, 12), device="cuda", dtype=torch.long)
        prompt[0, 5] = 2  # EOS isolation check inside batch
        step_toks = torch.randint(3, cfg.vocab_size, (2, 5), device="cuda", dtype=torch.long)
        full_ids = torch.cat([prompt, step_toks], dim=1)

        with torch.no_grad():
            ref_r2_fp32 = DiffLoopLM(cfg).to(device="cuda", dtype=torch.float32)
            ref_r2_fp32.load_state_dict({k: v.detach().clone().to(dtype=torch.float32) for k, v in model.state_dict().items()})
            ref_r2_fp32.eval()
            sess_fp32 = IncrementalDecodeSession(
                ref_r2_fp32,
                batch_size=2,
                max_seq_len=64,
                active_loops=2,
                dtype=torch.float32,
                device="cuda",
                use_cuda_graph=False,
                offload_engram_to_cpu=False,
            )
            p_fp32 = sess_fp32.prefill(prompt, last_token_only=True)
            outs_fp32 = [p_fp32[:, -1:, :].float()]
            for s_i in range(step_toks.shape[1]):
                outs_fp32.append(sess_fp32.decode_step(step_toks[:, s_i : s_i + 1]).float())
            ref_fp32 = ref_r2_fp32(full_ids, active_loops=2)[:, 11:, :].float()
            fp32_err = float((torch.cat(outs_fp32[:-1], dim=1) - ref_fp32[:, : step_toks.shape[1], :]).abs().max().item())
            self.assertLess(fp32_err, 1e-4, f"FP32 MoE+MLA-320d exact parity failed: {fp32_err}")
            del ref_r2_fp32, sess_fp32

            ref_r2 = model(full_ids, active_loops=2)[:, 11:, :].float()
            ref_r3 = model(full_ids, active_loops=3)[:, 11:, :].float()

        for eff_r, ref_lg, offload_flag in ((2, ref_r2, False), (3, ref_r3, True)):
            sess = IncrementalDecodeSession(
                model,
                batch_size=2,
                max_seq_len=64,
                active_loops=eff_r,
                dtype=torch.bfloat16,
                device="cuda",
                use_cuda_graph=True,
                offload_engram_to_cpu=offload_flag,
            )
            with torch.no_grad():
                p_lg = sess.prefill(prompt, last_token_only=True)
                outs = [p_lg[:, -1:, :].float()]
                for s_i in range(step_toks.shape[1]):
                    d_lg = sess.decode_step(step_toks[:, s_i : s_i + 1])
                    outs.append(d_lg.float())
            # Match decode predictions at positions [11, 12, 13, 14, 15] against ref[:, :5, :]
            dec_pred = torch.cat(outs[:-1], dim=1)
            diff_abs = (dec_pred - ref_lg[:, : step_toks.shape[1], :]).abs()
            mean_err = float(diff_abs.mean().item())
            max_err = float(diff_abs.max().item())
            self.assertLess(mean_err, 1e-2, f"CUDA-Graph MoE decode mean err too high (R={eff_r}, offload={offload_flag}): {mean_err}")
            self.assertLess(max_err, 3e-2, f"CUDA-Graph MoE decode max err too high (R={eff_r}, offload={offload_flag}): {max_err}")
            self.assertIsNotNone(sess._cuda_graph)

        # Verify FastRolloutEngine captures CUDA Graphs cleanly & produces finite rollouts
        # Note: recreate clean GPU model if Engram was offloaded to CPU above
        for blk in model.begin:
            if blk.engram is not None:
                blk.engram.memory_table.weight = torch.nn.Parameter(
                    blk.engram.memory_table.weight.detach().to(device="cuda", dtype=torch.bfloat16)
                )
        eng = FastRolloutEngine(model, device="cuda", max_seq_len=64)
        seqs = eng.generate_grouped_turn1([[3, 12, 18, 25]], group_size=2, active_loops=2, max_new_tokens=6, temperature=0.8)
        self.assertEqual(len(seqs), 2)
        self.assertTrue(all(len(s) >= 1 for s in seqs))

    def test_streaming_sharder_end_to_end_train_and_init_ckpt_cpu(self) -> None:
        tok_path = ROOT / "data" / "ja_showcase_1b" / "tokenizer.json"
        if not tok_path.exists():
            self.skipTest(f"Missing tokenizer at {tok_path}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            shards_d = tmp_p / "shards"
            out1 = tmp_p / "run1"
            out2 = tmp_p / "run2"

            ns = types.SimpleNamespace(
                tokenizer=str(tok_path),
                output_dir=str(shards_d),
                stage="stage1",
                ja_frac=-1.0,
                en_frac=-1.0,
                code_math_frac=-1.0,
                tool_frac=-1.0,
                max_tokens=16_000,
                max_shards=0,
                keep_max_shards=0,
                shard_tokens=5_000,
                val_tokens_per_split=1_500,
                val_mod=10,
                num_workers=2,
                docs_per_batch=12,
                seed=2026,
                local_jsonl="",
                smoke_synthetic=True,
                flush_partial_shard=True,
            )
            sharder.run_sharding(ns)

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            cmd1 = [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--data-shards-dir",
                str(shards_d),
                "--output-dir",
                str(out1),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile-model",
                "--vocab-size",
                "65536",
                "--dim",
                "64",
                "--n-heads",
                "4",
                "--n-kv-heads",
                "2",
                "--head-dim",
                "16",
                "--context-length",
                "32",
                "--mlp-hidden-dim",
                "128",
                "--kv-mode",
                "tala_mla",
                "--tala-base-dim",
                "32",
                "--tala-stage-dim",
                "16",
                "--tala-rope-dim",
                "8",
                "--tala-mla-weight-norm",
                "--attn-output-gate",
                "elem_sigmoid",
                "--use-fox",
                "--fox-long-horizon-heads",
                "1",
                "--use-eos-doc-reset",
                "--multi-exit-residuals",
                "--num-loops",
                "3",
                "--moe-middle-only",
                "--moe-num-experts",
                "6",
                "--moe-top-k",
                "2",
                "--moe-shared-ffn-dim",
                "64",
                "--moe-expert-ffn-dim",
                "64",
                "--moe-share-slot0-during-warmup",
                "--use-xtoken-bridge",
                "--xtoken-bridge-rank",
                "32",
                "--use-engram",
                "--engram-v2-init",
                "--engram-table-size",
                "256",
                "--engram-dim",
                "32",
                "--mtp-mode",
                "soft",
                "--use-chunked-ce",
                "--ce-chunk-tokens",
                "32",
                "--varloop-detached-r1",
                "--varloop-warm-clone-all-step",
                "3",
                "--tst-sandwich",
                "--tst-start-step",
                "1",
                "--tst-frac",
                "0.25",
                "--tst-bag-size",
                "2",
                "--batch-size",
                "2",
                "--max-steps",
                "4",
                "--warmup-steps",
                "1",
                "--log-every",
                "1",
                "--eval-every",
                "4",
                "--eval-context-length",
                "16",
                "--eval-batch-size",
                "1",
                "--eval-batches",
                "2",
                "--save-every",
                "4",
            ]
            subprocess.run(cmd1, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            ckpt_p = out1 / "ckpt_latest.pt"
            self.assertTrue(ckpt_p.exists())
            recs = [json.loads(line) for line in (out1 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 4)
            final_rec = recs[-1]
            for req_key in (
                "step",
                "tokens_done",
                "raw_tokens_done",
                "tok_per_sec",
                "raw_tok_per_sec",
                "train_loss",
                "val_loss_ja",
                "val_loss_en",
                "val_loss_code",
                "grad_norm",
                "moe_max_load_ratio",
                "diff_attn_gain",
                "fox_forget_mean",
            ):
                self.assertIn(req_key, final_rec, f"Missing telemetry key '{req_key}' in metrics.jsonl")

            # Resume into Stage-2 64-ctx with RoPE ABF 500k + grad-checkpoint
            cmd2 = [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--data-shards-dir",
                str(shards_d),
                "--output-dir",
                str(out2),
                "--init-from-checkpoint",
                str(ckpt_p),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile-model",
                "--vocab-size",
                "65536",
                "--dim",
                "64",
                "--n-heads",
                "4",
                "--n-kv-heads",
                "2",
                "--head-dim",
                "16",
                "--context-length",
                "48",
                "--rope-theta",
                "500000.0",
                "--grad-checkpoint",
                "--mlp-hidden-dim",
                "128",
                "--kv-mode",
                "tala_mla",
                "--tala-base-dim",
                "32",
                "--tala-stage-dim",
                "16",
                "--tala-rope-dim",
                "8",
                "--tala-mla-weight-norm",
                "--attn-output-gate",
                "elem_sigmoid",
                "--use-fox",
                "--fox-long-horizon-heads",
                "1",
                "--use-eos-doc-reset",
                "--multi-exit-residuals",
                "--num-loops",
                "3",
                "--moe-middle-only",
                "--moe-num-experts",
                "6",
                "--moe-top-k",
                "2",
                "--moe-shared-ffn-dim",
                "64",
                "--moe-expert-ffn-dim",
                "64",
                "--use-xtoken-bridge",
                "--xtoken-bridge-rank",
                "32",
                "--use-engram",
                "--engram-v2-init",
                "--engram-table-size",
                "256",
                "--engram-dim",
                "32",
                "--mtp-mode",
                "soft",
                "--use-chunked-ce",
                "--ce-chunk-tokens",
                "32",
                "--batch-size",
                "1",
                "--max-steps",
                "2",
                "--log-every",
                "1",
                "--eval-every",
                "0",
                "--save-every",
                "0",
            ]
            subprocess.run(cmd2, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            recs2 = [json.loads(line) for line in (out2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs2), 2)

    def test_target_wall_hours_calibration_lazy_val_refresh_and_watchdog_multistage(self) -> None:
        # 1. Calibration helper math (TST speedup weighting + compile-elapsed subtraction + clamp)
        cal_steps, sps, eff_sec = train_mod.calibrate_target_max_steps(
            target_wall_hours=7.8,
            elapsed_from_start_sec=180.0,
            window_sec=36.0,
            window_steps=36,
            current_step=60,
            tst_enabled=True,
            tst_frac=0.25,
            tst_speed_ratio=0.85,
            min_steps=400,
            max_steps_cap=200_000,
        )
        # s1=1.0s/step -> eff = 1.0*(0.75 + 0.25*0.85) = 0.9625s/step; remaining=(7.8*3600-180)=27900s -> 60+28987=29047
        self.assertAlmostEqual(sps, 1.0, places=5)
        self.assertAlmostEqual(eff_sec, 0.9625, places=5)
        self.assertEqual(cal_steps, 29047)

        cal_clamped_lo, _, _ = train_mod.calibrate_target_max_steps(
            target_wall_hours=0.01,
            elapsed_from_start_sec=100.0,
            window_sec=20.0,
            window_steps=10,
            current_step=60,
            tst_enabled=False,
            tst_frac=0.0,
            min_steps=400,
            max_steps_cap=200_000,
        )
        self.assertEqual(cal_clamped_lo, 400)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            shards_d = tmp_p / "shards"
            shards_d.mkdir()

            # 2. Lazy _refresh_val_bins_map picks up val splits created after startup + updates when grown
            val_map: dict[str, np.memmap] = {}
            val_sizes: dict[str, int] = {}
            self.assertFalse(train_mod._refresh_val_bins_map(shards_d, val_map, val_sizes, min_val_bytes=64))
            self.assertEqual(len(val_map), 0)

            np.arange(100, dtype=np.uint16).tofile(shards_d / "val_ja.uint16.bin")
            np.arange(100, dtype=np.uint16).tofile(shards_d / "val_en.uint16.bin")
            self.assertTrue(train_mod._refresh_val_bins_map(shards_d, val_map, val_sizes, min_val_bytes=64))
            self.assertEqual(set(val_map.keys()), {"ja", "en"})
            np.arange(150, dtype=np.uint16).tofile(shards_d / "val_code_tool.uint16.bin")
            self.assertTrue(train_mod._refresh_val_bins_map(shards_d, val_map, val_sizes, min_val_bytes=64))
            self.assertEqual(set(val_map.keys()), {"ja", "en", "code"})
            del val_map

            # 3. End-to-end short train.py run with --target-wall-hours + --tst-sandwich calibration
            rng = np.random.default_rng(1234)
            rng.integers(3, 256, size=8192, dtype=np.uint16).tofile(shards_d / "shard_0000.uint16.bin")
            out_cal = tmp_p / "cal_out"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--data-shards-dir",
                str(shards_d),
                "--output-dir",
                str(out_cal),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile-model",
                "--vocab-size",
                "256",
                "--dim",
                "64",
                "--n-heads",
                "4",
                "--n-kv-heads",
                "2",
                "--head-dim",
                "16",
                "--context-length",
                "16",
                "--begin-layers",
                "1",
                "--middle-layers",
                "1",
                "--num-loops",
                "2",
                "--end-layers",
                "1",
                "--mlp-hidden-dim",
                "128",
                "--kv-mode",
                "standard",
                "--residual-mode",
                "standard",
                "--mtp-mode",
                "none",
                "--optimizer",
                "adamw",
                "--batch-size",
                "1",
                "--max-steps",
                "100",
                "--warmup-steps",
                "1",
                "--target-wall-hours",
                "0.002",
                "--calibrate-start-step",
                "2",
                "--calibrate-end-step",
                "3",
                "--calibrate-min-steps",
                "5",
                "--calibrate-max-steps",
                "7",
                "--tst-sandwich",
                "--tst-frac",
                "0.30",
                "--log-every",
                "1",
                "--eval-every",
                "1",
                "--eval-context-length",
                "16",
                "--eval-batch-size",
                "1",
                "--eval-batches",
                "1",
                "--save-every",
                "0",
            ]
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            m_recs = [json.loads(line) for line in (out_cal / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            cal_events = [r for r in m_recs if r.get("event") == "calibrated_max_steps"]
            self.assertEqual(len(cal_events), 1)
            comp_json_p = out_cal / "completed.json"
            self.assertTrue(comp_json_p.exists())
            comp_rec = json.loads(comp_json_p.read_text(encoding="utf-8"))
            new_ms = int(cal_events[0]["calibrated_max_steps"])
            self.assertTrue(5 <= new_ms <= 7)
            self.assertEqual(int(comp_rec["step"]), new_ms)
            self.assertTrue((out_cal / f"model-final-step-{new_ms:08d}.pt").exists())

            # 4. Watchdog multi-stage comma-separated metrics-path handling
            s1_m = tmp_p / "s1" / "metrics.jsonl"
            s2_m = tmp_p / "s2" / "metrics.jsonl"
            s1_m.parent.mkdir(parents=True, exist_ok=True)
            s2_m.parent.mkdir(parents=True, exist_ok=True)
            hb_p = tmp_p / "hb.json"
            pid_f = tmp_p / "pid"
            pid_f.write_text(str(os.getpid()), encoding="utf-8")

            s1_m.write_text(
                "\n".join(
                    [
                        json.dumps({"step": 500, "tokens": 5_000_000, "loss": 3.1, "window_tokens_per_sec": 350000.0}),
                        json.dumps({"event": "completed", "step": 500}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            ns_wd = types.SimpleNamespace(
                max_wall_hours=11.3,
                hourly_rate_usd=21.52,
                max_budget_usd=245.0,
                post_exit_grace_min=25.0,
                poll_interval_sec=60.0,
                train_pid=0,
                train_pid_file=str(pid_f),
                exit_status_file="",
                metrics_path=f"{s1_m},{s2_m}",
                checkpoint_dir="",
                heartbeat_path=str(hb_p),
                target_total_tokens=10_000_000.0,
                pod_id="pod_test",
                api_key="key",
                api_url="https://api.runpod.io/graphql",
                on_abort_action="auto",
                has_ckpt_action="stop",
                on_clean_exit="none",
                graceful_upload_cmd="",
                start_timestamp=time.time() - 100.0,
                max_iterations=1,
                skip_nvidia_smi=True,
                dry_run=True,
            )
            wd = watchdog.RunPodWatchdog(ns_wd)
            hb_between = wd.step_once()
            # Between Stage 1 completion and Stage 2 creation, status MUST stay "running"!
            self.assertEqual(hb_between["status"], "running")
            self.assertEqual(hb_between["step"], 500)

            s2_m.write_text(
                json.dumps({"step": 12, "tokens": 6_291_456, "loss": 2.45, "window_tokens_per_sec": 290000.0}) + "\n",
                encoding="utf-8",
            )
            os.utime(s2_m, (time.time() + 2.0, time.time() + 2.0))
            hb_s2 = wd.step_once()
            self.assertEqual(hb_s2["status"], "running")
            self.assertEqual(hb_s2["step"], 12)
            self.assertEqual(hb_s2["train_loss"], 2.45)

            with s2_m.open("a", encoding="utf-8") as fp_s2:
                fp_s2.write(json.dumps({"event": "completed", "step": 12}) + "\n")
            hb_done = wd.step_once()
            self.assertEqual(hb_done["status"], "completed")

    # ------------------------------------------------------------------
    # GPT-6.3-Astra Pre-Flight Remediation Regression Tests (Items 1..8)
    # ------------------------------------------------------------------

    def test_astra_1_cce_fp32_parity_no_sign_flip_and_eps_bound(self) -> None:
        self.assertEqual(DiffLoopConfig().cce_filter_eps, 0.0)
        self.assertEqual(DiffLoopConfig.diffloop_v2_moe_2b().cce_filter_eps, 0.0)
        self.assertEqual(train_mod.build_arg_parser().get_default("cce_filter_eps"), 0.0)

        # Confident target row producing logit ~16.0703 (where BF16 softmax vs FP32 LSE could flip sign)
        torch.manual_seed(6301)
        n_rows, dim, vocab = 6, 32, 128
        w_base = torch.randn(vocab, dim, dtype=torch.bfloat16) * 0.2
        z_base = torch.randn(n_rows, dim, dtype=torch.bfloat16) * 0.2
        t_ce = torch.tensor([5, 17, 42, 88, 3, 101], dtype=torch.long)
        # Align row 0 strongly along w_base[5] to hit ~16.07 logit in BF16
        w5_u = F.normalize(w_base[5].float(), dim=0)
        w_base[5] = (4.0 * w5_u).to(torch.bfloat16)
        z_base[0] = (4.018 * w5_u).to(torch.bfloat16)

        # Confident BF16 activation + FP32 master weight check (real Stage-1/2 H100 regime)
        z_fn = z_base.clone().detach().requires_grad_(True)
        w_fn = w_base.clone().detach().float().requires_grad_(True)
        loss_fn = _ChunkedLinearCEFn.apply(z_fn, w_fn, t_ce, 2, -100, None, 0.0, False)
        loss_fn.backward()

        z_ref = z_base.clone().detach().float().requires_grad_(True)
        w_ref = w_base.clone().detach().float().requires_grad_(True)
        loss_ref = F.cross_entropy(F.linear(z_ref, w_ref), t_ce)
        loss_ref.backward()

        assert z_fn.grad is not None and w_fn.grad is not None
        assert z_ref.grad is not None and w_ref.grad is not None
        self.assertLess(float((loss_fn - loss_ref).abs().item()), 1e-4)
        self.assertLess(float((z_fn.grad.float() - z_ref.grad).abs().max().item()), 1e-3)
        self.assertLess(float((w_fn.grad.float() - w_ref.grad).abs().max().item()), 1e-4)
        # Verify zero sign flips on the confident w_fn[5] row!
        nz = w_ref.grad[5].abs() > 1e-6
        self.assertTrue(bool(((w_fn.grad[5, nz] * w_ref.grad[5, nz]) > 0).all()))

        # MCE FP32 parity check
        t_bags = torch.tensor([[5, 11], [17, 17], [42, -100], [88, 99], [3, 4], [101, 102]], dtype=torch.long)
        bw = torch.tensor([0.6, 0.4], dtype=torch.float32)
        z_m = z_base.clone().detach().requires_grad_(True)
        w_m = w_base.clone().detach().float().requires_grad_(True)
        l_mce = _ChunkedLinearMCEFn.apply(z_m, w_m, t_bags, 2, -100, None, bw, 0.0, False)
        l_mce.backward()

        z_mr = z_base.clone().detach().float().requires_grad_(True)
        w_mr = w_base.clone().detach().float().requires_grad_(True)
        lg_mr = F.linear(z_mr, w_mr)
        row_losses = []
        for r_i in range(n_rows):
            b0, b1 = int(t_bags[r_i, 0]), int(t_bags[r_i, 1])
            lse_i = torch.logsumexp(lg_mr[r_i], dim=-1)
            if b1 == -100:
                row_losses.append(lse_i - lg_mr[r_i, b0])
            else:
                row_losses.append(lse_i - (0.6 * lg_mr[r_i, b0] + 0.4 * lg_mr[r_i, b1]))
        l_mr = torch.stack(row_losses).mean()
        l_mr.backward()
        assert z_m.grad is not None and w_m.grad is not None
        assert z_mr.grad is not None and w_mr.grad is not None
        self.assertLess(float((z_m.grad.float() - z_mr.grad).abs().max().item()), 1e-3)
        self.assertLess(float((w_m.grad.float() - w_mr.grad).abs().max().item()), 1e-4)

        # Verify dropped-mass bound (vocab - min_active_vocab) * eff_eps <= 0.01 inside _should_use_sparse_cce_bwd
        # Vocab=65536, min_lse=0.0, tile_max=-12 across all non-target tiles except 1 active tile (128 tokens)
        num_mb, num_vb = 2, 512  # 512 * 128 = 65536
        ml = torch.zeros((num_mb,), dtype=torch.float32)
        tm = torch.full((num_mb, num_vb), -12.0, dtype=torch.float32)
        tht = torch.zeros((num_mb, num_vb), dtype=torch.bool)
        tht[:, 0] = True
        tm[:, 0] = 0.0
        # filter_eps = 1e-4 -> (65536 - 128) * 1e-4 = 6.54 > 0.01 -> must tighten eff_eps -> ~0.01 / 65536 = 1.52e-7
        # At tile_max=-12 -> thresh is -15.7 -> ALL tiles become active (>20% active -> force_sparse=False picks exact dense!)
        use_sp, act_t = _should_use_sparse_cce_bwd(
            65536, ml, tm, tht, filter_eps=1e-4, force_sparse=False, ce_mean=0.5, loss_mean_t=None
        )
        self.assertFalse(use_sp)
        assert act_t is not None
        self.assertEqual(float(act_t.float().mean().item()), 1.0)

    def test_astra_2_soft_mtp_tied_lm_head_exact_kl_grads(self) -> None:
        torch.manual_seed(6302)
        cfg = DiffLoopConfig(
            vocab_size=64,
            dim=24,
            n_heads=4,
            n_kv_heads=2,
            head_dim=6,
            context_length=8,
            begin_layers=1,
            middle_layers=1,
            num_loops=3,
            end_layers=1,
            mlp_hidden_dim_override=32,
            kv_mode="standard",
            residual_mode="standard",
            mtp_mode="soft",
            loop_mtp_weight=0.25,
            use_eos_doc_reset=True,
            eos_token_id=2,
            use_chunked_ce=True,
            ce_chunk_tokens=4,
            cce_filter_eps=0.0,
        )
        bsz, seq_len, dim, vocab = 2, 6, cfg.dim, cfg.vocab_size
        inp_ids = torch.randint(3, vocab, (bsz, seq_len))
        inp_ids[0, 2] = 2  # EOS boundary mid-sequence in batch 0
        tgt_ids = torch.cat([inp_ids[:, 1:], torch.randint(3, vocab, (bsz, 1))], dim=1)
        tgt_ids[1, 4] = -100  # extra PAD/ignored token

        base_feat = torch.randn(bsz, seq_len, dim) * 0.4
        base_feat_2 = torch.randn(bsz, seq_len, dim) * 0.4
        base_w = torch.randn(vocab, dim) * 0.3

        # Case A: DualCE (both chunked=True and chunked=False) exact Soft-MTP KL tied-W gradient!
        for use_ck in (True, False):
            m_dual = DiffLoopLM(DiffLoopConfig(**{**cfg.__dict__, "use_chunked_ce": use_ck})).float()
            with torch.no_grad():
                m_dual.lm_head.weight.copy_(base_w)
            h_test = base_feat.clone().detach().requires_grad_(True)
            m_dual.zero_grad()
            ce_d, mtp_d = m_dual.forward_ntp_and_mtp_losses(h_test, tgt_ids, mtp_weight_override=0.25, ntp_loss_scale=0.5)
            tot_d = 0.5 * ce_d + 0.25 * mtp_d
            tot_d.backward()

            m_ref = DiffLoopLM(DiffLoopConfig(**{**cfg.__dict__, "use_chunked_ce": False})).float()
            m_ref.load_state_dict(m_dual.state_dict())
            h_ref = base_feat.clone().detach().requires_grad_(True)
            m_ref.zero_grad()
            lg_ntp = m_ref.lm_head(h_ref).float()
            ce_ref = F.cross_entropy(lg_ntp.reshape(-1, vocab), tgt_ids.reshape(-1), ignore_index=-100)
            valid_ntp = tgt_ids != -100
            invalid_mtp = (~valid_ntp[:, :-1]) | (~valid_ntp[:, 1:]) | (tgt_ids[:, :-1] == 2)
            mask_mtp = (~invalid_mtp).float()
            h_mtp_ref = m_ref.compute_mtp_hidden(h_ref, tgt_ids)
            lg_mtp = m_ref.lm_head(h_mtp_ref).float()
            p_teacher = F.softmax(lg_ntp[:, 1:, :].detach(), dim=-1)
            log_student = F.log_softmax(lg_mtp, dim=-1)
            kl_per_tok = F.kl_div(log_student, p_teacher, reduction="none").sum(dim=-1)
            kl_ref = (kl_per_tok * mask_mtp).sum() / mask_mtp.sum().clamp_min(1.0)
            tot_ref = 0.5 * ce_ref + 0.25 * kl_ref
            tot_ref.backward()

            assert h_test.grad is not None and h_ref.grad is not None
            assert m_dual.lm_head.weight.grad is not None and m_ref.lm_head.weight.grad is not None
            assert m_dual.mtp_proj is not None and m_ref.mtp_proj is not None
            assert m_dual.mtp_proj.weight.grad is not None and m_ref.mtp_proj.weight.grad is not None
            self.assertLess(float((h_test.grad - h_ref.grad).abs().max().item()), 1e-5, f"DualCE dH err (chunked={use_ck})")
            self.assertLess(
                float((m_dual.lm_head.weight.grad - m_ref.lm_head.weight.grad).abs().max().item()),
                1e-5,
                f"DualCE tied lm_head dW err (chunked={use_ck})",
            )
            self.assertLess(
                float((m_dual.mtp_proj.weight.grad - m_ref.mtp_proj.weight.grad).abs().max().item()),
                1e-5,
                f"DualCE mtp_proj dW err (chunked={use_ck})",
            )

        # Case B: _ChunkedLinearR3R2MTPFn exact Soft-MTP KL tied-W gradient on B=2!
        m_r3 = DiffLoopLM(cfg).float()
        with torch.no_grad():
            m_r3.lm_head.weight.copy_(base_w)
        h3_t = base_feat.clone().detach().requires_grad_(True)
        h2_t = base_feat_2.clone().detach().requires_grad_(True)
        h_mtp_t, mtp_tgt_t, ntp_f3_t = m_r3._prepare_mtp_inputs(
            h3_t, tgt_ids, mtp_weight_override=0.25, ntp_loss_scale=0.50
        )
        m_r3.zero_grad()
        ce3_fn, ce2_fn, kl_fn, mtp_fn = _ChunkedLinearR3R2MTPFn.apply(
            ntp_f3_t.reshape(-1, dim),
            h2_t.reshape(-1, dim),
            tgt_ids.reshape(-1),
            h_mtp_t.reshape(-1, dim),
            mtp_tgt_t.reshape(-1),
            m_r3.lm_head.weight,
            None,
            True,
            True,
            3,
            -100,
            True,
            seq_len,
        )
        loss_fn_all = 0.50 * ce3_fn + 0.50 * ce2_fn + 0.15 * kl_fn + 0.25 * mtp_fn
        loss_fn_all.backward()

        m_ref2 = DiffLoopLM(cfg).float()
        m_ref2.load_state_dict(m_r3.state_dict())
        h3_r = base_feat.clone().detach().requires_grad_(True)
        h2_r = base_feat_2.clone().detach().requires_grad_(True)
        m_ref2.zero_grad()
        lg3 = m_ref2.lm_head(h3_r).float()
        lg2 = m_ref2.lm_head(h2_r).float()
        ce3_r = F.cross_entropy(lg3.reshape(-1, vocab), tgt_ids.reshape(-1), ignore_index=-100)
        ce2_r = F.cross_entropy(lg2.reshape(-1, vocab), tgt_ids.reshape(-1), ignore_index=-100)
        vn = (tgt_ids != -100).float().reshape(-1)
        kl32_r = (
            F.kl_div(F.log_softmax(lg2.reshape(-1, vocab), dim=-1), F.softmax(lg3.detach().reshape(-1, vocab), dim=-1), reduction="none").sum(dim=-1) * vn
        ).sum() / vn.sum().clamp_min(1.0)
        hm_r = m_ref2.compute_mtp_hidden(h3_r, tgt_ids)
        lgm_r = m_ref2.lm_head(hm_r).float()
        valid_ntp = tgt_ids != -100
        invalid_mtp = (~valid_ntp[:, :-1]) | (~valid_ntp[:, 1:]) | (tgt_ids[:, :-1] == 2)
        mm_r = (~invalid_mtp).float()
        mtp_kl_r = (
            F.kl_div(F.log_softmax(lgm_r, dim=-1), F.softmax(lg3[:, 1:, :].detach(), dim=-1), reduction="none").sum(dim=-1) * mm_r
        ).sum() / mm_r.sum().clamp_min(1.0)
        loss_ref_all = 0.50 * ce3_r + 0.50 * ce2_r + 0.15 * kl32_r + 0.25 * mtp_kl_r
        loss_ref_all.backward()

        assert h3_t.grad is not None and h3_r.grad is not None
        assert h2_t.grad is not None and h2_r.grad is not None
        assert m_r3.lm_head.weight.grad is not None and m_ref2.lm_head.weight.grad is not None
        self.assertLess(float((h3_t.grad - h3_r.grad).abs().max().item()), 1e-5)
        self.assertLess(float((h2_t.grad - h2_r.grad).abs().max().item()), 1e-5)
        self.assertLess(float((m_r3.lm_head.weight.grad - m_ref2.lm_head.weight.grad).abs().max().item()), 1e-5)

    def test_astra_3_warm_clone_r3_preserves_r2_and_unshares_moe_routers(self) -> None:
        cfg = _make_compact_moe_v2_cfg()
        model = DiffLoopLM(cfg).float()
        with torch.no_grad():
            for blk in model.middle:
                blk.attn_norms[1].weight.fill_(1.73)
                blk.ffn_norms[1].weight.fill_(1.31)
                blk.ffn_out_scale[1].fill_(0.88)
                assert blk.attn.forget_slot_bias is not None and blk.attn.lambda_slot_bias is not None
                blk.attn.forget_slot_bias[1].fill_(0.42)
                blk.attn.lambda_slot_bias[1].fill_(-0.37)
                if blk.attn.tala_stage_projs is not None:
                    blk.attn.tala_stage_projs[1].weight.uniform_(0.1, 0.2)
            assert model.xtoken_bridge is not None
            model.xtoken_bridge.prev_down[0].weight.uniform_(0.05, 0.15)
            model.xtoken_bridge.xtoken_gain[0].fill_(0.19)
            assert hasattr(model.residuals, "q_pos")
            model.residuals.q_pos.data.normal_(0.0, 0.2)  # type: ignore[union-attr]

        snap_attn1 = [blk.attn_norms[1].weight.detach().clone() for blk in model.middle]
        snap_ffn1 = [blk.ffn_norms[1].weight.detach().clone() for blk in model.middle]
        snap_fscale1 = [blk.ffn_out_scale[1].detach().clone() for blk in model.middle]
        snap_stage1 = [blk.attn.tala_stage_projs[1].weight.detach().clone() for blk in model.middle if blk.attn.tala_stage_projs is not None]
        snap_xb0 = model.xtoken_bridge.prev_down[0].weight.detach().clone()  # type: ignore[union-attr]
        end_base = cfg.begin_layers + cfg.middle_layers * cfg.num_loops
        tail_per = cfg.end_layers + 1
        r2_q_snap = model.residuals.q_pos[end_base + 2 * tail_per : end_base + 3 * tail_per].detach().clone()  # type: ignore[index]

        cloned = model.warm_clone_loop_slot(src_slot=1, dst_slot=2, clone_r1_exit=False)
        self.assertGreater(len(cloned), 0)

        for m_i, blk in enumerate(model.middle):
            # Slot 1 strictly preserved
            self.assertTrue(torch.equal(blk.attn_norms[1].weight, snap_attn1[m_i]))
            self.assertTrue(torch.equal(blk.ffn_norms[1].weight, snap_ffn1[m_i]))
            self.assertTrue(torch.equal(blk.ffn_out_scale[1], snap_fscale1[m_i]))
            assert blk.attn.tala_stage_projs is not None
            self.assertTrue(torch.equal(blk.attn.tala_stage_projs[1].weight, snap_stage1[m_i]))
            # Slot 2 cloned from slot 1
            self.assertTrue(torch.equal(blk.attn_norms[2].weight, snap_attn1[m_i]))
            self.assertTrue(torch.equal(blk.ffn_norms[2].weight, snap_ffn1[m_i]))
            self.assertTrue(torch.equal(blk.attn.tala_stage_projs[2].weight, snap_stage1[m_i]))
            # MoE router slot 0 -> 1 & 2 unshared
            assert isinstance(blk.ffn, SharedExpertTiedMoEFFN)
            self.assertFalse(blk.ffn.router.share_slot0_during_warmup)
            self.assertTrue(bool(blk.ffn.router._routers_cloned_buf.item()))
            self.assertEqual(blk.ffn.router.resolve_slot(1), 1)
            self.assertEqual(blk.ffn.router.resolve_slot(2), 2)
            self.assertTrue(torch.equal(blk.ffn.router.routers[1].weight, blk.ffn.router.routers[0].weight))
            self.assertTrue(torch.equal(blk.ffn.router.routers[2].weight, blk.ffn.router.routers[0].weight))

        assert model.xtoken_bridge is not None
        self.assertTrue(torch.equal(model.xtoken_bridge.prev_down[0].weight, snap_xb0))
        self.assertTrue(torch.equal(model.xtoken_bridge.prev_down[1].weight, snap_xb0))
        self.assertTrue(
            torch.equal(model.residuals.q_pos[end_base + 2 * tail_per : end_base + 3 * tail_per], r2_q_snap)  # type: ignore[index]
        )
        # Verify R=3 tail read queries shifted cleanly by +middle_layers vs R=2
        q_r3 = model.residuals.q_pos[end_base + 3 * tail_per : end_base + 4 * tail_per]  # type: ignore[index]
        self.assertEqual(float((q_r3 - r2_q_snap).abs().max().item()), 0.0)

    def test_astra_4_tst_v2_zero_cross_eos_document_bleed(self) -> None:
        cfg_base = _make_compact_moe_v2_cfg()
        for use_hard_mask in (True, False):
            cfg = DiffLoopConfig(
                **{
                    **cfg_base.__dict__,
                    "use_hard_doc_mask": use_hard_mask,
                    "use_eos_doc_reset": not use_hard_mask,
                    "use_chunked_ce": False,
                    "engram_v2_init": True,
                }
            )
            model = DiffLoopLM(cfg).float().eval()
            with torch.no_grad():
                for blk in model.begin:
                    if blk.engram is not None:
                        blk.engram.memory_table.weight.normal_(0.0, 0.05)

            for s_bag in (2, 4):
                seq_len = 4
                # Bag 1 straddles <EOS> ([old, ..., EOS, new_0] or [old, EOS]), Bags 2..3 are pure new_doc
                raw_a = torch.randint(10, cfg.vocab_size, (1, s_bag * (seq_len + 1)))
                raw_a[0, 6] = 2  # EOS inside bag 1 (pos 6..7 if s=2? Let's place explicitly!)
                if s_bag == 4:
                    raw_a[0, 0:8] = torch.tensor([11, 12, 13, 14, 15, 16, 2, 17])  # EOS at bag1 subpos 2 (`old=[15,16]`, `new=[17]`)
                    tgt_eos_bag_pos = 1
                    post_idx = 2
                else:
                    raw_a[0, 0:6] = torch.tensor([11, 12, 13, 2, 15, 16])  # bag 1 = [13, EOS], bag 2 = [15, 16]
                    tgt_eos_bag_pos = 1
                    post_idx = 2
                raw_b = raw_a.clone()
                raw_b[0, : 6 if s_bag == 4 else 3] = torch.tensor([31, 32, 33, 34, 35, 36] if s_bag == 4 else [31, 32, 33])

                # Check forward_features_from_h0 isolation directly with TST input weight masking
                def _run_tst_feat(raw_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    in_f = raw_seq[:, : s_bag * seq_len]
                    in_w, _ = model.compute_tst_bag_weights(s_bag, 0.65, in_f.device)
                    rb = in_f.view(1, seq_len, s_bag)
                    is_e = rb == 2
                    h_e = is_e.any(dim=-1)
                    b_idx = torch.arange(s_bag, dtype=torch.int64).view(1, 1, s_bag)
                    le = torch.where(is_e, b_idx, torch.full_like(b_idx, -1)).amax(dim=-1, keepdim=True)
                    km = (~h_e.unsqueeze(-1)) | (b_idx >= le)
                    iw = torch.where(km, in_w.view(1, 1, s_bag), torch.zeros((1, 1, s_bag)))
                    iw = iw / torch.linalg.vector_norm(iw, dim=-1, keepdim=True).clamp_min(1e-12)
                    h0_v = (model.token_embedding(rb).float() * iw.unsqueeze(-1)).sum(dim=2)
                    eng_ret = model._compute_tst_engram_retrieved(
                        model.begin[0], in_f, 1, seq_len, s_bag, torch.float32, in_f.device, iw
                    )
                    assert eng_ret is not None
                    btok = torch.where(h_e, torch.full_like(rb[:, :, -1], 2), rb[:, :, -1])
                    feat_v = model._forward_features_from_h0(
                        btok, h0_v, active_loops=2, raw_engram_ids=in_f, bag_size=s_bag, bag_weights_l2=iw
                    )
                    return h0_v, eng_ret, feat_v

                with torch.no_grad():
                    h0_a, eng_a, feat_a = _run_tst_feat(raw_a)
                    h0_b, eng_b, feat_b = _run_tst_feat(raw_b)

                self.assertEqual(float((h0_a[:, post_idx - 1 :] - h0_b[:, post_idx - 1 :]).abs().max().item()), 0.0)
                self.assertEqual(float((eng_a[:, post_idx - 1 :] - eng_b[:, post_idx - 1 :]).abs().max().item()), 0.0)
                tol = 0.0 if use_hard_mask else 1e-6
                self.assertLessEqual(
                    float((feat_a[:, post_idx - 1 :] - feat_b[:, post_idx - 1 :]).abs().max().item()),
                    tol,
                    f"TST pre-EOS leaked into post-EOS features (hard_mask={use_hard_mask}, s={s_bag})",
                )

                # Check target bag masking strictly after first EOS in target_bags (both chunked and dense paths!)
                in_flat = raw_a[:, : s_bag * seq_len]
                tgt_a = raw_a[:, s_bag:].view(1, seq_len, s_bag).clone()
                tgt_a[0, tgt_eos_bag_pos, 0] = 2  # EOS at subpos 0 of target bag 1
                tgt_b = tgt_a.clone()
                tgt_b[0, tgt_eos_bag_pos, 1:] = 77  # Tokens strictly AFTER first EOS in target bag -> must be masked to -100!
                l_a, _ = model.forward_tst_losses(in_flat, tgt_a, bag_size=s_bag, tst_decay=0.65)
                l_b, _ = model.forward_tst_losses(in_flat, tgt_b, bag_size=s_bag, tst_decay=0.65)
                self.assertEqual(float((l_a - l_b).abs().item()), 0.0)

    def test_astra_5_watchdog_retry_clean_grace_and_nan_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            m_p = tmp_p / "metrics.jsonl"
            hb_p = tmp_p / "hb.json"
            pid_f = tmp_p / "train.pid"
            pid_f.write_text(str(os.getpid()), encoding="utf-8")
            m_p.write_text(json.dumps({"step": 10, "tokens": 1000, "loss": 3.2}) + "\n", encoding="utf-8")

            base_ts = 1_000_000.0
            ns = types.SimpleNamespace(
                max_wall_hours=1.0,
                hourly_rate_usd=21.52,
                max_budget_usd=245.0,
                post_exit_grace_min=25.0,
                poll_interval_sec=60.0,
                train_pid=0,
                train_pid_file=str(pid_f),
                exit_status_file="",
                metrics_path=str(m_p),
                checkpoint_dir="",
                heartbeat_path=str(hb_p),
                target_total_tokens=100_000.0,
                pod_id="pod_retry",
                api_key="test_key",
                api_url="https://api.runpod.io/graphql",
                on_abort_action="terminate",
                has_ckpt_action="terminate",
                on_clean_exit="stop",
                clean_exit_grace_min=20.0,
                graceful_upload_cmd="",
                start_timestamp=base_ts,
                max_iterations=1,
                skip_nvidia_smi=True,
                dry_run=False,
                verify_auth_on_start=False,
            )

            # 1. Failed API call must NOT lock `self.triggered = True` and must retry next poll!
            orig_exec = watchdog.execute_runpod_action
            call_results = [
                {"ok": False, "dry_run": False, "action": "terminate", "error": "transient_503"},
                {"ok": True, "dry_run": False, "action": "terminate", "pod_id": "pod_retry"},
            ]
            watchdog.execute_runpod_action = lambda **_kw: call_results.pop(0)  # type: ignore[assignment]
            try:
                wd = watchdog.RunPodWatchdog(ns)
                hb_fail = wd.step_once(now=base_ts + 3700.0)
                self.assertFalse(wd.triggered)
                self.assertEqual(hb_fail["status"], "shutdown_retry_pending")
                self.assertEqual(hb_fail["last_action_error"], "transient_503")

                hb_ok = wd.step_once(now=base_ts + 3760.0)
                self.assertTrue(wd.triggered)
                self.assertEqual(hb_ok["status"], "shutdown_triggered")
            finally:
                watchdog.execute_runpod_action = orig_exec

            # 2. Clean exit with `--on-clean-exit stop --clean-exit-grace-min 20`: countdown then stop
            (tmp_p / "completed.json").write_text(json.dumps({"event": "completed"}), encoding="utf-8")
            ns_clean = types.SimpleNamespace(**{**ns.__dict__, "dry_run": True, "max_wall_hours": 10.0})
            wd_clean = watchdog.RunPodWatchdog(ns_clean)
            hb_c1 = wd_clean.step_once(now=base_ts + 100.0)
            self.assertEqual(hb_c1["status"], "completed_grace")
            self.assertIsNone(hb_c1["action_result"])
            hb_c2 = wd_clean.step_once(now=base_ts + 100.0 + 10.0 * 60.0)
            self.assertEqual(hb_c2["status"], "completed_grace")
            hb_c3 = wd_clean.step_once(now=base_ts + 100.0 + 21.0 * 60.0)
            self.assertEqual(hb_c3["status"], "shutdown_triggered")
            assert hb_c3["action_result"] is not None
            self.assertEqual(hb_c3["action_result"]["action"], "stop")

            # 3. NaN loss / nonfinite_grad_abort triggers immediate emergency shutdown
            (tmp_p / "completed.json").unlink()
            with m_p.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({"event": "nonfinite_grad_abort", "step": 11, "loss_nonfinite": True}) + "\n")
            wd_nan = watchdog.RunPodWatchdog(ns_clean)
            hb_nan = wd_nan.step_once(now=base_ts + 100.0)
            self.assertTrue(hb_nan["loss_nonfinite"])
            self.assertEqual(hb_nan["status"], "shutdown_triggered")
            self.assertEqual(hb_nan["trigger_reason"], "nan_inf_loss_detected")

    def test_astra_6_ckpt_rotation_lineage_recalibration_and_budget_clamp(self) -> None:
        # 1. respect_wall_budget=True never forces min_steps > remaining budget
        cal_tight, _, _ = train_mod.calibrate_target_max_steps(
            target_wall_hours=0.01,
            elapsed_from_start_sec=100.0,
            window_sec=20.0,
            window_steps=10,
            current_step=60,
            tst_enabled=False,
            tst_frac=0.0,
            min_steps=400,
            max_steps_cap=200_000,
            respect_wall_budget=True,
        )
        self.assertLess(cal_tight, 400)

        # 2. Checkpoint rotation + fallback + Stage-2 lineage verification
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            ck1, prev1 = train_mod.rotate_and_save_checkpoint({"step": 10, "parent_checkpoint": ""}, tmp_p)
            self.assertTrue(ck1.exists())
            self.assertFalse(prev1.exists())
            ck2, prev2 = train_mod.rotate_and_save_checkpoint({"step": 20, "parent_checkpoint": ""}, tmp_p)
            self.assertTrue(ck2.exists() and prev2.exists())
            self.assertEqual(torch.load(ck2, map_location="cpu", weights_only=False)["step"], 20)
            self.assertEqual(torch.load(prev2, map_location="cpu", weights_only=False)["step"], 10)

            ok_s, _ = train_mod.should_load_auto_resume(
                {"config": {"dim": 64, "context_length": 4096}, "parent_checkpoint": "/a/s1.pt"},
                expected_parent="/a/s1.pt",
                dim=64,
                context_length=4096,
            )
            self.assertTrue(ok_s)
            ok_bad_p, r_bad_p = train_mod.should_load_auto_resume(
                {"config": {"dim": 64, "context_length": 32768}, "parent_checkpoint": "/a/old.pt"},
                expected_parent="/a/new.pt",
                dim=64,
                context_length=32768,
            )
            self.assertFalse(ok_bad_p)
            self.assertIn("parent_checkpoint_mismatch", r_bad_p)
            ok_bad_ctx, r_bad_ctx = train_mod.should_load_auto_resume(
                {"config": {"dim": 64, "context_length": 4096}, "parent_checkpoint": ""},
                expected_parent="",
                dim=64,
                context_length=32768,
            )
            self.assertFalse(ok_bad_ctx)
            self.assertIn("context_length_mismatch", r_bad_ctx)

            # 3. Subprocess Stage-2 step-10 run testing both Step-10 recalibration AND corrupt-latest fallback!
            shards_d = tmp_p / "shards"
            shards_d.mkdir()
            np.random.default_rng(55).integers(3, 256, size=4096, dtype=np.uint16).tofile(shards_d / "shard_0000.uint16.bin")
            out_r = tmp_p / "recal_run"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
            common = [
                sys.executable,
                str(ROOT / "scripts" / "train.py"),
                "--data-shards-dir",
                str(shards_d),
                "--output-dir",
                str(out_r),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-compile-model",
                "--vocab-size",
                "256",
                "--dim",
                "64",
                "--n-heads",
                "4",
                "--n-kv-heads",
                "2",
                "--head-dim",
                "16",
                "--context-length",
                "16",
                "--begin-layers",
                "1",
                "--middle-layers",
                "1",
                "--num-loops",
                "2",
                "--end-layers",
                "1",
                "--mlp-hidden-dim",
                "128",
                "--kv-mode",
                "standard",
                "--residual-mode",
                "standard",
                "--mtp-mode",
                "none",
                "--optimizer",
                "adamw",
                "--batch-size",
                "1",
                "--warmup-steps",
                "1",
                "--log-every",
                "1",
                "--save-every",
                "2",
                "--eval-every",
                "0",
            ]
            subprocess.run(
                common
                + [
                    "--max-steps",
                    "100",
                    "--target-wall-hours",
                    "0.002",
                    "--calibrate-start-step",
                    "2",
                    "--calibrate-end-step",
                    "3",
                    "--recalibrate-start-step",
                    "5",
                    "--recalibrate-end-step",
                    "7",
                    "--calibrate-min-steps",
                    "8",
                    "--calibrate-max-steps",
                    "9",
                ],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            recs = [json.loads(line) for line in (out_r / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(any(r.get("event") == "calibrated_max_steps" for r in recs))
            self.assertTrue(any(r.get("event") == "recalibrated_max_steps" for r in recs))
            self.assertTrue((out_r / "ckpt_latest.pt").exists())
            self.assertTrue((out_r / "ckpt_prev_good.pt").exists())

            # Corrupt ckpt_latest.pt and verify --resume-auto cleanly falls back to ckpt_prev_good.pt!
            (out_r / "ckpt_latest.pt").write_bytes(b"corrupt_header")
            subprocess.run(
                common + ["--max-steps", "10", "--resume-auto"],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertGreater(int(torch.load(out_r / "ckpt_latest.pt", map_location="cpu", weights_only=False)["step"]), 0)

            # Verify clip_and_guard_grads aborts & logs nonfinite_grad_abort on NaN gradients
            nan_m = DiffLoopLM(_make_compact_moe_v2_cfg()).float()
            p_nan = next(nan_m.parameters())
            p_nan.grad = torch.full_like(p_nan, float("nan"))
            nan_log = tmp_p / "nan_metrics.jsonl"
            with nan_log.open("w", encoding="utf-8") as nfp:
                with self.assertRaises(RuntimeError):
                    train_mod.clip_and_guard_grads(nan_m, grad_clip=1.0, step=42, metrics_fp=nfp, is_rank0=True)
            nan_rec = json.loads(nan_log.read_text(encoding="utf-8").strip())
            self.assertEqual(nan_rec["event"], "nonfinite_grad_abort")
            self.assertTrue(nan_rec["loss_nonfinite"])

    def test_astra_7_sharder_mcp_parser_stage2_mix_and_stream_reader_eviction(self) -> None:
        # 1. Stage-2 default mixture is 45% JA / 25% EN / 24% Code+Math / 6% Tool
        mix_ns = types.SimpleNamespace(stage="stage2_midtrain", ja_frac=-1.0, en_frac=-1.0, code_math_frac=-1.0, tool_frac=-1.0)
        mix_s2 = sharder.resolve_mixture_fractions(mix_ns)
        self.assertAlmostEqual(mix_s2["code_math"], 0.24, places=5)
        self.assertAlmostEqual(mix_s2["tool"], 0.06, places=5)

        # 2. Validate 2,000 synthesized tool episodes cleanly parse under mcp_env.parse_assistant_turn()
        tok_path = ROOT / "data" / "ja_showcase_1b" / "tokenizer.json"
        if not tok_path.exists():
            self.skipTest(f"Missing tokenizer at {tok_path}")
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(tok_path))
        rng = random.Random(6307)
        unique_eps: set[str] = set()
        tool_call_turns = 0
        abstain_turns = 0
        for idx in range(2000):
            ep = sharder.synthesize_tool_episode(rng, idx, long_mode=(idx % 5 == 0))
            unique_eps.add(ep)
            self.assertNotIn("<|endoftext|>", ep)
            self.assertNotIn("<|im_start|>tool_call", ep)
            ep_ids = tok.encode(ep, add_special_tokens=False).ids
            self.assertNotIn(2, ep_ids)
            turns = re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", ep, flags=re.DOTALL)
            self.assertGreater(len(turns), 0)
            for turn_body in turns:
                t_full = turn_body + "<|im_end|>"
                t_ids = tok.encode(t_full, add_special_tokens=False).ids
                parsed = parse_assistant_turn(t_full, token_ids=t_ids)
                self.assertFalse(parsed.duplicate_think_tags, f"Dup think/tool tags on idx={idx}: {turn_body}")
                self.assertFalse(parsed.unclosed_think, f"Unclosed think on idx={idx}: {turn_body}")
                self.assertFalse(parsed.malformed_tool_call, f"Malformed tool call on idx={idx}: {turn_body}")
                self.assertFalse(parsed.unclosed_tool_call, f"Unclosed tool call on idx={idx}: {turn_body}")
                self.assertFalse(parsed.has_eos_leak, f"EOS leak on idx={idx}")
                if "<tool_call>" in turn_body:
                    self.assertIsNotNone(parsed.tool_call, f"Tool call failed parse on idx={idx}: {turn_body}")
                    tool_call_turns += 1
                if "<|abstain|>" in turn_body:
                    self.assertTrue(parsed.has_abstain)
                    abstain_turns += 1
        self.assertGreaterEqual(len(unique_eps), 1800)
        self.assertGreater(tool_call_turns, 1200)
        self.assertGreater(abstain_turns, 300)

        # 3. Verify Stage-2 synthetic long-doc span telemetry + StreamingShardDataset weighted sampling & memmap close
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            s_dir = tmp_p / "s2_shards"
            ns_s2 = types.SimpleNamespace(
                tokenizer=str(tok_path),
                output_dir=str(s_dir),
                stage="stage2_midtrain",
                ja_frac=-1.0,
                en_frac=-1.0,
                code_math_frac=-1.0,
                tool_frac=-1.0,
                max_tokens=100_000,
                max_shards=0,
                keep_max_shards=0,
                shard_tokens=50_000,
                val_tokens_per_split=5_000,
                val_mod=20,
                num_workers=2,
                docs_per_batch=12,
                seed=6307,
                local_jsonl="",
                smoke_synthetic=True,
                flush_partial_shard=True,
            )
            man_s2 = sharder.run_sharding(ns_s2)
            self.assertGreater(man_s2["frac_tokens_ge_4k"], 0.1)
            self.assertGreater(man_s2["max_doc_tokens"], 4096)

            # Weighted sampling test: shard_0000 has ~20x windows of shard_0001
            w_dir = tmp_p / "weighted_shards"
            w_dir.mkdir()
            np.full((4000,), 10, dtype=np.uint16).tofile(w_dir / "shard_0000.uint16.bin")
            np.full((264,), 20, dtype=np.uint16).tofile(w_dir / "shard_0001.uint16.bin")
            ds = train_mod.StreamingShardDataset(w_dir, min_chunk_len=64, wait_timeout_sec=1.0, max_open_handles=2)
            s_rng = np.random.default_rng(77)
            rows = ds.sample_rows(64, 200, s_rng)
            frac_big = float((rows[:, 0] == 10).mean())
            self.assertGreater(frac_big, 0.85, f"Expected weighted shard sampling >85%, got {frac_big:.3f}")
            self.assertEqual(len(ds._handles), 2)

            # LRU eviction + close() closes mmap handles so Windows allows unlinking cleanly!
            np.full((4000,), 30, dtype=np.uint16).tofile(w_dir / "shard_0002.uint16.bin")
            ds.refresh(wait_if_empty=False)
            _ = ds._get_memmap(w_dir / "shard_0000.uint16.bin")
            _ = ds._get_memmap(w_dir / "shard_0001.uint16.bin")
            _ = ds._get_memmap(w_dir / "shard_0002.uint16.bin")
            self.assertEqual(len(ds._handles), 2)
            self.assertNotIn(w_dir / "shard_0000.uint16.bin", ds._handles)
            (w_dir / "shard_0000.uint16.bin").unlink()
            ds.refresh(wait_if_empty=False)
            ds.close()

    def test_astra_8_pad_moe_mask_lr_ratio_bf16_engram_ddp_and_rope_override(self) -> None:
        # 1. PAD-masked MoE router excludes PAD tokens from bincount & z_loss, and all-PAD gives 0.0 bias change
        torch.manual_seed(6308)
        moe = SharedExpertTiedMoEFFN(
            dim=32,
            d_ff_shared=32,
            d_ff_exp=32,
            num_experts=4,
            top_k=2,
            num_slots=2,
            bias_update_rate=1e-2,
            router_z_loss_weight=1e-3,
            share_slot0_during_warmup=False,
        )
        moe.train()
        x = torch.randn(2, 4, 32)
        b_before = moe.router.router_bias.detach().clone()
        all_pad_mask = torch.zeros((2, 4), dtype=torch.bool)
        _, aux_pad, _ = moe(x, slot_id=0, token_mask=all_pad_mask)
        self.assertEqual(float(aux_pad.item()), 0.0)
        self.assertTrue(torch.equal(moe.router.router_bias, b_before))

        half_mask = torch.tensor([[True, True, False, False], [False, True, False, False]], dtype=torch.bool)
        _, aux_half, _ = moe(x, slot_id=0, token_mask=half_mask)
        moe.router.router_bias.data.copy_(b_before)
        # Compare vs computing router directly on the 3 non-PAD tokens only
        x_valid = x.reshape(-1, 32)[half_mask.reshape(-1)].unsqueeze(0)
        _, aux_dense, _ = moe(x_valid, slot_id=0, token_mask=None)
        self.assertAlmostEqual(float(aux_half.item()), float(aux_dense.item()), places=5)

        # 2. Pass-normalized MoE z_loss & HybridMuonAdamW 4.0 * adamw_lr router LR scaling across Stage-1/Stage-2/SFT
        cfg_moe = _make_compact_moe_v2_cfg()
        m_moe = DiffLoopLM(cfg_moe).float()
        for aw_lr, exp_r_lr in ((2.5e-4, 1e-3), (1.2e-4, 4.8e-4), (9.5e-5, 3.8e-4)):
            opt_chk = HybridMuonAdamW(m_moe, muon_lr=4e-3, adamw_lr=aw_lr, hyperball=False, compile_muon=False)
            assert opt_chk.adamw is not None
            rtr_p = next(m_moe.middle[0].ffn.router.parameters())
            rtr_grp = next(g for g in opt_chk.adamw.param_groups if any(p is rtr_p for p in g["params"]))
            self.assertAlmostEqual(float(rtr_grp["base_lr"]), exp_r_lr, places=8)

        # Aux loss should scale uniformly with num active middle loops
        ids = torch.randint(3, 64, (1, 8))
        _ = m_moe.forward_features(ids, active_loops=2)
        aux_r2 = float(m_moe.regularizer_loss().item())
        _ = m_moe.forward_features(ids, active_loops=3)
        aux_r3 = float(m_moe.regularizer_loss().item())
        self.assertTrue(0.5 < (aux_r2 / max(1e-12, aux_r3)) < 2.0)

        # 3. RotaryEmbedding._apply keeps inv_freq/caches FP32 across .to(bfloat16), and _ensure_rope_fp32 recovers manual casts
        m_tiny = DiffLoopLM(DiffLoopConfig(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, head_dim=16, context_length=16, begin_layers=1, middle_layers=1, num_loops=2, end_layers=1, kv_mode="standard")).to(dtype=torch.bfloat16)
        self.assertEqual(m_tiny.rope.inv_freq.dtype, torch.float32)
        self.assertEqual(m_tiny.rope._cos_cached.dtype, torch.float32)
        m_tiny.rope.inv_freq.data = m_tiny.rope.inv_freq.data.to(dtype=torch.bfloat16)
        m_tiny.rope._cos_cached = torch.ones(1, 1)
        sess = IncrementalDecodeSession(m_tiny, batch_size=1, max_seq_len=16, dtype=torch.bfloat16, device="cpu", use_cuda_graph=False)
        self.assertEqual(sess.model.rope.inv_freq.dtype, torch.float32)
        assert sess.model.rope._cos_cached is not None
        self.assertEqual(sess.model.rope._cos_cached.dtype, torch.float32)
        self.assertGreaterEqual(int(sess.model.rope._cos_cached.shape[2]), 80)

        # 4. --rope-theta 10000.0 explicit override over preset diffloop_v2_moe_2b (which defaults to 100_000.0)
        parser = train_mod.build_arg_parser()
        cfg_default_theta = train_mod._resolve_model_config(parser.parse_args(["--output-dir", "x", "--preset", "diffloop_v2_moe_2b"]), parser)
        self.assertEqual(cfg_default_theta.rope_theta, 100_000.0)
        cfg_override_theta = train_mod._resolve_model_config(
            parser.parse_args(["--output-dir", "x", "--preset", "diffloop_v2_moe_2b", "--rope-theta", "10000.0"]), parser
        )
        self.assertEqual(cfg_override_theta.rope_theta, 10_000.0)

        # 5. Distributed 2-rank gloo check: deferred MoE router sync, BF16 Engram all_reduce, & n_slices==1 broadcast
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as tmpdir:
            mp.spawn(_ddp_astra_worker, args=(2, port, tmpdir), nprocs=2, join=True)
            d0 = torch.load(Path(tmpdir) / "rank_0.pt", map_location="cpu", weights_only=False)
            d1 = torch.load(Path(tmpdir) / "rank_1.pt", map_location="cpu", weights_only=False)
            for k, v0 in d0.items():
                self.assertLess(float((v0 - d1[k]).abs().max().item()), 1e-5, f"DDP Astra parity mismatch on {k}")


def _ddp_astra_worker(rank: int, world_size: int, port: int, tmp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(6309 + rank)
        cfg = _make_compact_moe_v2_cfg()
        model = DiffLoopLM(cfg).float()
        model.set_deferred_moe_bias_update(True)
        train_mod._sync_model_from_rank0(model)
        opt = HybridMuonAdamW(model, muon_lr=0.01, adamw_lr=2.5e-4, hyperball=False, compile_muon=False, dist_shard=True)

        gen = torch.Generator().manual_seed(777 + rank * 19)
        for step in range(1, 3):
            opt.zero_grad(set_to_none=True)
            seq = torch.randint(3, cfg.vocab_size, (2, 17), generator=gen)
            seq[:, 5] = cfg.pad_token_id
            main_loss, mtp_loss, _ = model.forward_detached_r1_varloop_losses(seq[:, :-1], seq[:, 1:], run_r3=(step == 2), run_r1=True, mtp_weight=0.15)
            tot = main_loss + 0.15 * mtp_loss + model.regularizer_loss()
            tot.backward()
            train_mod._all_reduce_coalesced_grads(model, world_size)
            n_synced = model.step_moe_router_biases(sync_ddp=True)
            assert n_synced == cfg.middle_layers
            opt.step()

        snap = {
            **{f"p:{n}": p.detach().cpu() for n, p in model.named_parameters()},
            **{f"b:{n}": b.detach().cpu() for n, b in model.named_buffers() if "router_bias" in n},
        }
        torch.save(snap, Path(tmp_dir) / f"rank_{rank}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestGroupedMM16TokAlignment(unittest.TestCase):
    def test_grouped_mm_16tok_tma_padding_zero_and_odd_experts(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for _dispatch_grouped_mm test")

        from src.diff_loop_llm.moe import SharedExpertTiedMoEFFN

        device = torch.device("cuda")
        torch.manual_seed(1601)
        moe = SharedExpertTiedMoEFFN(
            dim=128,
            d_ff_shared=0,
            d_ff_exp=192,
            num_experts=24,
            top_k=2,
            num_slots=1,
            sync_ddp_counts=False,
        ).to(device=device, dtype=torch.float32)

        # Force empty (0), 1-token, odd-count, and trailing slack experts across 24 experts (N=200 -> 400 assigns)
        forced_counts = [0, 1, 0, 3, 0, 17, 2, 0, 5, 0, 16, 0, 0, 31, 0, 7, 0, 1, 0, 19, 0, 0, 4, 294]
        self.assertEqual(sum(forced_counts), 400)
        flat_e = torch.cat([torch.full((c,), e, device=device, dtype=torch.int64) for e, c in enumerate(forced_counts) if c > 0])
        perm = torch.randperm(400, device=device)
        # Ensure pair distinctness where possible (pure dispatch math doesn't require distinct, just valid [0..23])
        topk_idx = flat_e[perm].view(200, 2)
        counts_i64 = torch.bincount(topk_idx.reshape(-1), minlength=24)
        self.assertEqual(counts_i64.tolist(), forced_counts)

        flat_expert_i32 = topk_idx.to(dtype=torch.int32).reshape(-1)
        order = torch.argsort(flat_expert_i32)
        m_pad, offs, dst_pos = SharedExpertTiedMoEFFN._build_tma_aligned_routing(
            counts_i64, flat_expert_i32, order, 24
        )
        self.assertEqual(m_pad % 16, 0)
        self.assertEqual(int(offs[-1].item()), m_pad)
        self.assertGreaterEqual(int(offs[0].item()), 16)
        self.assertTrue(bool((offs % 16 == 0).all().item()))
        deltas = torch.cat([offs[:1], offs[1:] - offs[:-1]])
        self.assertTrue(bool((deltas >= 16).all().item()))
        self.assertEqual(int(dst_pos.unique().numel()), 400)

        x_base = torch.randn(200, 128, device=device, dtype=torch.bfloat16)
        w_base = torch.softmax(torch.randn(200, 2, device=device, dtype=torch.bfloat16), dim=-1)
        up_grad_ref = torch.randn(200, 128, device=device, dtype=torch.bfloat16)

        # Reference unpadded _dispatch_sorted_slices on exact BF16 inputs
        x_ref = x_base.detach().clone().requires_grad_(True)
        w_ref = w_base.detach().clone().requires_grad_(True)
        moe.zero_grad(set_to_none=True)
        out_ref = moe._dispatch_sorted_slices(x_ref, topk_idx, w_ref, counts_i64)
        loss_ref = (out_ref.float() * up_grad_ref.float()).sum()
        loss_ref.backward()
        g_x_ref = x_ref.grad.detach().clone()
        g_w_ref = w_ref.grad.detach().clone()
        g_wu_ref = moe.w_gate_up.grad.detach().clone()
        g_wd_ref = moe.w_down.grad.detach().clone()

        # Padded TMA-aligned _dispatch_grouped_mm
        x_gmm = x_base.detach().clone().requires_grad_(True)
        w_gmm = w_base.detach().clone().requires_grad_(True)
        moe.zero_grad(set_to_none=True)
        out_gmm = moe._dispatch_grouped_mm(x_gmm, topk_idx, w_gmm, counts_i64)
        loss_gmm = (out_gmm.float() * up_grad_ref.float()).sum()
        loss_gmm.backward()
        torch.cuda.synchronize()

        self.assertLess(float((out_gmm - out_ref).abs().max().item()), 5e-2)
        self.assertLess(float((x_gmm.grad - g_x_ref).abs().max().item()), 1e-1)
        self.assertLess(float((w_gmm.grad - g_w_ref).abs().max().item()), 1e-1)
        self.assertLess(float((moe.w_gate_up.grad - g_wu_ref).abs().max().item()), 5e-1)
        self.assertLess(float((moe.w_down.grad - g_wd_ref).abs().max().item()), 5e-1)
        # Relative cosine / L2 error across BF16 grouped GEMM vs slice GEMM should be tiny
        rel_wu = float((moe.w_gate_up.grad - g_wu_ref).norm() / g_wu_ref.norm().clamp_min(1e-6))
        rel_wd = float((moe.w_down.grad - g_wd_ref).norm() / g_wd_ref.norm().clamp_min(1e-6))
        self.assertLess(rel_wu, 2e-2)
        self.assertLess(rel_wd, 2e-2)
        # Zero-token experts must receive exact 0.0 gradient
        zero_e = [e for e, c in enumerate(forced_counts) if c == 0]
        self.assertEqual(float(moe.w_gate_up.grad[zero_e].abs().max().item()), 0.0)
        self.assertEqual(float(moe.w_down.grad[zero_e].abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
