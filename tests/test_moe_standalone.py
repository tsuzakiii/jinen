from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import types
import unittest

import numpy as np
from tokenizers import Tokenizer
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diff_loop_llm.moe import (  # noqa: E402
    PRESET_MIMIMO_2B_24EXP,
    PRESET_MIMIMO_2B_26EXP,
    PRESET_MIMIMO_8EXP_EXACT,
    PerLoopMoERouter,
    SharedExpertTiedMoEFFN,
    estimate_diffloop_v2_moe_budget,
)
from diff_loop_llm.optim import HybridMuonAdamW  # noqa: E402
import prepare_2b_stream_shards as sharder  # noqa: E402
import runpod_2b_watchdog_guard as watchdog  # noqa: E402


class TestMoEStandaloneCPU(unittest.TestCase):
    def test_grouped_dispatch_parity_and_grads_across_loops(self) -> None:
        torch.manual_seed(20261)
        moe = SharedExpertTiedMoEFFN(
            dim=64,
            d_ff_shared=128,
            d_ff_exp=96,
            num_experts=8,
            top_k=2,
            num_slots=3,
            router_z_loss_weight=0.0,
            aux_loss_weight=0.0,
            bias_update_rate=0.0,
        ).to(dtype=torch.float32)

        # Tiny batch (`N=6 < E=8`) guarantees empty experts are exercised safely too
        x = torch.randn(2, 3, 64, dtype=torch.float32, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        go = torch.randn_like(x)

        for slot_id in range(3):
            moe.eval()
            moe.zero_grad(set_to_none=True)
            x.grad = None
            x_ref.grad = None

            out_fast, aux_fast, stats_fast = moe(x, slot_id=slot_id, force_slice_fallback=True)
            self.assertEqual(float(aux_fast.item()), 0.0)
            self.assertIn(f"moe_slot{slot_id}_active_experts", stats_fast)
            (out_fast * go).sum().backward()
            fast_grads = {n: p.grad.detach().clone() for n, p in moe.named_parameters() if p.grad is not None}
            gx_fast = x.grad.detach().clone()  # type: ignore[union-attr]

            # Confirm uncalled loop routers receive NO gradients when only `slot_id` executes
            for other_s in range(3):
                if other_s != slot_id:
                    self.assertIsNone(moe.router.routers[other_s].weight.grad)

            moe.zero_grad(set_to_none=True)
            out_ref, _, _ = moe.forward_reference(x_ref, slot_id=slot_id)
            (out_ref * go).sum().backward()

            self.assertLess(float((out_fast - out_ref).abs().max().item()), 1e-5)
            self.assertLess(float((gx_fast - x_ref.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
            for name, gf in fast_grads.items():
                gr = dict(moe.named_parameters())[name].grad
                assert gr is not None
                self.assertLess(float((gf - gr).abs().max().item()), 1e-5, f"Grad mismatch on {name} at slot {slot_id}")

    def test_warm_clone_loop0_routers_bias_update_and_muon_tags(self) -> None:
        torch.manual_seed(20262)
        moe = SharedExpertTiedMoEFFN(
            dim=64,
            d_ff_shared=64,
            d_ff_exp=64,
            num_experts=8,
            top_k=2,
            num_slots=3,
            bias_update_rate=1e-2,
            router_z_loss_weight=1e-4,
            share_slot0_during_warmup=True,
        )
        self.assertTrue(getattr(moe.w_gate_up, "_is_batched_muon_expert", False))
        self.assertTrue(getattr(moe.w_down, "_is_batched_muon_expert", False))
        for r_lin in moe.router.routers:
            self.assertTrue(getattr(r_lin.weight, "_no_muon", False))

        # Before Step-300 warm clone, all loops route through slot 0 (`routers[0]`)
        moe.train()
        x = torch.randn(4, 8, 64, requires_grad=True)
        bias0_before = moe.router.router_bias[0].clone()
        total = x.new_zeros(())
        for loop_r in range(3):
            y, aux, _ = moe(x, slot_id=loop_r)
            total = total + y.pow(2).mean() + aux
            self.assertGreater(float(aux.item()), 0.0)
        total.backward()

        self.assertIsNotNone(moe.router.routers[0].weight.grad)
        self.assertIsNone(moe.router.routers[1].weight.grad)
        self.assertIsNone(moe.router.routers[2].weight.grad)
        self.assertIsNone(moe.router.router_bias.grad)
        self.assertGreater(float((moe.router.router_bias[0] - bias0_before).abs().max().item()), 0.0)
        self.assertEqual(float(moe.router.router_bias[1].abs().max().item()), 0.0)

        # Warm clone slot 0 -> slots 1, 2
        cloned = moe.warm_clone_loop0_routers(src_slot=0)
        self.assertEqual(len(cloned), 2)
        self.assertTrue(torch.equal(moe.router.routers[1].weight, moe.router.routers[0].weight))
        self.assertTrue(torch.equal(moe.router.routers[2].weight, moe.router.routers[0].weight))
        self.assertTrue(torch.equal(moe.router.router_bias[1], moe.router.router_bias[0]))

        # Verify HybridMuonAdamW optimization step works cleanly on MoE + updates 3D expert banks & routers
        wrapper = nn.ModuleDict({"moe": moe})
        opt = HybridMuonAdamW(
            wrapper,
            muon_lr=0.01,
            adamw_lr=3e-4,
            hyperball=False,
            turbo_muon=True,
            compile_muon=False,
        )
        assert opt.muon is not None and opt.adamw is not None
        muon_ids = {id(p) for g in opt.muon.param_groups for p in g["params"]}
        self.assertIn(id(moe.w_gate_up), muon_ids)
        self.assertIn(id(moe.w_down), muon_ids)
        self.assertNotIn(id(moe.router.routers[0].weight), muon_ids)

        for _ in range(2):
            opt.zero_grad()
            loss = sum(moe(torch.randn(2, 6, 64), slot_id=r)[0].pow(2).mean() for r in range(3))
            loss.backward()
            for r in range(3):
                self.assertIsNotNone(moe.router.routers[r].weight.grad)
            opt.step()

        # Verify state_dict round-trip preserves `_routers_cloned` so Stage-2/inference never reverts to slot 0!
        moe_reloaded = SharedExpertTiedMoEFFN(
            dim=64,
            d_ff_shared=64,
            d_ff_exp=64,
            num_experts=8,
            top_k=2,
            num_slots=3,
            bias_update_rate=1e-2,
            router_z_loss_weight=1e-4,
            share_slot0_during_warmup=True,
        )
        self.assertEqual(moe_reloaded.router.resolve_slot(2), 0)
        moe_reloaded.load_state_dict(moe.state_dict(), strict=True)
        self.assertEqual(moe_reloaded.router.resolve_slot(1), 1)
        self.assertEqual(moe_reloaded.router.resolve_slot(2), 2)
        self.assertFalse(moe_reloaded.router.share_slot0_during_warmup)

    def test_2b_moe_parameter_budget_presets(self) -> None:
        b_26 = estimate_diffloop_v2_moe_budget(PRESET_MIMIMO_2B_26EXP)
        self.assertTrue(1.98 <= b_26["total_billions"] <= 2.05, f"Unexpected 26-exp budget: {b_26}")
        self.assertTrue(1.25 <= b_26["gpu_resident_billions"] <= 1.35)
        self.assertTrue(0.45 <= b_26["active_r2_billions"] <= 0.62)
        self.assertEqual(PRESET_MIMIMO_2B_26EXP.d_ff_shared % 128, 0)
        self.assertEqual(PRESET_MIMIMO_2B_26EXP.d_ff_exp % 128, 0)

        b_24 = estimate_diffloop_v2_moe_budget(PRESET_MIMIMO_2B_24EXP)
        self.assertTrue(1.95 <= b_24["total_billions"] <= 2.05, f"Unexpected 24-exp budget: {b_24}")
        self.assertEqual(PRESET_MIMIMO_2B_24EXP.num_experts % 8, 0)

        b_8 = estimate_diffloop_v2_moe_budget(PRESET_MIMIMO_8EXP_EXACT)
        self.assertGreater(b_8["routed_moe_unique_params"], 290_000_000)
        self.assertLess(b_8["routed_moe_unique_params"], 310_000_000)

    def test_streaming_sharder_atomic_mix_val_disjoint_and_fox_eos(self) -> None:
        tok_path = ROOT / "data" / "ja_showcase_1b" / "tokenizer.json"
        if not tok_path.exists():
            self.skipTest(f"Missing tokenizer at {tok_path}")

        # 1. Verify synthesize_tool_episode special token placement and strictly zero mid-turn <|endoftext|>
        tok = Tokenizer.from_file(str(tok_path))
        rng = random.Random(77)
        seen_ids: set[int] = set()
        for idx in range(12):
            ep = sharder.synthesize_tool_episode(rng, idx)
            self.assertNotIn("<|endoftext|>", ep)
            ids = tok.encode(ep, add_special_tokens=False).ids
            self.assertNotIn(2, ids, "Internal EOS token ID 2 leaked inside multi-turn tool episode!")
            seen_ids.update(ids)
        for req_id in (3, 4, 5, 6, 7, 8):
            self.assertIn(req_id, seen_ids, f"Special token id {req_id} missing from synthesized tool episodes!")

        # 2. End-to-end atomic sharding test with ProcessPoolExecutor (`num_workers=2`) + disjoint val splits
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "shards"
            ns = types.SimpleNamespace(
                tokenizer=str(tok_path),
                output_dir=str(out_dir),
                stage="stage1",
                ja_frac=-1.0,
                en_frac=-1.0,
                code_math_frac=-1.0,
                tool_frac=-1.0,
                max_tokens=45_000,
                shard_tokens=15_000,
                val_tokens_per_split=4_000,
                val_mod=15,
                num_workers=2,
                docs_per_batch=16,
                seed=2026,
                local_jsonl="",
                smoke_synthetic=True,
                flush_partial_shard=True,
            )
            manifest = sharder.run_sharding(ns)
            self.assertTrue(manifest["completed"])
            self.assertGreaterEqual(len(manifest["shards"]), 3)
            self.assertFalse(list(out_dir.glob("*.tmp*")), "Leftover .tmp file detected after atomic writes!")

            # Check actual mixture proportions closely follow 45/25/27/3
            act_mix = manifest["actual_mixture"]
            self.assertAlmostEqual(act_mix["ja"], 0.45, delta=0.08)
            self.assertAlmostEqual(act_mix["en"], 0.25, delta=0.08)
            self.assertAlmostEqual(act_mix["code_math"] + act_mix["tool"], 0.30, delta=0.08)

            # Check SHA256 integrity of every emitted shard & `<|endoftext|>` terminator boundaries
            import hashlib

            for sh_meta in manifest["shards"]:
                sp_path = out_dir / sh_meta["shard"]
                raw = sp_path.read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sh_meta["sha256"])
                arr = np.frombuffer(raw, dtype=np.uint16)
                self.assertGreater(np.count_nonzero(arr == 2), 0)

            for v_name in ("val_ja.uint16.bin", "val_en.uint16.bin", "val_code_tool.uint16.bin"):
                self.assertTrue((out_dir / v_name).exists())

            # Check disjoint hashing determinism
            self.assertEqual(
                sharder.deterministic_doc_bucket("sample-doc-xyz", 1000),
                sharder.deterministic_doc_bucket("sample-doc-xyz", 1000),
            )

    def test_runpod_watchdog_heartbeat_and_deadmans_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            metrics_p = tmp_p / "metrics.jsonl"
            hb_p = tmp_p / "status_heartbeat.json"
            ckpt_d = tmp_p / "ckpts"
            ckpt_d.mkdir()
            pid_f = tmp_p / "train.pid"

            metrics_p.write_text(
                "\n".join(
                    [
                        json.dumps({"step": 100, "tokens": 10_000_000, "window_tokens_per_sec": 450000.0, "loss": 3.45, "val_holdout_loss": 3.51, "grad_norm": 0.42}),
                        "{broken_partial_line",
                    ]
                ),
                encoding="utf-8",
            )

            # Launch a dummy live PID, verify healthy heartbeat export
            pid_f.write_text(str(os.getpid()), encoding="utf-8")
            base_ts = time.time() - 3600.0  # 1.0h elapsed
            ns = types.SimpleNamespace(
                max_wall_hours=11.3,
                hourly_rate_usd=21.52,
                max_budget_usd=245.0,
                post_exit_grace_min=25.0,
                poll_interval_sec=60.0,
                train_pid=0,
                train_pid_file=str(pid_f),
                exit_status_file="",
                metrics_path=str(metrics_p),
                checkpoint_dir=str(ckpt_d),
                heartbeat_path=str(hb_p),
                target_total_tokens=18_000_000_000.0,
                pod_id="pod_test_8xh100",
                api_key="test_key",
                api_url="https://api.runpod.io/graphql",
                on_abort_action="auto",
                has_ckpt_action="terminate",
                on_clean_exit="none",
                graceful_upload_cmd="",
                start_timestamp=base_ts,
                max_iterations=1,
                skip_nvidia_smi=True,
                dry_run=True,
            )
            wd = watchdog.RunPodWatchdog(ns)
            self.assertAlmostEqual(wd.max_wall_hours, 11.3, places=3)

            hb1 = wd.step_once(now=base_ts + 3600.0)
            self.assertEqual(hb1["status"], "running")
            self.assertEqual(hb1["step"], 100)
            self.assertEqual(hb1["tokens_done"], 10_000_000)
            self.assertEqual(hb1["train_loss"], 3.45)
            self.assertEqual(hb1["val_loss"], 3.51)
            self.assertEqual(hb1["grad_norm"], 0.42)
            self.assertTrue(hb_p.exists())

            # Simulate abnormal PID disappearance -> grace countdown -> abort terminate dry-run
            pid_f.write_text("999999", encoding="utf-8")
            hb2 = wd.step_once(now=base_ts + 3700.0)
            self.assertEqual(hb2["status"], "grace_countdown")
            self.assertIsNone(hb2["action_result"])

            # Advance past 25-minute grace window without checkpoint -> `podTerminate`
            hb3 = wd.step_once(now=base_ts + 3700.0 + 26.0 * 60.0)
            self.assertEqual(hb3["status"], "shutdown_triggered")
            self.assertIsNotNone(hb3["action_result"])
            assert hb3["action_result"] is not None
            self.assertEqual(hb3["action_result"]["action"], "terminate")
            self.assertTrue(hb3["action_result"]["dry_run"])

            # Verify hard wall-clock budget cap triggers even while PID is alive
            pid_f.write_text(str(os.getpid()), encoding="utf-8")
            wd2 = watchdog.RunPodWatchdog(ns)
            hb_wall = wd2.step_once(now=base_ts + 11.35 * 3600.0)
            self.assertEqual(hb_wall["status"], "shutdown_triggered")
            self.assertIn("wall_clock_cap_reached", hb_wall["trigger_reason"])


if __name__ == "__main__":
    unittest.main()
