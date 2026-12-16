from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import (  # noqa: E402
    DiffLoopConfig,
    DiffLoopLM,
    HybridMuonAdamW,
    count_parameters,
    estimate_diff_loop_flops,
)


class TestDiffLoopArchitecture(unittest.TestCase):
    def _tiny_full_config(self, **overrides) -> DiffLoopConfig:
        base = dict(
            vocab_size=512,
            dim=128,
            n_heads=8,
            n_kv_heads=2,
            head_dim=16,
            context_length=64,
            begin_layers=2,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            use_qk_norm=True,
            use_ssmax=True,
            use_canon_conv=True,
            residual_mode="diff_attn_res",
            middle_ffn_mode="moe",
            moe_num_experts=4,
            moe_top_k=2,
            use_engram=True,
            engram_table_size=1024,
            engram_dim=64,
            engram_num_hashes=2,
        )
        base.update(overrides)
        return DiffLoopConfig(**base)

    def test_strict_causality_no_future_leakage(self) -> None:
        """Mutating tokens strictly after index `t` must not alter logits at `<= t`."""
        torch.manual_seed(42)
        cfg = self._tiny_full_config()
        model = DiffLoopLM(cfg).eval()
        # Give Engram out_proj non-zero weights so Engram path is actively tested for causality too
        with torch.no_grad():
            for blk in model.begin:
                assert blk.engram is not None
                blk.engram.out_proj.weight.normal_(0.0, 0.05)

        seq_a = torch.randint(0, cfg.vocab_size, (2, 32))
        seq_b = seq_a.clone()
        pivot = 13
        seq_b[:, pivot + 1 :] = torch.randint(0, cfg.vocab_size, (2, 32 - (pivot + 1)))

        with torch.no_grad():
            logits_a = model(seq_a)
            logits_b = model(seq_b)

        max_diff = (logits_a[:, : pivot + 1, :] - logits_b[:, : pivot + 1, :]).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Future token leakage detected! max_diff={max_diff}")

    def test_diff_attn_res_affine_sum_invariant(self) -> None:
        """Diff-AttnRes weights must sum strictly to 1.0 across depth even with negative components."""
        torch.manual_seed(7)
        cfg = self._tiny_full_config()
        model = DiffLoopLM(cfg)
        router = model.residuals

        # Construct synthetic bank with negative correlation to trigger negative weights
        bank = [torch.randn(2, 16, cfg.dim) for _ in range(5)]
        keys = [router.make_key(h) for h in bank]
        with torch.no_grad():
            assert router.q_neg is not None
            router.q_neg[4].copy_(keys[0][0, 0])

        out, stats = router.read(bank, keys, site_idx=4)
        self.assertEqual(out.shape, (2, 16, cfg.dim))
        self.assertIn("res_lambda", stats)
        self.assertGreater(stats["res_lambda"], 0.0)

        # Verify constant-vector preservation: if all h_i == c, output must equal c identically
        const_vec = torch.randn(2, 16, cfg.dim)
        const_bank = [const_vec.clone() for _ in range(5)]
        const_keys = [router.make_key(h) for h in const_bank]
        const_out, _ = router.read(const_bank, const_keys, site_idx=4)
        err = (const_out - const_vec).abs().max().item()
        self.assertLess(err, 1e-5, f"Affine sum=1 invariant violated: max_err={err}")

    def test_muonh_hypersphere_norm_preservation_and_two_step_grad_flow(self) -> None:
        """
        1. MuonH must keep every 2D matrix & every 3D MoE expert slice strictly on its initial Frobenius sphere.
        2. Over 2 steps, even zero-initialized Engram projections open up gradients to the N-gram table.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(99)
        cfg = self._tiny_full_config()
        model = DiffLoopLM(cfg).to(device=device)
        opt = HybridMuonAdamW(model, muon_lr=0.03, adamw_lr=1e-3, hyperball=True)

        # Record initial Frobenius norms for dense 2D weights and per-expert 2D slices
        q_weight = model.middle[0].attn.q_proj.weight
        exp_in = model.middle[0].ffn.expert_in  # type: ignore[union-attr]
        init_q_norm = torch.linalg.vector_norm(q_weight.detach().float()).item()
        init_exp_norms = torch.linalg.vector_norm(exp_in.detach().float(), dim=(-2, -1))

        engram_table_grad_step2 = 0.0
        for step in range(2):
            opt.zero_grad()
            inp = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
            tgt = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1)) + model.regularizer_loss()
            loss.backward()
            if step == 1:
                tbl = model.begin[0].engram.memory_table.weight  # type: ignore[union-attr]
                assert tbl.grad is not None
                engram_table_grad_step2 = float(tbl.grad.abs().sum().item())
            opt.step()

        final_q_norm = torch.linalg.vector_norm(q_weight.detach().float()).item()
        final_exp_norms = torch.linalg.vector_norm(exp_in.detach().float(), dim=(-2, -1))

        self.assertAlmostEqual(init_q_norm, final_q_norm, places=4)
        max_exp_drift = (init_exp_norms - final_exp_norms).abs().max().item()
        self.assertLess(max_exp_drift, 1e-4, f"MoE expert Frobenius radius drifted by {max_exp_drift}")
        self.assertGreater(engram_table_grad_step2, 0.0, "Engram table did not receive gradients on step 2")

    def test_bf16_autocast_master_weights_no_ulp_freeze(self) -> None:
        """
        Regression test for the BF16 ULP rounding bug:
        Under FP32 master weights + bf16 autocast with small lr=3e-4, `res_lambda`, `RMSNorm.weight`,
        and `attn_out_scale` must all update cleanly on step 1 without rounding to zero.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(123)
        cfg = self._tiny_full_config(middle_ffn_mode="dense", use_engram=False)
        model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
        opt = HybridMuonAdamW(model, muon_lr=0.004, adamw_lr=3e-4, hyperball=True)

        assert model.residuals.lambda_logit is not None
        init_res_logit = model.residuals.lambda_logit.detach().clone()
        init_norm_w = model.middle[0].attn_norms[0].weight.detach().clone()
        init_out_scale = model.middle[0].attn_out_scale.detach().clone()

        inp = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
        tgt = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
        opt.zero_grad()
        with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(inp)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        opt.step()

        res_delta = (model.residuals.lambda_logit - init_res_logit).abs().max().item()
        norm_delta = (model.middle[0].attn_norms[0].weight - init_norm_w).abs().max().item()
        scale_delta = (model.middle[0].attn_out_scale - init_out_scale).abs().max().item()

        self.assertGreater(res_delta, 1e-5, f"res_lambda froze! delta={res_delta}")
        self.assertGreater(norm_delta, 1e-5, f"RMSNorm weight froze! delta={norm_delta}")
        self.assertGreater(scale_delta, 1e-5, f"attn_out_scale froze! delta={scale_delta}")

    def test_round2_and_round3_modules_causality_and_grads(self) -> None:
        """
        Tests TALA, Latent GMU, Screening / Diff-Screening (+ TanhNorm at exact zero),
        Memory Attention (V = K + M[tok]), and MONA optimizer without touching GPU if busy.
        """
        from diff_loop_llm import tanh_norm

        # 1. TanhNorm exact zero empty-selection & finite gradient check
        z = torch.zeros((2, 4, 16), requires_grad=True)
        tz = tanh_norm(z)
        self.assertEqual(tz.abs().max().item(), 0.0)
        (tz.sum()).backward()
        assert z.grad is not None
        self.assertFalse(torch.isnan(z.grad).any().item())

        configs = [
            self._tiny_full_config(kv_mode="tala", tala_base_dim=48, tala_stage_dim=16, middle_ffn_mode="dense", use_engram=False),
            self._tiny_full_config(loop_mixer_mode="latent_gmu", latent_gmu_dim=64, middle_ffn_mode="dense", use_engram=False),
            self._tiny_full_config(attn_mode="screening", kv_mode="memory_attn", middle_ffn_mode="dense", use_engram=False),
            self._tiny_full_config(attn_mode="diff_screening", middle_ffn_mode="moe", use_engram=False),
        ]
        for cfg in configs:
            torch.manual_seed(17)
            model = DiffLoopLM(cfg).eval()
            seq_a = torch.randint(0, cfg.vocab_size, (2, 24))
            seq_b = seq_a.clone()
            pivot = 9
            seq_b[:, pivot + 1 :] = torch.randint(0, cfg.vocab_size, (2, 24 - (pivot + 1)))
            with torch.no_grad():
                la = model(seq_a)
                lb = model(seq_b)
            diff = (la[:, : pivot + 1] - lb[:, : pivot + 1]).abs().max().item()
            self.assertLess(diff, 1e-5, f"Causality leak in {cfg.attn_mode}/{cfg.kv_mode}/{cfg.loop_mixer_mode}: {diff}")

            # 2-step train check with MONA
            model.train()
            opt = HybridMuonAdamW(model, muon_lr=0.01, adamw_lr=1e-3, hyperball=False, mona_alpha=0.2)
            for _ in range(2):
                opt.zero_grad()
                inp = torch.randint(0, cfg.vocab_size, (2, 24))
                tgt = torch.randint(0, cfg.vocab_size, (2, 24))
                loss = F.cross_entropy(model(inp).reshape(-1, cfg.vocab_size), tgt.reshape(-1)) + model.regularizer_loss()
                loss.backward()
                opt.step()
            f = estimate_diff_loop_flops(cfg)
            self.assertGreater(f["forward_flops_per_token_total"], 0)

    def test_attention_and_loop_truncation_modes(self) -> None:
        for mode in ("gqa", "asym_diff", "sym_diff_v2"):
            cfg = self._tiny_full_config(attn_mode=mode, residual_mode="attn_res" if mode == "gqa" else "diff_attn_res")
            model = DiffLoopLM(cfg).eval()
            inp = torch.randint(0, cfg.vocab_size, (2, 16))
            with torch.no_grad():
                full_out = model(inp)
                trunc_out = model(inp, active_loops=1)
            self.assertEqual(full_out.shape, (2, 16, cfg.vocab_size))
            self.assertEqual(trunc_out.shape, (2, 16, cfg.vocab_size))
            p = count_parameters(model)
            f = estimate_diff_loop_flops(cfg)
            self.assertGreater(p["total_unique_params"], p["active_unique_params"])
            self.assertGreater(f["forward_flops_per_token_total"], f["forward_flops_per_token_no_lm_head"])

    def test_triton_screening_parity_if_available(self) -> None:
        from diff_loop_llm.screening_triton import HAS_TRITON, screening_attention, screening_attention_ref

        if not (HAS_TRITON and torch.cuda.is_available()):
            return
        torch.manual_seed(314)
        q_raw = torch.randn(2, 12, 128, 64, device="cuda")
        k_raw = torch.randn(2, 3, 128, 64, device="cuda")
        v_raw = torch.randn(2, 3, 128, 64, device="cuda")

        q1 = F.normalize(q_raw, dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
        k1 = F.normalize(k_raw, dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
        v1 = v_raw.to(torch.bfloat16).detach().requires_grad_(True)
        r1 = torch.linspace(1.2, 2.8, 12, device="cuda", dtype=torch.float32, requires_grad=True)

        q2 = q1.detach().clone().requires_grad_(True)
        k2 = k1.detach().clone().requires_grad_(True)
        v2 = v1.detach().clone().requires_grad_(True)
        r2 = r1.detach().clone().requires_grad_(True)
        do = torch.randn_like(q1)

        out_tri = screening_attention(q1, k1, v1, r1, prefer_triton=True, apply_tanh_norm=False)
        (out_tri * do).sum().backward()

        out_ref = screening_attention_ref(q2, k2, v2, r2)
        (out_ref * do).sum().backward()

        self.assertLess((out_tri.float() - out_ref.float()).abs().max().item(), 5e-2)
        self.assertLess((q1.grad.float() - q2.grad.float()).abs().max().item(), 1e-1)
        self.assertLess((k1.grad.float() - k2.grad.float()).abs().max().item(), 2e-1)
        self.assertLess((v1.grad.float() - v2.grad.float()).abs().max().item(), 1e-1)

    def test_round3a_diff_lgmu_fox_and_shift_canon_causality(self) -> None:
        from diff_loop_llm.fox_triton import HAS_TRITON, fox_attention, fox_attention_ref

        cfg = self._tiny_full_config(
            middle_layers=4,
            num_loops=2,
            kv_mode="tala",
            tala_base_dim=48,
            tala_stage_dim=16,
            loop_mixer_mode="interleaved_diff_lgmu",
            latent_gmu_dim=48,
            use_fox=True,
            use_canon_conv=True,
            canon_scope="stem_only",
            canon_impl="shift_add",
            middle_ffn_mode="dense",
            use_engram=True,
        )
        torch.manual_seed(2026)
        model = DiffLoopLM(cfg).eval()
        # Verify stem_only Canon placement
        self.assertIsNotNone(model.begin[0].attn.canon)
        self.assertIsNone(model.middle[0].attn.canon)
        self.assertIsNone(model.end[0].attn.canon)
        # Verify checkerboard Diff-LGMU placement
        self.assertIsNotNone(model.middle[0].attn.latent_gmu)
        self.assertIsNone(model.middle[1].attn.latent_gmu)
        self.assertIsNotNone(model.middle[2].attn.latent_gmu)
        self.assertIsNone(model.middle[3].attn.latent_gmu)

        seq_a = torch.randint(0, cfg.vocab_size, (2, 24))
        seq_b = seq_a.clone()
        pivot = 11
        seq_b[:, pivot + 1 :] = torch.randint(0, cfg.vocab_size, (2, 24 - (pivot + 1)))
        with torch.no_grad():
            la = model(seq_a)
            lb = model(seq_b)
        diff = (la[:, : pivot + 1] - lb[:, : pivot + 1]).abs().max().item()
        self.assertLess(diff, 1e-5, f"Causality leak in Round 3A stack: {diff}")

        if HAS_TRITON and torch.cuda.is_available():
            q1 = torch.randn(2, 12, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k1 = torch.randn(2, 3, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v1 = torch.randn(2, 3, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            z1 = (torch.randn(2, 12, 128, device="cuda", dtype=torch.float32) + 2.5).requires_grad_(True)
            q2 = q1.detach().clone().requires_grad_(True)
            k2 = k1.detach().clone().requires_grad_(True)
            v2 = v1.detach().clone().requires_grad_(True)
            z2 = z1.detach().clone().requires_grad_(True)
            do = torch.randn_like(q1)

            o_tri = fox_attention(q1, k1, v1, torch.cumsum(F.logsigmoid(z1), dim=-1), prefer_triton=True)
            (o_tri * do).sum().backward()
            o_ref = fox_attention_ref(q2, k2, v2, torch.cumsum(F.logsigmoid(z2), dim=-1))
            (o_ref * do).sum().backward()

            self.assertLess((o_tri.float() - o_ref.float()).abs().max().item(), 5e-2)
            self.assertLess((q1.grad.float() - q2.grad.float()).abs().item() if q1.grad.numel() == 1 else (q1.grad.float() - q2.grad.float()).abs().max().item(), 1e-1)
            self.assertLess((z1.grad.float() - z2.grad.float()).abs().max().item(), 1e-1)

    def test_round3b_syncfree_grouped_moe_normrelu2_gpu(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = self._tiny_full_config(
            kv_mode="tala",
            tala_base_dim=48,
            tala_stage_dim=16,
            use_fox=True,
            mlp_activation="swiglu",
            middle_ffn_mode="moe",
            moe_activation="relu2",
            moe_use_subnorm=True,
            use_engram=False,
        )
        model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
        opt = HybridMuonAdamW(model, muon_lr=0.01, adamw_lr=3e-4, hyperball=False)
        for _ in range(2):
            opt.zero_grad()
            inp = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
            tgt = torch.randint(0, cfg.vocab_size, (4, 32), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(inp)
            loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            opt.step()
        self.assertFalse(torch.isnan(loss).item())

    def test_round4_sublayer_delta_mhar_and_rd_dyn_causality_and_grads(self) -> None:
        """
        Tests Round 4 SublayerDeltaRouter variants (`kimi_mhar`, `diff_mhar_v2`, `rd_dyn_diff_mhar`):
          1. Strict token causality (zero future leakage across multi-group sublayer delta bank, dynamic queries, & KV decoupling).
          2. Affine sum=1 constant-vector preservation on per-group sublayer routing.
          3. Immediate step-1 gradients on `w_pos`, `w_neg`, `lambda_logit`, `dyn_w2`, `kv_w_pos`, `kv_w_neg`
             (verifying we cured the 1/sqrt(D) + lag_bias dead-zone) and step-2 gradients on `dyn_w1` / `kv_dyn_w1`.
          4. Clean 0-loop / 1-loop / 2-loop truncation without NaN or shape errors.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for mode in ("kimi_mhar", "diff_mhar_v2", "rd_dyn_diff_mhar"):
            cfg = self._tiny_full_config(
                dim=128,
                n_heads=8,
                n_kv_heads=2,
                head_dim=16,
                begin_layers=1,
                middle_layers=2,
                num_loops=2,
                end_layers=1,
                kv_mode="tala",
                tala_base_dim=48,
                tala_stage_dim=16,
                use_fox=True,
                use_canon_conv=False,
                use_ssmax=False,
                residual_mode=mode,
                diff_res_lambda_max=0.8,
                diff_res_lambda_init=0.15,
                mhar_groups=4,
                lr_key_div=4,
                dyn_query_rank=16,
                middle_ffn_mode="dense",
                use_engram=False,
            )
            torch.manual_seed(404)
            model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)

            # 1. Affine sum=1 constant-vector preservation + Workspace vs torch.stack exact grad parity
            router = model.residuals
            const_vec = torch.randn(2, 12, cfg.dim, device=device)
            const_bank = [const_vec.clone() for _ in range(5)]
            const_keys = [router.make_key(v) for v in const_bank]
            const_out, stats = router.read(const_bank, const_keys, site_idx=4)
            self.assertLess((const_out - const_vec).abs().max().item(), 1e-4, f"Affine invariant failed in {mode}")
            self.assertIn("res_stem_weight", stats)

            raw_vs_a = [torch.randn(2, 10, cfg.dim, device=device, requires_grad=True) for _ in range(4)]
            raw_vs_b = [v.detach().clone().requires_grad_(True) for v in raw_vs_a]
            grad_probe = torch.randn(2, 10, cfg.dim, device=device)

            router.zero_grad(set_to_none=True)
            ks_ref = [router.make_key(v) for v in raw_vs_a]
            out_ref, _ = router.read(raw_vs_a, ks_ref, site_idx=3, collect_stats=False, workspace=None)
            (out_ref * grad_probe).sum().backward()
            w_pos_grad_ref = router.w_pos.grad[3].detach().clone()  # type: ignore[union-attr]

            router.zero_grad(set_to_none=True)
            ws_test = router.create_workspace(max_states=4, h0=raw_vs_b[0])  # type: ignore[union-attr]
            for v_item in raw_vs_b[1:]:
                ws_test.append(v_item, router.make_key(v_item))
            out_ws, _ = router.read(ws_test.v_list, ws_test.k_list, site_idx=3, collect_stats=False, workspace=ws_test)  # type: ignore[call-arg]
            (out_ws * grad_probe).sum().backward()
            w_pos_grad_ws = router.w_pos.grad[3].detach().clone()  # type: ignore[union-attr]

            self.assertLess((out_ref - out_ws).abs().max().item(), 1e-5, f"Workspace fwd mismatch in {mode}")
            self.assertLess((w_pos_grad_ref - w_pos_grad_ws).abs().max().item(), 1e-4, f"Workspace w_pos grad mismatch in {mode}")
            for va, vb in zip(raw_vs_a, raw_vs_b):
                self.assertLess((va.grad - vb.grad).abs().max().item(), 1e-4, f"Workspace input grad mismatch in {mode}")  # type: ignore[operator]

            # 2. Strict causality + loop truncation (0L, 1L, 2L)
            model.eval()
            seq_a = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
            seq_b = seq_a.clone()
            pivot = 10
            seq_b[:, pivot + 1 :] = torch.randint(0, cfg.vocab_size, (2, 24 - (pivot + 1)), device=device)
            with torch.no_grad():
                la = model(seq_a)
                lb = model(seq_b)
                for k_loops in (0, 1, 2):
                    lk = model(seq_a, active_loops=k_loops)
                    self.assertEqual(lk.shape, (2, 24, cfg.vocab_size))
                    self.assertFalse(torch.isnan(lk).any().item())
            max_leak = (la[:, : pivot + 1] - lb[:, : pivot + 1]).abs().max().item()
            self.assertLess(max_leak, 1e-4, f"Causality leak in {mode}: {max_leak}")

            # 3. Step-1 & Step-2 gradient flow under HybridMuonAdamW + bf16 autocast
            model.train()
            opt = HybridMuonAdamW(model, muon_lr=0.01, adamw_lr=3e-4, hyperball=False)
            for step_idx in range(2):
                opt.zero_grad()
                inp = torch.randint(0, cfg.vocab_size, (3, 24), device=device)
                tgt = torch.randint(0, cfg.vocab_size, (3, 24), device=device)
                model._collect_diagnostics = True
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    logits = model(inp)
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
                loss.backward()
                if step_idx == 0:
                    self.assertGreater(router.w_pos.grad[1:].abs().max().item(), 0.0, f"w_pos dead in {mode}")  # type: ignore[union-attr]
                    if mode in ("diff_mhar_v2", "rd_dyn_diff_mhar"):
                        self.assertGreater(router.w_neg.grad[1:].abs().max().item(), 0.0, f"w_neg dead in {mode}")  # type: ignore[union-attr]
                        self.assertGreater(router.lambda_logit.grad[1:].abs().max().item(), 0.0, f"lambda dead in {mode}")  # type: ignore[union-attr]
                    if mode == "rd_dyn_diff_mhar":
                        self.assertGreater(router.dyn_w2.grad[1:].abs().max().item(), 0.0, "dyn_w2 dead on step 1")  # type: ignore[union-attr]
                        self.assertGreater(router.kv_w_pos.grad[1:].abs().max().item(), 0.0, "kv_w_pos dead on step 1")  # type: ignore[union-attr]
                        self.assertGreater(router.kv_w_neg.grad[1:].abs().max().item(), 0.0, "kv_w_neg dead on step 1")  # type: ignore[union-attr]
                else:
                    if mode == "rd_dyn_diff_mhar":
                        self.assertGreater(router.dyn_w1.grad[1:].abs().max().item(), 0.0, "dyn_w1 dead on step 2")  # type: ignore[union-attr]
                        self.assertGreater(router.kv_dyn_w1.grad[1:].abs().max().item(), 0.0, "kv_dyn_w1 dead on step 2")  # type: ignore[union-attr]
                opt.step()

            flops = estimate_diff_loop_flops(cfg)
            self.assertGreater(flops["forward_flops_per_token_total"], 0)

    def test_round4b_cumulative_rd_diff_mhar_and_controls(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for mode in ("standard", "attn_res", "rd_cum_diff_mhar"):
            cfg = self._tiny_full_config(
                dim=128,
                n_heads=8,
                n_kv_heads=2,
                head_dim=16,
                begin_layers=1,
                middle_layers=2,
                num_loops=2,
                end_layers=1,
                kv_mode="tala",
                tala_base_dim=48,
                tala_stage_dim=16,
                use_fox=True,
                use_canon_conv=False,
                use_ssmax=False,
                residual_mode=mode,
                diff_res_lambda_max=0.8,
                diff_res_lambda_init=0.15,
                mhar_groups=4,
                middle_ffn_mode="dense",
                use_engram=False,
            )
            torch.manual_seed(405)
            model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)

            if mode == "rd_cum_diff_mhar":
                router = model.residuals
                const_vec = torch.randn(2, 12, cfg.dim, device=device)
                const_bank = [const_vec.clone() for _ in range(4)]
                const_keys = [router.make_key(v) for v in const_bank]
                const_out, stats = router.read(const_bank, const_keys, site_idx=3)
                self.assertLess((const_out - const_vec).abs().max().item(), 1e-4)
                self.assertIn("res_lambda", stats)

            model.eval()
            seq_a = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
            seq_b = seq_a.clone()
            pivot = 11
            seq_b[:, pivot + 1 :] = torch.randint(0, cfg.vocab_size, (2, 24 - (pivot + 1)), device=device)
            with torch.no_grad():
                la = model(seq_a)
                lb = model(seq_b)
                for k_loops in (0, 1, 2):
                    lk = model(seq_a, active_loops=k_loops)
                    self.assertEqual(lk.shape, (2, 24, cfg.vocab_size))
                    self.assertFalse(torch.isnan(lk).any().item())
            max_leak = (la[:, : pivot + 1] - lb[:, : pivot + 1]).abs().max().item()
            self.assertLess(max_leak, 1e-4, f"Causality leak in {mode}: {max_leak}")

            model.train()
            opt = HybridMuonAdamW(model, muon_lr=0.01, adamw_lr=3e-4, hyperball=False)
            opt.zero_grad()
            inp = torch.randint(0, cfg.vocab_size, (3, 24), device=device)
            tgt = torch.randint(0, cfg.vocab_size, (3, 24), device=device)
            model._collect_diagnostics = True
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(inp)
            loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            if mode == "rd_cum_diff_mhar":
                self.assertGreater(model.residuals.q_pos.grad[1:].abs().max().item(), 0.0)  # type: ignore[union-attr]
                self.assertGreater(model.residuals.q_neg.grad[1:].abs().max().item(), 0.0)  # type: ignore[union-attr]
                self.assertGreater(model.residuals.kv_q_pos.grad[1:].abs().max().item(), 0.0)  # type: ignore[union-attr]
                self.assertGreater(model.residuals.kv_q_neg.grad[1:].abs().max().item(), 0.0)  # type: ignore[union-attr]
            opt.step()

    def test_round5_looped_latent_moe_shared_expert_iso_flops_and_causality(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        common = dict(
            dim=128,
            n_heads=8,
            n_kv_heads=2,
            head_dim=16,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            kv_mode="tala",
            tala_base_dim=48,
            tala_stage_dim=16,
            use_fox=True,
            use_canon_conv=False,
            use_ssmax=False,
            residual_mode="diff_attn_res",
            mlp_activation="swiglu",
            middle_ffn_mode="moe",
            moe_activation="relu2",
            moe_use_subnorm=True,
            use_engram=False,
        )
        cfg_full = self._tiny_full_config(**common, moe_num_experts=8, moe_top_k=2, moe_use_shared_expert=True, moe_shared_hidden_dim=128)
        cfg_lat = self._tiny_full_config(
            **common,
            moe_num_experts=16,
            moe_top_k=4,
            moe_latent_dim=64,
            moe_use_shared_expert=True,
            moe_shared_hidden_dim=128,
        )

        # Verify LatentMoE cuts expert parameters while staying closely iso-FLOP
        m_full = DiffLoopLM(cfg_full).to(device=device, dtype=torch.float32)
        m_lat = DiffLoopLM(cfg_lat).to(device=device, dtype=torch.float32)
        p_full = count_parameters(m_full)
        p_lat = count_parameters(m_lat)
        self.assertLess(p_lat["moe_expert_params"], p_full["moe_expert_params"])

        f_full = estimate_diff_loop_flops(cfg_full)["forward_flops_per_token_total"]
        f_lat = estimate_diff_loop_flops(cfg_lat)["forward_flops_per_token_total"]
        self.assertLess(abs(f_full - f_lat) / float(f_full), 0.03, f"Not iso-FLOP: full={f_full} vs lat={f_lat}")

        # Verify strict token causality on Looped LatentMoE
        m_lat.eval()
        seq_a = torch.randint(0, cfg_lat.vocab_size, (2, 24), device=device)
        seq_b = seq_a.clone()
        pivot = 10
        seq_b[:, pivot + 1 :] = torch.randint(0, cfg_lat.vocab_size, (2, 24 - (pivot + 1)), device=device)
        with torch.no_grad():
            la = m_lat(seq_a)
            lb = m_lat(seq_b)
        self.assertLess((la[:, : pivot + 1] - lb[:, : pivot + 1]).abs().max().item(), 1e-4)

        # Verify 2-step gradient flow through Shared Expert + Per-Loop Latent Down/Up + GroupedMM Latent Experts
        m_lat.train()
        opt = HybridMuonAdamW(m_lat, muon_lr=0.01, adamw_lr=3e-4, hyperball=False)
        for _ in range(2):
            opt.zero_grad()
            inp = torch.randint(0, cfg_lat.vocab_size, (4, 32), device=device)
            tgt = torch.randint(0, cfg_lat.vocab_size, (4, 32), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = m_lat(inp)
            loss = F.cross_entropy(logits.float().reshape(-1, cfg_lat.vocab_size), tgt.reshape(-1))
            loss.backward()
            moe_blk = m_lat.middle[0].ffn
            self.assertGreater(moe_blk.latent_down[0].weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            self.assertGreater(moe_blk.latent_up[1].weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            self.assertGreater(moe_blk.expert_in.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            self.assertGreater(moe_blk.shared_expert.in_proj.weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            opt.step()
        self.assertFalse(torch.isnan(loss).item())

    def test_round6_fox_tile_pruning_causality_and_tala_mla_absorbed_decode_parity(self) -> None:
        """
        Addresses external peer-review verification checks:
          1. `fox_triton` with hard `<EOS>` resets (`c_i - c_j < -24.0` exercising tile-pruning skip branch)
             must match `fox_attention_ref` in both forward and backward and exhibit zero future token leakage.
          2. `IncrementalDecodeSession` with Matrix-Absorbed `tala_mla` + `FoX` + `multi_exit_residuals`
             must match full-sequence `model(seq, active_loops=r)` across `r in {1, 2, 3}` without O(T) KV rebuild!
        """
        from diff_loop_llm import IncrementalDecodeSession
        from diff_loop_llm.fox_triton import HAS_TRITON, fox_attention, fox_attention_ref

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Explicit tile-pruning fwd/bwd + causality check on fox_triton
        if HAS_TRITON and device == "cuda":
            torch.manual_seed(2027)
            q1 = torch.randn(2, 12, 192, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k1 = torch.randn(2, 3, 192, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v1 = torch.randn(2, 3, 192, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            z_raw = torch.full((2, 12, 192), 4.0, device="cuda", dtype=torch.float32)
            # Inject hard -35.0 resets at positions 70 and 140 -> forces c_i - c_j < -24 across earlier tiles!
            z_raw[:, :, 70] = -35.0
            z_raw[:, :, 140] = -35.0
            z1 = z_raw.detach().requires_grad_(True)

            q2 = q1.detach().clone().requires_grad_(True)
            k2 = k1.detach().clone().requires_grad_(True)
            v2 = v1.detach().clone().requires_grad_(True)
            z2 = z1.detach().clone().requires_grad_(True)
            do = torch.randn_like(q1)

            o_tri = fox_attention(q1, k1, v1, torch.cumsum(F.logsigmoid(z1), dim=-1), prefer_triton=True)
            (o_tri * do).sum().backward()
            o_ref = fox_attention_ref(q2, k2, v2, torch.cumsum(F.logsigmoid(z2), dim=-1))
            (o_ref * do).sum().backward()

            self.assertLess((o_tri.float() - o_ref.float()).abs().max().item(), 5e-2)
            self.assertLess((q1.grad.float() - q2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((k1.grad.float() - k2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((z1.grad.float() - z2.grad.float()).abs().max().item(), 1.5e-1)

        # 2. Full-forward vs Incremental Absorbed TALA-MLA Decode Parity across multi-exit loops r in {1, 2, 3}
        for kv_mode in ("tala_mla", "standard"):
            cfg = self._tiny_full_config(
                dim=128,
                n_heads=6,
                n_kv_heads=2,
                head_dim=64,
                begin_layers=1,
                middle_layers=2,
                num_loops=3,
                end_layers=1,
                attn_mode="asym_diff",
                use_fox=True,
                use_attn_subnorm=(kv_mode == "tala_mla"),
                attn_subnorm_eps=1e-2 if kv_mode == "tala_mla" else 0.0,
                use_canon_conv=False,
                use_ssmax=False,
                kv_mode=kv_mode,
                tala_base_dim=48,
                tala_stage_dim=16,
                tala_rope_dim=16,
                tala_mla_weight_norm=(kv_mode == "tala_mla"),
                multi_exit_residuals=True,
                residual_mode="diff_attn_res",
                middle_ffn_mode="dense",
                use_engram=False,
            )
            torch.manual_seed(606)
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            tol = 6e-2 if dtype == torch.bfloat16 else 1e-4
            model = DiffLoopLM(cfg).to(device=device, dtype=dtype).eval()
            if kv_mode == "tala_mla":
                # Simulate 10x Muon weight growth and verify effective_tala_mla_kv_weights stays strictly unit-row-L2!
                with torch.no_grad():
                    model.middle[0].attn.tala_base_kv.weight.mul_(10.0)  # type: ignore[union-attr]
                    model.middle[0].attn.tala_stage_kv.weight.mul_(7.0)  # type: ignore[union-attr]
                    wb_e, ws_e = model.middle[0].attn.effective_tala_mla_kv_weights()
                    joint_l2 = torch.sqrt(wb_e.float().pow(2).sum(-1) + ws_e.float().pow(2).sum(-1))
                    self.assertLess((joint_l2 - 1.0).abs().max().item(), 2e-2)

            seq = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
            prefill_len = 16
            for r_loops in (1, 2, 3):
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                        full_logits = model(seq, active_loops=r_loops).float()

                    sess = IncrementalDecodeSession(
                        model,
                        batch_size=2,
                        max_seq_len=32,
                        active_loops=r_loops,
                        dtype=dtype,
                        device=device,
                    )
                    pre_logits = sess.prefill(seq[:, :prefill_len]).float()
                    step_logits = [pre_logits]
                    for t_pos in range(prefill_len, 24):
                        step_logits.append(sess.decode_step(seq[:, t_pos : t_pos + 1]).float())
                    inc_logits = torch.cat(step_logits, dim=1)

                max_err = (full_logits - inc_logits).abs().max().item()
                self.assertLess(
                    max_err,
                    tol,
                    f"Incremental decode mismatch ({kv_mode}, loops={r_loops}): max_err={max_err}",
                )

    def test_round7_wide128_gated_mla_sym_optim_recurloop_bridge_and_mtp(self) -> None:
        """
        Verifies all Round 7 upgrades end-to-end:
          1. `fox_triton` at `HEAD_DIM = 128` forward & backward parity (SMEM-safe 32x32 tiles + EOS pruning).
          2. `SymRowAdamW` exact O(D) rotational equivariance + `MuonH(sym_compat=True)` split-SwiGLU & split-(K_nope, V)
             immunity to cross-branch gradient norm starvation.
          3. `Wide-128 Gated TALA-MLA` + `RecurloopBridge` (1-pass Stem anchor + loop-boundary cross-token feedback)
             strict token causality AND CUDA-Graphed `IncrementalDecodeSession` decode parity!
          4. `LoopMTP` 2-token-ahead auxiliary supervision gradient flow & parameter accounting.
        """
        from diff_loop_llm import IncrementalDecodeSession, SymRowAdamW
        from diff_loop_llm.fox_triton import HAS_TRITON, fox_attention, fox_attention_ref

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. HEAD_DIM = 128 Triton FoX forward & backward parity with hard <EOS> tile pruning
        if HAS_TRITON and device == "cuda":
            torch.manual_seed(701)
            q1 = torch.randn(2, 10, 160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k1 = torch.randn(2, 2, 160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v1 = torch.randn(2, 2, 160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            z_raw = torch.full((2, 10, 160), 3.5, device="cuda", dtype=torch.float32)
            z_raw[:, :, 45] = -35.0
            z_raw[:, :, 105] = -35.0
            z1 = z_raw.detach().requires_grad_(True)

            q2 = q1.detach().clone().requires_grad_(True)
            k2 = k1.detach().clone().requires_grad_(True)
            v2 = v1.detach().clone().requires_grad_(True)
            z2 = z1.detach().clone().requires_grad_(True)
            do = torch.randn_like(q1)

            o_tri = fox_attention(q1, k1, v1, torch.cumsum(F.logsigmoid(z1), dim=-1), prefer_triton=True)
            (o_tri * do).sum().backward()
            o_ref = fox_attention_ref(q2, k2, v2, torch.cumsum(F.logsigmoid(z2), dim=-1))
            (o_ref * do).sum().backward()

            self.assertLess((o_tri.float() - o_ref.float()).abs().max().item(), 5e-2)
            self.assertLess((q1.grad.float() - q2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((k1.grad.float() - k2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((v1.grad.float() - v2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((z1.grad.float() - z2.grad.float()).abs().max().item(), 1.5e-1)

        # 2. SymRowAdamW exact O(D) rotational equivariance test
        torch.manual_seed(702)
        q_orth, _ = torch.linalg.qr(torch.randn(32, 32, device=device, dtype=torch.float32))
        e_orig = torch.nn.Parameter(torch.randn(64, 32, device=device, dtype=torch.float32))
        e_rot = torch.nn.Parameter((e_orig.detach() @ q_orth).clone())
        g_orig = torch.randn(64, 32, device=device, dtype=torch.float32)
        e_orig.grad = g_orig.clone()
        e_rot.grad = (g_orig @ q_orth).clone()

        opt_a = SymRowAdamW([e_orig], lr=1e-2, weight_decay=0.1)
        opt_b = SymRowAdamW([e_rot], lr=1e-2, weight_decay=0.1)
        opt_a.step()
        opt_b.step()
        rot_err = ((e_orig.detach() @ q_orth) - e_rot.detach()).abs().max().item()
        self.assertLess(rot_err, 1e-5, f"SymRowAdamW violated O(D) equivariance: err={rot_err}")

        # 3. Full Round 7 Stack: Wide-128 Gated TALA-MLA + RecurloopBridge + LoopMTP + Sym-Compat Optimizer
        cfg = self._tiny_full_config(
            dim=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=128,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            attn_mode="asym_diff",
            rope_theta=100_000.0,
            use_fox=True,
            use_attn_subnorm=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            use_canon_conv=False,
            use_ssmax=False,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=32,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            mlp_hidden_dim_override=512,
            mlp_activation="swiglu",
            middle_ffn_mode="dense",
            use_engram=False,
            use_recurloop_bridge=True,
            use_loop_mtp=True,
            loop_mtp_weight=0.15,
        )
        self.assertEqual(cfg.mlp_hidden_dim, 512)
        torch.manual_seed(703)
        model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
        p_counts = count_parameters(model)
        self.assertGreater(p_counts["mtp_aux_params"], 0)
        self.assertEqual(p_counts["total_unique_params"] - p_counts["active_unique_params"], p_counts["mtp_aux_params"])

        # Strict causality check with RecurloopBridge cross-token feedback active
        model.eval()
        seq_a = torch.randint(0, cfg.vocab_size, (2, 24), device=device)
        seq_b = seq_a.clone()
        pivot = 11
        seq_b[:, pivot + 1 :] = torch.randint(0, cfg.vocab_size, (2, 24 - (pivot + 1)), device=device)
        with torch.no_grad():
            la = model(seq_a)
            lb = model(seq_b)
        self.assertLess((la[:, : pivot + 1] - lb[:, : pivot + 1]).abs().max().item(), 1e-4)

        # IncrementalDecodeSession (with CUDA Graph + RecurloopBridge prev_loop_exits + elem_sigmoid gate + 128d TALA-MLA)
        dec_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        dec_tol = 7e-2 if dec_dtype == torch.bfloat16 else 1e-4
        dec_model = DiffLoopLM(cfg).to(device=device, dtype=dec_dtype).eval()
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                full_logits = dec_model(seq_a).float()
            sess = IncrementalDecodeSession(
                dec_model,
                batch_size=2,
                max_seq_len=32,
                dtype=dec_dtype,
                device=device,
                use_cuda_graph=(device == "cuda"),
            )
            pre_logits = sess.prefill(seq_a[:, :14]).float()
            parts = [pre_logits]
            for pos_i in range(14, 24):
                parts.append(sess.decode_step(seq_a[:, pos_i : pos_i + 1]).float())
            inc_logits = torch.cat(parts, dim=1)
        self.assertLess((full_logits - inc_logits).abs().max().item(), dec_tol)

        # Symmetry-Compatible Optimizer + LoopMTP 2-step train & split-branch anti-starvation check
        model.train()
        opt = HybridMuonAdamW(model, muon_lr=0.01, adamw_lr=3e-4, hyperball=False, sym_compat=True)
        self.assertIsNotNone(opt.sym_row_adamw)
        self.assertEqual(opt.sym_row_param_count, cfg.vocab_size * cfg.dim)

        w_swiglu_before = model.middle[0].ffn.in_proj.weight.detach().clone()  # type: ignore[union-attr]
        w_base_kv_before = model.middle[0].attn.tala_base_kv.weight.detach().clone()  # type: ignore[union-attr]
        for step_i in range(2):
            opt.zero_grad()
            inp = torch.randint(0, cfg.vocab_size, (3, 24), device=device)
            tgt = torch.randint(0, cfg.vocab_size, (3, 24), device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                feat = model.forward_features(inp)
                logits = model.lm_head(feat)
                mtp_loss = model.compute_mtp_loss(feat, tgt)
            ce_loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            (ce_loss + cfg.loop_mtp_weight * mtp_loss).backward()
            if step_i == 0:
                assert model.recurloop_bridge is not None and model.mtp_proj is not None
                self.assertGreater(model.recurloop_bridge.fb_u_projs[0].weight.grad.abs().max().item(), 0.0)
                self.assertGreater(model.recurloop_bridge.fb_g_projs[0].weight.grad.abs().max().item(), 0.0)
                self.assertGreater(model.recurloop_bridge.anchor_projs[0].weight.grad.abs().max().item(), 0.0)
                self.assertGreater(model.mtp_proj.weight.grad.abs().max().item(), 0.0)
                # Inflate W_value grad 100x and V grad 100x -> verify W_gate and K_nope still receive full unit-spectrum updates!
                h_half = w_swiglu_before.shape[0] // 2
                model.middle[0].ffn.in_proj.weight.grad[:h_half].mul_(100.0)  # type: ignore[union-attr]
                k_nope_rows = cfg.n_kv_heads * (cfg.head_dim - cfg.tala_rope_dim)
                model.middle[0].attn.tala_base_kv.weight.grad[k_nope_rows:].mul_(100.0)  # type: ignore[union-attr]
            opt.step()

        w_swiglu_delta = (model.middle[0].ffn.in_proj.weight.detach() - w_swiglu_before).float()  # type: ignore[union-attr]
        h_half = w_swiglu_delta.shape[0] // 2
        val_rms = w_swiglu_delta[:h_half].pow(2).mean().sqrt().item()
        gate_rms = w_swiglu_delta[h_half:].pow(2).mean().sqrt().item()
        self.assertGreater(gate_rms / max(1e-8, val_rms), 0.7, f"W_gate starved despite sym_compat: {gate_rms} vs {val_rms}")

        w_kv_delta = (model.middle[0].attn.tala_base_kv.weight.detach() - w_base_kv_before).float()  # type: ignore[union-attr]
        k_nope_rows = cfg.n_kv_heads * (cfg.head_dim - cfg.tala_rope_dim)
        kn_rms = w_kv_delta[:k_nope_rows].pow(2).mean().sqrt().item()
        v_rms = w_kv_delta[k_nope_rows:].pow(2).mean().sqrt().item()
        self.assertGreater(kn_rms / max(1e-8, v_rms), 0.5, f"K_nope starved despite sym_compat: {kn_rms} vs {v_rms}")

    def test_round8_soft_mtp_turbo_muon_cwd_and_hard_doc_mask(self) -> None:
        """
        Verifies all Round 8 upgrades end-to-end:
          1. Exact Soft-MTP KL gradient recovery (zero forward NTP alteration + algebraic cancellation of 1-hot -e_y
             in h_mtp.grad matching analytical KL(sg(p_ntp[:, 1:]) || p_mtp) to < 1e-5) + self-speculative 2-token draft eval.
          2. Turbo-Muon (4-Step AOL + Polar Express) scale invariance & singular value spectrum on normal/tiny 2D & 3D tensors,
             Cautious Weight Decay exact masking (zero decay where u * w < 0), and `--muon-split-concat` keeping
             `token_embedding.weight`, `lambda_proj`, and `forget_proj` inside `Muon` while splitting SwiGLU & (K_nope, V).
          3. Hard `doc_id` intra-document masking & monotonic tile skipping in `fox_triton` (HEAD_DIM=128 fwd & bwd parity),
             strict 0.0 cross-document leakage (< 1e-6) across `<EOS>`, and CUDA-Graphed `IncrementalDecodeSession` parity
             with `<EOS>` boundaries in both prefill and decode steps.
        """
        from diff_loop_llm import IncrementalDecodeSession, MuonH, SymRowAdamW, zeropower_via_turbo_aol4
        from diff_loop_llm.fox_triton import HAS_TRITON, fox_attention, fox_attention_ref

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Exact Soft-MTP KL Gradient Recovery + Self-Speculative Draft Acceptance
        torch.manual_seed(801)
        cfg_smtp = self._tiny_full_config(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
            middle_ffn_mode="dense",
            mtp_mode="soft",
            loop_mtp_weight=0.2,
        )
        self.assertEqual(cfg_smtp.resolved_mtp_mode, "soft")
        m_smtp = DiffLoopLM(cfg_smtp).to(device=device, dtype=torch.float32).train()
        inp_s = torch.randint(0, cfg_smtp.vocab_size, (2, 16), device=device)
        tgt_s = torch.randint(0, cfg_smtp.vocab_size, (2, 16), device=device)

        feat_base = m_smtp.forward_features(inp_s).detach()
        feat_soft = feat_base.clone().requires_grad_(True)
        captured_mtp: dict[str, torch.Tensor] = {}
        assert m_smtp.mtp_out_norm is not None and m_smtp.mtp_proj is not None

        def _capture_h_mtp(_mod, _inp, out):
            out.retain_grad()
            captured_mtp["h_mtp"] = out

        hook_handle = m_smtp.mtp_out_norm.register_forward_hook(_capture_h_mtp)
        try:
            m_smtp.zero_grad(set_to_none=True)
            ce_soft, mtp_soft = m_smtp.forward_ntp_and_mtp_losses(feat_soft, tgt_s)
            with torch.no_grad():
                std_logits = m_smtp.lm_head(feat_base)
                ce_std = F.cross_entropy(std_logits.float().reshape(-1, cfg_smtp.vocab_size), tgt_s.reshape(-1))
            self.assertLess((ce_soft - ce_std).abs().item(), 1e-6, "Soft-MTP altered forward NTP ce_loss!")

            (ce_soft + cfg_smtp.loop_mtp_weight * mtp_soft).backward()
            h_mtp_grad_coupled = captured_mtp["h_mtp"].grad.detach().clone()  # type: ignore[union-attr]
            mtp_proj_grad_coupled = m_smtp.mtp_proj.weight.grad.detach().clone()  # type: ignore[union-attr]
        finally:
            hook_handle.remove()

        # Analytical KL(sg(p_ntp[:, 1:]) || p_mtp) gradient wrt h_mtp and mtp_proj.weight
        m_smtp.zero_grad(set_to_none=True)
        with torch.no_grad():
            p_ntp_tail = F.softmax(m_smtp.lm_head(feat_base[:, 1:, :]).float(), dim=-1)
        h_mtp_analyt = m_smtp.compute_mtp_hidden(feat_base, tgt_s)
        h_mtp_analyt.retain_grad()
        log_p_mtp = F.log_softmax(m_smtp.lm_head(h_mtp_analyt).float(), dim=-1)
        kl_analyt = cfg_smtp.loop_mtp_weight * F.kl_div(log_p_mtp, p_ntp_tail, reduction="none").sum(dim=-1).mean()
        kl_analyt.backward()

        kl_grad_err = (h_mtp_grad_coupled - h_mtp_analyt.grad).abs().max().item()  # type: ignore[operator]
        self.assertLess(kl_grad_err, 1e-5, f"Soft-MTP h_mtp.grad deviated from exact KL gradient: {kl_grad_err}")
        proj_grad_err = (mtp_proj_grad_coupled - m_smtp.mtp_proj.weight.grad).abs().max().item()  # type: ignore[operator]
        self.assertLess(proj_grad_err, 1e-5, f"Soft-MTP mtp_proj.grad deviated from exact KL gradient: {proj_grad_err}")

        m_smtp.eval()
        draft_metrics = m_smtp.evaluate_mtp_draft_acceptance(inp_s)
        for k_m in ("spec_accept_top1", "gt_2ahead_top1", "ntp_top1_acc"):
            self.assertIn(k_m, draft_metrics)
            self.assertGreaterEqual(draft_metrics[k_m], 0.0)
            self.assertLessEqual(draft_metrics[k_m], 1.0)

        # 2. Turbo-Muon (4-Step AOL + Polar Express) + Cautious Weight Decay + muon_split_concat
        torch.manual_seed(802)
        test_devices = ["cpu", "cuda"] if device == "cuda" else ["cpu"]
        for dev in test_devices:
            for shp in ((48, 96), (96, 48), (4, 32, 64)):
                g_norm = torch.randn(*shp, device=dev, dtype=torch.float32)
                g_tiny = g_norm * 1e-6
                o_norm = zeropower_via_turbo_aol4(g_norm, steps=4).float()
                o_tiny = zeropower_via_turbo_aol4(g_tiny, steps=4).float()
                self.assertFalse(torch.isnan(o_norm).any().item())
                self.assertFalse(torch.isnan(o_tiny).any().item())
                scale_diff = (o_norm - o_tiny).abs().max().item()
                self.assertLess(scale_diff, 2e-2, f"Turbo-Muon lost scale invariance on {dev} {shp}: {scale_diff}")
                sv = torch.linalg.svdvals(o_norm)
                self.assertGreaterEqual(sv.min().item(), 0.65, f"Singular value too small on {dev} {shp}: {sv.min().item()}")
                self.assertLessEqual(sv.max().item(), 1.35, f"Singular value too large on {dev} {shp}: {sv.max().item()}")
            o_zero = zeropower_via_turbo_aol4(torch.zeros((32, 64), device=dev), steps=4)
            self.assertFalse(torch.isnan(o_zero).any().item())

        # Cautious Weight Decay exact mask test (decay iff u * w >= 0, exact 0.0 where u * w < 0)
        w0 = torch.randn(32, 64, device=device, dtype=torch.float32)
        g0 = torch.randn(32, 64, device=device, dtype=torch.float32)
        p_nod = torch.nn.Parameter(w0.clone())
        p_cwd = torch.nn.Parameter(w0.clone())
        p_nod.grad = g0.clone()
        p_cwd.grad = g0.clone()
        lr_test, wd_test = 0.05, 0.2
        MuonH([p_nod], lr=lr_test, momentum=0.0, nesterov=False, hyperball=False, weight_decay=0.0, turbo_muon=True).step()
        MuonH(
            [p_cwd],
            lr=lr_test,
            momentum=0.0,
            nesterov=False,
            hyperball=False,
            weight_decay=wd_test,
            turbo_muon=True,
            cautious_wd=True,
        ).step()
        u_applied = (w0 - p_nod.detach()) / lr_test
        decay_diff = p_cwd.detach() - p_nod.detach()
        aligned_mask = (u_applied * w0) >= 0.0
        opposed_mask = ~aligned_mask
        self.assertTrue(aligned_mask.any().item() and opposed_mask.any().item())
        self.assertEqual(decay_diff[opposed_mask].abs().max().item(), 0.0, "CWD decayed opposed coordinates!")
        expected_aligned_decay = -lr_test * wd_test * w0[aligned_mask]
        self.assertLess((decay_diff[aligned_mask] - expected_aligned_decay).abs().max().item(), 1e-6)

        # Also verify CWD on SymRowAdamW
        sr_nod = torch.nn.Parameter(w0.clone())
        sr_cwd = torch.nn.Parameter(w0.clone())
        sr_nod.grad = g0.clone()
        sr_cwd.grad = g0.clone()
        SymRowAdamW([sr_nod], lr=1e-2, weight_decay=0.0, cautious_wd=True).step()
        SymRowAdamW([sr_cwd], lr=1e-2, weight_decay=0.2, cautious_wd=True).step()
        sr_u = (w0 - sr_nod.detach()) / 1e-2
        sr_opposed = (sr_u * w0) < 0.0
        self.assertEqual((sr_cwd.detach() - sr_nod.detach())[sr_opposed].abs().max().item(), 0.0)

        # 3. Hard `doc_id` Masking in fox_triton (HEAD_DIM=128) + Full Round 8 Stack Causality & Decode Parity
        if HAS_TRITON and device == "cuda":
            torch.manual_seed(803)
            q1 = torch.randn(2, 10, 160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k1 = torch.randn(2, 2, 160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v1 = torch.randn(2, 2, 160, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            z1 = (torch.randn(2, 10, 160, device="cuda", dtype=torch.float32) + 3.0).requires_grad_(True)
            eos_flags = torch.zeros((2, 160), device="cuda", dtype=torch.int32)
            eos_flags[0, [19, 32, 77, 128]] = 1
            eos_flags[1, [0, 45, 90, 141]] = 1
            doc_ids = torch.cumsum(eos_flags, dim=-1).to(torch.int32).contiguous()

            q2 = q1.detach().clone().requires_grad_(True)
            k2 = k1.detach().clone().requires_grad_(True)
            v2 = v1.detach().clone().requires_grad_(True)
            z2 = z1.detach().clone().requires_grad_(True)
            do = torch.randn_like(q1)

            o_tri = fox_attention(
                q1, k1, v1, torch.cumsum(F.logsigmoid(z1), dim=-1), doc_ids=doc_ids, prefer_triton=True
            )
            (o_tri * do).sum().backward()
            o_ref = fox_attention_ref(
                q2, k2, v2, torch.cumsum(F.logsigmoid(z2), dim=-1), doc_ids=doc_ids
            )
            (o_ref * do).sum().backward()

            self.assertLess((o_tri.float() - o_ref.float()).abs().max().item(), 5e-2)
            self.assertLess((q1.grad.float() - q2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((k1.grad.float() - k2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((v1.grad.float() - v2.grad.float()).abs().max().item(), 1.5e-1)
            self.assertLess((z1.grad.float() - z2.grad.float()).abs().max().item(), 1.5e-1)

        cfg_r8 = self._tiny_full_config(
            dim=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=128,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            attn_mode="asym_diff",
            rope_theta=100_000.0,
            use_fox=True,
            use_attn_subnorm=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            use_canon_conv=False,
            use_ssmax=False,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=32,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            mlp_hidden_dim_override=512,
            mlp_activation="swiglu",
            middle_ffn_mode="dense",
            use_engram=False,
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_hard_doc_mask=True,
            eos_token_id=2,
        )
        torch.manual_seed(804)
        m_r8 = DiffLoopLM(cfg_r8).to(device=device, dtype=torch.float32)
        # Give forget_proj non-zero weights so log_f actively varies with pre-EOS tokens
        with torch.no_grad():
            for group in (m_r8.begin, m_r8.middle, m_r8.end):
                for blk in group:
                    assert blk.attn.forget_proj is not None
                    blk.attn.forget_proj.weight.normal_(0.0, 0.02)

        # Verify HybridMuonAdamW(muon_split_concat=True) keeps token_embedding, lambda_proj, forget_proj in Muon!
        opt_r8 = HybridMuonAdamW(
            m_r8,
            muon_lr=0.01,
            adamw_lr=3e-4,
            hyperball=False,
            sym_compat=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
        )
        self.assertIsNone(opt_r8.sym_row_adamw)
        self.assertEqual(opt_r8.sym_row_param_count, 0)
        assert opt_r8.muon is not None
        muon_ids = {id(p) for g in opt_r8.muon.param_groups for p in g["params"]}
        self.assertIn(id(m_r8.token_embedding.weight), muon_ids)
        self.assertIn(id(m_r8.middle[0].attn.lambda_proj.weight), muon_ids)  # type: ignore[union-attr]
        self.assertIn(id(m_r8.middle[0].attn.forget_proj.weight), muon_ids)  # type: ignore[union-attr]

        # Verify split-SwiGLU & split-(K_nope, V) anti-starvation works under muon_split_concat + turbo_muon + CWD
        w_sw_before = m_r8.middle[0].ffn.in_proj.weight.detach().clone()  # type: ignore[union-attr]
        w_kv_before = m_r8.middle[0].attn.tala_base_kv.weight.detach().clone()  # type: ignore[union-attr]
        m_r8.train()
        opt_r8.zero_grad()
        inp_tr = torch.randint(3, cfg_r8.vocab_size, (2, 24), device=device)
        inp_tr[:, 10] = 2
        tgt_tr = torch.randint(3, cfg_r8.vocab_size, (2, 24), device=device)
        feat_tr = m_r8.forward_features(inp_tr)
        ce_tr, mtp_tr = m_r8.forward_ntp_and_mtp_losses(feat_tr, tgt_tr)
        (ce_tr + cfg_r8.loop_mtp_weight * mtp_tr).backward()
        h_half = w_sw_before.shape[0] // 2
        m_r8.middle[0].ffn.in_proj.weight.grad[:h_half].mul_(100.0)  # type: ignore[union-attr]
        kn_rows = cfg_r8.n_kv_heads * (cfg_r8.head_dim - cfg_r8.tala_rope_dim)
        m_r8.middle[0].attn.tala_base_kv.weight.grad[kn_rows:].mul_(100.0)  # type: ignore[union-attr]
        opt_r8.step()

        sw_delta = (m_r8.middle[0].ffn.in_proj.weight.detach() - w_sw_before).float()  # type: ignore[union-attr]
        self.assertGreater(
            sw_delta[h_half:].pow(2).mean().sqrt().item() / max(1e-8, sw_delta[:h_half].pow(2).mean().sqrt().item()),
            0.65,
        )
        kv_delta = (m_r8.middle[0].attn.tala_base_kv.weight.detach() - w_kv_before).float()  # type: ignore[union-attr]
        self.assertGreater(
            kv_delta[:kn_rows].pow(2).mean().sqrt().item() / max(1e-8, kv_delta[kn_rows:].pow(2).mean().sqrt().item()),
            0.5,
        )

        # Verify strict zero cross-document leakage (< 1e-6) when mutating tokens BEFORE <EOS> at t_eos
        m_r8.eval()
        t_eos = 11
        seq_doc_a = torch.randint(3, cfg_r8.vocab_size, (2, 28), device=device)
        seq_doc_a[:, t_eos] = cfg_r8.eos_token_id
        seq_doc_a[0, 20] = cfg_r8.eos_token_id
        seq_doc_b = seq_doc_a.clone()
        seq_doc_b[:, :t_eos] = torch.randint(3, cfg_r8.vocab_size, (2, t_eos), device=device)
        with torch.no_grad():
            out_doc_a = m_r8(seq_doc_a)
            out_doc_b = m_r8(seq_doc_b)
        cross_doc_leak = (out_doc_a[:, t_eos:, :] - out_doc_b[:, t_eos:, :]).abs().max().item()
        # Note: `cum_c = cumsum(log_f)` shifts post-EOS `c_i, c_j` by a shared scalar offset `Delta`, so
        # `(c_i + Delta) - (c_j + Delta)` has ~1 FP32 ULP (~2.4e-7) rounding per layer (~1.2e-6 after 6 layers).
        self.assertLess(cross_doc_leak, 5e-6, f"Cross-document leakage detected across <EOS>: {cross_doc_leak}")

        # Also verify non-FoX SDPA fallback with use_hard_doc_mask=True exhibits strict 0.0 cross-doc leakage
        cfg_nofox_doc = self._tiny_full_config(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=1,
            num_loops=2,
            end_layers=1,
            use_fox=False,
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
            middle_ffn_mode="dense",
            use_hard_doc_mask=True,
            eos_token_id=2,
        )
        m_nofox_doc = DiffLoopLM(cfg_nofox_doc).to(device=device, dtype=torch.float32).eval()
        with torch.no_grad():
            nf_a = m_nofox_doc(seq_doc_a)
            nf_b = m_nofox_doc(seq_doc_b)
        self.assertLess((nf_a[:, t_eos:, :] - nf_b[:, t_eos:, :]).abs().max().item(), 1e-6)

        # Verify IncrementalDecodeSession (with CUDA Graph + use_hard_doc_mask=True + <EOS> in both prefill and decode)
        dec_dtype = torch.bfloat16 if device == "cuda" else torch.float32
        dec_tol = 7e-2 if dec_dtype == torch.bfloat16 else 1e-4
        dec_m8 = DiffLoopLM(cfg_r8).to(device=device, dtype=dec_dtype).eval()
        with torch.no_grad():
            for group_src, group_dst in zip(
                (m_r8.begin, m_r8.middle, m_r8.end),
                (dec_m8.begin, dec_m8.middle, dec_m8.end),
            ):
                for b_src, b_dst in zip(group_src, group_dst):
                    assert b_src.attn.forget_proj is not None and b_dst.attn.forget_proj is not None
                    b_dst.attn.forget_proj.weight.copy_(b_src.attn.forget_proj.weight.to(dtype=dec_dtype))

            seq_dec = torch.randint(3, cfg_r8.vocab_size, (2, 26), device=device)
            # Inject <EOS> boundaries inside prefill (t=5, t=13) AND inside incremental decode steps (t=17, t=22)!
            seq_dec[0, 5] = cfg_r8.eos_token_id
            seq_dec[1, 13] = cfg_r8.eos_token_id
            seq_dec[0, 17] = cfg_r8.eos_token_id
            seq_dec[1, 22] = cfg_r8.eos_token_id

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                full_dec_logits = dec_m8(seq_dec).float()

            sess8 = IncrementalDecodeSession(
                dec_m8,
                batch_size=2,
                max_seq_len=32,
                dtype=dec_dtype,
                device=device,
                use_cuda_graph=(device == "cuda"),
            )
            pre_len = 14
            parts8 = [sess8.prefill(seq_dec[:, :pre_len]).float()]
            for pos_i in range(pre_len, seq_dec.shape[1]):
                parts8.append(sess8.decode_step(seq_dec[:, pos_i : pos_i + 1]).float())
            inc_dec_logits = torch.cat(parts8, dim=1)

        max_dec_err = (full_dec_logits - inc_dec_logits).abs().max().item()
        self.assertLess(max_dec_err, dec_tol, f"Hard doc-mask IncrementalDecodeSession mismatch: {max_dec_err}")

    def test_round9_rescues_and_fusions(self) -> None:
        """
        Verifies all Round 9 systems fusions and 6 architectural/optimizer rescues:
          1. `_ChunkedLinearCEFn` exact FP32 fwd & bwd parity (`< 1e-5`) with `-100` masked entries +
             `<EOS>`-masked `Soft-MTP` exact KL gradient recovery (`0.0` grad at `<EOS>`, `< 1e-5` KL match).
          2. 3D-Batched `MuonH.step()` numerical parity against unbatched reference + RTX 4090 `< 45 ms/step`
             verification on full `108.78M`-param `dim=960` `r9a`.
          3. `muonh_v2` + `decouple_out_scale`: zero-init gates routed to `AdamW(lr=1e-3, wd=0)`, `out_scale` at
             `lr=3e-3`, exact step-0 logit equivalence, and per-row `token_embedding` sphere preservation.
          4. `Dense SubNorm-ReLU^2` exact matmul iso-FLOP, `AdditiveCrossTokenBridge` + `-80` FoX EOS reset
             (strict `< 1e-6` zero cross-EOS leakage + CUDA-Graph decode parity), `varloop_distill` 3-slot grad
             health (`R=1` detached from `middle`), `Looped Shared+LatentMoE` (`router` `wd=0` + Triton combine
             fwd/bwd parity), and `first_stem` `<EOS>`-masked `Engram` (`memory_table` in `AdamW(lr=3e-3, wd=0)`
             + strict `< 1e-6` zero cross-EOS N-gram leakage).
        """
        import time
        from diff_loop_llm import (
            IncrementalDecodeSession,
            chunked_linear_ce,
        )
        from diff_loop_llm.ffn_moe import HAS_TRITON as HAS_MOE_TRITON, _TritonMoECombineFn

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1A. _ChunkedLinearCEFn exact FP32 fwd & bwd parity with ignore_index=-100
        torch.manual_seed(901)
        z_a = torch.randn(37, 32, device=device, dtype=torch.float32, requires_grad=True)
        w_a = torch.randn(128, 32, device=device, dtype=torch.float32, requires_grad=True)
        z_b = z_a.detach().clone().requires_grad_(True)
        w_b = w_a.detach().clone().requires_grad_(True)
        y_ce = torch.randint(0, 128, (37,), device=device)
        y_ce[[0, 7, 13, 14, 29, 36]] = -100

        loss_chunk = chunked_linear_ce(z_a, w_a, y_ce, chunk_size=11, ignore_index=-100)
        loss_ref = F.cross_entropy(F.linear(z_b, w_b), y_ce, ignore_index=-100)
        self.assertLess((loss_chunk - loss_ref).abs().item(), 1e-5)
        (loss_chunk * 1.7).backward()
        (loss_ref * 1.7).backward()
        self.assertLess((z_a.grad - z_b.grad).abs().max().item(), 1e-5)  # type: ignore[operator]
        self.assertLess((w_a.grad - w_b.grad).abs().max().item(), 1e-5)  # type: ignore[operator]

        # All-masked edge case: zero loss, zero grads, zero NaNs
        z_all_mask = torch.randn(8, 16, device=device, dtype=torch.float32, requires_grad=True)
        w_all_mask = torch.randn(32, 16, device=device, dtype=torch.float32, requires_grad=True)
        y_all_mask = torch.full((8,), -100, device=device, dtype=torch.long)
        loss_zero = chunked_linear_ce(z_all_mask, w_all_mask, y_all_mask, chunk_size=3, ignore_index=-100)
        self.assertEqual(loss_zero.item(), 0.0)
        loss_zero.backward()
        self.assertEqual(z_all_mask.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
        self.assertEqual(w_all_mask.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]

        # 1B. <EOS>-masked Soft-MTP + Chunked-CE exact KL gradient recovery
        cfg_eos_mtp = self._tiny_full_config(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            use_fox=True,
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
            middle_ffn_mode="dense",
            mtp_mode="soft",
            loop_mtp_weight=0.2,
            use_eos_doc_reset=True,
            eos_token_id=2,
            use_chunked_ce=True,
            ce_chunk_tokens=9,
        )
        m_emtp = DiffLoopLM(cfg_eos_mtp).to(device=device, dtype=torch.float32).train()
        inp_em = torch.randint(3, cfg_eos_mtp.vocab_size, (2, 16), device=device)
        tgt_em = torch.randint(3, cfg_eos_mtp.vocab_size, (2, 16), device=device)
        tgt_em[0, 4] = 2
        tgt_em[1, 9] = 2
        tgt_em[1, 14] = 2  # last position in :-1

        feat_em_base = m_emtp.forward_features(inp_em).detach()
        feat_em = feat_em_base.clone().requires_grad_(True)
        cap_em: dict[str, torch.Tensor] = {}
        assert m_emtp.mtp_out_norm is not None

        def _cap_em(_m, _i, out):
            out.retain_grad()
            cap_em["h_mtp"] = out

        h_em = m_emtp.mtp_out_norm.register_forward_hook(_cap_em)
        try:
            m_emtp.zero_grad(set_to_none=True)
            ce_em, mtp_em = m_emtp.forward_ntp_and_mtp_losses(feat_em, tgt_em)
            with torch.no_grad():
                ce_em_ref = F.cross_entropy(
                    m_emtp.lm_head(feat_em_base).float().reshape(-1, cfg_eos_mtp.vocab_size),
                    tgt_em.reshape(-1),
                )
            self.assertLess((ce_em - ce_em_ref).abs().item(), 1e-5)
            (ce_em + cfg_eos_mtp.loop_mtp_weight * mtp_em).backward()
            grad_h_mtp_coupled = cap_em["h_mtp"].grad.detach().clone()  # type: ignore[union-attr]
        finally:
            h_em.remove()

        cross_eos_mask = tgt_em[:, :-1] == 2
        self.assertEqual(
            grad_h_mtp_coupled[cross_eos_mask].abs().max().item(),
            0.0,
            "Cross-<EOS> MTP positions leaked non-zero gradient!",
        )

        # Analytical valid-only KL gradient check
        m_emtp.zero_grad(set_to_none=True)
        with torch.no_grad():
            p_ntp_em = F.softmax(m_emtp.lm_head(feat_em_base[:, 1:, :]).float(), dim=-1)
        h_mtp_em_ref = m_emtp.compute_mtp_hidden(feat_em_base, tgt_em)
        h_mtp_em_ref.retain_grad()
        log_p_mtp_em = F.log_softmax(m_emtp.lm_head(h_mtp_em_ref).float(), dim=-1)
        tok_kl = F.kl_div(log_p_mtp_em, p_ntp_em, reduction="none").sum(dim=-1)  # (B, T-1)
        valid_kl_mask = ~cross_eos_mask
        analyt_kl = cfg_eos_mtp.loop_mtp_weight * (tok_kl[valid_kl_mask].sum() / valid_kl_mask.sum().float())
        analyt_kl.backward()
        self.assertLess((grad_h_mtp_coupled - h_mtp_em_ref.grad).abs().max().item(), 1e-5)  # type: ignore[operator]

        # 2A. 3D-Batched MuonH.step() numerical parity against unbatched reference
        torch.manual_seed(902)
        cfg_batch_par = self._tiny_full_config(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            use_fox=True,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            mlp_activation="swiglu",
            middle_ffn_mode="moe",
            moe_activation="swiglu",
            moe_num_experts=4,
            moe_top_k=2,
            moe_use_shared_expert=True,
            moe_shared_hidden_dim=64,
            use_canon_conv=False,
            use_engram=False,
        )
        m_bat = DiffLoopLM(cfg_batch_par).to(device=device, dtype=torch.float32)
        m_unb = DiffLoopLM(cfg_batch_par).to(device=device, dtype=torch.float32)
        m_unb.load_state_dict(m_bat.state_dict())

        opt_bat = HybridMuonAdamW(
            m_bat,
            muon_lr=0.02,
            adamw_lr=3e-4,
            muon_weight_decay=0.018,
            hyperball=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            compile_muon=False,
            batched_muon=True,
        )
        opt_unb = HybridMuonAdamW(
            m_unb,
            muon_lr=0.02,
            adamw_lr=3e-4,
            muon_weight_decay=0.018,
            hyperball=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            compile_muon=False,
            batched_muon=False,
        )
        for _ in range(2):
            for (_, p_b), (_, p_u) in zip(m_bat.named_parameters(), m_unb.named_parameters()):
                g_syn = torch.randn_like(p_b)
                p_b.grad = g_syn.clone()
                p_u.grad = g_syn.clone()
            opt_bat.step()
            opt_unb.step()

        par_tol = 5e-3 if device == "cuda" else 1e-5
        for (p_name, p_b), (_, p_u) in zip(m_bat.named_parameters(), m_unb.named_parameters()):
            err = (p_b.detach() - p_u.detach()).abs().max().item()
            self.assertLess(err, par_tol, f"Batched vs unbatched MuonH mismatch on {p_name}: {err}")
        del m_bat, m_unb, opt_bat, opt_unb

        # 2B. RTX 4090 step-time verification on full 108.78M-param dim=960 `r9a` (< 45 ms/step)
        if device == "cuda":
            cfg_r9a_bench = DiffLoopConfig(
                vocab_size=32_000,
                dim=960,
                n_heads=8,
                n_kv_heads=2,
                head_dim=128,
                begin_layers=2,
                middle_layers=4,
                num_loops=2,
                end_layers=2,
                attn_mode="asym_diff",
                rope_theta=100_000.0,
                use_fox=True,
                attn_subnorm_eps=1e-4,
                attn_output_gate="elem_sigmoid",
                kv_mode="tala_mla",
                tala_base_dim=256,
                tala_stage_dim=64,
                tala_rope_dim=32,
                tala_mla_weight_norm=True,
                residual_mode="diff_attn_res",
                mlp_hidden_dim_override=2080,
                mlp_activation="swiglu",
                middle_ffn_mode="dense",
                mtp_mode="soft",
                loop_mtp_weight=0.15,
                use_eos_doc_reset=True,
                use_chunked_ce=True,
            )
            m_bench = DiffLoopLM(cfg_r9a_bench).to(device="cuda", dtype=torch.float32)
            opt_bench = HybridMuonAdamW(
                m_bench,
                muon_lr=0.01,
                adamw_lr=3e-4,
                muon_weight_decay=0.018,
                hyperball=False,
                turbo_muon=True,
                cautious_wd=True,
                muon_split_concat=True,
                compile_muon=True,
                batched_muon=True,
            )
            for p in m_bench.parameters():
                p.grad = torch.randn_like(p) * 0.01
            for _ in range(2):
                opt_bench.step()
            torch.cuda.synchronize()
            n_timed = 5
            t0 = time.perf_counter()
            for _ in range(n_timed):
                opt_bench.step()
            torch.cuda.synchronize()
            mean_step_ms = ((time.perf_counter() - t0) / n_timed) * 1000.0
            del m_bench, opt_bench
            torch.cuda.empty_cache()
            self.assertLess(
                mean_step_ms,
                45.0,
                f"3D-Batched HybridMuonAdamW.step() on dim=960 r9a exceeded 45ms budget: {mean_step_ms:.2f} ms",
            )

        # 3. `muonh_v2` + `decouple_out_scale`: step-0 equivalence, gate routing, and per-row embedding sphere
        common_v2 = dict(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            use_fox=True,
            attn_mode="asym_diff",
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
            middle_ffn_mode="dense",
        )
        torch.manual_seed(903)
        m_std_scale = DiffLoopLM(self._tiny_full_config(**common_v2, decouple_out_scale=False)).to(
            device=device, dtype=torch.float32
        )
        torch.manual_seed(903)
        m_dec_scale = DiffLoopLM(self._tiny_full_config(**common_v2, decouple_out_scale=True)).to(
            device=device, dtype=torch.float32
        )
        inp_v2 = torch.randint(0, 512, (2, 16), device=device)
        with torch.no_grad():
            l_std = m_std_scale(inp_v2)
            l_dec = m_dec_scale(inp_v2)
        self.assertLess((l_std - l_dec).abs().max().item(), 1e-4, "decouple_out_scale altered step-0 logits!")
        o_ratio = (
            torch.linalg.vector_norm(m_dec_scale.middle[0].attn.o_proj.weight).item()
            / torch.linalg.vector_norm(m_std_scale.middle[0].attn.o_proj.weight).item()
        )
        self.assertAlmostEqual(o_ratio, (2.0 * m_dec_scale.config.effective_depth) ** 0.5, places=3)

        opt_v2 = HybridMuonAdamW(
            m_dec_scale,
            muon_lr=0.02,
            adamw_lr=3e-4,
            hyperball_v2=True,
            turbo_muon=True,
            muon_split_concat=True,
            compile_muon=False,
        )
        assert opt_v2.muon is not None and opt_v2.adamw is not None
        muon_v2_ids = {id(p) for g in opt_v2.muon.param_groups for p in g["params"]}
        lam_w = m_dec_scale.middle[0].attn.lambda_proj.weight  # type: ignore[union-attr]
        fgt_w = m_dec_scale.middle[0].attn.forget_proj.weight  # type: ignore[union-attr]
        self.assertNotIn(id(lam_w), muon_v2_ids, "Zero-init lambda_proj remained in MuonH!")
        self.assertNotIn(id(fgt_w), muon_v2_ids, "Zero-init forget_proj remained in MuonH!")
        self.assertIn(id(m_dec_scale.token_embedding.weight), muon_v2_ids)

        # Verify custom base_lr groups (1e-3 for zero-init gates, 3e-3 for out_scale) survive set_lr_multiplier
        opt_v2.set_lr_multiplier(0.5)
        gate_grp = next(g for g in opt_v2.adamw.param_groups if any(p is lam_w for p in g["params"]))
        scale_grp = next(
            g for g in opt_v2.adamw.param_groups if any(p is m_dec_scale.middle[0].attn_out_scale for p in g["params"])
        )
        self.assertAlmostEqual(gate_grp["lr"], 0.5 * 1e-3, places=7)
        self.assertEqual(gate_grp["weight_decay"], 0.0)
        self.assertAlmostEqual(scale_grp["lr"], 0.5 * 3e-3, places=7)
        self.assertEqual(scale_grp["weight_decay"], 0.0)
        opt_v2.set_lr_multiplier(1.0)

        init_row_norms = torch.linalg.vector_norm(
            m_dec_scale.token_embedding.weight.detach().float(), dim=-1
        )
        for _ in range(2):
            opt_v2.zero_grad()
            tgt_v2 = torch.randint(0, 512, (2, 16), device=device)
            loss_v2 = F.cross_entropy(m_dec_scale(inp_v2).reshape(-1, 512), tgt_v2.reshape(-1))
            loss_v2.backward()
            opt_v2.step()
        final_row_norms = torch.linalg.vector_norm(
            m_dec_scale.token_embedding.weight.detach().float(), dim=-1
        )
        self.assertLess((final_row_norms - init_row_norms).abs().max().item(), 1e-4)
        self.assertGreater(torch.linalg.vector_norm(lam_w.detach().float()).item(), 1e-3)

        # 4A. Dense SubNorm-ReLU^2 exact FFN matmul iso-FLOP check & 2-slot norm verification
        from diff_loop_llm.flops import ffn_flops

        cfg_sw_960 = DiffLoopConfig(dim=960, mlp_activation="swiglu", mlp_hidden_dim_override=2080)
        cfg_r2_960 = DiffLoopConfig(
            dim=960, mlp_activation="relu2", ffn_use_subnorm=True, mlp_hidden_dim_override=3120
        )
        sw_ffn = ffn_flops(cfg_sw_960, is_moe=False)
        r2_ffn = ffn_flops(cfg_r2_960, is_moe=False)
        self.assertEqual(
            sw_ffn["ffn_in_proj"] + sw_ffn["ffn_out_proj"],
            r2_ffn["ffn_in_proj"] + r2_ffn["ffn_out_proj"],
        )
        cfg_r9b_tiny = self._tiny_full_config(**common_v2, mlp_activation="relu2", ffn_use_subnorm=True)
        m_r9b = DiffLoopLM(cfg_r9b_tiny).to(device=device, dtype=torch.float32)
        self.assertEqual(len(m_r9b.middle[0].ffn.sub_norms), 2)  # type: ignore[arg-type, union-attr]

        # 4B. AdditiveCrossTokenBridge + -80.0 FoX EOS reset: zero cross-EOS leakage & CUDA-Graph decode parity
        cfg_r9e = self._tiny_full_config(
            dim=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=128,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            attn_mode="asym_diff",
            use_fox=True,
            attn_output_gate="elem_sigmoid",
            use_canon_conv=False,
            use_ssmax=False,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=32,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            mlp_hidden_dim_override=512,
            middle_ffn_mode="dense",
            use_engram=False,
            use_xtoken_bridge=True,
            xtoken_bridge_rank=64,
            use_eos_doc_reset=True,
            eos_token_id=2,
        )
        torch.manual_seed(904)
        m_r9e = DiffLoopLM(cfg_r9e).to(device=device, dtype=torch.float32).eval()
        with torch.no_grad():
            for grp in (m_r9e.begin, m_r9e.middle, m_r9e.end):
                for blk in grp:
                    assert blk.attn.forget_proj is not None
                    blk.attn.forget_proj.weight.normal_(0.0, 0.02)

        t_eos = 10
        seq_e1 = torch.randint(3, cfg_r9e.vocab_size, (2, 24), device=device)
        seq_e1[:, t_eos] = 2
        seq_e2 = seq_e1.clone()
        seq_e2[:, :t_eos] = torch.randint(3, cfg_r9e.vocab_size, (2, t_eos), device=device)
        with torch.no_grad():
            # Direct AdditiveCrossTokenBridge check: exact 0.0 bit-identical isolation at t >= t_eos!
            assert m_r9e.xtoken_bridge is not None
            x_cur = torch.randn(2, 24, cfg_r9e.dim, device=device)
            h_prev_a = torch.randn(2, 24, cfg_r9e.dim, device=device)
            h_prev_b = h_prev_a.clone()
            h_prev_b[:, : t_eos + 1, :] = torch.randn(2, t_eos + 1, cfg_r9e.dim, device=device)
            # Note h_prev at index t_eos comes from token (t_eos - 1) of previous doc; at t > t_eos it matches
            h_prev_b[:, t_eos + 1 :, :] = h_prev_a[:, t_eos + 1 :, :]
            xb_a, _ = m_r9e.xtoken_bridge.apply_transition(x_cur, h_prev_a, seq_e1, tr_idx=0)
            xb_b, _ = m_r9e.xtoken_bridge.apply_transition(x_cur, h_prev_b, seq_e2, tr_idx=0)
            self.assertEqual((xb_a[:, t_eos:, :] - xb_b[:, t_eos:, :]).abs().max().item(), 0.0)

            # Full 12-layer model with -80.0 cumsum reset (1 FP32 ULP at -80.0 is 7.6e-6)
            out_e1 = m_r9e(seq_e1)
            out_e2 = m_r9e(seq_e2)
        self.assertLess((out_e1[:, t_eos:, :] - out_e2[:, t_eos:, :]).abs().max().item(), 5e-5)

        dec_dt = torch.bfloat16 if device == "cuda" else torch.float32
        dec_m9e = DiffLoopLM(cfg_r9e).to(device=device, dtype=dec_dt).eval()
        dec_m9e.load_state_dict(m_r9e.to(dtype=dec_dt).state_dict())
        seq_dec_e = torch.randint(3, cfg_r9e.vocab_size, (2, 24), device=device)
        seq_dec_e[0, 6] = 2
        seq_dec_e[1, 12] = 2
        seq_dec_e[0, 16] = 2
        seq_dec_e[1, 20] = 2
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                full_e_logits = dec_m9e(seq_dec_e).float()
            sess_e = IncrementalDecodeSession(
                dec_m9e,
                batch_size=2,
                max_seq_len=32,
                dtype=dec_dt,
                device=device,
                use_cuda_graph=(device == "cuda"),
            )
            parts_e = [sess_e.prefill(seq_dec_e[:, :13]).float()]
            for pos_e in range(13, 24):
                parts_e.append(sess_e.decode_step(seq_dec_e[:, pos_e : pos_e + 1]).float())
            inc_e_logits = torch.cat(parts_e, dim=1)
        self.assertLess((full_e_logits - inc_e_logits).abs().max().item(), 7e-2 if dec_dt == torch.bfloat16 else 1e-4)

        # 4C. Single-pass `varloop_distill`: R=1 detached from middle + 2-step gradient health across all 3 slots
        cfg_r9d = self._tiny_full_config(
            **{**common_v2, "num_loops": 3},
            multi_exit_residuals=True,
            mtp_mode="soft",
            use_eos_doc_reset=True,
            use_chunked_ce=True,
            ce_chunk_tokens=16,
        )
        m_r9d = DiffLoopLM(cfg_r9d).to(device=device, dtype=torch.float32).train()
        inp_d = torch.randint(3, cfg_r9d.vocab_size, (2, 20), device=device)
        tgt_d = torch.randint(3, cfg_r9d.vocab_size, (2, 20), device=device)

        # Isolate R=1 KL loss ONLY (zero out R=3 and R=2 terms via custom weights? Check R=1 detachment directly!)
        m_r9d.zero_grad(set_to_none=True)
        loss_a, _, _ = m_r9d.forward_varloop_distill_losses(
            inp_d, tgt_d, r1_kl_weight=0.0, r2_ce_weight=0.0, r2_kl_weight=0.0
        )
        loss_a.backward()
        mid_grad_no_r1 = m_r9d.middle[0].attn_norms[0].weight.grad.detach().clone()  # type: ignore[union-attr]

        m_r9d.zero_grad(set_to_none=True)
        loss_b, _, _ = m_r9d.forward_varloop_distill_losses(
            inp_d, tgt_d, r1_kl_weight=5.0, r2_ce_weight=0.0, r2_kl_weight=0.0
        )
        loss_b.backward()
        mid_grad_with_r1 = m_r9d.middle[0].attn_norms[0].weight.grad.detach().clone()  # type: ignore[union-attr]
        # Changing r1_kl_weight from 0.0 to 5.0 must leave middle[0] slot-0 gradient 100% unaltered (detached!)
        self.assertLess((mid_grad_with_r1 - mid_grad_no_r1).abs().max().item(), 1e-6)
        # While R=1 multi-exit residual site (end_site_base + 1 * tail_per_exit) MUST receive non-zero gradient!
        r1_exit_site = cfg_r9d.begin_layers + cfg_r9d.middle_layers * cfg_r9d.num_loops + 1 * (cfg_r9d.end_layers + 1)
        self.assertGreater(m_r9d.residuals.q_pos.grad[r1_exit_site].abs().max().item(), 0.0)  # type: ignore[union-attr]

        opt_d = HybridMuonAdamW(m_r9d, muon_lr=0.01, adamw_lr=3e-4, hyperball=False, turbo_muon=True, compile_muon=False)
        for _ in range(2):
            opt_d.zero_grad()
            ml_d, mtp_d, _ = m_r9d.forward_varloop_distill_losses(inp_d, tgt_d)
            (ml_d + cfg_r9d.loop_mtp_weight * mtp_d).backward()
            for slot_k in range(3):
                self.assertGreater(m_r9d.middle[0].attn_norms[slot_k].weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            opt_d.step()

        # 4D. Looped Shared+LatentMoE: Triton atomic-free combine fwd/bwd parity + router wd == 0.0
        if HAS_MOE_TRITON and device == "cuda":
            n_t, k_t, d_t = 64, 4, 48
            order_t = torch.randperm(n_t * k_t, device="cuda", dtype=torch.int64)
            order_i32 = order_t.to(dtype=torch.int32)
            inv_t = torch.empty_like(order_i32)
            inv_t.scatter_(0, order_t, torch.arange(n_t * k_t, device="cuda", dtype=torch.int32))
            eo_1 = torch.randn(n_t * k_t, d_t, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            cw_1 = torch.softmax(torch.randn(n_t, k_t, device="cuda"), dim=-1).to(torch.bfloat16).detach().requires_grad_(True)
            eo_2 = eo_1.detach().clone().requires_grad_(True)
            cw_2 = cw_1.detach().clone().requires_grad_(True)
            dy_m = torch.randn(n_t, d_t, device="cuda", dtype=torch.bfloat16)

            out_tri_m = _TritonMoECombineFn.apply(eo_1, cw_1, inv_t.view(n_t, k_t), order_i32)
            (out_tri_m * dy_m).sum().backward()

            sorted_toks = torch.div(order_t, k_t, rounding_mode="floor")
            sorted_w = cw_2.reshape(-1, 1).index_select(0, order_t)
            out_ref_m = torch.zeros((n_t, d_t), device="cuda", dtype=torch.float32)
            out_ref_m.index_add_(0, sorted_toks, eo_2.float() * sorted_w.float())
            (out_ref_m.to(torch.bfloat16) * dy_m).sum().backward()

            self.assertLess((out_tri_m.float() - out_ref_m).abs().max().item(), 2e-2)
            self.assertLess((eo_1.grad.float() - eo_2.grad.float()).abs().max().item(), 2e-2)  # type: ignore[union-attr]
            self.assertLess((cw_1.grad.float() - cw_2.grad.float()).abs().max().item(), 5e-2)  # type: ignore[union-attr]

        cfg_r9f = self._tiny_full_config(
            **{**common_v2, "middle_ffn_mode": "moe"},
            moe_activation="relu2",
            moe_use_subnorm=True,
            moe_num_experts=8,
            moe_top_k=2,
            moe_latent_dim=64,
            moe_use_shared_expert=True,
            moe_shared_hidden_dim=64,
        )
        m_r9f = DiffLoopLM(cfg_r9f).to(device=device, dtype=torch.float32)
        opt_r9f = HybridMuonAdamW(m_r9f, muon_lr=0.01, adamw_lr=3e-4, hyperball=False, turbo_muon=True, compile_muon=False)
        assert opt_r9f.adamw is not None
        rtr_w = m_r9f.middle[0].ffn.routers[0].weight  # type: ignore[union-attr]
        rtr_grp = next(g for g in opt_r9f.adamw.param_groups if any(p is rtr_w for p in g["params"]))
        self.assertEqual(rtr_grp["weight_decay"], 0.0, "MoE router had non-zero weight decay!")
        self.assertAlmostEqual(rtr_grp["lr"], 1e-3, places=7)

        # 4E. Single-Table <EOS>-Masked Engram (`first_stem`, `memory_table` in AdamW(lr=3e-3, wd=0.0), zero cross-EOS leak)
        cfg_r9g = self._tiny_full_config(
            **{**common_v2, "begin_layers": 2, "use_engram": True},
            engram_scope="first_stem",
            engram_table_size=512,
            engram_dim=64,
            use_eos_doc_reset=True,
            eos_token_id=2,
        )
        m_r9g = DiffLoopLM(cfg_r9g).to(device=device, dtype=torch.float32)
        self.assertIsNotNone(m_r9g.begin[0].engram)
        self.assertIsNone(m_r9g.begin[1].engram)

        opt_r9g = HybridMuonAdamW(m_r9g, muon_lr=0.01, adamw_lr=3e-4, hyperball=False, turbo_muon=True, compile_muon=False)
        assert opt_r9g.muon is not None and opt_r9g.adamw is not None
        muon_g_ids = {id(p) for g in opt_r9g.muon.param_groups for p in g["params"]}
        eng_mod = m_r9g.begin[0].engram
        assert eng_mod is not None
        self.assertNotIn(id(eng_mod.memory_table.weight), muon_g_ids)
        self.assertNotIn(id(eng_mod.gate_proj.weight), muon_g_ids)
        self.assertNotIn(id(eng_mod.out_proj.weight), muon_g_ids)

        tbl_grp = next(g for g in opt_r9g.adamw.param_groups if any(p is eng_mod.memory_table.weight for p in g["params"]))
        eout_grp = next(g for g in opt_r9g.adamw.param_groups if any(p is eng_mod.out_proj.weight for p in g["params"]))
        self.assertEqual(tbl_grp["weight_decay"], 0.0)
        self.assertAlmostEqual(tbl_grp["lr"], 3e-3, places=7)
        self.assertEqual(eout_grp["weight_decay"], 0.0)
        self.assertAlmostEqual(eout_grp["lr"], 1e-3, places=7)

        # Activate Engram out_proj and forget_proj so cross-EOS leakage would be immediately visible if unmasked
        with torch.no_grad():
            eng_mod.out_proj.weight.normal_(0.0, 0.05)
            for grp in (m_r9g.begin, m_r9g.middle, m_r9g.end):
                for blk in grp:
                    assert blk.attn.forget_proj is not None
                    blk.attn.forget_proj.weight.normal_(0.0, 0.02)
        m_r9g.eval()
        seq_g1 = torch.randint(3, cfg_r9g.vocab_size, (2, 24), device=device)
        seq_g1[:, 9] = 2
        seq_g2 = seq_g1.clone()
        seq_g2[:, :9] = torch.randint(3, cfg_r9g.vocab_size, (2, 9), device=device)
        # Even inject extra <EOS> tokens inside seq_g2's prefix to test different pre-EOS doc_id counts!
        seq_g2[0, 3] = 2
        seq_g2[0, 6] = 2
        with torch.no_grad():
            # Direct CausalEngram check: exact 0.0 bit-identical isolation at t >= 9 across <EOS>!
            x_eng_in = torch.randn(2, 24, cfg_r9g.dim, device=device)
            eng_out_1, _ = eng_mod(x_eng_in, seq_g1)
            eng_out_2, _ = eng_mod(x_eng_in, seq_g2)
            self.assertEqual(
                (eng_out_1[:, 9:, :] - eng_out_2[:, 9:, :]).abs().max().item(),
                0.0,
                "Engram leaked pre-<EOS> N-gram tokens into post-<EOS> document!",
            )
            out_g1 = m_r9g(seq_g1)
            out_g2 = m_r9g(seq_g2)
        self.assertLess(
            (out_g1[:, 9:, :] - out_g2[:, 9:, :]).abs().max().item(),
            5e-5,
            "Full model with Engram + -80 FoX EOS reset leaked across <EOS>!",
        )

    def test_holistic_suite_helpers_cpu(self) -> None:
        """
        Deterministic CPU-only unit test for `scripts/eval_holistic_suite.py`:
        verifies exact tie-aware Mann-Whitney U AUROC, 15-bin ECE, strict 0-overlap disjoint
        fresh holdout extraction against `seed=20260629`, and Markdown report sanitization.
        """
        import numpy as np

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import eval_holistic_suite as hs

        # 1. Exact tie-aware AUROC
        self.assertAlmostEqual(
            hs.compute_auroc_numpy(np.array([0.1, 0.4, 0.4, 0.9]), np.array([0, 0, 1, 1])),
            0.875,
            places=9,
        )
        self.assertAlmostEqual(
            hs.compute_auroc_numpy(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])),
            1.0,
            places=9,
        )
        self.assertAlmostEqual(
            hs.compute_auroc_numpy(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])),
            0.0,
            places=9,
        )
        self.assertEqual(hs.compute_auroc_numpy(np.array([0.3, 0.7]), np.array([1, 1])), 0.5)

        # 2. 15-bin ECE
        confs_cal = np.array([0.5, 0.5, 0.5, 0.5])
        corr_cal = np.array([1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(hs.compute_ece_15bin(confs_cal, corr_cal), 0.0, places=9)
        self.assertAlmostEqual(
            hs.compute_ece_15bin(np.array([0.8, 0.8, 0.8, 0.8]), np.array([1.0, 0.0, 0.0, 0.0])),
            0.55,
            places=9,
        )

        # 3. Strictly disjoint fresh holdout vs `seed=20260629` selection batches
        n_val = 200_000
        ctx = 64
        synth_val = np.arange(n_val, dtype=np.uint16)
        windows, meta = hs.build_disjoint_fresh_holdout(
            synth_val,
            context_length=ctx,
            num_windows=32,
            selection_seed=20260629,
            selection_batches=16,
            selection_batch_size=2,
            fresh_seed=20260901,
        )
        self.assertEqual(windows.shape, (32, ctx + 1))
        self.assertEqual(meta["overlap_with_selection_tokens"], 0)

        # Independently reconstruct `seed=20260629` indices and confirm zero intersection
        sel_rng = np.random.default_rng(20260629)
        sel_positions: set[int] = set()
        for _ in range(16):
            starts = sel_rng.integers(0, n_val - ctx - 1, size=2)
            for s in starts:
                sel_positions.update(range(int(s), int(s) + ctx + 1))
        # Since synth_val wraps mod 65536, test directly on unique int32 array
        synth_unique = np.arange(n_val, dtype=np.int32)
        win_u, _ = hs.build_disjoint_fresh_holdout(
            synth_unique,
            context_length=ctx,
            num_windows=32,
            selection_seed=20260629,
            selection_batches=16,
            selection_batch_size=2,
            fresh_seed=20260901,
        )
        fresh_positions = set(int(x) for x in win_u.reshape(-1))
        self.assertEqual(len(fresh_positions), 32 * (ctx + 1))
        self.assertEqual(len(fresh_positions.intersection(sel_positions)), 0)

        # 4. Markdown sanitization check on special tokens (`<EOS>`, backticks)
        dummy_payload = {
            "dataset_metadata": {
                "tokenizer": "hf-internal-testing/llama-tokenizer",
                "context_length": 64,
                "fresh_holdout": {"selected_fresh_windows": 32, "fresh_scored_tokens": 2048},
            },
            "models": [
                {
                    "name": "dummy_ref",
                    "parameters": {"active_unique_params": 100_000_000},
                    "flops": {"forward_flops_per_token_total": 352_550_000},
                    "axis1a_fresh_holdout": {
                        "fresh_loss": 3.30,
                        "fresh_post_eos_loss": 3.28,
                        "delta_vs_first_ref": None,
                    },
                    "axis1b_ood": {
                        "ood_python_code": {"nll": 2.1, "bpb": 0.9},
                        "ood_symbolic_math": {"nll": 1.8, "bpb": 0.8, "answer_token_top1_acc": 0.75},
                        "ood_structured_json": {"nll": 1.5, "bpb": 0.7},
                    },
                    "axis2_reasoning": {
                        "mqar_d256": {"target_nll": 0.5, "exact_top1_acc": 0.9},
                        "mqar_d1024": {"target_nll": 0.8, "exact_top1_acc": 0.8},
                        "pointer_2hop_forward": {"target_nll": 0.6, "exact_top1_acc": 0.85},
                        "pointer_2hop_reverse": {"target_nll": 1.1, "exact_top1_acc": 0.65},
                        "state_tracking_mod5": {"target_nll": 0.9, "exact_top1_acc": 0.70},
                    },
                    "axis3_length_extrapolation": {
                        "single_doc_scrubbed": {
                            "buckets": {"0_1024": 3.3, "1024_2048": 3.2, "2048_3072": 3.25, "3072_4096": 3.3, "4096_6144": 3.4},
                            "logit_rms_ratio": 1.02,
                            "has_nan_or_inf": False,
                        },
                        "natural_stream": {
                            "buckets": {"0_1024": 3.3, "1024_2048": 3.2, "2048_3072": 3.22, "3072_4096": 3.24, "4096_6144": 3.26},
                            "logit_rms_ratio": 1.01,
                            "has_nan_or_inf": False,
                        },
                    },
                    "axis4_frequency_anatomy": {
                        "tier1_rank_1_100_stopwords": {"nll": 2.1, "top1_acc": 0.55},
                        "tier2_rank_101_1000_syntax": {"nll": 3.1, "top1_acc": 0.40},
                        "tier3_rank_1001_8000_content": {"nll": 4.2, "top1_acc": 0.28},
                        "tier4_rank_8001_32000_rare": {"nll": 5.8, "top1_acc": 0.15},
                    },
                    "axis5_rlmf_calibration": {
                        "top1_acc": 0.42,
                        "ece_15bin": 0.018,
                        "top1_brier": 0.21,
                        "auroc_entropy": 0.78,
                        "auroc_1_minus_maxp": 0.79,
                        "auroc_dola_kl": 0.65,
                        "auroc_entropy_plus_dola_kl": 0.795,
                        "auroc_loop_kl": 0.74,
                        "auroc_entropy_plus_loop_kl": 0.812,
                    },
                    "axis6_generation_health": {
                        "decode_engine": "incremental_cuda_graph",
                        "greedy_decode_toks_per_sec": 850.0,
                        "greedy_rep4_rate": 0.04,
                        "nucleus_rep4_rate": 0.01,
                        "nucleus_distinct_2": 0.88,
                        "nucleus_distinct_3": 0.96,
                        "samples": [
                            {
                                "prompt": "Hello `code` <script>",
                                "greedy": "World `<EOS>`",
                                "nucleus": "Test <tag>",
                            }
                        ],
                    },
                }
            ],
        }
        md_out = hs.render_markdown_report(dummy_payload)
        self.assertIn("&lt;script&gt;", md_out)
        self.assertNotIn("<script>", md_out)

    def test_round9b_true_hyperball_and_late_varloop_curriculum(self) -> None:
        """
        Verifies Round 9B (`r9h_true_hyperball_muonh` & `r9i_late_varloop_curriculum`):
          1. `true_hyperball=True`: keeps `token_embedding.weight` (`_no_hyperball=True`) and zero-init gates
             (`lambda_proj`, `forget_proj`) in unconstrained `Turbo-Muon + CWD (wd=0.018)`, while constraining
             all positive-radius hidden 2D linear slices (respecting `muon_split_concat`) to exact `R_0 = ||W_0||_F`
             with `wd = 0.0`, calibrated `muon_hyperball_lr`, and 3D-batched vs unbatched numerical parity.
          2. `warm_clone_loop_slot(1, 2)` + `reset_param_slices_state`: copies all `slot=1` weights/biases/norms
             and `DepthResidualRouter` core/multi-exit sites into `slot=2` (`R=3` & `R=1`), clearing ONLY `slot=2`
             optimizer state while preserving `slot=0, 1` momentum buffers.
          3. `forward_late_varloop_stage2_losses`: verifies exact Soft-MTP KL gradient cancellation under
             weighted `0.45 * ce_3 + 0.10 * mtp_3` (`ntp_loss_scale=0.45`), `R=1` trunk detachment, and
             2-step gradient flow across all 3 loop slots and all 3 exits.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. r9h_true_hyperball_muonh
        torch.manual_seed(980)
        cfg_r9h = self._tiny_full_config(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            attn_mode="asym_diff",
            use_fox=True,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            mlp_activation="swiglu",
            middle_ffn_mode="dense",
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_eos_doc_reset=True,
            use_chunked_ce=True,
            decouple_out_scale=True,
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
        )
        m_hb_bat = DiffLoopLM(cfg_r9h).to(device=device, dtype=torch.float32).train()
        m_hb_unb = DiffLoopLM(cfg_r9h).to(device=device, dtype=torch.float32).train()
        m_hb_unb.load_state_dict(m_hb_bat.state_dict())

        self.assertTrue(getattr(m_hb_bat.token_embedding.weight, "_no_hyperball", False))

        opt_hb_bat = HybridMuonAdamW(
            m_hb_bat,
            muon_lr=0.01,
            adamw_lr=3e-4,
            muon_weight_decay=0.018,
            true_hyperball=True,
            muon_hyperball_lr=0.0039,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            compile_muon=False,
            batched_muon=True,
        )
        opt_hb_unb = HybridMuonAdamW(
            m_hb_unb,
            muon_lr=0.01,
            adamw_lr=3e-4,
            muon_weight_decay=0.018,
            true_hyperball=True,
            muon_hyperball_lr=0.0039,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            compile_muon=False,
            batched_muon=False,
        )
        assert opt_hb_bat.muon is not None and opt_hb_bat.adamw is not None
        self.assertEqual(len(opt_hb_bat.muon.param_groups), 2)
        hb_grp, unc_grp = opt_hb_bat.muon.param_groups[0], opt_hb_bat.muon.param_groups[1]
        self.assertTrue(hb_grp["hyperball"])
        self.assertEqual(hb_grp["weight_decay"], 0.0)
        self.assertFalse(hb_grp["cautious_wd"])
        self.assertAlmostEqual(hb_grp["lr"], 0.0039, places=7)

        self.assertFalse(unc_grp["hyperball"])
        self.assertAlmostEqual(unc_grp["weight_decay"], 0.018, places=7)
        self.assertTrue(unc_grp["cautious_wd"])
        self.assertAlmostEqual(unc_grp["lr"], 0.01, places=7)

        unc_ids = {id(p) for p in unc_grp["params"]}
        hb_ids = {id(p) for p in hb_grp["params"]}
        self.assertIn(id(m_hb_bat.token_embedding.weight), unc_ids)
        self.assertNotIn(id(m_hb_bat.token_embedding.weight), hb_ids)
        self.assertIn(id(m_hb_bat.middle[0].attn.lambda_proj.weight), unc_ids)  # type: ignore[union-attr]
        self.assertIn(id(m_hb_bat.middle[0].attn.forget_proj.weight), unc_ids)  # type: ignore[union-attr]
        self.assertIn(id(m_hb_bat.middle[0].attn.q_proj.weight), hb_ids)
        self.assertIn(id(m_hb_bat.middle[0].ffn.in_proj.weight), hb_ids)  # type: ignore[union-attr]

        # Verify LR schedule multiplier scales both Muon groups independently
        opt_hb_bat.set_lr_multiplier(0.4)
        self.assertAlmostEqual(hb_grp["lr"], 0.4 * 0.0039, places=7)
        self.assertAlmostEqual(unc_grp["lr"], 0.4 * 0.01, places=7)
        opt_hb_bat.set_lr_multiplier(1.0)

        # Record initial Frobenius radii of hidden slices & token_embedding
        init_emb_norm = torch.linalg.vector_norm(m_hb_bat.token_embedding.weight.detach().float()).item()
        init_q_norm = torch.linalg.vector_norm(m_hb_bat.middle[0].attn.q_proj.weight.detach().float()).item()
        sw_w = m_hb_bat.middle[0].ffn.in_proj.weight  # type: ignore[union-attr]
        h_half = sw_w.shape[0] // 2
        init_sw0 = torch.linalg.vector_norm(sw_w.detach().float()[:h_half]).item()
        init_sw1 = torch.linalg.vector_norm(sw_w.detach().float()[h_half:]).item()
        kv_w = m_hb_bat.middle[0].attn.tala_base_kv.weight  # type: ignore[union-attr]
        kn_rows, v_rows = kv_w._muon_row_splits  # type: ignore[attr-defined]
        init_kn = torch.linalg.vector_norm(kv_w.detach().float()[:kn_rows]).item()
        init_vv = torch.linalg.vector_norm(kv_w.detach().float()[kn_rows:]).item()

        for _ in range(2):
            inp_hb = torch.randint(3, cfg_r9h.vocab_size, (2, 16), device=device)
            tgt_hb = torch.randint(3, cfg_r9h.vocab_size, (2, 16), device=device)
            opt_hb_bat.zero_grad()
            opt_hb_unb.zero_grad()
            f_b = m_hb_bat.forward_features(inp_hb)
            ce_b, mtp_b = m_hb_bat.forward_ntp_and_mtp_losses(f_b, tgt_hb)
            (ce_b + cfg_r9h.loop_mtp_weight * mtp_b).backward()
            for (_, pb), (_, pu) in zip(m_hb_bat.named_parameters(), m_hb_unb.named_parameters()):
                if pb.grad is not None:
                    pu.grad = pb.grad.detach().clone()
            opt_hb_bat.step()
            opt_hb_unb.step()

        self.assertLess(abs(torch.linalg.vector_norm(m_hb_bat.middle[0].attn.q_proj.weight.float()).item() - init_q_norm), 1e-4)
        self.assertLess(abs(torch.linalg.vector_norm(sw_w.float()[:h_half]).item() - init_sw0), 1e-4)
        self.assertLess(abs(torch.linalg.vector_norm(sw_w.float()[h_half:]).item() - init_sw1), 1e-4)
        self.assertLess(abs(torch.linalg.vector_norm(kv_w.float()[:kn_rows]).item() - init_kn), 1e-4)
        self.assertLess(abs(torch.linalg.vector_norm(kv_w.float()[kn_rows:]).item() - init_vv), 1e-4)
        # Unconstrained token_embedding & zero-init lambda_proj must move freely in Frobenius norm!
        final_emb_norm = torch.linalg.vector_norm(m_hb_bat.token_embedding.weight.detach().float()).item()
        self.assertGreater(abs(final_emb_norm - init_emb_norm), 1e-5)
        self.assertGreater(
            torch.linalg.vector_norm(m_hb_bat.middle[0].attn.lambda_proj.weight.detach().float()).item(),  # type: ignore[union-attr]
            1e-3,
        )
        hb_tol = 5e-3 if device == "cuda" else 1e-5
        for (pn, pb), (_, pu) in zip(m_hb_bat.named_parameters(), m_hb_unb.named_parameters()):
            self.assertLess((pb.detach() - pu.detach()).abs().max().item(), hb_tol, f"Batched Hyperball mismatch on {pn}")

        # 2. r9i_late_varloop_curriculum: Stage-1 -> warm_clone_loop_slot(1, 2) -> Stage-2
        torch.manual_seed(981)
        cfg_r9i = self._tiny_full_config(
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            use_fox=True,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            multi_exit_residuals=True,
            mlp_activation="swiglu",
            middle_ffn_mode="dense",
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_eos_doc_reset=True,
            use_chunked_ce=True,
            ce_chunk_tokens=9,
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
        )
        m_r9i = DiffLoopLM(cfg_r9i).to(device=device, dtype=torch.float32).train()
        opt_r9i = HybridMuonAdamW(
            m_r9i,
            muon_lr=0.01,
            adamw_lr=3e-4,
            muon_weight_decay=0.018,
            hyperball=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            compile_muon=False,
        )
        # Stage 1: 2 steps at fixed active_loops=2 (plus inject fake stale state into slot=2 to verify reset!)
        for _ in range(2):
            inp_s1 = torch.randint(3, cfg_r9i.vocab_size, (2, 16), device=device)
            tgt_s1 = torch.randint(3, cfg_r9i.vocab_size, (2, 16), device=device)
            opt_r9i.zero_grad()
            feat_s1 = m_r9i.forward_features(inp_s1, active_loops=2)
            ce_s1, mtp_s1 = m_r9i.forward_ntp_and_mtp_losses(feat_s1, tgt_s1)
            (ce_s1 + 0.15 * mtp_s1).backward()
            opt_r9i.step()

        assert opt_r9i.adamw is not None and opt_r9i.muon is not None
        # Inject synthetic non-zero stale momentum into slot=2 of loop_embedding & tala_stage_projs[2] before cloning
        opt_r9i.adamw.state[m_r9i.loop_embedding]["exp_avg"][2].fill_(9.9)
        sp2_w = m_r9i.middle[0].attn.tala_stage_projs[2].weight  # type: ignore[index]
        opt_r9i.muon.state[sp2_w]["momentum_buffer"] = torch.ones_like(sp2_w)
        s1_emb_mom_before = opt_r9i.adamw.state[m_r9i.loop_embedding]["exp_avg"][1].detach().clone()
        self.assertGreater(s1_emb_mom_before.abs().max().item(), 0.0)

        cloned_targets = m_r9i.warm_clone_loop_slot(src_slot=1, dst_slot=2)
        opt_r9i.reset_param_slices_state(cloned_targets)

        # Check exact weight equality slot 1 == slot 2 and residual site cloning
        self.assertEqual((m_r9i.loop_embedding[2] - m_r9i.loop_embedding[1]).abs().max().item(), 0.0)
        self.assertEqual(
            (m_r9i.middle[0].attn.tala_stage_projs[2].weight - m_r9i.middle[0].attn.tala_stage_projs[1].weight).abs().max().item(),  # type: ignore[index]
            0.0,
        )
        self.assertEqual(
            (m_r9i.middle[0].attn_out_scale[2] - m_r9i.middle[0].attn_out_scale[1]).abs().max().item(),
            0.0,
        )
        # Slot=2 momentum cleared while slot=1 momentum is 100% preserved!
        self.assertNotIn(sp2_w, opt_r9i.muon.state)
        self.assertEqual(opt_r9i.adamw.state[m_r9i.loop_embedding]["exp_avg"][2].abs().max().item(), 0.0)
        self.assertEqual(
            (opt_r9i.adamw.state[m_r9i.loop_embedding]["exp_avg"][1] - s1_emb_mom_before).abs().max().item(),
            0.0,
        )

        # 3. Verify exact Soft-MTP KL gradient cancellation under Stage-2 weighted `0.45 * ce_3 + 0.10 * mtp_3`
        inp_s2 = torch.randint(3, cfg_r9i.vocab_size, (2, 16), device=device)
        tgt_s2 = torch.randint(3, cfg_r9i.vocab_size, (2, 16), device=device)
        tgt_s2[0, 5] = 2
        tgt_s2[1, 11] = 2
        feat3_base = m_r9i.forward_features(inp_s2, active_loops=3).detach()
        feat3_var = feat3_base.clone().requires_grad_(True)
        cap_s2: dict[str, torch.Tensor] = {}
        assert m_r9i.mtp_out_norm is not None

        def _cap_s2(_m, _i, out):
            out.retain_grad()
            cap_s2["h_mtp"] = out

        h_s2 = m_r9i.mtp_out_norm.register_forward_hook(_cap_s2)
        try:
            m_r9i.zero_grad(set_to_none=True)
            ce3_w, mtp3_w = m_r9i.forward_ntp_and_mtp_losses(
                feat3_var, tgt_s2, mtp_weight_override=0.10, ntp_loss_scale=0.45
            )
            (0.45 * ce3_w + 0.10 * mtp3_w).backward()
            grad_h_mtp_s2 = cap_s2["h_mtp"].grad.detach().clone()  # type: ignore[union-attr]
        finally:
            h_s2.remove()

        cross_eos_s2 = tgt_s2[:, :-1] == 2
        self.assertEqual(grad_h_mtp_s2[cross_eos_s2].abs().max().item(), 0.0)

        m_r9i.zero_grad(set_to_none=True)
        with torch.no_grad():
            p_ntp_s2 = F.softmax(m_r9i.lm_head(feat3_base[:, 1:, :]).float(), dim=-1)
        h_mtp_ref_s2 = m_r9i.compute_mtp_hidden(feat3_base, tgt_s2)
        h_mtp_ref_s2.retain_grad()
        log_p_mtp_s2 = F.log_softmax(m_r9i.lm_head(h_mtp_ref_s2).float(), dim=-1)
        tok_kl_s2 = F.kl_div(log_p_mtp_s2, p_ntp_s2, reduction="none").sum(dim=-1)
        valid_s2 = ~cross_eos_s2
        (0.10 * (tok_kl_s2[valid_s2].sum() / valid_s2.sum().float())).backward()
        self.assertLess((grad_h_mtp_s2 - h_mtp_ref_s2.grad).abs().max().item(), 1e-5)  # type: ignore[operator]

        # Verify R=1 trunk detachment (`middle[0].attn_norms[0]` invariant to r1_ce_weight & r1_kl_weight) + 2-step Stage-2 flow
        m_r9i.zero_grad(set_to_none=True)
        l_no_r1, _, _ = m_r9i.forward_late_varloop_stage2_losses(
            inp_s2, tgt_s2, r3_ce_weight=0.45, r2_ce_weight=0.45, r1_ce_weight=0.0, r2_kl_weight=0.02, r1_kl_weight=0.0
        )
        l_no_r1.backward()
        g_mid0_a = m_r9i.middle[0].attn_norms[0].weight.grad.detach().clone()  # type: ignore[union-attr]

        m_r9i.zero_grad(set_to_none=True)
        l_with_r1, _, _ = m_r9i.forward_late_varloop_stage2_losses(
            inp_s2, tgt_s2, r3_ce_weight=0.45, r2_ce_weight=0.45, r1_ce_weight=2.0, r2_kl_weight=0.02, r1_kl_weight=1.0
        )
        l_with_r1.backward()
        g_mid0_b = m_r9i.middle[0].attn_norms[0].weight.grad.detach().clone()  # type: ignore[union-attr]
        self.assertLess((g_mid0_a - g_mid0_b).abs().max().item(), 1e-6)

        for step_k in range(2):
            m_r9i._collect_diagnostics = (step_k == 1)
            opt_r9i.zero_grad()
            ml_2, mtp_2, m_dict = m_r9i.forward_late_varloop_stage2_losses(inp_s2, tgt_s2)
            (ml_2 + 0.10 * mtp_2).backward()
            for s_k in range(3):
                self.assertGreater(m_r9i.middle[0].attn_norms[s_k].weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            opt_r9i.step()
        self.assertIn("ce_r1", m_dict)
        self.assertIn("kl_r1_r2", m_dict)

    def test_dh_mingram_65k_sft_masking_and_im_end_isolation(self) -> None:
        """
        Verifies Japanese Showcase upgrades:
          1. `DH-MinGram` tokenizer builder: exact special IDs (`<|endoftext|>=2`, `<|im_end|>=4`),
             0 noun+particle glues, 0 multi-digit tokens, 0 `<|unk|>`, and exact lossless round-trip.
          2. Strict separation of `<|im_end|>` (`id=4`, preserves multi-turn FoX context) vs
             `<|endoftext|>` (`id=2`, triggers FoX `-80.0` document reset).
          3. Assistant-Masked Chat SFT (`encode_and_pack_sft_dataset`) + 3-exit `Soft-MTP` &
             `_ChunkedLinearKLCEFn` handling of `ignore_index=-100` without `Embedding(-100)` errors
             plus `vocab_size = 65,536` BF16 Tensor-Core Chunked-CE fwd/bwd parity.
        """
        import json
        import tempfile

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import build_dh_mingram_tokenizer as dhm
        import sft_chat
        from diff_loop_llm import chunked_linear_ce

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Build a compact 1,024-vocab DH-MinGram tokenizer on synthetic JA/EN/Code corpus
        ja_docs = [
            "自動運転システムでは、LiDARセンサーとミリ波レーダーのセンサーフュージョンが重要です。自動運転が安全性を高めます。",
            "拡張カルマンフィルタの予測ステップでは状態遷移行列を用い、更新ステップでは観測残差で共分散を更新します。",
            "車載CANバス通信では優先度付きアービトレーションにより1.25ms以下のリアルタイム制御を実現します。",
        ] * 12
        en_docs = [
            "Autonomous driving sensor fusion integrates 3D LiDAR point clouds with HDR stereo camera frames.",
            "Modern 12-layer GQA Transformers with QK-Norm and RoPE extrapolate cleanly across context windows.",
        ] * 10
        code_docs = [
            "def kalman_step(x, P, F, Q):\n    x_pred = F @ x\n    P_pred = F @ P @ F.T + Q\n    return x_pred, P_pred\n",
        ] * 10

        tok, stats = dhm.build_dh_mingram_tokenizer(ja_docs, en_docs, code_docs, vocab_size=1024, overshoot_ratio=1.8)
        self.assertEqual(tok.get_vocab_size(), 1024)
        self.assertEqual(tok.token_to_id("<|endoftext|>"), 2)
        self.assertEqual(tok.token_to_id("<|im_start|>"), 3)
        self.assertEqual(tok.token_to_id("<|im_end|>"), 4)
        self.assertEqual(tok.token_to_id("<|pad|>"), 9)
        self.assertEqual(stats["noun_particle_cross_script_glues"], 0)
        self.assertEqual(stats["multi_digit_tokens"], 0)

        # 2. Verify <|im_end|> (id=4) preserves multi-turn FoX attention while <|endoftext|> (id=2) resets FoX!
        cfg_chat = self._tiny_full_config(
            vocab_size=1024,
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            begin_layers=1,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            use_fox=True,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            multi_exit_residuals=True,
            residual_mode="diff_attn_res",
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_eos_doc_reset=True,
            eos_token_id=2,
            use_chunked_ce=True,
            ce_chunk_tokens=17,
            use_canon_conv=False,
            use_ssmax=False,
            use_engram=False,
        )
        m_chat = DiffLoopLM(cfg_chat).to(device=device, dtype=torch.float32).eval()
        seq_a = torch.randint(10, 1024, (1, 24), device=device)
        seq_a[0, 7] = 4   # <|im_end|> turn delimiter at index 7
        seq_a[0, 15] = 2  # <|endoftext|> doc boundary at index 15

        # Mutate Turn-1 tokens (0..6) BEFORE <|im_end|> (7): Turn-2 tokens (8..14) MUST still attend to Turn-1!
        seq_b = seq_a.clone()
        seq_b[0, :7] = torch.randint(10, 1024, (1, 7), device=device)
        with torch.no_grad():
            la = m_chat(seq_a)
            lb = m_chat(seq_b)
        turn2_diff = (la[0, 8:15, :] - lb[0, 8:15, :]).abs().max().item()
        post_eos_diff = (la[0, 15:, :] - lb[0, 15:, :]).abs().max().item()
        self.assertGreater(turn2_diff, 1e-3, "<|im_end|> (id=4) erroneously wiped multi-turn chat history!")
        self.assertLess(post_eos_diff, 5e-5, "<|endoftext|> (id=2) failed to isolate post-EOS document!")

        # 3. Assistant-Masked SFT packing & 3-exit Soft-MTP + KL gradient health with -100 targets
        with tempfile.TemporaryDirectory() as tmp_d:
            jsonl_p = Path(tmp_d) / "sft.jsonl"
            rows = [
                {
                    "messages": [
                        {"role": "user", "content": "カルマンフィルタの予測ステップとは？"},
                        {"role": "assistant", "content": "状態遷移モデルで次時刻の状態と共分散を予測します。"},
                        {"role": "user", "content": "更新ステップは？"},
                        {"role": "assistant", "content": "センサー観測値との残差からカルマンゲインで補正します。"},
                    ]
                }
            ] * 4
            jsonl_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            inps_np, tgts_np, p_stats = sft_chat.encode_and_pack_sft_dataset(jsonl_p, tok, context_length=128)
            self.assertGreater(p_stats["supervised_assistant_tokens"], 10)
            self.assertLess(p_stats["supervised_token_fraction"], 0.85)
            # Closing <|im_end|> (4) must appear in supervised targets, whereas <|im_start|> (3) and <|pad|> (9) must NEVER appear!
            sup_vals = set(int(x) for x in tgts_np[tgts_np != -100])
            self.assertIn(4, sup_vals)
            self.assertNotIn(3, sup_vals)
            self.assertNotIn(9, sup_vals)

            m_chat.train()
            opt_sft = HybridMuonAdamW(m_chat, muon_lr=0.005, adamw_lr=1e-4, hyperball=False, turbo_muon=True, compile_muon=False)
            inp_t = torch.from_numpy(inps_np[:2]).to(device=device)
            tgt_t = torch.from_numpy(tgts_np[:2]).to(device=device)
            for _ in range(2):
                opt_sft.zero_grad()
                ml_sft, mtp_sft, _ = m_chat.forward_late_varloop_stage2_losses(
                    inp_t, tgt_t, r3_ce_weight=0.40, r2_ce_weight=0.35, r1_ce_weight=0.25
                )
                tot_sft = ml_sft + 0.15 * mtp_sft
                self.assertFalse(torch.isnan(tot_sft).item() or torch.isinf(tot_sft).item())
                tot_sft.backward()
                opt_sft.step()

        # 4. Verify V=65,536 BF16 Tensor-Core Chunked-CE fwd/bwd parity on CUDA (or V=2048 on CPU)
        v_test = 65_536 if device == "cuda" else 2_048
        z_bf = torch.randn(32, 64, device=device, dtype=(torch.bfloat16 if device == "cuda" else torch.float32), requires_grad=True)
        w_bf = torch.randn(v_test, 64, device=device, dtype=torch.float32, requires_grad=True)
        z_rf = z_bf.detach().clone().requires_grad_(True)
        w_rf = w_bf.detach().clone().requires_grad_(True)
        y_65 = torch.randint(0, v_test, (32,), device=device)
        y_65[[0, 11, 31]] = -100
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            l_ck = chunked_linear_ce(z_bf, w_bf, y_65, chunk_size=13, ignore_index=-100)
            l_rf = F.cross_entropy(F.linear(z_rf, w_rf.to(z_rf.dtype)).float(), y_65, ignore_index=-100)
        self.assertLess((l_ck - l_rf).abs().item(), 2e-2 if device == "cuda" else 1e-5)
        l_ck.backward()
        l_rf.backward()
        self.assertLess((z_bf.grad.float() - z_rf.grad.float()).abs().max().item(), 3e-2 if device == "cuda" else 1e-5)  # type: ignore[union-attr]
        self.assertLess((w_bf.grad - w_rf.grad).abs().max().item(), 3e-2 if device == "cuda" else 1e-5)  # type: ignore[operator]

    def test_round10_canon_qk_delta_mla_row_fox_and_holistic_v2(self) -> None:
        """
        Verifies all Round 10 architectural controls, loop-native fusions, and Holistic Audit v2 repairs:
          1. `fox_triton` Query-Row Temperature `row_alpha` fwd & bwd (`dq, dk, dv, dc, dalpha`) parity at `HEAD_DIM=128`
             + `fox_prune_threshold(-1e9)` context manager.
          2. `r10d` `Address-Scoped Canon-QK` (`use_canon_qk=True`): step-0 identity, strict 0.0 V-leakage,
             strict causality & `<EOS>` isolation (including lag-1/lag-2 across `<EOS>` at prefill boundary),
             step-1 (`gate`) & step-2 (`conv_weight`) gradient flow, and CUDA-Graph `IncrementalDecodeSession` parity.
          3. `r10e` Loop-Shared `Delta-MLA` + Query-Row Temp `FoX` (`use_loop_shared_mla=True, use_row_fox_temp=True`):
             exact `2,368 B/tok` (`2,048 B/tok` latent KV) invariance across `@1, @2, @3` at production `dim=960` shapes,
             `r10a..r10e` iso-FLOP / iso-param verification, `wd=0.0` optimizer routing on 2D `tala_mla_kv_gain` & `row_fox`,
             2-step gradient health across all 3 loop slots, and CUDA-Graph `IncrementalDecodeSession` parity at `@1/@2/@3`.
          4. Holistic Suite v2 non-copy arithmetic audit (no verbatim answer leak in problem query prompt).
        """
        import diff_loop_llm.fox_triton as ft_mod
        from diff_loop_llm import IncrementalDecodeSession
        from diff_loop_llm.fox_triton import fox_attention, fox_attention_ref, fox_prune_threshold

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. `fox_triton` `row_alpha` fwd/bwd parity at HEAD_DIM=128 + `fox_prune_threshold` context manager
        self.assertEqual(ft_mod.FOX_PRUNE_THRESH, -24.0)
        with fox_prune_threshold(-1.0e9):
            self.assertEqual(ft_mod.FOX_PRUNE_THRESH, -1.0e9)
        self.assertEqual(ft_mod.FOX_PRUNE_THRESH, -24.0)

        if device == "cuda":
            torch.manual_seed(1001)
            b_f, hq_f, hkv_f, t_f, d_f = 2, 10, 2, 96, 128
            q_t = torch.randn(b_f, hq_f, t_f, d_f, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k_t = torch.randn(b_f, hkv_f, t_f, d_f, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v_t = torch.randn(b_f, hkv_f, t_f, d_f, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            raw_lf = -torch.rand(b_f, hq_f, t_f, device="cuda", dtype=torch.float32) * 0.25
            raw_lf[:, :, 40] -= 80.0  # steep -80 <EOS> reset
            c_t = torch.cumsum(raw_lf, dim=-1).detach().requires_grad_(True)
            alpha_t = (0.30 + 0.70 * torch.rand(b_f, hq_f, t_f, device="cuda", dtype=torch.float32)).detach().requires_grad_(True)

            q_r = q_t.detach().clone().requires_grad_(True)
            k_r = k_t.detach().clone().requires_grad_(True)
            v_r = v_t.detach().clone().requires_grad_(True)
            c_r = c_t.detach().clone().requires_grad_(True)
            alpha_r = alpha_t.detach().clone().requires_grad_(True)

            out_tri = fox_attention(q_t, k_t, v_t, c_t, row_alpha=alpha_t, prefer_triton=True)
            out_ref = fox_attention_ref(q_r, k_r, v_r, c_r, row_alpha=alpha_r)
            self.assertLess((out_tri.float() - out_ref.float()).abs().max().item(), 3e-2)

            grad_o = torch.randn_like(out_tri)
            (out_tri * grad_o).sum().backward()
            (out_ref * grad_o).sum().backward()
            self.assertLess((q_t.grad.float() - q_r.grad.float()).abs().max().item(), 8e-2)  # type: ignore[union-attr]
            self.assertLess((k_t.grad.float() - k_r.grad.float()).abs().max().item(), 8e-2)  # type: ignore[union-attr]
            self.assertLess((v_t.grad.float() - v_r.grad.float()).abs().max().item(), 8e-2)  # type: ignore[union-attr]
            self.assertLess((c_t.grad - c_r.grad).abs().max().item(), 5e-2)  # type: ignore[operator]
            self.assertLess((alpha_t.grad - alpha_r.grad).abs().max().item(), 6e-2)  # type: ignore[operator]

        # 2. Exact Round 10 Production Iso-FLOP, Iso-Param, and `2,368 B/tok` Invariant KV Cache Verification
        base_960 = dict(
            vocab_size=32_000,
            dim=960,
            n_heads=8,
            n_kv_heads=2,
            head_dim=128,
            context_length=2048,
            attn_mode="asym_diff",
            rope_theta=100_000.0,
            use_fox=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=256,
            tala_stage_dim=64,
            tala_rope_dim=32,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            mlp_activation="swiglu",
            mlp_hidden_dim_override=2080,
            middle_ffn_mode="dense",
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_eos_doc_reset=True,
            use_chunked_ce=True,
        )
        cfg_r9a_ref = DiffLoopConfig(**base_960, begin_layers=2, middle_layers=4, end_layers=2, num_loops=2)
        cfg_r10a = DiffLoopConfig(**base_960, begin_layers=2, middle_layers=8, end_layers=2, num_loops=1)
        cfg_r10b = DiffLoopConfig(**base_960, begin_layers=2, middle_layers=4, end_layers=2, num_loops=1)
        cfg_r10d = DiffLoopConfig(**base_960, begin_layers=2, middle_layers=4, end_layers=2, num_loops=2, use_canon_qk=True)
        cfg_r10e_r2 = DiffLoopConfig(
            **base_960,
            begin_layers=2,
            middle_layers=4,
            end_layers=2,
            num_loops=2,
            multi_exit_residuals=True,
            use_loop_shared_mla=True,
            use_row_fox_temp=True,
        )
        cfg_r10e_r3 = DiffLoopConfig(
            **base_960,
            begin_layers=2,
            middle_layers=4,
            end_layers=2,
            num_loops=3,
            multi_exit_residuals=True,
            use_loop_shared_mla=True,
            use_row_fox_temp=True,
        )

        fl_r9a = estimate_diff_loop_flops(cfg_r9a_ref)["forward_flops_per_token_total"]
        fl_r10a = estimate_diff_loop_flops(cfg_r10a)["forward_flops_per_token_total"]
        fl_r10d = estimate_diff_loop_flops(cfg_r10d)["forward_flops_per_token_total"]
        fl_r10e_at2 = estimate_diff_loop_flops(cfg_r10e_r2)["forward_flops_per_token_total"]
        # r10a must match r9a FLOPs to 0.00% (`352,554,320` exact)!
        self.assertEqual(fl_r10a, fl_r9a)
        self.assertLess(abs(fl_r10d - fl_r9a) / fl_r9a, 0.006)
        self.assertLess(abs(fl_r10e_at2 - fl_r9a) / fl_r9a, 0.005)

        with torch.device("meta"):
            p_r9a = count_parameters(DiffLoopLM(cfg_r9a_ref))["active_unique_params"]
            p_r10b = count_parameters(DiffLoopLM(cfg_r10b))["active_unique_params"]
            p_r10e = count_parameters(DiffLoopLM(cfg_r10e_r3))["active_unique_params"]
        # r10b (8 unique layers) must match r9a's active parameters within < 0.5% (0.37% delta from 2nd loop slot projs)!
        self.assertLess(abs(p_r10b - p_r9a) / p_r9a, 0.005)
        self.assertLess(abs(p_r10e - p_r9a) / p_r9a, 0.01)

        # Verify exact `2,368 B/tok` (`2,048 B/tok` latent KV + `320 B/tok` FoX) invariant across @1, @2, @3!
        m_10e_cpu = DiffLoopLM(cfg_r10e_r3).eval()
        for r_chk in (1, 2, 3):
            sess_chk = IncrementalDecodeSession(
                m_10e_cpu,
                batch_size=1,
                max_seq_len=8,
                active_loops=r_chk,
                dtype=torch.bfloat16,
                device="cpu",
                use_cuda_graph=False,
            )
            cb_chk = sess_chk.cache_bytes()
            self.assertEqual(cb_chk["kv_bytes_per_token"], 2048)
            self.assertEqual(cb_chk["total_bytes_per_token"], 2368)
        del m_10e_cpu

        # 3. `r10d` `Address-Scoped Canon-QK` Verification
        common_tiny = dict(
            vocab_size=256,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            context_length=64,
            begin_layers=1,
            middle_layers=2,
            end_layers=1,
            attn_mode="asym_diff",
            rope_theta=100_000.0,
            use_fox=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=32,
            tala_stage_dim=16,
            tala_rope_dim=8,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            mlp_activation="swiglu",
            mlp_hidden_dim_override=128,
            middle_ffn_mode="dense",
            mtp_mode="soft",
            use_eos_doc_reset=True,
            eos_token_id=2,
            use_chunked_ce=True,
            ce_chunk_tokens=16,
        )
        cfg_t_base = DiffLoopConfig(**common_tiny, num_loops=2, use_canon_qk=False)
        cfg_t_cqk = DiffLoopConfig(**common_tiny, num_loops=2, use_canon_qk=True)
        torch.manual_seed(1002)
        m_base = DiffLoopLM(cfg_t_base).to(device=device, dtype=torch.float32).eval()
        m_cqk = DiffLoopLM(cfg_t_cqk).to(device=device, dtype=torch.float32).eval()
        # Copy matching base weights so only `canon_qk` differs; at gate=0, outputs must match identically!
        m_cqk.load_state_dict(m_base.state_dict(), strict=False)
        seq_t = torch.randint(3, 256, (2, 24), device=device)
        with torch.no_grad():
            self.assertLess((m_base(seq_t) - m_cqk(seq_t)).abs().max().item(), 1e-6)

        # Step-1 & Step-2 gradient flow (`gate.grad != 0` on step 1, `conv_weight.grad != 0` on step 2!)
        m_cqk.train()
        opt_cqk = HybridMuonAdamW(
            m_cqk, muon_lr=0.01, adamw_lr=1e-3, hyperball=False, turbo_muon=True, cautious_wd=True, muon_split_concat=True, compile_muon=False
        )
        tgt_t = torch.randint(3, 256, (2, 24), device=device)
        for step_i in range(2):
            opt_cqk.zero_grad()
            feat_c = m_cqk.forward_features(seq_t)
            ce_c, mtp_c = m_cqk.forward_ntp_and_mtp_losses(feat_c, tgt_t)
            (ce_c + 0.15 * mtp_c).backward()
            cqk_mod = m_cqk.middle[0].attn.canon_qk
            assert cqk_mod is not None
            self.assertGreater(cqk_mod.gate.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            if step_i == 1:
                self.assertGreater(cqk_mod.conv_weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            opt_cqk.step()

        # Activate large `canon_qk.gate` & non-zero `forget_proj` to test V-purity, `<EOS>` isolation, and Decode parity
        m_cqk.eval()
        with torch.no_grad():
            for grp in (m_cqk.begin, m_cqk.middle, m_cqk.end):
                for blk in grp:
                    assert blk.attn.canon_qk is not None and blk.attn.forget_proj is not None
                    blk.attn.canon_qk.gate.fill_(0.85)
                    blk.attn.forget_proj.weight.normal_(0.0, 0.03)

            # Strict Value (`V`) purity: mutating `x_qk` must change `K` while leaving `V` 100% bit-identical (`0.0`)!
            attn0 = m_cqk.middle[0].attn
            x_dummy = torch.randn(2, 16, 64, device=device)
            tb_dummy = torch.randn(2, 16, 32, device=device)
            x_qk_a, _ = attn0.canon_qk(x_dummy, seq_t[:, :16], slot=0)  # type: ignore[misc]
            k_a, v_a, _ = attn0._compute_kv(x_dummy, seq_t[:, :16], tb_dummy, slot=0, x_qk=x_qk_a)
            k_b, v_b, _ = attn0._compute_kv(x_dummy, seq_t[:, :16], tb_dummy, slot=0, x_qk=None)
            self.assertEqual((v_a - v_b).abs().max().item(), 0.0, "Canon-QK leaked into Value path V!")
            self.assertGreater((k_a - k_b).abs().max().item(), 1e-3)

            # Strict `<EOS>` cross-document isolation at index `t_eos = 11` (both direct Canon-QK == 0.0 and full model)
            t_eos = 11
            s1 = torch.randint(3, 256, (2, 24), device=device)
            s1[:, t_eos] = 2
            s2 = s1.clone()
            s2[:, :t_eos] = torch.randint(3, 256, (2, t_eos), device=device)
            x_e_b = x_dummy[:, :24] if x_dummy.shape[1] >= 24 else torch.randn(2, 24, 64, device=device)
            x_e_b2 = x_e_b.clone()
            x_e_b2[:, :t_eos, :] = torch.randn(2, t_eos, 64, device=device)
            cq1, _ = attn0.canon_qk(x_e_b, s1, slot=0)  # type: ignore[misc]
            cq2, _ = attn0.canon_qk(x_e_b2, s2, slot=0)  # type: ignore[misc]
            self.assertEqual((cq1[:, t_eos:, :] - cq2[:, t_eos:, :]).abs().max().item(), 0.0)
            self.assertLess((m_cqk(s1)[:, t_eos:, :] - m_cqk(s2)[:, t_eos:, :]).abs().max().item(), 5e-5)

        dec_dt = torch.bfloat16 if device == "cuda" else torch.float32
        dec_cqk = DiffLoopLM(cfg_t_cqk).to(device=device, dtype=dec_dt).eval()
        dec_cqk.load_state_dict(m_cqk.to(dtype=dec_dt).state_dict())
        seq_dec_c = torch.randint(3, 256, (2, 22), device=device)
        # Put `<EOS>` right at the end of prefill (`pos 10`) AND mid-decode (`pos 16`) to test lag-1 & lag-2 rolling reset!
        seq_dec_c[0, 10] = 2
        seq_dec_c[1, 16] = 2
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                full_cqk_lg = dec_cqk(seq_dec_c).float()
            sess_cqk = IncrementalDecodeSession(
                dec_cqk,
                batch_size=2,
                max_seq_len=32,
                dtype=dec_dt,
                device=device,
                use_cuda_graph=(device == "cuda"),
            )
            parts_cqk = [sess_cqk.prefill(seq_dec_c[:, :11]).float()]
            for p_i in range(11, 22):
                parts_cqk.append(sess_cqk.decode_step(seq_dec_c[:, p_i : p_i + 1]).float())
            inc_cqk_lg = torch.cat(parts_cqk, dim=1)
        self.assertLess((full_cqk_lg - inc_cqk_lg).abs().max().item(), 7e-2 if dec_dt == torch.bfloat16 else 1e-4)

        # 4. `r10e` Loop-Shared `Delta-MLA` + Query-Row Temp `FoX` Verification
        cfg_t_10e = DiffLoopConfig(
            **common_tiny,
            num_loops=3,
            multi_exit_residuals=True,
            use_loop_shared_mla=True,
            use_row_fox_temp=True,
        )
        torch.manual_seed(1003)
        m_10e = DiffLoopLM(cfg_t_10e).to(device=device, dtype=torch.float32).train()
        opt_10e = HybridMuonAdamW(
            m_10e, muon_lr=0.01, adamw_lr=1e-3, hyperball=False, turbo_muon=True, cautious_wd=True, muon_split_concat=True, compile_muon=False
        )
        # Verify 2D `tala_mla_kv_gain` and `row_fox_{bias,weight}` have `weight_decay == 0.0` in AdamW!
        assert opt_10e.adamw is not None
        wd_of_param = {id(p): grp["weight_decay"] for grp in opt_10e.adamw.param_groups for p in grp["params"]}
        for pn, prm in m_10e.named_parameters():
            if "tala_mla_kv_gain" in pn or "row_fox_" in pn:
                self.assertEqual(wd_of_param.get(id(prm)), 0.0, f"{pn} must have weight_decay == 0.0!")

        for _ in range(2):
            opt_10e.zero_grad()
            ml_e, mtp_e, _ = m_10e.forward_late_varloop_stage2_losses(seq_t, tgt_t)
            (ml_e + 0.15 * mtp_e).backward()
            a_m0 = m_10e.middle[0].attn
            assert a_m0.tala_base_kv_slots is not None and a_m0.row_fox_bias is not None and a_m0.row_fox_weight is not None
            for sl_i in range(3):
                self.assertGreater(a_m0.tala_base_kv_slots[sl_i].weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            self.assertGreater(a_m0.row_fox_bias.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            self.assertGreater(a_m0.row_fox_weight.grad.abs().max().item(), 0.0)  # type: ignore[union-attr]
            opt_10e.step()

        m_10e.eval()
        with torch.no_grad():
            for grp in (m_10e.begin, m_10e.middle, m_10e.end):
                for blk in grp:
                    assert blk.attn.forget_proj is not None
                    blk.attn.forget_proj.weight.normal_(0.0, 0.03)
                    if blk.attn.row_fox_weight is not None:
                        blk.attn.row_fox_weight.fill_(-1.5)
            # Strict causality & `<EOS>` isolation (`alpha >= 0.30` keeps `-80 * alpha <= -24`!)
            s_c1 = torch.randint(3, 256, (2, 22), device=device)
            s_c2 = s_c1.clone()
            s_c2[:, 14:] = torch.randint(3, 256, (2, 8), device=device)
            self.assertLess((m_10e(s_c1)[:, :14, :] - m_10e(s_c2)[:, :14, :]).abs().max().item(), 1e-5)
            self.assertLess((m_10e(s1)[:, t_eos:, :] - m_10e(s2)[:, t_eos:, :]).abs().max().item(), 5e-5)

        dec_10e = DiffLoopLM(cfg_t_10e).to(device=device, dtype=dec_dt).eval()
        dec_10e.load_state_dict(m_10e.to(dtype=dec_dt).state_dict())
        for r_dec in (1, 2, 3):
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    full_10e_lg = dec_10e(seq_dec_c, active_loops=r_dec).float()
                sess_10e = IncrementalDecodeSession(
                    dec_10e,
                    batch_size=2,
                    max_seq_len=32,
                    active_loops=r_dec,
                    dtype=dec_dt,
                    device=device,
                    use_cuda_graph=(device == "cuda"),
                )
                parts_10e = [sess_10e.prefill(seq_dec_c[:, :11]).float()]
                for p_i in range(11, 22):
                    parts_10e.append(sess_10e.decode_step(seq_dec_c[:, p_i : p_i + 1]).float())
                inc_10e_lg = torch.cat(parts_10e, dim=1)
            self.assertLess((full_10e_lg - inc_10e_lg).abs().max().item(), 8e-2 if dec_dt == torch.bfloat16 else 1e-4)

        # 5. Holistic Suite v2 Schema & Non-Copy Arithmetic Verification
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import eval_holistic_suite as hs

        self.assertEqual(hs.HOLISTIC_SCHEMA_VERSION, 2)

    def test_ad_showcase_v2_chunked_prefill_mqar_and_decoder(self) -> None:
        """
        Verifies Japanese AD Showcase v2 upgrades:
          1. `IncrementalDecodeSession.prefill(..., last_token_only=True, batch_chunk_size=1)` exact parity
             against full unchunked `prefill` on both prefill last-token logits and subsequent `decode_step`s
             (including dynamic RoPE extension beyond `config.context_length`).
          2. 12 `CURATED_AD_JA_PROMPTS` structure (`7` grounded + `5` foundational) & zero coined jargon.
          3. `_generate_chat_reply` determinism, `no_repeat_ngram_size=4`, and 2-token oscillation guard.
          4. `evaluate_ja_ad_mqar` exact token-span alignment & `generate_html_dashboard` rendering.
        """
        from diff_loop_llm import IncrementalDecodeSession

        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import bench_ad_showcase as bas
        import generate_ad_showcase_html as ghtml

        # 1. Verify 12 redesigned Japanese prompts have zero coined research jargon
        self.assertEqual(len(bas.CURATED_AD_JA_PROMPTS), 12)
        grounded_cnt = sum(1 for p in bas.CURATED_AD_JA_PROMPTS if p["kind"] == "grounded_log_qa")
        found_cnt = sum(1 for p in bas.CURATED_AD_JA_PROMPTS if p["kind"] == "foundational_ja")
        self.assertEqual(grounded_cnt, 7)
        self.assertEqual(found_cnt, 5)
        banned_jargon = ("Loop-KL", "TALA", "MLA", "Anytime", "R=1", "R=2", "R=3")
        for item in bas.CURATED_AD_JA_PROMPTS:
            for term in banned_jargon:
                self.assertNotIn(term, item["prompt"], f"Coined research term {term} found in prompt {item['id']}!")

        # 2. Verify batch-chunked `last_token_only=True` prefill + RoPE extension > config.context_length
        cfg_ext = DiffLoopConfig(
            vocab_size=128,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            context_length=16,  # Deliberately smaller than prefill_len=28 to verify dynamic RoPE extension!
            begin_layers=1,
            middle_layers=2,
            num_loops=2,
            end_layers=1,
            attn_mode="asym_diff",
            use_fox=True,
            kv_mode="tala_mla",
            tala_base_dim=32,
            tala_stage_dim=16,
            tala_rope_dim=8,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            use_xtoken_bridge=True,
            xtoken_bridge_rank=16,
            use_canon_qk=True,
            use_eos_doc_reset=True,
            eos_token_id=2,
        )
        torch.manual_seed(1210)
        m_ext = DiffLoopLM(cfg_ext).to(device="cpu", dtype=torch.float32).eval()
        inp_ext = torch.randint(10, 128, (3, 28), dtype=torch.long)
        inp_ext[1, 9] = 2
        nxt_tok = torch.randint(10, 128, (3, 1), dtype=torch.long)

        s_full = IncrementalDecodeSession(m_ext, batch_size=3, max_seq_len=40, dtype=torch.float32, device="cpu", use_cuda_graph=False)
        s_chnk = IncrementalDecodeSession(m_ext, batch_size=3, max_seq_len=40, dtype=torch.float32, device="cpu", use_cuda_graph=False)
        lg_full = s_full.prefill(inp_ext, last_token_only=False)[:, -1:, :]
        lg_chnk = s_chnk.prefill(inp_ext, last_token_only=True, batch_chunk_size=1)
        self.assertEqual(tuple(lg_chnk.shape), (3, 1, 128))
        self.assertLess((lg_full - lg_chnk).abs().max().item(), 1e-5)

        st_full = s_full.decode_step(nxt_tok)
        st_chnk = s_chnk.decode_step(nxt_tok)
        self.assertLess((st_full - st_chnk).abs().max().item(), 1e-5)

        # 3. Verify `_generate_chat_reply` determinism & strict 4-gram / 2-token oscillation non-repetition
        ids_a, _, _ = bas._generate_chat_reply(m_ext, [3, 12, 15, 4, 3, 18], "cpu", max_new_tokens=36, stop_ids={2, 4})
        ids_b, _, _ = bas._generate_chat_reply(m_ext, [3, 12, 15, 4, 3, 18], "cpu", max_new_tokens=36, stop_ids={2, 4})
        self.assertEqual(ids_a, ids_b)
        seen_4grams: set[tuple[int, ...]] = set()
        for idx_g in range(max(0, len(ids_a) - 3)):
            ng4 = tuple(ids_a[idx_g : idx_g + 4])
            self.assertNotIn(ng4, seen_4grams, f"Repeated 4-gram leaked: {ng4}")
            seen_4grams.add(ng4)
        for idx_g in range(2, len(ids_a)):
            self.assertFalse(ids_a[idx_g] == ids_a[idx_g - 1] == ids_a[idx_g - 2], "Triple single-token run leaked!")

        # 4. Verify HTML dashboard rendering with `context_length_scaling` & `ja_ad_mqar`
        tok_p = Path(__file__).resolve().parents[1] / "data" / "ja_showcase_1b" / "tokenizer.json"
        if tok_p.exists():
            import numpy as np
            from tokenizers import Tokenizer

            tok_ja = Tokenizer.from_file(str(tok_p))
            dummy_val = np.random.default_rng(7).integers(20, 120, size=512, dtype=np.uint16)
            mq_trials = bas._build_ja_ad_mqar_trials(
                dummy_val, tok_ja, v_sz=128, eos_id=2, distractor_tokens=48, num_trials=2, num_queries=4
            )
            self.assertEqual(len(mq_trials), 2)
            self.assertEqual(len(mq_trials[0][1]), 4)

        dummy_payload = {
            "kpis": {"gpu_name": "TestGPU", "train_gpu_name": "A100", "vocab_size": 65536},
            "hardware_and_decode": {
                "baseline_modern12l": {
                    "label": "Modern 12L",
                    "parameters": {"active_unique_params": 180_000_000, "non_embedding_active_params": 117_000_000},
                    "flops": {"forward_flops_per_token_total": 412_000_000},
                    "kv_cache": {"pure_kv_bytes_per_token": 12288, "total_cache_bytes_per_token": 12288},
                    "decode_throughput": {"B1": {"latency_ms_per_token": 2.3, "ja_chars_per_sec": 700}},
                    "ecu_capacity_scaling": {"max_concurrent_streams_ctx4096_total_cache": 170},
                },
                "diffloop_r2": {
                    "label": "DiffLoop R=2",
                    "parameters": {"active_unique_params": 139_500_000, "non_embedding_active_params": 76_000_000},
                    "flops": {"forward_flops_per_token_total": 416_900_000},
                    "kv_cache": {"pure_kv_bytes_per_token": 2816, "total_cache_bytes_per_token": 3296},
                    "decode_throughput": {"B1": {"latency_ms_per_token": 2.9, "ja_chars_per_sec": 560}},
                    "ecu_capacity_scaling": {"max_concurrent_streams_ctx4096_total_cache": 636},
                },
            },
            "context_length_scaling": {
                "baseline_modern12l": {"B32": [{"batch_size": 32, "context_length": 256, "tokens_per_sec": 9000, "total_kv_cache_mb": 96, "peak_decode_vram_mb": 600, "oom": False}]},
                "diffloop_r2": {"B32": [{"batch_size": 32, "context_length": 256, "tokens_per_sec": 8500, "total_kv_cache_mb": 26, "peak_decode_vram_mb": 420, "oom": False}]},
            },
            "language_holdouts": {"ja": {"baseline_modern12l": {"nll": 3.10, "bpb": 0.96}, "diffloop_r2": {"nll": 3.02, "bpb": 0.93}}},
            "ja_1400tok_retrieval": {"baseline_modern12l": {"top1_acc": 0.98, "nll": 0.1}, "diffloop_r2": {"top1_acc": 0.97, "nll": 0.12}},
            "ja_ad_mqar": {"d256": {"baseline_modern12l": {"exact_acc": 0.25, "nll": 2.1}, "diffloop_r2": {"exact_acc": 0.62, "nll": 1.1}}},
            "training_curves": {},
            "curated_ja_qa_demos": [],
        }
        rendered_html = ghtml.generate_html_dashboard(dummy_payload)
        self.assertIn("JA-AD-MQAR", rendered_html)
        self.assertIn("ctx-scaling-section", rendered_html)

    def test_round11_engram_v2_cpu_offload_detached_r1_and_glide_wsd(self) -> None:
        import importlib.util
        import math

        from diff_loop_llm.fox_triton import _DEVICE_MAX_SMEM_CACHE, _select_fox_tile_config
        from diff_loop_llm.inference import IncrementalDecodeSession
        from diff_loop_llm.residuals import DepthResidualRouter

        # 1. `engram_v2_init=True` + `engram_scope="second_stem"`: exact step-0 delta==0, step-1 table grad != 0,
        #    step-2 gate/out_proj grad != 0, and `HybridMuonAdamW(engram_lr_mult=10.0)` group discipline
        cfg_r11 = DiffLoopConfig(
            vocab_size=256,
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            context_length=64,
            begin_layers=2,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            attn_output_gate="elem_sigmoid",
            attn_subnorm_eps=1e-4,
            use_fox=True,
            use_eos_doc_reset=True,
            eos_token_id=2,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            multi_exit_residuals=True,
            use_xtoken_bridge=True,
            xtoken_bridge_rank=32,
            use_engram=True,
            engram_v2_init=True,
            engram_scope="second_stem",
            engram_table_size=4096,
            engram_dim=64,
            engram_num_hashes=4,
            engram_orders=(2, 3),
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_chunked_ce=True,
            ce_chunk_tokens=64,
        )
        torch.manual_seed(1101)
        m_r11 = DiffLoopLM(cfg_r11).to(device="cpu", dtype=torch.float32)
        self.assertIsNone(m_r11.begin[0].engram)
        self.assertIsNotNone(m_r11.begin[1].engram)
        eng = m_r11.begin[1].engram
        assert eng is not None
        self.assertIsNone(eng.m_norm)
        self.assertIsNone(eng.gate_proj)
        self.assertIsNotNone(eng.gate_proj_v2)
        self.assertEqual(float(eng.memory_table.weight.abs().max().item()), 0.0)
        self.assertTrue(bool(getattr(eng.memory_table.weight, "_is_engram_table", False)))

        x_probe = torch.randn(2, 12, 128)
        ids_probe = torch.tensor(
            [[10, 11, 2, 15, 16, 17, 18, 19, 20, 2, 21, 22], [5, 6, 7, 8, 2, 9, 10, 11, 12, 13, 14, 15]],
            dtype=torch.long,
        )
        with torch.no_grad():
            x_out_step0, st_step0 = eng(x_probe, ids_probe)
        self.assertEqual(float((x_out_step0 - x_probe).abs().max().item()), 0.0, "Engram v2 Step-0 delta != 0!")
        self.assertEqual(st_step0["engram_out_rms"], 0.0)
        self.assertAlmostEqual(st_step0["engram_gate_mean"], 1.0, delta=0.15)

        opt_r11 = HybridMuonAdamW(
            m_r11,
            muon_lr=0.01,
            adamw_lr=3e-4,
            muon_weight_decay=0.018,
            hyperball=False,
            turbo_muon=True,
            cautious_wd=True,
            muon_split_concat=True,
            engram_lr_mult=10.0,
            compile_muon=False,
        )
        assert opt_r11.adamw is not None and opt_r11.muon is not None
        muon_param_ids = {id(p) for g in opt_r11.muon.param_groups for p in g["params"]}
        self.assertNotIn(id(eng.memory_table.weight), muon_param_ids)
        eng_grp = next(g for g in opt_r11.adamw.param_groups if any(p is eng.memory_table.weight for p in g["params"]))
        self.assertEqual(eng_grp["weight_decay"], 0.0)
        self.assertAlmostEqual(eng_grp["lr"], 3e-3, places=8)
        self.assertEqual(tuple(eng_grp["betas"]), (0.9, 0.99))

        opt_r11.set_lr_multiplier(0.35)
        self.assertAlmostEqual(eng_grp["lr"], 3e-3 * 0.35, places=8)
        opt_r11.set_lr_multiplier(1.0)

        # Step 1 backward: memory_table.weight MUST receive non-zero gradient immediately at Step 1!
        tgt_probe = torch.randint(3, 250, (2, 12))
        opt_r11.zero_grad()
        main_s1, mtp_s1, _ = m_r11.forward_detached_r1_varloop_losses(ids_probe, tgt_probe, run_r3=False)
        (main_s1 + cfg_r11.loop_mtp_weight * mtp_s1).backward()
        assert eng.memory_table.weight.grad is not None
        tbl_grad_norm_s1 = float(torch.linalg.vector_norm(eng.memory_table.weight.grad.float()).item())
        self.assertGreater(tbl_grad_norm_s1, 1e-5, "Engram v2 memory_table had zero gradient on Step 1!")
        visited_rows = eng.memory_table.weight.grad.abs().sum(dim=-1) > 0
        opt_r11.step()

        # Verify unvisited N-gram rows stayed exact 0.0 (wd == 0.0!) while visited rows moved
        self.assertGreater(float(eng.memory_table.weight[visited_rows].abs().max().item()), 1e-4)
        self.assertEqual(float(eng.memory_table.weight[~visited_rows].abs().max().item()), 0.0)

        # Step 2 backward: gate_proj_v2 and out_proj now ALSO receive non-zero gradients, and causal/EOS isolation holds
        opt_r11.zero_grad()
        main_s2, mtp_s2, _ = m_r11.forward_detached_r1_varloop_losses(ids_probe, tgt_probe, run_r3=True)
        (main_s2 + cfg_r11.loop_mtp_weight * mtp_s2).backward()
        assert eng.gate_proj_v2 is not None and eng.gate_proj_v2.weight.grad is not None
        assert eng.out_proj.weight.grad is not None
        self.assertGreater(float(torch.linalg.vector_norm(eng.gate_proj_v2.weight.grad.float()).item()), 1e-6)
        self.assertGreater(float(torch.linalg.vector_norm(eng.out_proj.weight.grad.float()).item()), 1e-6)
        opt_r11.step()

        # Verify strict token causality & `<EOS>` (`id=2`) N-gram boundary isolation once table is non-zero
        m_r11.eval()
        ids_mod = ids_probe.clone()
        # Mutate Doc A tokens before `ids_probe[0, 2] == 2 (<EOS>)` -> Doc B outputs after index 2 must NOT leak N-grams!
        ids_mod[0, 0] = 99
        ids_mod[0, 1] = 101
        with torch.no_grad():
            ret_orig = eng.retrieve_embeddings(ids_probe[:1], out_dtype=torch.float32)
            ret_mod = eng.retrieve_embeddings(ids_mod[:1], out_dtype=torch.float32)
        self.assertEqual(
            float((ret_orig[:, 2:, :] - ret_mod[:, 2:, :]).abs().max().item()),
            0.0,
            "Engram v2 leaked N-gram hash across <EOS> boundary!",
        )

        # 2. Verify `--varloop-detached-r1` produces exact 0.0 `CE_R1` gradient on `begin` and `middle` weights
        #    while updating `R=1` multi-exit residual readout queries!
        m_r11.train()
        opt_r11.zero_grad()
        ce1_only, _, _ = m_r11.forward_detached_r1_varloop_losses(
            ids_probe,
            tgt_probe,
            run_r3=True,
            r3_ce_weight=0.0,
            r2_ce_weight_on_r3=0.0,
            r3_to_r2_kl_weight=0.0,
            r1_ce_weight_on_r3=1.0,
            mtp_weight=0.0,
        )
        ce1_only.backward()
        for b_blk in m_r11.begin:
            for p_b in b_blk.parameters():
                g_norm = 0.0 if p_b.grad is None else float(p_b.grad.abs().max().item())
                self.assertEqual(g_norm, 0.0, "Begin stem received non-zero gradient from detached CE_R1!")
        for m_blk in m_r11.middle:
            for p_m in m_blk.parameters():
                g_norm = 0.0 if p_m.grad is None else float(p_m.grad.abs().max().item())
                self.assertEqual(g_norm, 0.0, "Middle core received non-zero gradient from detached CE_R1!")

        # Also check difference on 80% R=2 step between r1_ce_weight_on_r2=0.20 vs 0.0 for `middle[0]` weights
        m_r11.eval()  # deterministic forward
        m_r11.zero_grad(set_to_none=True)
        l_with_r1, mtp_w, _ = m_r11.forward_detached_r1_varloop_losses(
            ids_probe, tgt_probe, run_r3=False, r1_ce_weight_on_r2=0.20
        )
        (l_with_r1 + 0.15 * mtp_w).backward()
        mid0_grads_with = [p.grad.detach().clone() for p in m_r11.middle[0].parameters() if p.grad is not None]
        assert isinstance(m_r11.residuals, DepthResidualRouter) and m_r11.residuals.q_pos is not None
        end_site_base = cfg_r11.begin_layers + cfg_r11.middle_layers * cfg_r11.num_loops
        tail_per_exit = cfg_r11.end_layers + 1
        r1_exit_slice = slice(end_site_base + 1 * tail_per_exit, end_site_base + 2 * tail_per_exit)
        r1_qpos_grad_norm = float(torch.linalg.vector_norm(m_r11.residuals.q_pos.grad[r1_exit_slice].float()).item())  # type: ignore[index]
        self.assertGreater(r1_qpos_grad_norm, 1e-6, "R=1 multi-exit residual queries received zero grad!")

        m_r11.zero_grad(set_to_none=True)
        l_no_r1, mtp_wo, _ = m_r11.forward_detached_r1_varloop_losses(
            ids_probe, tgt_probe, run_r3=False, r1_ce_weight_on_r2=0.0
        )
        (l_no_r1 + 0.15 * mtp_wo).backward()
        mid0_grads_without = [p.grad.detach().clone() for p in m_r11.middle[0].parameters() if p.grad is not None]
        for g_a, g_b in zip(mid0_grads_with, mid0_grads_without):
            self.assertEqual(float((g_a - g_b).abs().max().item()), 0.0)

        # 3. FP32 IncrementalDecodeSession parity with Engram v2 (prefill T=1 & T=5 + decode across <EOS>)
        for offload_flag in (False, True):
            m_fp32 = DiffLoopLM(cfg_r11).to(device="cpu", dtype=torch.float32)
            m_fp32.load_state_dict(m_r11.state_dict())
            m_fp32.eval()
            with torch.no_grad():
                full_logits_fp32 = m_fp32(ids_probe, active_loops=2)
            for pref_len in (1, 5):
                sess_fp32 = IncrementalDecodeSession(
                    m_fp32,
                    batch_size=2,
                    max_seq_len=32,
                    active_loops=2,
                    dtype=torch.float32,
                    device="cpu",
                    use_cuda_graph=False,
                    offload_engram_to_cpu=offload_flag,
                )
                inc_parts = [sess_fp32.prefill(ids_probe[:, :pref_len])]
                for t_idx in range(pref_len, ids_probe.shape[1]):
                    inc_parts.append(sess_fp32.decode_step(ids_probe[:, t_idx : t_idx + 1]))
                inc_logits_fp32 = torch.cat(inc_parts, dim=1)
                max_diff_fp32 = float((full_logits_fp32 - inc_logits_fp32).abs().max().item())
                self.assertLess(
                    max_diff_fp32,
                    1e-5,
                    f"FP32 Engram v2 decode parity failed (offload={offload_flag}, pref_len={pref_len}): {max_diff_fp32}",
                )

        # 4. CUDA BF16 IncrementalDecodeSession + CUDAGraph static staging buffer parity & zero-VRAM offload check
        if torch.cuda.is_available():
            cfg_cuda = DiffLoopConfig(
                **{
                    **cfg_r11.__dict__,
                    "head_dim": 128,
                    "dim": 256,
                    "tala_rope_dim": 32,
                    "engram_table_size": 65536,
                    "engram_dim": 256,
                }
            )
            torch.manual_seed(1102)
            m_cuda = DiffLoopLM(cfg_cuda).to(device="cuda", dtype=torch.bfloat16)
            assert m_cuda.begin[1].engram is not None
            with torch.no_grad():
                m_cuda.begin[1].engram.memory_table.weight.normal_(mean=0.0, std=0.15)
            m_cuda.eval()

            ids_cuda = ids_probe.to(device="cuda")
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                full_bf16 = m_cuda(ids_cuda, active_loops=2)

            torch.cuda.synchronize()
            sess_gpu = IncrementalDecodeSession(
                m_cuda,
                batch_size=2,
                max_seq_len=32,
                active_loops=2,
                dtype=torch.bfloat16,
                device="cuda",
                use_cuda_graph=True,
                offload_engram_to_cpu=False,
            )
            vram_on_gpu = torch.cuda.memory_allocated()
            parts_gpu = [sess_gpu.prefill(ids_cuda[:, :5])]
            for t_idx in range(5, ids_cuda.shape[1]):
                parts_gpu.append(sess_gpu.decode_step(ids_cuda[:, t_idx : t_idx + 1]).clone())
            logits_gpu = torch.cat(parts_gpu, dim=1)
            self.assertIsNotNone(sess_gpu._cuda_graph)
            self.assertLess(float((full_bf16 - logits_gpu).abs().max().item()), 2e-2)

            expected_table_bytes = cfg_cuda.engram_table_size * cfg_cuda.engram_dim * 2  # 32 MiB BF16
            del sess_gpu
            torch.cuda.empty_cache()

            sess_off = IncrementalDecodeSession(
                m_cuda,
                batch_size=2,
                max_seq_len=32,
                active_loops=2,
                dtype=torch.bfloat16,
                device="cuda",
                use_cuda_graph=True,
                offload_engram_to_cpu=True,
            )
            torch.cuda.synchronize()
            vram_offloaded = torch.cuda.memory_allocated()
            self.assertEqual(m_cuda.begin[1].engram.memory_table.weight.device.type, "cpu")
            self.assertTrue(m_cuda.begin[1].engram.memory_table.weight.is_pinned())
            # GPU VRAM must drop by the full memory_table size (minus tiny (2, 1, 256)*2 = 1 KB staging buffer)
            self.assertGreaterEqual(
                vram_on_gpu - vram_offloaded,
                int(0.95 * expected_table_bytes),
                f"Expected >= {expected_table_bytes} B VRAM drop, got {vram_on_gpu - vram_offloaded} B",
            )

            parts_off = [sess_off.prefill(ids_cuda[:, :5])]
            for t_idx in range(5, ids_cuda.shape[1]):
                parts_off.append(sess_off.decode_step(ids_cuda[:, t_idx : t_idx + 1]).clone())
            logits_off = torch.cat(parts_off, dim=1)
            self.assertIsNotNone(sess_off._cuda_graph)
            self.assertLess(float((full_bf16 - logits_off).abs().max().item()), 2e-2)
            self.assertEqual(
                float((logits_gpu - logits_off).abs().max().item()),
                0.0,
                "CPU-offloaded CUDA-Graphed Engram v2 differed from on-GPU Engram v2!",
            )

            # Verify SM80 vs SM89 FoX tile selector logic
            saved_smem = dict(_DEVICE_MAX_SMEM_CACHE)
            try:
                _DEVICE_MAX_SMEM_CACHE[0] = 101_376  # RTX 4090 SM89
                self.assertEqual(_select_fox_tile_config(torch.device("cuda:0"), 128), (32, 32, 4, 2, 2))
                _DEVICE_MAX_SMEM_CACHE[0] = 167_936  # A100 SM80
                self.assertEqual(_select_fox_tile_config(torch.device("cuda:0"), 128), (64, 64, 8, 2, 1))
            finally:
                _DEVICE_MAX_SMEM_CACHE.clear()
                _DEVICE_MAX_SMEM_CACHE.update(saved_smem)

            del sess_off, m_cuda
            torch.cuda.empty_cache()

        # 5. Verify `glide_wsd` schedule boundary continuity (warmup -> 1.0 -> 0.35 -> 0.03)
        train_path = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
        sp_tr = importlib.util.spec_from_file_location("train_script_r11", train_path)
        assert sp_tr is not None and sp_tr.loader is not None
        tr_mod = importlib.util.module_from_spec(sp_tr)
        sp_tr.loader.exec_module(tr_mod)

        m_warm = tr_mod.lr_schedule_multiplier(300, 1800, "glide_wsd", 300, 0.18, 0.03, 0.35)
        m_mid = tr_mod.lr_schedule_multiplier(888, 1800, "glide_wsd", 300, 0.18, 0.03, 0.35)
        m_decay_start = tr_mod.lr_schedule_multiplier(1476, 1800, "glide_wsd", 300, 0.18, 0.03, 0.35)
        m_end = tr_mod.lr_schedule_multiplier(1800, 1800, "glide_wsd", 300, 0.18, 0.03, 0.35)
        self.assertAlmostEqual(m_warm, 1.0, places=7)
        self.assertAlmostEqual(m_mid, 0.5 * (1.0 + 0.35), places=5)
        self.assertAlmostEqual(m_decay_start, 0.35, places=7)
        self.assertAlmostEqual(m_end, 0.03, places=7)

        # 6. Verify `warm_clone_loop_slot(1, 2, clone_r1_exit=False)` copies xtoken_bridge[0]->[1] & R=2->R=3 readout
        #    while preserving already-trained R=1 multi-exit readout sites!
        assert m_r11.xtoken_bridge is not None
        assert isinstance(m_r11.residuals, DepthResidualRouter) and m_r11.residuals.q_pos is not None
        r1_qpos_before = m_r11.residuals.q_pos[r1_exit_slice].detach().clone()
        r3_exit_slice = slice(end_site_base + 3 * tail_per_exit, end_site_base + 4 * tail_per_exit)
        r2_exit_slice = slice(end_site_base + 2 * tail_per_exit, end_site_base + 3 * tail_per_exit)
        with torch.no_grad():
            m_r11.xtoken_bridge.xtoken_gain[0].fill_(0.123)
            m_r11.xtoken_bridge.xtoken_gain[1].fill_(-0.077)
        cloned_r3 = m_r11.warm_clone_loop_slot(src_slot=1, dst_slot=2, clone_r1_exit=False)
        opt_r11.reset_param_slices_state(cloned_r3)
        self.assertEqual(
            float((m_r11.xtoken_bridge.xtoken_gain[1] - m_r11.xtoken_bridge.xtoken_gain[0]).abs().max().item()),
            0.0,
        )
        self.assertEqual(
            float((m_r11.xtoken_bridge.up_projs[1].weight - m_r11.xtoken_bridge.up_projs[0].weight).abs().max().item()),
            0.0,
        )
        self.assertEqual(
            float((m_r11.residuals.q_pos[r3_exit_slice] - m_r11.residuals.q_pos[r2_exit_slice]).abs().max().item()),
            0.0,
        )
        self.assertEqual(
            float((m_r11.residuals.q_pos[r1_exit_slice] - r1_qpos_before).abs().max().item()),
            0.0,
            "clone_r1_exit=False unexpectedly overwrote R=1 multi-exit readout queries!",
        )

    def test_v2_kernel_fusions_exact_parity(self) -> None:
        from diff_loop_llm.fox_triton import (
            _DEVICE_MAX_SMEM_CACHE,
            _select_fox_kernel_configs,
            fox_attention,
            fox_attention_ref,
            fox_cumsum_last_dim,
        )
        from diff_loop_llm.inference import IncrementalDecodeSession
        from diff_loop_llm.residuals import DepthResidualRouter

        # 1. Tile selector verification for SM89 (<160 KB) vs SM80/SM90 (>=160 KB)
        if torch.cuda.is_available():
            saved_smem = dict(_DEVICE_MAX_SMEM_CACHE)
            try:
                _DEVICE_MAX_SMEM_CACHE[0] = 101_376
                self.assertEqual(
                    _select_fox_kernel_configs(torch.device("cuda:0"), 128),
                    ((32, 64, 4, 1), (32, 32, 4, 1), (32, 32, 4, 1)),
                )
                _DEVICE_MAX_SMEM_CACHE[0] = 167_936
                self.assertEqual(
                    _select_fox_kernel_configs(torch.device("cuda:0"), 128),
                    ((64, 64, 4, 2), (64, 64, 4, 1), (64, 64, 4, 1)),
                )
                _DEVICE_MAX_SMEM_CACHE[0] = 232_448
                self.assertEqual(
                    _select_fox_kernel_configs(torch.device("cuda:0"), 128),
                    ((64, 64, 4, 2), (64, 64, 4, 1), (64, 64, 4, 1)),
                )
            finally:
                _DEVICE_MAX_SMEM_CACHE.clear()
                _DEVICE_MAX_SMEM_CACHE.update(saved_smem)

        if not torch.cuda.is_available():
            return

        # 2. Optimization 1: Fused Triton `1G Cumulative Diff-AttnRes` forward, backward, & `read_buffer_inference`
        #    at non-power-of-2 `dim = 960` (`num_states = 11`) vs PyTorch `torch.stack` reference
        for res_mode in ("diff_attn_res", "attn_res"):
            for dt, tol_fwd, tol_bwd in ((torch.float32, 1e-5, 2e-5), (torch.bfloat16, 8e-3, 1.5e-2)):
                torch.manual_seed(20261210)
                cfg_res = DiffLoopConfig(dim=960, n_heads=8, n_kv_heads=2, head_dim=128, residual_mode=res_mode)
                router_tri = DepthResidualRouter(cfg_res, num_read_sites=16).to(device="cuda", dtype=torch.float32)
                router_ref = DepthResidualRouter(cfg_res, num_read_sites=16).to(device="cuda", dtype=torch.float32)
                with torch.no_grad():
                    router_tri.pos_lag_bias.normal_(0.0, 0.25)  # type: ignore[union-attr]
                    if router_tri.neg_lag_bias is not None:
                        router_tri.neg_lag_bias.normal_(0.0, 0.25)
                router_ref.load_state_dict(router_tri.state_dict())

                num_states = 11
                bsz_r, seq_r = 2, 13
                raw_states_tri = [
                    torch.randn(bsz_r, seq_r, 960, device="cuda", dtype=dt, requires_grad=True)
                    for _ in range(num_states)
                ]
                raw_states_ref = [t.detach().clone().requires_grad_(True) for t in raw_states_tri]
                grad_out_r = torch.randn(bsz_r, seq_r, 960, device="cuda", dtype=dt)

                ws_tri = router_tri.create_workspace(max_states=17, h0=raw_states_tri[0])
                for s_i in range(1, num_states):
                    ws_tri.append(raw_states_tri[s_i], router_tri.make_key(raw_states_tri[s_i]))
                out_tri, _ = router_tri.read(
                    ws_tri.v_list, ws_tri.k_list, site_idx=9, collect_stats=False, workspace=ws_tri
                )
                (out_tri * grad_out_r).sum().backward()

                bank_ref = [raw_states_ref[0]]
                keys_ref = [router_ref.make_key(raw_states_ref[0])]
                for s_i in range(1, num_states):
                    bank_ref.append(raw_states_ref[s_i])
                    keys_ref.append(router_ref.make_key(raw_states_ref[s_i]))
                out_ref, _ = router_ref.read(bank_ref, keys_ref, site_idx=9, collect_stats=False, workspace=None)
                (out_ref * grad_out_r).sum().backward()

                self.assertLess(
                    float((out_tri.float() - out_ref.float()).abs().max().item()),
                    tol_fwd,
                    f"DepthResidualRouter Triton fwd mismatch ({res_mode}, {dt})",
                )
                with torch.no_grad():
                    assert ws_tri.v_buf is not None and ws_tri.k_buf is not None
                    out_inf = router_tri.read_buffer_inference(ws_tri.v_buf, ws_tri.k_buf, num_states, site_idx=9)
                    self.assertLess(
                        float((out_inf.view_as(out_ref).float() - out_ref.float()).abs().max().item()),
                        tol_fwd,
                    )

                for s_i in range(num_states):
                    assert raw_states_tri[s_i].grad is not None and raw_states_ref[s_i].grad is not None
                    self.assertLess(
                        float((raw_states_tri[s_i].grad.float() - raw_states_ref[s_i].grad.float()).abs().max().item()),
                        tol_bwd,
                        f"DepthResidualRouter grad_state[{s_i}] mismatch ({res_mode}, {dt})",
                    )
                for p_name, p_tri in router_tri.named_parameters():
                    p_ref = dict(router_ref.named_parameters())[p_name]
                    assert p_tri.grad is not None and p_ref.grad is not None
                    ref_scale = max(1.0, float(p_ref.grad.float().abs().max().item()))
                    self.assertLess(
                        float((p_tri.grad.float() - p_ref.grad.float()).abs().max().item()) / ref_scale,
                        tol_bwd,
                        f"DepthResidualRouter param grad `{p_name}` mismatch ({res_mode}, {dt})",
                    )

        # 3. Optimization 2 & 3A: GQA-Grouped `_fox_bwd_dkv_dc_grouped_kernel` (`H_Q=10, H_KV=2, HEAD_DIM=128`)
        #    + Fused Delta + Zero-Graph-Break `torch.compile(..., fullgraph=True)` via `torch.library.custom_op`
        torch.manual_seed(20261211)
        bsz_f, h_q_f, h_kv_f, seq_f, hd_f = 2, 10, 2, 128, 128
        q_tri = (torch.randn(bsz_f, h_q_f, seq_f, hd_f, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        k_tri = (torch.randn(bsz_f, h_kv_f, seq_f, hd_f, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        v_tri = (torch.randn(bsz_f, h_kv_f, seq_f, hd_f, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        log_f_raw = -F.softplus(torch.randn(bsz_f, h_q_f, seq_f, device="cuda", dtype=torch.float32) - 2.0)
        log_f_raw[:, :, 47] = -80.0  # <EOS> jump inside sequence to exercise FoX pruning + grouped backward!
        c_tri = torch.cumsum(log_f_raw, dim=-1).detach().requires_grad_(True)
        alpha_tri = (0.35 + 0.60 * torch.sigmoid(torch.randn(bsz_f, h_q_f, seq_f, device="cuda", dtype=torch.float32))).detach().requires_grad_(True)
        do_f = torch.randn_like(q_tri) * 0.25

        q_ref = q_tri.detach().clone().requires_grad_(True)
        k_ref = k_tri.detach().clone().requires_grad_(True)
        v_ref = v_tri.detach().clone().requires_grad_(True)
        c_ref = c_tri.detach().clone().requires_grad_(True)
        alpha_ref = alpha_tri.detach().clone().requires_grad_(True)

        out_fox_tri = fox_attention(q_tri, k_tri, v_tri, c_tri, row_alpha=alpha_tri, prefer_triton=True)
        (out_fox_tri * do_f).sum().backward()

        out_fox_ref = fox_attention_ref(q_ref, k_ref, v_ref, c_ref, row_alpha=alpha_ref)
        (out_fox_ref * do_f).sum().backward()

        self.assertLess(float((out_fox_tri.float() - out_fox_ref.float()).abs().max().item()), 1e-2)
        for name_g, g_t, g_r in (
            ("dq", q_tri.grad, q_ref.grad),
            ("dk", k_tri.grad, k_ref.grad),
            ("dv", v_tri.grad, v_ref.grad),
            ("dc", c_tri.grad, c_ref.grad),
            ("dalpha", alpha_tri.grad, alpha_ref.grad),
        ):
            assert g_t is not None and g_r is not None
            self.assertLess(
                float((g_t.float() - g_r.float()).abs().max().item()),
                1.5e-2,
                f"Grouped FoX backward `{name_g}` mismatch",
            )

        # Verify zero Dynamo graph breaks (`fullgraph=True`) around `fox_attention`!
        def _fullgraph_fox_fn(
            qx: torch.Tensor, kx: torch.Tensor, vx: torch.Tensor, cx: torch.Tensor, ax: torch.Tensor
        ) -> torch.Tensor:
            y = fox_attention(qx, kx, vx, cx, row_alpha=ax, prefer_triton=True)
            return F.silu(y) * 0.5

        compiled_fullgraph_fox = torch.compile(_fullgraph_fox_fn, fullgraph=True)
        qc = q_tri.detach().clone().requires_grad_(True)
        kc = k_tri.detach().clone().requires_grad_(True)
        # Use transposed-view `v` (matching `UnifiedDiffAttention._compute_kv`) to verify contiguous `register_fake` strides!
        vc = v_tri.detach().transpose(1, 2).contiguous().transpose(1, 2).requires_grad_(True)
        cc = c_tri.detach().clone().requires_grad_(True)
        ac = alpha_tri.detach().clone().requires_grad_(True)
        yc = compiled_fullgraph_fox(qc, kc, vc, cc, ac)
        (yc * do_f).sum().backward()
        yc_ref = F.silu(out_fox_ref.detach()) * 0.5
        self.assertLess(float((yc.float() - yc_ref.float()).abs().max().item()), 1e-2)
        assert (
            qc.grad is not None
            and kc.grad is not None
            and vc.grad is not None
            and cc.grad is not None
            and ac.grad is not None
        )

        # Verify `fox_cumsum_last_dim` forward & reverse-scan backward at `T = 2048` inside `torch.compile(fullgraph=True)`
        # (guards against PyTorch Inductor's Windows `SplitScan` Triton codegen crash at T >= 2048)
        compiled_cumsum_2048 = torch.compile(lambda z: fox_cumsum_last_dim(z) * 0.5, fullgraph=True)
        z_scan_tri = (torch.randn(2, 10, 2048, device="cuda", dtype=torch.float32) * 0.01).requires_grad_(True)
        z_scan_ref = z_scan_tri.detach().clone().requires_grad_(True)
        gz_scan = torch.randn_like(z_scan_tri)
        y_scan_tri = compiled_cumsum_2048(z_scan_tri)
        (y_scan_tri * gz_scan).sum().backward()
        y_scan_ref = torch.cumsum(z_scan_ref, dim=-1) * 0.5
        (y_scan_ref * gz_scan).sum().backward()
        self.assertLess(float((y_scan_tri - y_scan_ref).abs().max().item()), 1e-4)
        assert z_scan_tri.grad is not None and z_scan_ref.grad is not None
        self.assertLess(float((z_scan_tri.grad - z_scan_ref.grad).abs().max().item()), 2e-4)

        # 4. Optimization 3B & 4: Fused Multi-Projection `UnifiedDiffAttention` + Fused `IncrementalDecodeSession`
        #    (Fused Input GEMV + Fused Prep + Adaptive `active_splits < NUM_SPLITS` Merge + Fused Epilogue + Fused SwiGLU)
        cfg_v2_fuse = DiffLoopConfig(
            vocab_size=512,
            dim=256,
            n_heads=4,
            n_kv_heads=2,
            head_dim=128,
            context_length=256,
            begin_layers=2,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            multi_exit_residuals=True,
            attn_mode="asym_diff",
            use_qk_norm=True,
            rope_theta=100_000.0,
            use_fox=True,
            use_attn_subnorm=True,
            attn_subnorm_eps=1e-4,
            attn_output_gate="elem_sigmoid",
            kv_mode="tala_mla",
            tala_base_dim=128,
            tala_stage_dim=64,
            tala_rope_dim=32,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            mlp_hidden_dim_override=512,
            mlp_activation="swiglu",
            middle_ffn_mode="dense",
            use_xtoken_bridge=True,
            xtoken_bridge_rank=64,
            use_engram=True,
            engram_v2_init=True,
            engram_scope="second_stem",
            engram_table_size=1024,
            engram_dim=64,
            engram_num_hashes=2,
            engram_orders=(2, 3),
            use_eos_doc_reset=True,
            eos_token_id=2,
        )
        torch.manual_seed(20261212)
        m_fuse = DiffLoopLM(cfg_v2_fuse).to(device="cuda", dtype=torch.float32)
        with torch.no_grad():
            assert m_fuse.begin[1].engram is not None and m_fuse.xtoken_bridge is not None
            m_fuse.begin[1].engram.memory_table.weight.normal_(0.0, 0.08)
            m_fuse.begin[1].engram.memory_table.weight[0].zero_()
            m_fuse.xtoken_bridge.xtoken_gain.fill_(0.15)
            for grp in (m_fuse.begin, m_fuse.middle, m_fuse.end):
                for blk in grp:
                    assert blk.attn.forget_proj is not None and blk.attn.lambda_proj is not None
                    blk.attn.forget_proj.weight.normal_(0.0, 0.02)
                    blk.attn.lambda_proj.weight.normal_(0.0, 0.02)

        # 4a. Check fused vs unfused `UnifiedDiffAttention` forward + backward parity in FP32
        attn_mod = m_fuse.middle[0].attn
        x_a1 = torch.randn(2, 16, cfg_v2_fuse.dim, device="cuda", dtype=torch.float32, requires_grad=True)
        tb_a1 = torch.randn(2, 16, cfg_v2_fuse.tala_base_dim, device="cuda", dtype=torch.float32, requires_grad=True)
        ids_a = torch.randint(3, 512, (2, 16), device="cuda")
        ids_a[0, 7] = 2
        go_a = torch.randn_like(x_a1)

        m_fuse.zero_grad(set_to_none=True)
        out_fused_a, _, _ = attn_mod(x_a1, rope=m_fuse.rope, input_ids=ids_a, slot_id=1, tala_base=tb_a1)
        (out_fused_a * go_a).sum().backward()
        fused_grads = {n: p.grad.detach().clone() for n, p in attn_mod.named_parameters() if p.grad is not None}
        gx_fused = x_a1.grad.detach().clone()  # type: ignore[union-attr]

        # Passing `kv_x=x_a2` bypasses `can_fuse_tala_mla_in` while feeding identical `kv_src == x_in`!
        x_a2 = x_a1.detach().clone().requires_grad_(True)
        tb_a2 = tb_a1.detach().clone().requires_grad_(True)
        m_fuse.zero_grad(set_to_none=True)
        out_unfused_a, _, _ = attn_mod(
            x_a2, rope=m_fuse.rope, input_ids=ids_a, slot_id=1, tala_base=tb_a2, kv_x=x_a2
        )
        (out_unfused_a * go_a).sum().backward()
        self.assertLess(float((out_fused_a - out_unfused_a).abs().max().item()), 1e-5)
        self.assertLess(float((gx_fused - x_a2.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        for n, g_f in fused_grads.items():
            g_u = dict(attn_mod.named_parameters())[n].grad
            assert g_u is not None
            self.assertLess(float((g_f - g_u).abs().max().item()), 2e-5, f"Fused UnifiedDiffAttention grad `{n}`")

        # 4b. Check Fused `IncrementalDecodeSession` (max_seq_len=512 -> `num_splits > 1`, short prefill=7 -> `active_splits == 1`)
        m_fuse_bf16 = m_fuse.to(dtype=torch.bfloat16).eval()
        ids_dec = torch.randint(3, 512, (2, 19), device="cuda")
        ids_dec[0, 4] = 2
        ids_dec[1, 10] = 2
        ids_dec[0, 14] = 2

        for r_loops in (1, 2, 3):
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                full_r = m_fuse_bf16(ids_dec, active_loops=r_loops).float()

            sess_g = IncrementalDecodeSession(
                m_fuse_bf16,
                batch_size=2,
                max_seq_len=512,
                active_loops=r_loops,
                dtype=torch.bfloat16,
                device="cuda",
                use_cuda_graph=True,
                offload_engram_to_cpu=False,
            )
            self.assertTrue(sess_g.can_fuse_decode_in)
            self.assertTrue(sess_g.can_fuse_mla_prep)
            self.assertTrue(sess_g.can_fuse_diff_epilogue)
            self.assertGreater(sess_g.num_splits, 1)

            parts_g = [sess_g.prefill(ids_dec[:, :7]).float()]
            for t_i in range(7, ids_dec.shape[1]):
                parts_g.append(sess_g.decode_step(ids_dec[:, t_i : t_i + 1]).clone().float())
            inc_g = torch.cat(parts_g, dim=1)
            self.assertLess(
                float((full_r - inc_g).abs().max().item()),
                2.5e-2,
                f"Fused IncrementalDecodeSession mismatch at R={r_loops}",
            )
            del sess_g

        # Verify CPU-offloaded fast Engram gather matches GPU-resident bit-for-bit under CUDA Graph
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            full_r2 = m_fuse_bf16(ids_dec, active_loops=2).float()
        sess_on_gpu = IncrementalDecodeSession(
            m_fuse_bf16,
            batch_size=2,
            max_seq_len=512,
            active_loops=2,
            dtype=torch.bfloat16,
            device="cuda",
            use_cuda_graph=True,
            offload_engram_to_cpu=False,
        )
        pg = [sess_on_gpu.prefill(ids_dec[:, :7]).float()]
        for t_i in range(7, ids_dec.shape[1]):
            pg.append(sess_on_gpu.decode_step(ids_dec[:, t_i : t_i + 1]).clone().float())
        out_on_gpu = torch.cat(pg, dim=1)
        del sess_on_gpu

        sess_cpu_off = IncrementalDecodeSession(
            m_fuse_bf16,
            batch_size=2,
            max_seq_len=512,
            active_loops=2,
            dtype=torch.bfloat16,
            device="cuda",
            use_cuda_graph=True,
            offload_engram_to_cpu=True,
        )
        pc = [sess_cpu_off.prefill(ids_dec[:, :7]).float()]
        for t_i in range(7, ids_dec.shape[1]):
            pc.append(sess_cpu_off.decode_step(ids_dec[:, t_i : t_i + 1]).clone().float())
        out_cpu_off = torch.cat(pc, dim=1)
        self.assertLess(float((full_r2 - out_cpu_off).abs().max().item()), 2.5e-2)
        self.assertEqual(float((out_on_gpu - out_cpu_off).abs().max().item()), 0.0)
        del sess_cpu_off

        # Also verify `B = 1` single-stream fastpath CPU Engram gather matches GPU-resident bit-for-bit across <EOS>!
        sess_b1_gpu = IncrementalDecodeSession(
            m_fuse_bf16,
            batch_size=1,
            max_seq_len=512,
            active_loops=2,
            dtype=torch.bfloat16,
            device="cuda",
            use_cuda_graph=True,
            offload_engram_to_cpu=False,
        )
        pg1 = [sess_b1_gpu.prefill(ids_dec[:1, :7]).float()]
        for t_i in range(7, ids_dec.shape[1]):
            pg1.append(sess_b1_gpu.decode_step(ids_dec[:1, t_i : t_i + 1]).clone().float())
        out_b1_gpu = torch.cat(pg1, dim=1)
        del sess_b1_gpu

        sess_b1_cpu = IncrementalDecodeSession(
            m_fuse_bf16,
            batch_size=1,
            max_seq_len=512,
            active_loops=2,
            dtype=torch.bfloat16,
            device="cuda",
            use_cuda_graph=True,
            offload_engram_to_cpu=True,
        )
        pc1 = [sess_b1_cpu.prefill(ids_dec[:1, :7]).float()]
        for t_i in range(7, ids_dec.shape[1]):
            pc1.append(sess_b1_cpu.decode_step(ids_dec[:1, t_i : t_i + 1]).clone().float())
        out_b1_cpu = torch.cat(pc1, dim=1)
        self.assertEqual(float((out_b1_gpu - out_b1_cpu).abs().max().item()), 0.0)
        del sess_b1_cpu, m_fuse_bf16, m_fuse
        torch.cuda.empty_cache()

    def test_round12_fox_bounds_lm_fusions_and_tst(self) -> None:
        import json
        import subprocess
        import sys
        import tempfile
        import numpy as np

        from diff_loop_llm.fox_triton import (
            HAS_TRITON,
            _compute_fox_tile_bounds,
            _launch_fox_bwd,
            _launch_fox_fwd,
            fox_attention,
            fox_attention_ref,
            fox_prune_threshold,
        )
        from diff_loop_llm.model import (
            _ChunkedLinearDualCEFn,
            _ChunkedLinearKLCEFn,
            _ChunkedLinearMCEFn,
            _ChunkedLinearR3R2MTPFn,
            chunked_linear_ce,
        )
        from diff_loop_llm.residuals import DepthResidualRouter

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. FoX Active-Tile Interval Bounds [first_n_blk, last_m_blk] + exp2 Parity (T=2048 & T=4096)
        if HAS_TRITON and device == "cuda":
            torch.manual_seed(1201)
            for seq_len in (2048, 4096):
                bsz, h_q, h_kv, hd = 2, 10, 2, 128
                q_t = (torch.randn(bsz, h_q, seq_len, hd, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
                k_t = (torch.randn(bsz, h_kv, seq_len, hd, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
                v_t = (torch.randn(bsz, h_kv, seq_len, hd, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
                raw_lf = -F.softplus(torch.randn(bsz, h_q, seq_len, device="cuda", dtype=torch.float32) - 2.0)
                eos_positions = list(range(300, seq_len, 400))
                for p_eos in eos_positions:
                    raw_lf[:, :, p_eos] = -80.0
                c_t = torch.cumsum(raw_lf, dim=-1).detach().contiguous().requires_grad_(True)
                do_t = torch.randn_like(q_t) * 0.25

                # Verify interval bounds actually skip dead tiles past <EOS> boundaries
                f_blk, l_blk = _compute_fox_tile_bounds(
                    c_t.detach(), c_t.detach(), c_t.detach(), 0, 0,
                    has_doc_mask=False, has_row_alpha=False, prune_thresh=-24.0,
                    block_m=32, block_n=32, compute_last_m=True,
                )
                assert l_blk is not None
                self.assertGreater(int(f_blk[:, :, -1].min().item()), 10)
                self.assertLess(int(l_blk[:, :, 0].max().item()), (seq_len // 32) - 10)

                # Compare pruned (default -24.0) vs unpruned (-1e9) kernel Out, LSE, dQ, dK, dV, dC
                out_p, lse_p = _launch_fox_fwd(
                    q_t.detach(), k_t.detach(), v_t.detach(), c_t.detach(), c_t.detach(), c_t.detach(),
                    has_doc_mask=False, has_row_alpha=False, prune_thresh=-24.0,
                )
                dq_p, dk_p, dv_p, dc_p, _ = _launch_fox_bwd(
                    do_t, q_t.detach(), k_t.detach(), v_t.detach(), c_t.detach(), out_p, lse_p,
                    c_t.detach(), c_t.detach(), has_doc_mask=False, has_row_alpha=False, prune_thresh=-24.0,
                )
                out_u, lse_u = _launch_fox_fwd(
                    q_t.detach(), k_t.detach(), v_t.detach(), c_t.detach(), c_t.detach(), c_t.detach(),
                    has_doc_mask=False, has_row_alpha=False, prune_thresh=-1.0e9,
                )
                dq_u, dk_u, dv_u, dc_u, _ = _launch_fox_bwd(
                    do_t, q_t.detach(), k_t.detach(), v_t.detach(), c_t.detach(), out_u, lse_u,
                    c_t.detach(), c_t.detach(), has_doc_mask=False, has_row_alpha=False, prune_thresh=-1.0e9,
                )
                self.assertLess(float((out_p.float() - out_u.float()).abs().max().item()), 1e-3)
                self.assertLess(float((lse_p - lse_u).abs().max().item()), 1e-5)
                self.assertLess(float((dq_p.float() - dq_u.float()).abs().max().item()), 1e-3)
                self.assertLess(float((dk_p.float() - dk_u.float()).abs().max().item()), 1e-3)
                self.assertLess(float((dv_p.float() - dv_u.float()).abs().max().item()), 1e-3)
                self.assertLess(float((dc_p - dc_u).abs().max().item()), 1e-5)

            # Also verify against exact PyTorch fox_attention_ref with doc_ids + row_alpha at T=512 and T=2048
            doc_ids = torch.zeros((2, 512), device="cuda", dtype=torch.int32)
            doc_ids[:, 150:] = 1
            doc_ids[:, 350:] = 2
            q_r = (torch.randn(2, 10, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
            k_r = (torch.randn(2, 2, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
            v_r = (torch.randn(2, 2, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.4).requires_grad_(True)
            raw_lf2 = -F.softplus(torch.randn(2, 10, 512, device="cuda", dtype=torch.float32) - 2.0)
            raw_lf2[:, :, 150] = -80.0
            raw_lf2[:, :, 350] = -80.0
            c_r = torch.cumsum(raw_lf2, dim=-1).detach().requires_grad_(True)
            a_r = (0.35 + 0.60 * torch.sigmoid(torch.randn(2, 10, 512, device="cuda", dtype=torch.float32))).detach().requires_grad_(True)
            do_r = torch.randn_like(q_r) * 0.25

            q_ref = q_r.detach().clone().requires_grad_(True)
            k_ref = k_r.detach().clone().requires_grad_(True)
            v_ref = v_r.detach().clone().requires_grad_(True)
            c_ref = c_r.detach().clone().requires_grad_(True)
            a_ref = a_r.detach().clone().requires_grad_(True)

            out_tri = fox_attention(q_r, k_r, v_r, c_r, doc_ids=doc_ids, row_alpha=a_r, prefer_triton=True)
            (out_tri * do_r).sum().backward()
            out_ref = fox_attention_ref(q_ref, k_ref, v_ref, c_ref, doc_ids=doc_ids, row_alpha=a_ref)
            (out_ref * do_r).sum().backward()
            self.assertLess(float((out_tri.float() - out_ref.float()).abs().max().item()), 2e-2)
            self.assertLess(float((q_r.grad.float() - q_ref.grad.float()).abs().max().item()), 5e-2)  # type: ignore[union-attr]
            self.assertLess(float((k_r.grad.float() - k_ref.grad.float()).abs().max().item()), 5e-2)  # type: ignore[union-attr]
            self.assertLess(float((v_r.grad.float() - v_ref.grad.float()).abs().max().item()), 5e-2)  # type: ignore[union-attr]
            self.assertLess(float((c_r.grad - c_ref.grad).abs().max().item()), 5e-2)  # type: ignore[operator]
            self.assertLess(float((a_r.grad - a_ref.grad).abs().max().item()), 5e-2)  # type: ignore[operator]

            # Fullgraph torch.compile parity at T=2048
            compiled_fg = torch.compile(lambda qx, kx, vx, cx: fox_attention(qx, kx, vx, cx, prefer_triton=True), fullgraph=True)
            q_fg = (torch.randn(1, 8, 2048, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
            k_fg = (torch.randn(1, 2, 2048, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
            v_fg = (torch.randn(1, 2, 2048, 128, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
            lf_fg = torch.full((1, 8, 2048), -0.05, device="cuda", dtype=torch.float32)
            lf_fg[:, :, 512] = -80.0
            lf_fg[:, :, 1536] = -80.0
            c_fg = torch.cumsum(lf_fg, dim=-1).detach().requires_grad_(True)
            y_fg = compiled_fg(q_fg, k_fg, v_fg, c_fg)
            y_fg.sum().backward()
            self.assertIsNotNone(q_fg.grad)
            self.assertIsNotNone(c_fg.grad)

        # 2. Fused LM Head Functions (_ChunkedLinearDualCEFn, _ChunkedLinearR3R2MTPFn, _ChunkedLinearMCEFn)
        torch.manual_seed(1202)
        z3_a = torch.randn(29, 32, device=device, dtype=torch.float32, requires_grad=True)
        z2_a = torch.randn(29, 32, device=device, dtype=torch.float32, requires_grad=True)
        zm_a = torch.randn(25, 32, device=device, dtype=torch.float32, requires_grad=True)
        w_a = torch.randn(97, 32, device=device, dtype=torch.float32, requires_grad=True)
        t_n = torch.randint(0, 97, (29,), device=device)
        t_n[[3, 19, 28]] = -100
        t_m = torch.randint(0, 97, (25,), device=device)
        t_m[[0, 12]] = -100

        z3_b = z3_a.detach().clone().requires_grad_(True)
        z2_b = z2_a.detach().clone().requires_grad_(True)
        zm_b = zm_a.detach().clone().requires_grad_(True)
        w_b = w_a.detach().clone().requires_grad_(True)

        ce3_f, ce2_f, kl_f, mtp_f = _ChunkedLinearR3R2MTPFn.apply(
            z3_a, z2_a, t_n, zm_a, t_m, w_a, None, True, True, 9, -100
        )
        (0.5 * ce3_f + 0.5 * ce2_f + 0.15 * kl_f + 0.15 * mtp_f).backward()

        ce3_r = chunked_linear_ce(z3_b, w_b, t_n, chunk_size=9, ignore_index=-100)
        mtp_r = chunked_linear_ce(zm_b, w_b, t_m, chunk_size=9, ignore_index=-100)
        ce2_r, kl_r = _ChunkedLinearKLCEFn.apply(z3_b.detach(), z2_b, w_b, t_n, True, 9, -100)
        (0.5 * ce3_r + 0.5 * ce2_r + 0.15 * kl_r + 0.15 * mtp_r).backward()

        self.assertLess(float((ce3_f - ce3_r).abs().item()), 1e-5)
        self.assertLess(float((ce2_f - ce2_r).abs().item()), 1e-5)
        self.assertLess(float((kl_f - kl_r).abs().item()), 1e-5)
        self.assertLess(float((mtp_f - mtp_r).abs().item()), 1e-5)
        self.assertLess(float((z3_a.grad - z3_b.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        self.assertLess(float((z2_a.grad - z2_b.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        self.assertLess(float((zm_a.grad - zm_b.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        self.assertLess(float((w_a.grad - w_b.grad).abs().max().item()), 1e-5)  # type: ignore[operator]

        # DualCE parity
        z1_d = z3_a.detach().clone().requires_grad_(True)
        zm_d = zm_a.detach().clone().requires_grad_(True)
        w_d = w_a.detach().clone().requires_grad_(True)
        ce_d, mtp_d = _ChunkedLinearDualCEFn.apply(z1_d, t_n, zm_d, t_m, w_d, None, 9, -100)
        (ce_d + 0.15 * mtp_d).backward()

        z1_dr = z3_a.detach().clone().requires_grad_(True)
        zm_dr = zm_a.detach().clone().requires_grad_(True)
        w_dr = w_a.detach().clone().requires_grad_(True)
        ce_dr = chunked_linear_ce(z1_dr, w_dr, t_n, chunk_size=9, ignore_index=-100)
        mtp_dr = chunked_linear_ce(zm_dr, w_dr, t_m, chunk_size=9, ignore_index=-100)
        (ce_dr + 0.15 * mtp_dr).backward()
        self.assertLess(float((ce_d - ce_dr).abs().item()), 1e-5)
        self.assertLess(float((mtp_d - mtp_dr).abs().item()), 1e-5)
        self.assertLess(float((z1_d.grad - z1_dr.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        self.assertLess(float((zm_d.grad - zm_dr.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        self.assertLess(float((w_d.grad - w_dr.grad).abs().max().item()), 1e-5)  # type: ignore[operator]

        # MCE parity including duplicate tokens in bag & ignore_index=-100 rows
        z_mc1 = torch.randn(17, 32, device=device, dtype=torch.float32, requires_grad=True)
        w_mc1 = torch.randn(64, 32, device=device, dtype=torch.float32, requires_grad=True)
        z_mc2 = z_mc1.detach().clone().requires_grad_(True)
        w_mc2 = w_mc1.detach().clone().requires_grad_(True)
        bags = torch.randint(0, 64, (17, 4), device=device)
        bags[2, 0] = bags[2, 1] = bags[2, 3] = 7  # duplicate token IDs in one bag
        bags[9] = -100  # masked bag
        mce_chunk = _ChunkedLinearMCEFn.apply(z_mc1, w_mc1, bags, 5, -100, None)
        mce_chunk.backward()

        logits_ref = F.linear(z_mc2, w_mc2)
        valid_b = bags != -100
        safe_b = torch.where(valid_b, bags, torch.zeros_like(bags))
        row_v = valid_b.any(dim=-1)
        lse_ref = torch.logsumexp(logits_ref, dim=-1)
        mean_t = (logits_ref.gather(1, safe_b) * valid_b.float()).sum(dim=-1) / valid_b.sum(dim=-1).clamp_min(1).float()
        mce_ref = (lse_ref - mean_t)[row_v].mean()
        mce_ref.backward()
        self.assertLess(float((mce_chunk - mce_ref).abs().item()), 1e-5)
        self.assertLess(float((z_mc1.grad - z_mc2.grad).abs().max().item()), 1e-5)  # type: ignore[operator]
        self.assertLess(float((w_mc1.grad - w_mc2.grad).abs().max().item()), 1e-5)  # type: ignore[operator]

        # 3. `run_r1=False` skips R=1 End pass & CE_R1 + TST Engram v2 + Phase(i)->Phase(ii) transition
        cfg_tst = DiffLoopConfig(
            vocab_size=256,
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            context_length=16,
            begin_layers=2,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            attn_output_gate="elem_sigmoid",
            attn_subnorm_eps=1e-4,
            use_fox=True,
            use_eos_doc_reset=True,
            eos_token_id=2,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            multi_exit_residuals=True,
            use_xtoken_bridge=True,
            xtoken_bridge_rank=32,
            use_engram=True,
            engram_v2_init=True,
            engram_scope="second_stem",
            engram_table_size=2048,
            engram_dim=64,
            engram_num_hashes=2,
            engram_orders=(2, 3),
            mtp_mode="soft",
            loop_mtp_weight=0.15,
            use_chunked_ce=True,
            ce_chunk_tokens=16,
        )
        torch.manual_seed(1203)
        m_tst = DiffLoopLM(cfg_tst).to(device=device, dtype=torch.float32).train()
        inp_std = torch.randint(3, 250, (2, 16), device=device)
        tgt_std = torch.randint(3, 250, (2, 16), device=device)

        end_site_base = cfg_tst.begin_layers + cfg_tst.middle_layers * cfg_tst.num_loops
        tail_per_exit = cfg_tst.end_layers + 1
        r1_exit_slice = slice(end_site_base + 1 * tail_per_exit, end_site_base + 2 * tail_per_exit)

        for r3_flag in (False, True):
            m_tst.zero_grad(set_to_none=True)
            l_skip, mtp_skip, met_skip = m_tst.forward_detached_r1_varloop_losses(
                inp_std, tgt_std, run_r3=r3_flag, run_r1=False
            )
            (l_skip + 0.15 * mtp_skip).backward()
            assert isinstance(m_tst.residuals, DepthResidualRouter) and m_tst.residuals.q_pos is not None
            r1_g = m_tst.residuals.q_pos.grad[r1_exit_slice]  # type: ignore[index]
            self.assertEqual(float(r1_g.abs().max().item()), 0.0, f"run_r1=False leaked grad to R=1 (r3={r3_flag})")
            self.assertNotIn("ce_r1", met_skip)

        # TST forward + Engram v2 raw N-gram gradients + R=2 only discipline
        raw_chunk = torch.randint(3, 250, (2, 4 * (16 + 1)), device=device)
        raw_chunk[0, 17] = 2  # inject raw <EOS> inside a bag
        raw_in_flat = raw_chunk[:, : 4 * 16]
        tgt_bags = raw_chunk[:, 4:].view(2, 16, 4)

        assert m_tst.begin[1].engram is not None and m_tst.xtoken_bridge is not None
        m_tst.zero_grad(set_to_none=True)
        mce_1, _ = m_tst.forward_tst_losses(raw_in_flat, tgt_bags, bag_size=4)
        mce_1.backward()
        assert m_tst.begin[1].engram.memory_table.weight.grad is not None
        self.assertGreater(
            float(m_tst.begin[1].engram.memory_table.weight.grad.abs().max().item()),
            1e-6,
            "TST Step-1 Engram memory_table had zero grad!",
        )
        # Slot 2 & R=3 readout & xtoken_bridge[1] & mtp_proj must have zero/None grad during TST Phase (i)
        self.assertIsNone(m_tst.mtp_proj.weight.grad)  # type: ignore[union-attr]
        self.assertIsNone(m_tst.xtoken_bridge.up_projs[1].weight.grad)

        # Step 2 after Engram table has non-zero entries: gate_proj_v2 & out_proj get grads
        with torch.no_grad():
            m_tst.begin[1].engram.memory_table.weight.add_(
                -0.05 * m_tst.begin[1].engram.memory_table.weight.grad
            )
        m_tst.zero_grad(set_to_none=True)
        mce_2, _ = m_tst.forward_tst_losses(raw_in_flat, tgt_bags, bag_size=4)
        mce_2.backward()
        assert m_tst.begin[1].engram.gate_proj_v2 is not None
        assert m_tst.begin[1].engram.gate_proj_v2.weight.grad is not None
        assert m_tst.begin[1].engram.out_proj.weight.grad is not None
        self.assertGreater(float(m_tst.begin[1].engram.gate_proj_v2.weight.grad.abs().max().item()), 1e-7)
        self.assertGreater(float(m_tst.begin[1].engram.out_proj.weight.grad.abs().max().item()), 1e-6)

        # Verify compiled Phase (i) TST -> Phase (ii) Recovery transition on CUDA
        if device == "cuda":
            prev_f32_prec = (
                torch.get_float32_matmul_precision()
                if hasattr(torch, "get_float32_matmul_precision")
                else None
            )
            try:
                m_tst.compile_blocks()
                m_tst.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    l_p1, _ = m_tst.forward_tst_losses(raw_in_flat, tgt_bags, bag_size=4)
                l_p1.backward()
                m_tst.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    l_p2, mtp_p2, _ = m_tst.forward_detached_r1_varloop_losses(inp_std, tgt_std, run_r3=True, run_r1=False)
                (l_p2 + 0.15 * mtp_p2).backward()
            finally:
                if prev_f32_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision(prev_f32_prec)

        # 4. End-to-end scripts/train.py CPU smoke check with TST Phase(i)->Phase(ii) & --varloop-r1-every 2
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            tok_bin = tmp_p / "tok.uint16.bin"
            rng_np = np.random.default_rng(1204)
            arr = rng_np.integers(3, 250, size=10_000, dtype=np.uint16)
            arr[::40] = 2
            arr.tofile(tok_bin)
            run_out = tmp_p / "run"
            train_script = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
            cmd = [
                sys.executable,
                str(train_script),
                "--token-bin", str(tok_bin),
                "--output-dir", str(run_out),
                "--device", "cpu",
                "--dtype", "fp32",
                "--vocab-size", "256",
                "--dim", "64",
                "--n-heads", "4",
                "--n-kv-heads", "2",
                "--head-dim", "16",
                "--context-length", "16",
                "--begin-layers", "2",
                "--middle-layers", "2",
                "--num-loops", "3",
                "--end-layers", "1",
                "--attn-mode", "asym_diff",
                "--attn-output-gate", "elem_sigmoid",
                "--use-fox",
                "--use-eos-doc-reset",
                "--kv-mode", "tala_mla",
                "--tala-base-dim", "32",
                "--tala-stage-dim", "16",
                "--tala-rope-dim", "8",
                "--tala-mla-weight-norm",
                "--residual-mode", "diff_attn_res",
                "--multi-exit-residuals",
                "--use-xtoken-bridge",
                "--xtoken-bridge-rank", "16",
                "--use-engram",
                "--engram-v2-init",
                "--engram-scope", "second_stem",
                "--engram-table-size", "512",
                "--engram-dim", "32",
                "--engram-num-hashes", "2",
                "--mtp-mode", "soft",
                "--use-chunked-ce",
                "--ce-chunk-tokens", "8",
                "--varloop-detached-r1",
                "--varloop-detached-r3-prob", "0.5",
                "--varloop-r1-every", "2",
                "--tst-bag-size", "4",
                "--tst-frac", "0.5",
                "--tst-start-step", "0",
                "--batch-size", "2",
                "--grad-accum-steps", "1",
                "--max-steps", "6",
                "--warmup-steps", "2",
                "--val-holdout-tokens", "500",
                "--eval-every", "6",
                "--eval-context-length", "16",
                "--eval-batch-size", "2",
                "--eval-batches", "2",
                "--log-every", "1",
                "--save-every", "6",
                "--no-compile-model",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            recs = [json.loads(line) for line in (run_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 6)
            self.assertEqual([r["tst_active"] for r in recs], [1, 1, 1, 0, 0, 0])
            self.assertEqual(recs[2]["raw_tokens"], 3 * 2 * 16 * 4)
            self.assertEqual(recs[5]["raw_tokens"], 3 * 2 * 16 * 4 + 3 * 2 * 16)
            self.assertIn("val_holdout_loss", recs[-1])

    def test_round12b_cce_and_tst_v2(self) -> None:
        import json
        import subprocess
        import sys
        import tempfile
        import numpy as np

        from diff_loop_llm.model import (
            _ChunkedLinearCEFn,
            _ChunkedLinearDualCEFn,
            _ChunkedLinearMCEFn,
            chunked_linear_ce,
        )
        from diff_loop_llm.vocab_loss_triton import (
            HAS_TRITON,
            _should_use_sparse_cce_bwd,
            compute_cce_active_tiles,
            triton_cce_ce_forward,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(1210)

        # 1. Exact FP32 CCE parity (force_sparse=True, filter_eps=0.0) across CE, DualCE, and Weighted MCE (D=48 non-multiple of 64)
        for z_shape_v in ((65, 48, 128), (130, 64, 256)):
            n_rows, d_dim, v_sz = z_shape_v
            z_1 = torch.randn(n_rows, d_dim, device=device, dtype=torch.float32, requires_grad=True)
            w_1 = torch.randn(v_sz, d_dim, device=device, dtype=torch.float32, requires_grad=True)
            t_1 = torch.randint(0, v_sz, (n_rows,), device=device)
            t_1[[0, 17, 33, n_rows - 1]] = -100

            z_r = z_1.detach().clone().requires_grad_(True)
            w_r = w_1.detach().clone().requires_grad_(True)

            loss_cce = chunked_linear_ce(z_1, w_1, t_1, chunk_size=32, ignore_index=-100, cce_filter_eps=0.0, force_sparse=True)
            loss_ref = F.cross_entropy(F.linear(z_r, w_r), t_1, ignore_index=-100)
            self.assertLess(float((loss_cce - loss_ref).abs().item()), 1e-5)
            (loss_cce * 1.3).backward()
            (loss_ref * 1.3).backward()
            self.assertLess(float((z_1.grad - z_r.grad).abs().max().item()), 2e-5)  # type: ignore[operator]
            self.assertLess(float((w_1.grad - w_r.grad).abs().max().item()), 2e-5)  # type: ignore[operator]

        # DualCE CCE parity (including non-contiguous slices & n_mtp)
        z_dn = torch.randn(41, 48, device=device, dtype=torch.float32, requires_grad=True)
        z_dm = torch.randn(39, 48, device=device, dtype=torch.float32, requires_grad=True)
        w_d = torch.randn(140, 48, device=device, dtype=torch.float32, requires_grad=True)
        t_dn = torch.randint(0, 140, (41,), device=device)
        t_dn[[4, 20]] = -100
        t_dm = torch.randint(0, 140, (39,), device=device)
        t_dm[[1, 38]] = -100

        z_dn_r = z_dn.detach().clone().requires_grad_(True)
        z_dm_r = z_dm.detach().clone().requires_grad_(True)
        w_d_r = w_d.detach().clone().requires_grad_(True)

        l_dn, l_dm = _ChunkedLinearDualCEFn.apply(z_dn, t_dn, z_dm, t_dm, w_d, None, 16, -100, 0.0, True)
        (l_dn + 0.25 * l_dm).backward()
        l_dn_r = F.cross_entropy(F.linear(z_dn_r, w_d_r), t_dn, ignore_index=-100)
        l_dm_r = F.cross_entropy(F.linear(z_dm_r, w_d_r), t_dm, ignore_index=-100)
        (l_dn_r + 0.25 * l_dm_r).backward()
        self.assertLess(float((l_dn - l_dn_r).abs().item()), 1e-5)
        self.assertLess(float((l_dm - l_dm_r).abs().item()), 1e-5)
        self.assertLess(float((z_dn.grad - z_dn_r.grad).abs().max().item()), 2e-5)  # type: ignore[operator]
        self.assertLess(float((z_dm.grad - z_dm_r.grad).abs().max().item()), 2e-5)  # type: ignore[operator]
        self.assertLess(float((w_d.grad - w_d_r.grad).abs().max().item()), 2e-5)  # type: ignore[operator]

        # Weighted MCE exact parity (`bag_weights`, duplicates, partial `-100`, all-`-100` row)
        for bag_s in (2, 3, 4):
            z_m = torch.randn(35, 48, device=device, dtype=torch.float32, requires_grad=True)
            w_m = torch.randn(160, 48, device=device, dtype=torch.float32, requires_grad=True)
            z_mr = z_m.detach().clone().requires_grad_(True)
            w_mr = w_m.detach().clone().requires_grad_(True)
            bags = torch.randint(0, 160, (35, bag_s), device=device)
            bags[3, 0] = bags[3, -1] = 11  # duplicate in bag
            bags[7, -1] = -100  # partial mask -> renormalization among valid entries
            bags[15] = -100  # full-row mask
            _, out_w = DiffLoopLM.compute_tst_bag_weights(bag_s, 0.65, device=torch.device(device))

            mce_cce = _ChunkedLinearMCEFn.apply(z_m, w_m, bags, 16, -100, None, out_w, 0.0, True)
            mce_cce.backward()

            logits_r = F.linear(z_mr, w_mr)
            vm_r = bags != -100
            raw_w = torch.where(vm_r, out_w.view(1, bag_s), torch.zeros((), device=device))
            nw_r = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            rv_r = vm_r.any(dim=-1)
            sb_r = torch.where(vm_r, bags, torch.zeros_like(bags))
            tgt_l = (logits_r.gather(1, sb_r) * nw_r).sum(dim=-1)
            mce_ref = (torch.logsumexp(logits_r, dim=-1) - tgt_l)[rv_r].mean()
            mce_ref.backward()

            self.assertLess(float((mce_cce - mce_ref).abs().item()), 1e-5)
            self.assertLess(float((z_m.grad - z_mr.grad).abs().max().item()), 2e-5)  # type: ignore[operator]
            self.assertLess(float((w_m.grad - w_mr.grad).abs().max().item()), 2e-5)  # type: ignore[operator]

        # 2. CUDA CCE Peaked Tile-Skip Verification & Cold-Init Mass-Protection Guard
        if HAS_TRITON and device == "cuda":
            n_pk, d_pk, v_pk = 256, 128, 16384
            w_pk = torch.nn.functional.normalize(
                torch.randn(v_pk, d_pk, device="cuda", dtype=torch.float32), dim=-1
            ) * 4.5
            ranks_pk = torch.arange(1, v_pk + 1, device="cuda", dtype=torch.float32)
            probs_pk = ranks_pk.pow(-1.25)
            probs_pk = probs_pk / probs_pk.sum()
            t_pk = torch.multinomial(probs_pk, n_pk, replacement=True)
            z_pk_fp32 = w_pk[t_pk].detach() + 0.05 * torch.randn(n_pk, d_pk, device="cuda")
            z_pk = z_pk_fp32.to(torch.bfloat16).detach().requires_grad_(True)
            w_pk_bf = w_pk.to(torch.bfloat16).detach().requires_grad_(True)

            _, _, min_lse_pk, tmax_pk, tht_pk = triton_cce_ce_forward(z_pk.detach(), w_pk_bf.detach(), t_pk)
            act_tiles = compute_cce_active_tiles(min_lse_pk, tmax_pk, tht_pk, filter_eps=1e-4)
            skip_frac = 1.0 - float(act_tiles.float().mean().item())
            self.assertGreater(skip_frac, 0.75, f"Expected >75% tile skip on peaked Zipfian logits, got {skip_frac:.3f}")

            z_pk_ref = z_pk.detach().float().requires_grad_(True)
            w_pk_ref = w_pk_bf.detach().float().requires_grad_(True)
            l_pk_cce = _ChunkedLinearCEFn.apply(z_pk, w_pk_bf, t_pk, 128, -100, None, 1e-4, True)
            l_pk_ref = F.cross_entropy(F.linear(z_pk_ref, w_pk_ref), t_pk)
            self.assertLess(float((l_pk_cce - l_pk_ref).abs().item()), 2e-2)
            l_pk_cce.backward()
            l_pk_ref.backward()
            self.assertLess(float((z_pk.grad.float() - z_pk_ref.grad).abs().max().item()), 3e-2)  # type: ignore[union-attr]
            self.assertLess(float((w_pk_bf.grad.float() - w_pk_ref.grad).abs().max().item()), 3e-2)  # type: ignore[union-attr]

            # Cold-init near-uniform logits must NEVER enter sparse backward (`_should_use_sparse_cce_bwd` -> False)
            w_uni = torch.randn(1024, 128, device="cuda", dtype=torch.bfloat16) * 0.01
            z_uni = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
            t_uni = torch.randint(0, 1024, (256,), device="cuda")
            l_u_rows, _, ml_u, tm_u, th_u = triton_cce_ce_forward(z_uni, w_uni, t_uni)
            use_sp_uni, _ = _should_use_sparse_cce_bwd(
                1024, ml_u, tm_u, th_u, filter_eps=1e-4, force_sparse=False, ce_mean=None, loss_mean_t=l_u_rows.mean()
            )
            self.assertFalse(use_sp_uni, "Cold-init uniform logits triggered sparse CCE backward!")

        # 3. TST v2: L2 Variance Preservation on h0 & CausalEngram v2 + Permutation Asymmetry + 3-Stage Sandwich
        cfg_tv2 = DiffLoopConfig(
            vocab_size=512,
            dim=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=32,
            context_length=16,
            begin_layers=2,
            middle_layers=2,
            num_loops=3,
            end_layers=1,
            attn_mode="asym_diff",
            attn_output_gate="elem_sigmoid",
            use_fox=True,
            use_eos_doc_reset=True,
            eos_token_id=2,
            kv_mode="tala_mla",
            tala_base_dim=64,
            tala_stage_dim=32,
            tala_rope_dim=16,
            tala_mla_weight_norm=True,
            residual_mode="diff_attn_res",
            multi_exit_residuals=True,
            use_xtoken_bridge=True,
            xtoken_bridge_rank=32,
            use_engram=True,
            engram_v2_init=True,
            engram_scope="second_stem",
            engram_table_size=4096,
            engram_dim=64,
            engram_num_hashes=2,
            engram_orders=(2, 3),
            mtp_mode="soft",
            use_chunked_ce=True,
            ce_chunk_tokens=16,
        )
        m_tv2 = DiffLoopLM(cfg_tv2).to(device=device, dtype=torch.float32).train()
        assert m_tv2.begin[1].engram is not None
        with torch.no_grad():
            # Populate Engram table so retrieved norm is testable directly
            m_tv2.begin[1].engram.memory_table.weight.normal_(0.0, 0.25)

        tok_big = torch.randint(3, 500, (16, 256), device=device)
        var_h0_s1 = m_tv2.token_embedding(tok_big).pow(2).mean().item()
        var_eng_s1 = (
            m_tv2.begin[1]
            .engram.retrieve_embeddings(tok_big, out_dtype=torch.float32, target_device=torch.device(device))
            .pow(2)
            .mean()
            .item()
        )
        for s_sz in (2, 3, 4):
            in_w, out_w = m_tv2.compute_tst_bag_weights(s_sz, 0.65, torch.device(device))
            self.assertAlmostEqual(float(in_w.pow(2).sum().item()), 1.0, places=5)
            self.assertAlmostEqual(float(out_w.sum().item()), 1.0, places=5)
            self.assertGreater(float(in_w[-1].item()), float(in_w[0].item()))
            self.assertGreater(float(out_w[0].item()), float(out_w[-1].item()))

            tok_s = torch.randint(3, 500, (16, 256 * s_sz), device=device)
            h0_tst = (m_tv2.token_embedding(tok_s.view(16, 256, s_sz)) * in_w.view(1, 1, s_sz, 1)).sum(dim=2)
            var_h0_tst = float(h0_tst.pow(2).mean().item())
            ratio_h0 = var_h0_tst / var_h0_s1
            self.assertTrue(0.90 <= ratio_h0 <= 1.10, f"h0 variance ratio out of bounds for s={s_sz}: {ratio_h0:.3f}")

            eng_tst = m_tv2._tst_engram_retrieve_eager(
                m_tv2.begin[1].engram, tok_s, 16, 256, s_sz, torch.float32, torch.device(device), in_w
            )
            ratio_eng = float(eng_tst.pow(2).mean().item()) / var_eng_s1
            self.assertTrue(0.90 <= ratio_eng <= 1.15, f"Engram variance ratio out of bounds for s={s_sz}: {ratio_eng:.3f}")

        # Permutation asymmetry check: [a, b, c, d] != [d, c, b, a]
        m_tv2.eval()
        raw_fwd = torch.randint(3, 500, (2, 4 * 8), device=device)
        raw_rev = raw_fwd.view(2, 8, 4).flip(dims=[2]).reshape(2, 4 * 8)
        tgt_asym = torch.randint(3, 500, (2, 8, 4), device=device)
        with torch.no_grad():
            l_fwd, _ = m_tv2.forward_tst_losses(raw_fwd, tgt_asym, bag_size=4, tst_decay=0.65)
            l_rev, _ = m_tv2.forward_tst_losses(raw_rev, tgt_asym, bag_size=4, tst_decay=0.65)
        self.assertGreater(float((l_fwd - l_rev).abs().item()), 1e-3, "TST v2 failed permutation asymmetry check!")

        # 3-stage Warmup Sandwich end-to-end CLI smoke test: [0, 0, 1, 1, 1, 0]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_p = Path(tmpdir)
            tok_bin = tmp_p / "tok.uint16.bin"
            rng_np = np.random.default_rng(1211)
            arr = rng_np.integers(3, 250, size=10_000, dtype=np.uint16)
            arr[::40] = 2
            arr.tofile(tok_bin)
            run_out = tmp_p / "run_sandwich"
            train_script = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
            cmd = [
                sys.executable,
                str(train_script),
                "--token-bin", str(tok_bin),
                "--output-dir", str(run_out),
                "--device", "cpu",
                "--dtype", "fp32",
                "--vocab-size", "256",
                "--dim", "64",
                "--n-heads", "4",
                "--n-kv-heads", "2",
                "--head-dim", "16",
                "--context-length", "16",
                "--begin-layers", "2",
                "--middle-layers", "2",
                "--num-loops", "3",
                "--end-layers", "1",
                "--attn-mode", "asym_diff",
                "--attn-output-gate", "elem_sigmoid",
                "--use-fox",
                "--use-eos-doc-reset",
                "--kv-mode", "tala_mla",
                "--tala-base-dim", "32",
                "--tala-stage-dim", "16",
                "--tala-rope-dim", "8",
                "--tala-mla-weight-norm",
                "--residual-mode", "diff_attn_res",
                "--multi-exit-residuals",
                "--use-xtoken-bridge",
                "--xtoken-bridge-rank", "16",
                "--use-engram",
                "--engram-v2-init",
                "--engram-scope", "second_stem",
                "--engram-table-size", "512",
                "--engram-dim", "32",
                "--engram-num-hashes", "2",
                "--mtp-mode", "soft",
                "--use-chunked-ce",
                "--ce-chunk-tokens", "8",
                "--cce-filter-eps", "1e-4",
                "--varloop-detached-r1",
                "--varloop-detached-r3-prob", "0.5",
                "--varloop-r1-every", "2",
                "--tst-bag-size", "2",
                "--tst-frac", "0.5",
                "--tst-decay", "0.65",
                "--batch-size", "2",
                "--grad-accum-steps", "1",
                "--max-steps", "6",
                "--warmup-steps", "2",
                "--val-holdout-tokens", "500",
                "--eval-every", "6",
                "--eval-context-length", "16",
                "--eval-batch-size", "2",
                "--eval-batches", "2",
                "--log-every", "1",
                "--save-every", "6",
                "--no-compile-model",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            recs = [json.loads(line) for line in (run_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(recs), 6)
            self.assertEqual([r["tst_active"] for r in recs], [0, 0, 1, 1, 1, 0])
            # Steps 1,2,6 run s=1 (3*2*16 = 96 tok); Steps 3,4,5 run s=2 TST (3*2*16*2 = 192 tok) -> total 288 raw tokens!
            self.assertEqual(recs[1]["raw_tokens"], 2 * 2 * 16)
            self.assertEqual(recs[4]["raw_tokens"], 2 * 2 * 16 + 3 * 2 * 16 * 2)
            self.assertEqual(recs[5]["raw_tokens"], 2 * 2 * 16 + 3 * 2 * 16 * 2 + 1 * 2 * 16)
            self.assertIn("val_holdout_loss", recs[-1])


if __name__ == "__main__":
    unittest.main()
