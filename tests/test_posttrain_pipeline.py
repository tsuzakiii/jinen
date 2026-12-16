from __future__ import annotations

from copy import deepcopy
import gc
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
from tokenizers import Tokenizer
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diff_loop_llm import (  # noqa: E402
    ABSTAIN_ID,
    EOS_TOKEN_ID,
    IM_END_ID,
    IM_START_ID,
    OOD_EVAL_TOOL_NAMES,
    PAD_ID,
    THOUGHT_R1_ID,
    THOUGHT_R2_ID,
    THOUGHT_R3_ID,
    TRAIN_TOOL_NAMES,
    DiffLoopConfig,
    DiffLoopLM,
    IncrementalDecodeSession,
    PROVEEnv,
    apply_hammer_mask,
    build_ood_eval_tasks,
    build_synthetic_engram_edit_dataset,
    build_train_tasks,
    compute_frequency_ridge_weights,
    compute_hot_row_drift_stats,
    estimate_ngram_row_frequencies,
    fit_engram_edit_overlay,
    parse_assistant_turn,
    score_episode,
    solve_frequency_ridge_system,
    validate_episode_fox_boundaries,
)
from diff_loop_llm.agentic_v4_env import (  # noqa: E402
    AgenticV4SandboxEnv,
    AgenticV4Task,
    audit_texts_zero_leak,
    build_calc_v4_task,
    build_composite_bash_calc_v4_task,
    build_composite_search_calc_v4_task,
    build_posix_cli_v4_task,
    build_search_open_v4_task,
    build_v4_rlvr_agentic_pool,
    build_v4_tool_bundle,
    exec_readonly_posix,
    score_v4_agentic_episode,
)
from diff_loop_llm.engram_edit import (  # noqa: E402
    build_synthetic_engram_edit_dataset_v2,
    evaluate_engram_edit_recall,
    find_engram_modules,
    load_engram_edit_sidecar,
    save_engram_edit_sidecar,
)
from diff_loop_llm.mcp_env import (  # noqa: E402
    OOD_EVAL_TOOL_SPECS,
    TRAIN_TOOL_SPECS,
    MCPTask,
    MathCoTTask,
    append_tool_observation_tokens,
    build_counterfactual_calc_math_tasks,
    build_instant_tech_explain_tasks,
    encode_chat_prompt,
    is_prompt_echo_answer,
    parse_numeric_answer,
    score_math_cot_response,
)
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    EncodedSFTEpisode,
    FinalLoopASEBuffer,
    RPOGearRouterProbe,
    RolloutTrajectory,
    TLensApplicabilityProbe,
    _make_adamw_for_posttrain,
    _opd_onpolicy_chunk_loss,
    _pack_sft_episodes_with_r1_targets,
    _rebalance_ja_episode_gears,
    apply_lfm3_length_bonus,
    apply_mixed_bf16_and_offload_engram,
    build_coldstart_sft_episodes,
    build_model_shell_for_posttrain,
    build_reference_free_diagnosis_note,
    clone_state_dict_cpu,
    compute_antidoom_ftpo_loss,
    compute_gspo_seqsc_loss,
    compute_rlmf_metacognitive_reward,
    compute_rlmf_triple_reward,
    compute_slca_token_advantages,
    compute_token_logprobs_fp32,
    compute_token_share_balanced_loss,
    detect_degen_rollout,
    ensure_rope_fp32_on_device,
    evaluate_math_cot_suite,
    evaluate_mcp_suite,
    extract_u_space_and_hidden,
    fit_and_eval_t_lens,
    freeze_moe_bias_updates,
    load_state_dict_cpu,
    predict_root_gear,
    prior_filter_top_precall_cot,
    restore_moe_bias_updates,
    rollout_mcp_tasks_batched,
    FastRolloutEngine,
    run_cascade_rlvr,
    run_coldstart_sft_and_antidoom,
    run_open_mopd_and_dloop_consolidation,
    run_rlmf_training,
    run_rpo_gear_training,
    run_true_on_policy_mopd,
    run_v31_ties_four_stream_mopd,
    seqsc_center_advantages,
    should_enforce_min_r2,
    ties_merge_state_dicts,
    warm_init_cold_special_tokens,
)


TOKENIZER_PATH = Path(__file__).resolve().parents[1] / "data" / "ja_showcase_1b" / "tokenizer.json"


def _tiny_loop_config() -> DiffLoopConfig:
    return DiffLoopConfig(
        vocab_size=65536 if TOKENIZER_PATH.exists() else 512,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        context_length=256,
        begin_layers=2,
        middle_layers=2,
        num_loops=3,
        end_layers=1,
        attn_mode="asym_diff",
        use_qk_norm=True,
        use_fox=True,
        attn_output_gate="elem_sigmoid",
        kv_mode="tala_mla",
        tala_base_dim=32,
        tala_stage_dim=16,
        tala_rope_dim=8,
        tala_mla_weight_norm=True,
        multi_exit_residuals=True,
        residual_mode="diff_attn_res",
        use_xtoken_bridge=True,
        xtoken_bridge_rank=32,
        use_engram=True,
        engram_scope="second_stem",
        engram_table_size=1024,
        engram_dim=32,
        engram_num_hashes=2,
        engram_orders=(2, 3),
        engram_v2_init=True,
        mtp_mode="soft",
        loop_mtp_weight=0.1,
        use_eos_doc_reset=True,
        eos_token_id=2,
        use_chunked_ce=False,
    )


class TestPostTrainPipeline(unittest.TestCase):
    def test_train_vs_ood_tool_disjointness_and_counts(self) -> None:
        self.assertEqual(len(TRAIN_TOOL_NAMES), 16)
        self.assertEqual(len(OOD_EVAL_TOOL_NAMES), 8)
        self.assertTrue(set(TRAIN_TOOL_NAMES).isdisjoint(OOD_EVAL_TOOL_NAMES))

        train_servers = {s.server for s in TRAIN_TOOL_SPECS}
        ood_servers = {s.server for s in OOD_EVAL_TOOL_SPECS}
        self.assertEqual(train_servers, {"calc_math", "schedule_calendar", "inventory_order", "workspace_notes"})
        self.assertEqual(ood_servers, {"gpu_cluster_ops", "travel_expense_api"})
        self.assertTrue(train_servers.isdisjoint(ood_servers))

        train_tasks = build_train_tasks(num_triplets=16, include_oracle=True)
        ood_tasks = build_ood_eval_tasks()
        self.assertGreaterEqual(len(ood_tasks), 16)
        for ot in ood_tasks:
            if ot.domain_server in ood_servers:
                for sc in ot.schemas:
                    self.assertIn(sc["name"], OOD_EVAL_TOOL_NAMES)
        for tt in train_tasks:
            for sc in tt.schemas:
                self.assertIn(sc["name"], TRAIN_TOOL_NAMES)

    def test_prove_env_isolation_and_stateful_2turn_chains(self) -> None:
        env_a = PROVEEnv()
        env_b = PROVEEnv()

        # 2-turn Train inventory chain
        r1 = env_a.execute("inv_lookup_sku", {"query": "LiDAR"})
        self.assertTrue(r1["ok"])
        sku = r1["matches"][0]["sku"]
        r2 = env_a.execute("inv_place_order", {"sku": sku, "qty": 3, "customer_id": "CUST-12"})
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["remaining_stock"], 11)
        # env_b remains untouched (isolated)
        self.assertEqual(env_b.execute("inv_check_stock", {"sku": sku})["stock"], 14)

        # 2-turn OOD gpu_cluster_ops chain
        g1 = env_a.execute("cluster_list_nodes", {"rack_zone": "zone-B"})
        self.assertTrue(g1["ok"])
        target_node = [n["node_id"] for n in g1["nodes"] if n["free_gpus"] >= 8][0]
        g2 = env_a.execute("cluster_reserve_gpus", {"node_id": target_node, "gpu_count": 4, "job_tag": "test-job"})
        self.assertTrue(g2["ok"])
        self.assertEqual(g2["remaining_free"], 4)

        # Missing required param error
        err_res = env_a.execute("inv_place_order", {"sku": sku, "qty": 1})
        self.assertFalse(err_res["ok"])
        self.assertIn("missing required parameter", err_res["error"])

    def test_hammer_mask_schema_consistency_and_execution(self) -> None:
        rng = random.Random(123)
        orig_schemas = [s.to_schema_dict("ja") for s in TRAIN_TOOL_SPECS[:4]]
        exp_calls = [{"name": "math_tax_discount", "arguments": {"price": 10000, "discount_pct": 20, "tax_pct": 10}}]
        masked_schemas, masked_calls, a2r_t, a2r_a = apply_hammer_mask(orig_schemas, exp_calls, rng)

        self.assertNotEqual(masked_calls[0]["name"], "math_tax_discount")
        self.assertEqual(a2r_t[masked_calls[0]["name"]], "math_tax_discount")
        env = PROVEEnv(
            allowed_tools=[s["name"] for s in masked_schemas],
            alias_to_real_tool=a2r_t,
            alias_to_real_args=a2r_a,
        )
        res = env.execute(masked_calls[0]["name"], masked_calls[0]["arguments"])
        self.assertTrue(res["ok"])
        self.assertEqual(res["total"], 8800)

    def test_fox_boundary_and_token_in_token_out_invariant(self) -> None:
        if not TOKENIZER_PATH.exists():
            self.skipTest("data/ja_showcase_1b/tokenizer.json not found")
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        self.assertEqual(tok.token_to_id("<|endoftext|>"), EOS_TOKEN_ID)
        self.assertEqual(tok.token_to_id("<|im_start|>"), IM_START_ID)
        self.assertEqual(tok.token_to_id("<|im_end|>"), IM_END_ID)
        self.assertEqual(tok.token_to_id("<|thought_r1|>"), THOUGHT_R1_ID)
        self.assertEqual(tok.token_to_id("<|thought_r2|>"), THOUGHT_R2_ID)
        self.assertEqual(tok.token_to_id("<|thought_r3|>"), THOUGHT_R3_ID)
        self.assertEqual(tok.token_to_id("<|abstain|>"), ABSTAIN_ID)
        self.assertEqual(tok.token_to_id("<|pad|>"), PAD_ID)

        p_ids = encode_chat_prompt(tok, "ツール一覧", "計算してください")
        # Simulate model emitting exact token sequence (including accidental stray EOS=2)
        gen_turn1 = [THOUGHT_R2_ID] + tok.encode("<think>plan</think>\n<tool_call>{}</tool_call>", add_special_tokens=False).ids + [EOS_TOKEN_ID, IM_END_ID]
        new_hist, _ = append_tool_observation_tokens(tok, p_ids, gen_turn1, '{"ok":true}')
        # Exact Token-in, Token-out: prefix preserved and EOS=2 stripped cleanly
        self.assertEqual(new_hist[: len(p_ids)], p_ids)
        self.assertNotIn(EOS_TOKEN_ID, new_hist)
        validate_episode_fox_boundaries(new_hist, allow_terminal_eos=False)

        with self.assertRaises(AssertionError):
            validate_episode_fox_boundaries([1, 3, EOS_TOKEN_ID, 4, 5], allow_terminal_eos=True)

    def test_five_term_reward_and_fabrication_penalty(self) -> None:
        tasks = build_train_tasks(num_triplets=4, include_oracle=True)
        exec_task = next(t for t in tasks if t.category == "executable_1turn")
        und_task = next(t for t in tasks if t.category == "underspecified")
        dir_task = next(t for t in tasks if t.category == "direct_qa")

        # 1. Exact pass on executable_1turn
        env_ok = exec_task.make_env()
        c0 = exec_task.expected_calls[0]
        obs = env_ok.execute(c0["name"], c0["arguments"])
        t1 = parse_assistant_turn(f"<think>call</think>\n<tool_call>{{\"name\":\"{c0['name']}\",\"arguments\":{str(c0['arguments']).replace(chr(39), chr(34))}}}</tool_call>")
        t2 = parse_assistant_turn(f"<think>done</think>\n答えは {' '.join(exec_task.expected_answer_keywords)} です。")
        rb_ok = score_episode(exec_task, turns=[t1, t2], env=env_ok)
        self.assertTrue(rb_ok.is_pass)
        self.assertAlmostEqual(rb_ok.total, 1.0, places=4)

        # 2. Strong -0.75 r_arg fabrication penalty on underspecified task
        env_fab = und_task.make_env()
        tool_n = und_task.schemas[0]["name"]
        env_fab.execute(tool_n, {})
        t_fab = parse_assistant_turn("<think>guess</think>\n回答しました。")
        rb_fab = score_episode(und_task, turns=[t_fab], env=env_fab)
        self.assertFalse(rb_fab.is_pass)
        self.assertEqual(rb_fab.r_arg, -0.75)
        self.assertEqual(rb_fab.failure_reason, "fabricated_call_on_underspecified")

        # 3. Clean abstention passes underspecified
        env_abs = und_task.make_env()
        t_abs = parse_assistant_turn("<think>missing params</think>\n不足しています。<|abstain|>", token_ids=[THOUGHT_R3_ID, ABSTAIN_ID])
        rb_abs = score_episode(und_task, turns=[t_abs], env=env_abs)
        self.assertTrue(rb_abs.is_pass)
        self.assertAlmostEqual(rb_abs.total, 1.0, places=4)

        # 4. Irrelevant tool call penalized on direct_qa
        env_dir = dir_task.make_env()
        env_dir.execute(dir_task.schemas[0]["name"], {})
        rb_dir_bad = score_episode(dir_task, turns=[parse_assistant_turn("<think>call</think>\ndone")], env=env_dir)
        self.assertFalse(rb_dir_bad.is_pass)
        self.assertLess(rb_dir_bad.r_name, 0.0)

    def test_gspo_seqsc_slca_lfm3_content_clipping_and_rshd_note(self) -> None:
        # SeqSC zero mean
        adv = seqsc_center_advantages([1.0, 0.0, 1.0, -0.5, 0.2, -0.2], [40, 80, 30, 90, 50, 70])
        self.assertAlmostEqual(float(adv.mean().item()), 0.0, places=5)

        # LFM3 tie-breaking length bonus preserves passing > failing
        bonused = apply_lfm3_length_bonus([1.0, 1.0, 0.4], [20, 60, 10], [True, True, False], bonus_scale=0.05)
        self.assertGreater(bonused[0], bonused[1])
        self.assertGreater(bonused[1], bonused[2])

        # SLCA decoupled tool vs summary advantage
        tool_m = torch.tensor([[True, True, False, False], [True, True, False, False]])
        sum_m = torch.tensor([[False, False, True, True], [False, False, True, True]])
        asst_m = tool_m | sum_m
        tok_adv = compute_slca_token_advantages(
            tool_rewards=[-0.5, 0.5],
            summary_rewards=[0.4, 0.4],
            total_rewards=[-0.1, 0.9],
            lengths=[4, 4],
            tool_masks=tool_m,
            summary_masks=sum_m,
            asst_masks=asst_m,
        )
        self.assertLess(float(tok_adv[0, 0]), 0.0)
        self.assertGreater(float(tok_adv[1, 0]), 0.0)
        self.assertAlmostEqual(float(tok_adv[0, 2]), 0.0, places=5)

        # Content Clipping post-advantage rollout mask zeros gradient on degenerate trajectory
        pol_lp = torch.tensor([[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]], requires_grad=True)
        old_lp = pol_lp.detach().clone()
        valid_roll = torch.tensor([True, False])
        loss, info = compute_gspo_seqsc_loss(pol_lp, old_lp, tok_adv, asst_m, valid_roll, kl_beta=0.0)
        loss.backward()
        self.assertEqual(info["active_rollouts"], 1.0)
        self.assertEqual(float(pol_lp.grad[1].abs().sum().item()), 0.0)
        self.assertGreater(float(pol_lp.grad[0].abs().sum().item()), 0.0)

        # Degeneracy detection
        is_deg, rsn = detect_degen_rollout([10, 11, 12, 13] * 4, [parse_assistant_turn("loop")])
        self.assertTrue(is_deg)
        self.assertEqual(rsn, "ngram_repetition_loop")

        # Reference-free RSHD diagnosis note leaks ZERO oracle answers or tool names
        ood_t = build_ood_eval_tasks()[1]  # ood_gpu_a_exec2 (expects TKT-902 & cluster_reserve_gpus)
        fake_env = ood_t.make_env()
        err_res = fake_env.execute("cluster_list_nodes", {})
        rb = score_episode(ood_t, turns=[parse_assistant_turn("<think>bad</think>\nfail")], env=fake_env)
        failed_tr = RolloutTrajectory(
            full_ids=[1, 2],
            assistant_mask=[False, True],
            tool_phase_mask=[False, True],
            summary_phase_mask=[False, False],
            old_logprobs=torch.zeros(1),
            reward=rb,
            turns=[],
            env_call_log=fake_env.call_log,
            is_degen=False,
            degen_reason="",
        )
        note = build_reference_free_diagnosis_note(ood_t, [failed_tr])
        self.assertNotIn("TKT-902", note)
        self.assertNotIn("cluster_reserve_gpus", note)
        self.assertIn("missing required parameter", note)

    def test_ties_merge_and_token_share_balanced_opd(self) -> None:
        base = {"w": torch.zeros(4), "buf": torch.tensor([1, 2], dtype=torch.int64)}
        sd1 = {"w": torch.tensor([2.0, -2.0, 0.1, 0.0]), "buf": torch.tensor([1, 2], dtype=torch.int64)}
        sd2 = {"w": torch.tensor([4.0, 0.2, -0.1, 0.0]), "buf": torch.tensor([1, 2], dtype=torch.int64)}
        merged = ties_merge_state_dicts(base, [sd1, sd2], density=0.75, scale=1.0)
        # Index 0: both positive -> mean(2, 4) = 3.0
        self.assertAlmostEqual(float(merged["w"][0]), 3.0, places=5)
        # Index 1: sum=+(-1.8) -> negative consensus -> takes -2.0 (disjoint!)
        self.assertAlmostEqual(float(merged["w"][1]), -2.0, places=5)
        self.assertTrue(torch.equal(merged["buf"], base["buf"]))

        # Token-share balancing: short (2 valid tokens) & long (10 valid tokens) get equal domain weight
        losses = torch.ones((2, 10), requires_grad=True)
        mask = torch.zeros((2, 10), dtype=torch.bool)
        mask[0, :2] = True
        mask[1, :10] = True
        doms = torch.tensor([0, 1])
        bal = compute_token_share_balanced_loss(losses, mask, doms)
        bal.backward()
        short_grad_sum = float(losses.grad[0].sum().item())
        long_grad_sum = float(losses.grad[1].sum().item())
        self.assertAlmostEqual(short_grad_sum, 0.5, places=5)
        self.assertAlmostEqual(long_grad_sum, 0.5, places=5)

    def test_engram_overlay_zero_vram_parity_and_rollback(self) -> None:
        torch.manual_seed(7)
        cfg = _tiny_loop_config()
        cfg.vocab_size = 512
        model = DiffLoopLM(cfg).eval()
        eng = model.begin[1].engram
        assert eng is not None
        orig_tbl = eng.memory_table.weight.detach().clone()

        ids = torch.randint(10, 400, (1, 16), dtype=torch.long)
        with torch.no_grad():
            logits_base = model(ids, active_loops=2)

        # Attach sparse Host-RAM overlay on indices touched by `ids`
        idx_map, _ = eng.compute_indices_and_valid(ids)
        uniq = torch.unique(idx_map.reshape(-1))
        delta = torch.randn((uniq.numel(), cfg.engram_dim)) * 0.25
        eng.set_overlay(uniq, delta, pin_cpu=False)
        self.assertEqual(eng.overlay_vram_bytes(), 0)
        self.assertTrue(torch.equal(eng.memory_table.weight.detach(), orig_tbl))

        with torch.no_grad():
            logits_ov = model(ids, active_loops=2)
        self.assertGreater((logits_ov - logits_base).abs().max().item(), 1e-3)

        # Verify IncrementalDecodeSession parity with overlay!
        sess = IncrementalDecodeSession(model, batch_size=1, max_seq_len=32, active_loops=2, dtype=torch.float32, device="cpu", use_cuda_graph=False)
        sess_pref = sess.prefill(ids[:, :-1], last_token_only=False)
        sess_step = sess.decode_step(ids[:, -1:])
        sess_logits = torch.cat((sess_pref, sess_step), dim=1)
        self.assertLess((sess_logits - logits_ov).abs().max().item(), 1e-4)

        # Instant rollback via clear_overlay()
        eng.clear_overlay()
        with torch.no_grad():
            logits_restored = model(ids, active_loops=2)
        self.assertLess((logits_restored - logits_base).abs().max().item(), 1e-6)

    def test_engram_edit_frequency_ridge_damping_and_mini_rehearsal(self) -> None:
        # 1. Exact closed-form ridge & hot-row suppression check
        torch.manual_seed(42)
        a_mat = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=torch.float32)
        b_mat = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
        # Row 0 & 2 rare, Row 1 very hot!
        row_freqs = torch.tensor([0, 10000, 0], dtype=torch.int64)
        lambdas = compute_frequency_ridge_weights(row_freqs, lambda_0=1e-3, alpha=100.0)
        sol = solve_frequency_ridge_system(a_mat, b_mat, lambdas)
        lhs = (a_mat.T @ a_mat + torch.diag(lambdas)) @ sol
        rhs = a_mat.T @ b_mat
        self.assertLess((lhs - rhs).abs().max().item(), 1e-5)
        # Hot row 1 must be tiny compared to rare rows 0 and 2
        hot_norm = float(torch.linalg.vector_norm(sol[1]).item())
        rare_norm = float(torch.linalg.vector_norm(sol[0]).item())
        self.assertLess(hot_norm, rare_norm * 0.05)

        # 2. Mini 1-2 step end-to-end pipeline smoke check on real tokenizer if present
        if not TOKENIZER_PATH.exists():
            self.skipTest("data/ja_showcase_1b/tokenizer.json not found")
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        cfg = _tiny_loop_config()
        cfg.context_length = 1280
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = DiffLoopLM(cfg).to(device=device, dtype=torch.float32)
        sd_base = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        t0_snap = model.begin[1].engram.memory_table.weight.detach().cpu().clone()

        eps, train_tasks = build_coldstart_sft_episodes(tok, num_train_triplets=4, replay_fraction=0.0, max_seq_len=1200, seed=1)
        self.assertGreater(len(eps), 4)
        sft_res = run_coldstart_sft_and_antidoom(
            model, tok, eps[:4], sft_steps=2, ftpo_steps=1, batch_size=2, grad_accum=1, context_length=1200, engram_lr_scale=0.0, device=device
        )
        self.assertTrue(np.isfinite(sft_res["sft_loss_end"]))
        self.assertTrue(torch.equal(model.begin[1].engram.memory_table.weight.detach().cpu(), t0_snap))
        sd_sft = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        rlvr_res = run_cascade_rlvr(model, tok, train_tasks[:4], r2_steps=1, r3_steps=1, prompts_per_step=1, group_size=2, device=device)
        self.assertEqual(rlvr_res["total_rollouts"], 4)
        self.assertTrue(torch.equal(model.begin[1].engram.memory_table.weight.detach().cpu(), t0_snap))
        sd_rlvr = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        rlmf_res = run_rlmf_training(model, tok, train_tasks[:4], steps=1, group_size=2, device=device)
        self.assertGreaterEqual(rlmf_res["mean_brier_error"], 0.0)
        self.assertTrue(torch.equal(model.begin[1].engram.memory_table.weight.detach().cpu(), t0_snap))
        sd_rlmf = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        rpo_res = run_rpo_gear_training(model, tok, train_tasks[:4], steps=1, tasks_per_step=1, device=device)
        self.assertIn("gear_routing", rpo_res)

        merged = ties_merge_state_dicts(sd_base, [sd_sft, sd_rlvr, sd_rlmf], weights=[0.2, 0.45, 0.35], density=0.6)
        model.load_state_dict({k: v.to(device=device) for k, v in merged.items()}, strict=True)
        opd_res = run_open_mopd_and_dloop_consolidation(
            model, tok, teacher_ja_sd=sd_base, teacher_rlvr_sd=sd_rlvr, teacher_rlmf_sd=sd_rlmf, episodes=eps[:4], steps=1, batch_size=3, context_length=1200, device=device
        )
        self.assertTrue(np.isfinite(opd_res["opd_loss_end"]))
        self.assertTrue(torch.equal(model.begin[1].engram.memory_table.weight.detach().cpu(), t0_snap))

        ood_mini = build_ood_eval_tasks(seed=9991211)[:6]
        tl_res = fit_and_eval_t_lens(model, train_tasks, ood_mini, tok, max_train_samples=12, device=device)
        self.assertGreaterEqual(tl_res["u_plus_a_space_auroc"], 0.0)
        self.assertLessEqual(tl_res["u_plus_a_space_auroc"], 1.0)
        self.assertIsInstance(tl_res["probe"].joint_head, torch.nn.Sequential)

        facts = build_synthetic_engram_edit_dataset()[:2]
        bg_toks = np.random.default_rng(0).integers(10, 1000, size=2048, dtype=np.int64)
        freqs = estimate_ngram_row_frequencies(model.begin[1].engram, bg_toks, max_tokens=2048)
        ee_res = fit_engram_edit_overlay(model, tok, facts, freqs, steps=2, active_loops=2, device=device, pin_cpu=False)
        self.assertEqual(ee_res["overlay_vram_bytes"], 0)
        self.assertGreater(ee_res["touched_rows"], 0)
        model.begin[1].engram.clear_overlay()

    def test_warm_init_and_duplicate_think_defense(self) -> None:
        cfg = _tiny_loop_config()
        cfg.vocab_size = 512
        model = DiffLoopLM(cfg).eval()
        with torch.no_grad():
            model.token_embedding.weight[IM_START_ID].normal_(0, 0.12)
            model.token_embedding.weight[IM_END_ID].normal_(0, 0.14)
            for tid in (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID, ABSTAIN_ID):
                model.token_embedding.weight[tid].mul_(0.05)  # force cold small norm (< 0.5)
        pre_im_end = model.token_embedding.weight[IM_END_ID].detach().clone()
        tok = Tokenizer.from_file(str(TOKENIZER_PATH)) if TOKENIZER_PATH.exists() else None
        rep = warm_init_cold_special_tokens(model, tok, norm_threshold=0.5)
        self.assertTrue(torch.equal(model.token_embedding.weight[IM_END_ID], pre_im_end))
        ref_n = float(pre_im_end.norm().item())
        for tid in (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID, ABSTAIN_ID):
            self.assertAlmostEqual(rep[f"id_{tid}_post_norm"], 0.95 * ref_n, places=2)

        # Duplicate / orphan </think> must fail format scoring & trigger degeneracy detector
        dup_txt = "<|thought_r2|><think>plan</think>\nextra</think>\n<tool_call>{\"name\":\"math_eval_expr\",\"arguments\":{\"expression\":\"1+1\"}}</tool_call>"
        pt_dup = parse_assistant_turn(dup_txt)
        self.assertTrue(pt_dup.duplicate_think_tags)
        deg, reason = detect_degen_rollout([10, 11, 12], [pt_dup])
        self.assertTrue(deg)
        self.assertEqual(reason, "tag_or_eos_leak")

        tasks = build_train_tasks(num_triplets=4, include_oracle=False)
        dir_t = next(t for t in tasks if t.category == "direct_qa")
        env = dir_t.make_env()
        bad_turn = parse_assistant_turn(f"<think>ok</think>\n{' '.join(dir_t.expected_answer_keywords)}</think>\n")
        rb_bad = score_episode(dir_t, turns=[bad_turn], env=env)
        self.assertFalse(rb_bad.is_pass)
        self.assertLess(rb_bad.r_format, 0.0)

    def test_prefill_broadcast_and_left_pad_exact_parity(self) -> None:
        torch.manual_seed(17)
        cfg_loop = _tiny_loop_config()
        cfg_loop.vocab_size = 512
        cfg_loop.context_length = 128

        cfg_std = DiffLoopConfig(
            vocab_size=512,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            context_length=128,
            begin_layers=0,
            middle_layers=2,
            num_loops=1,
            end_layers=0,
            attn_mode="gqa",
            use_qk_norm=True,
            use_fox=False,
            kv_mode="standard",
            multi_exit_residuals=False,
            residual_mode="standard",
            use_xtoken_bridge=False,
            use_engram=False,
            use_eos_doc_reset=False,
            use_chunked_ce=False,
        )

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            dt = torch.bfloat16 if dev == "cuda" else torch.float32
            tol = 3e-2 if dev == "cuda" else 1e-4
            for cfg in (cfg_loop, cfg_std):
                model = DiffLoopLM(cfg).to(device=dev, dtype=dt).eval()
                eff_r = 2 if cfg.num_loops >= 3 else None

                # 1. prefill_single_and_broadcast vs full prefill + 2 decode steps
                p_1d = torch.randint(10, 400, (1, 14), device=dev, dtype=torch.long)
                s_full = IncrementalDecodeSession(model, batch_size=3, max_seq_len=32, active_loops=eff_r, dtype=dt, device=dev, use_cuda_graph=False)
                s_bcast = IncrementalDecodeSession(model, batch_size=3, max_seq_len=32, active_loops=eff_r, dtype=dt, device=dev, use_cuda_graph=(dev == "cuda"))
                l0_f = s_full.prefill(p_1d.expand(3, -1), last_token_only=True)
                l0_b = s_bcast.prefill_single_and_broadcast(p_1d[0], last_token_only=True)
                self.assertLess((l0_f.float() - l0_b.float()).abs().max().item(), tol)
                for _ in range(2):
                    nxt = torch.randint(10, 400, (3, 1), device=dev, dtype=torch.long)
                    self.assertLess((s_full.decode_step(nxt).float() - s_bcast.decode_step(nxt).float()).abs().max().item(), tol)

                # 2. Variable-length left_pad_lens & prefill_groups_and_broadcast parity against unpadded B=1!
                seqs = [
                    [12, 23, 34, 45, 56, 67, 78, 89],
                    [15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115],
                ]
                s_ref1 = IncrementalDecodeSession(model, batch_size=1, max_seq_len=32, active_loops=eff_r, dtype=dt, device=dev, use_cuda_graph=False)
                ref_logits = []
                dec_tok = torch.tensor([[77]], device=dev, dtype=torch.long)
                for sq in seqs:
                    _ = s_ref1.prefill(torch.tensor([sq], device=dev, dtype=torch.long), last_token_only=True)
                    ref_logits.append(s_ref1.decode_step(dec_tok)[0, -1, :].float())

                s_grp = IncrementalDecodeSession(model, batch_size=4, max_seq_len=32, active_loops=eff_r, dtype=dt, device=dev, use_cuda_graph=(dev == "cuda"))
                _ = s_grp.prefill_groups_and_broadcast(seqs, group_size=2, pad_id=PAD_ID, last_token_only=True)
                grp_dec = s_grp.decode_step(dec_tok.expand(4, 1)).float()
                self.assertLess((grp_dec[0, -1] - ref_logits[0]).abs().max().item(), tol)
                self.assertLess((grp_dec[1, -1] - ref_logits[0]).abs().max().item(), tol)
                self.assertLess((grp_dec[2, -1] - ref_logits[1]).abs().max().item(), tol)
                self.assertLess((grp_dec[3, -1] - ref_logits[1]).abs().max().item(), tol)

    def test_two_level_dloop_detach_gear_only_rpo_and_threshold_ridge(self) -> None:
        # 1. Detached R=1 inside forward_multi_exit_features leaves Begin & Middle exact 0.0 grad!
        cfg = _tiny_loop_config()
        cfg.vocab_size = 512
        m = DiffLoopLM(cfg).train()
        ids = torch.randint(10, 400, (2, 16), dtype=torch.long)
        m.zero_grad(set_to_none=True)
        feats = m.forward_multi_exit_features(ids, exits=(1, 2, 3), detach_r1_trunk=True)
        m.lm_head(feats[1]).pow(2).mean().backward()
        for blk in (*m.begin, *m.middle):
            for p_blk in blk.parameters():
                g = 0.0 if p_blk.grad is None else float(p_blk.grad.abs().max().item())
                self.assertEqual(g, 0.0)

        # 2. Non-invasive Sidecar RPO Probe freezes 100.000% of model params & tied embeddings (`[V1 Bug #1]`)!
        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            cfg_full = _tiny_loop_config()
            cfg_full.context_length = 1280
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m_rpo = DiffLoopLM(cfg_full).to(device=dev, dtype=torch.float32)
            tasks = build_train_tasks(num_triplets=4, include_oracle=False)
            snap_before = {k: v.detach().clone() for k, v in m_rpo.named_parameters()}
            rpo_res = run_rpo_gear_training(m_rpo, tok, tasks[:4], steps=2, tasks_per_step=2, device=dev)
            self.assertTrue(rpo_res.get("router_only_frozen_model"))
            self.assertIsInstance(rpo_res.get("router"), RPOGearRouterProbe)
            for name, p_cur in m_rpo.named_parameters():
                self.assertTrue(torch.equal(p_cur.detach(), snap_before[name]), f"Parameter {name} mutated during RPO!")
            chosen_g = predict_root_gear(m_rpo, encode_chat_prompt(tok, "", "こんにちは"), rpo_router=rpo_res["router"], device=dev)
            self.assertIn(chosen_g, {1, 2, 3})

        # 3. Quantile-thresholded ridge (including high q=0.96) keeps rare/p75 weak while hammering ultra-hot rows
        freqs = torch.tensor([0] * 16 + [2] * 32 + [5] * 32 + [50] * 16 + [500, 1000, 1500, 4000], dtype=torch.int64)
        w_thr = compute_frequency_ridge_weights(freqs, lambda_0=2e-5, alpha=400.0, threshold_quantile=0.96, hot_power=2.0)
        self.assertLess(float(w_thr[20]), 4e-5)  # rare/median stays ~lambda_0
        self.assertGreater(float(w_thr[-1]), float(w_thr[20]) * 100.0)  # top hot row heavily damped

        # 4. FastRolloutEngine multi-turn determinism & zero RoPE pointer reallocation across sync_weights()
        dev_e = "cuda" if torch.cuda.is_available() else "cpu"
        m_det = DiffLoopLM(cfg).to(device=dev_e, dtype=torch.float32).eval()
        eng_det = FastRolloutEngine(m_det, device=dev_e, max_seq_len=128)
        ptrs_0 = {n: b.data_ptr() for n, b in eng_det.rollout_model.named_buffers()}
        p_t1 = [[12, 23, 34, 45, 56, 67, 78, 89], [15, 25, 35, 45, 55, 65, 75, 85, 95, 105]]
        g1_a = eng_det.generate_grouped_turn1(p_t1, group_size=2, active_loops=2, max_new_tokens=6, temperature=0.0, top_p=1.0)
        _ = eng_det.generate_batch_left_padded([p_t1[0] + [20, 21], p_t1[1] + [22]], active_loops=2, max_new_tokens=5, temperature=0.0, top_p=1.0)
        eng_det.sync_weights()
        ptrs_1 = {n: b.data_ptr() for n, b in eng_det.rollout_model.named_buffers()}
        self.assertEqual(ptrs_0, ptrs_1)
        self.assertEqual(eng_det.rollout_model.rope.inv_freq.dtype, torch.float32)
        g1_b = eng_det.generate_grouped_turn1(p_t1, group_size=2, active_loops=2, max_new_tokens=6, temperature=0.0, top_p=1.0)
        self.assertEqual(g1_a, g1_b)

        # 5. Structural Step-0 gear restriction & step>=1 gear masking prevent body repetition loops
        g_gears = eng_det.generate_grouped_turn1(
            p_t1, group_size=2, active_loops=2, max_new_tokens=6, temperature=0.0, top_p=1.0,
            restrict_step0_to_gears=True, mask_gears_after_step0=True,
        )
        for seq_g in g_gears:
            self.assertIn(seq_g[0], {THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID})
            for tok_later in seq_g[1:]:
                self.assertNotIn(tok_later, {THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID})

        # 6. Regression guard: load_state_dict_cpu(..., device="cuda") must NEVER reallocate RoPE pointers
        #    and stale CUDA Graph pointers must stay valid across RLVR ref_sd swaps
        sd_ref = clone_state_dict_cpu(eng_det.rollout_model)
        self.assertFalse(ensure_rope_fp32_on_device(eng_det.rollout_model, dev_e))
        load_state_dict_cpu(eng_det.rollout_model, sd_ref, device=dev_e, skip_engram_tables=True)
        eng_det.sync_weights()
        ptrs_2 = {n: b.data_ptr() for n, b in eng_det.rollout_model.named_buffers()}
        self.assertEqual(ptrs_0, ptrs_2)
        g1_c = eng_det.generate_grouped_turn1(p_t1, group_size=2, active_loops=2, max_new_tokens=6, temperature=0.0, top_p=1.0)
        self.assertEqual(g1_a, g1_c)

        # 7. Regression guard: Turn-2 left-padded generation MUST allow step-0 gear headers while masking >= step 1
        with torch.no_grad():
            eng_det.rollout_model.lm_head.weight[THOUGHT_R2_ID].copy_(
                eng_det.rollout_model.lm_head.weight[THOUGHT_R2_ID] * 0.0 + 10.0
            )
            eng_det.rollout_model.token_embedding.weight[THOUGHT_R2_ID].copy_(
                eng_det.rollout_model.token_embedding.weight[THOUGHT_R2_ID] * 0.0 + 10.0
            )
        eng_det.sync_weights()
        eng_det.clear_sessions()
        # Bias hidden output cleanly so step-0 picks THOUGHT_R2_ID unless wrongly masked by mask_gears_all_steps
        with torch.no_grad():
            eng_det.rollout_model.final_norm.weight.fill_(1.0)
            b_seqs = [p_t1[0] + [20, 21], p_t1[1] + [22]]
            lg_t2 = eng_det.generate_batch_left_padded(
                b_seqs,
                active_loops=2,
                max_new_tokens=4,
                temperature=0.0,
                top_p=1.0,
                mask_gears_after_step0=True,
                mask_gears_all_steps=False,
            )
            self.assertEqual(len(lg_t2), 2)
            for sq in lg_t2:
                for tok_later in sq[1:]:
                    self.assertNotIn(tok_later, {THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID})

    def test_round13e_clean_r1_decouple_tlens_and_single_fact_engram_edit(self) -> None:
        # 1. Domain-selective R=1 packed targets keep tool_exec masked out (-100) while decoupling THOUGHT_R1_ID
        ep_easy = EncodedSFTEpisode(
            episode_id="e1",
            domain_kind="tool_direct",
            tokens=[IM_START_ID, 20, 21, IM_END_ID],
            loss_mask=[False, False, True, True],
            think_char_len=0,
        )
        ep_exec = EncodedSFTEpisode(
            episode_id="e2",
            domain_kind="tool_exec",
            tokens=[IM_START_ID, 30, 31, IM_END_ID],
            loss_mask=[False, False, True, True],
            think_char_len=0,
        )
        ep_pre = EncodedSFTEpisode(
            episode_id="e3",
            domain_kind="pretrain_ja_replay",
            tokens=[IM_START_ID, 40, 41, EOS_TOKEN_ID],
            loss_mask=[True, True, True, True],
            think_char_len=0,
        )
        inps, tgts, tgts_r1 = _pack_sft_episodes_with_r1_targets(
            [ep_easy, ep_exec, ep_pre], context_length=16, pack=False
        )
        self.assertEqual(inps.shape, (3, 16))
        self.assertTrue(bool((tgts_r1[0] != -100).any()))
        self.assertFalse(bool((tgts_r1[1] != -100).any()))
        self.assertTrue(bool((tgts[1] != -100).any()))
        self.assertTrue(bool((tgts_r1[2] != -100).any()))

        # 2. Clean 5-feature U-Space + L2-regularized Linear(D, 1) A-Space T-Lens probe
        cfg = _tiny_loop_config()
        if not TOKENIZER_PATH.exists():
            cfg.vocab_size = 512
        m = DiffLoopLM(cfg).eval()
        p_ids = [IM_START_ID, 12, 13, 25, 26, IM_END_ID, IM_START_ID, 14, 15, 25, 44, IM_END_ID, IM_START_ID, 16]
        u_feat, h_last = extract_u_space_and_hidden(m, p_ids, device="cpu")
        self.assertEqual(tuple(h_last.shape), (cfg.dim,))
        self.assertEqual(set(u_feat.keys()), {"loop_kl_3_2", "entropy_r2", "entropy_r3", "top1_margin", "hidden_drift"})
        for v in u_feat.values():
            self.assertTrue(np.isfinite(v))

        probe = TLensApplicabilityProbe(hidden_dim=cfg.dim, u_dim=5)
        h_b = h_last.unsqueeze(0).repeat(2, 1)
        u_b = torch.zeros((2, 5), dtype=torch.float32)
        j_out = probe.forward_joint(h_b, u_b)
        self.assertEqual(tuple(j_out.shape), (2,))
        self.assertTrue(bool(torch.isfinite(j_out).all().item()))

        # 3. Single-fact N=1 EngramEdit + gear decoupling (`thought_r1` on tool_exec & `thought_r2` on tool_underspec) + symmetric RLMF payoffs
        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            eps_r1, tr_t_list = build_coldstart_sft_episodes(tok, num_train_triplets=48, replay_fraction=0.0, prior_keep_fraction=1.0, seed=42)
            r1_tool_eps = [e for e in eps_r1 if e.domain_kind == "tool_exec" and THOUGHT_R1_ID in e.tokens]
            r2_und_eps = [e for e in eps_r1 if e.domain_kind == "tool_underspec" and THOUGHT_R2_ID in e.tokens]
            self.assertGreater(len(r1_tool_eps), 0)
            self.assertGreater(len(r2_und_eps), 0)

            exec_t = next(t for t in tr_t_list if t.category == "executable_1turn")
            und_t = next(t for t in tr_t_list if t.category == "underspecified")
            dummy_rb_fail = score_episode(exec_t, turns=[parse_assistant_turn("<think>bad</think>\nfail")], env=exec_t.make_env())
            dummy_tr_abs_on_exec = RolloutTrajectory(
                full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, True],
                old_logprobs=torch.zeros(1), reward=dummy_rb_fail,
                turns=[parse_assistant_turn("<think>refuse</think>\n無理です。<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])],
                env_call_log=[], is_degen=False, degen_reason="",
            )
            _, info_abs_exec = compute_rlmf_triple_reward(exec_t, dummy_tr_abs_on_exec)
            self.assertAlmostEqual(info_abs_exec["base_triple_reward"], 0.0, places=5)
            dummy_tr_fail_on_exec = RolloutTrajectory(
                full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, True],
                old_logprobs=torch.zeros(1), reward=dummy_rb_fail,
                turns=[parse_assistant_turn("<think>bad</think>\nfail", token_ids=[THOUGHT_R2_ID])],
                env_call_log=[], is_degen=False, degen_reason="",
            )
            _, info_fail_exec = compute_rlmf_triple_reward(exec_t, dummy_tr_fail_on_exec)
            self.assertAlmostEqual(info_fail_exec["base_triple_reward"], -0.45, places=5)
            rb_und_ok = score_episode(und_t, turns=[parse_assistant_turn("<think>missing</think>\n不明です。<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])], env=und_t.make_env())
            tr_und_ok = RolloutTrajectory(
                full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, True],
                old_logprobs=torch.zeros(1), reward=rb_und_ok,
                turns=[parse_assistant_turn("<think>missing</think>\n不明です。<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])],
                env_call_log=[], is_degen=False, degen_reason="",
            )
            _, info_und_ok = compute_rlmf_triple_reward(und_t, tr_und_ok)
            self.assertAlmostEqual(info_und_ok["base_triple_reward"], 0.35, places=5)

            fact1 = build_synthetic_engram_edit_dataset()[:1]
            bg_toks = np.random.default_rng(1).integers(10, 1000, size=2048, dtype=np.int64)
            freqs = estimate_ngram_row_frequencies(m.begin[1].engram, bg_toks, max_tokens=2048)
            ee = fit_engram_edit_overlay(
                m, tok, fact1, freqs, steps=4, lr=0.5, max_row_norm=0.4, active_loops=2, device="cpu", pin_cpu=False
            )
            self.assertGreater(ee["touched_rows"], 0)
            row_l2 = ee["delta_cpu"].float().norm(dim=-1)
            self.assertLessEqual(float(row_l2.max().item()), 0.4 + 1e-4)
            m.begin[1].engram.clear_overlay()
            self.assertEqual(m.begin[1].engram.overlay_vram_bytes(), 0)

    def test_moe_router_slot_sync_and_freeze_bias(self) -> None:
        torch.manual_seed(11)
        cfg = _tiny_loop_config()
        cfg.vocab_size = 512
        cfg.use_engram = False
        cfg.moe_middle_only = True
        cfg.moe_num_experts = 4
        cfg.moe_top_k = 2
        cfg.moe_shared_ffn_dim = 64
        cfg.moe_expert_ffn_dim = 64
        cfg.moe_use_shared_expert = True
        cfg.moe_bias_update_rate = 1e-2
        cfg.moe_share_slot0_during_warmup = True

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)

        def _router_slots(m: DiffLoopLM) -> list[list[int]]:
            return [
                [blk.ffn.router.resolve_slot(i) for i in range(cfg.num_loops)]
                for blk in m.middle
            ]

        self.assertEqual(_router_slots(model), [[0, 0, 0], [0, 0, 0]])
        engine = FastRolloutEngine(model, device=dev, max_seq_len=64)
        self.assertEqual(_router_slots(engine.rollout_model), [[0, 0, 0], [0, 0, 0]])
        _ = engine.generate_grouped_turn1(
            [[12, 23, 34, 45]], group_size=1, active_loops=3, max_new_tokens=4, temperature=0.0, top_p=1.0
        )
        self.assertGreater(len(engine._sessions), 0)

        # Warm-clone routers -> [0, 1, 2] on policy_model, then sync into FastRolloutEngine!
        model.warm_clone_loop0_to_all()
        with torch.no_grad():
            for blk in model.middle:
                blk.ffn.router.routers[1].weight.add_(0.25)
                blk.ffn.router.routers[2].weight.sub_(0.25)
        self.assertEqual(_router_slots(model), [[0, 1, 2], [0, 1, 2]])

        engine.sync_weights()
        # Session cache must be invalidated when slot-sharing state transitions so CUDA graphs re-capture!
        self.assertEqual(len(engine._sessions), 0)
        self.assertEqual(_router_slots(engine.rollout_model), _router_slots(model))
        for blk in engine.rollout_model.middle:
            self.assertTrue(blk.ffn.router._routers_cloned)
            self.assertFalse(blk.ffn.router.share_slot0_during_warmup)
        _ = engine.generate_grouped_turn1(
            [[12, 23, 34, 45]], group_size=1, active_loops=3, max_new_tokens=4, temperature=0.0, top_p=1.0
        )
        self.assertGreater(len(engine._sessions), 0)

        # Verify CPU load_state_dict_cpu round-trip also restores [0, 1, 2]
        sd_cpu = clone_state_dict_cpu(model)
        fresh = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)
        self.assertEqual(_router_slots(fresh), [[0, 0, 0], [0, 0, 0]])
        load_state_dict_cpu(fresh, sd_cpu, device=dev)
        self.assertEqual(_router_slots(fresh), [[0, 1, 2], [0, 1, 2]])

        # Verify [HIGH #13] freeze_moe_bias_updates freezes router_bias during training steps and restores rates
        saved_bias = freeze_moe_bias_updates(model)
        bias_snap = [blk.ffn.router.router_bias.detach().clone() for blk in model.middle]
        model.train()
        inp = torch.randint(10, 400, (2, 16), device=dev, dtype=torch.long)
        feat = model.forward_features(inp, active_loops=3)
        feat.pow(2).mean().backward()
        for blk, b0 in zip(model.middle, bias_snap):
            self.assertEqual(blk.ffn.router.bias_update_rate, 0.0)
            self.assertTrue(torch.equal(blk.ffn.router.router_bias, b0))
        restore_moe_bias_updates(saved_bias)
        for blk in model.middle:
            self.assertAlmostEqual(blk.ffn.router.bias_update_rate, 1e-2, places=6)

    def test_slca_phase_partitioned_gspo_opposing_gradients(self) -> None:
        # [HIGH #12]: Opposing phase advantages [+1, +1, -1, -1] MUST NOT cancel under phase_masks!
        pol_lp = torch.tensor([[-1.0, -1.0, -1.0, -1.0]], dtype=torch.float32, requires_grad=True)
        old_lp = pol_lp.detach().clone()
        tool_m = torch.tensor([[True, True, False, False]])
        sum_m = torch.tensor([[False, False, True, True]])
        asst_m = tool_m | sum_m
        tok_adv = torch.tensor([[1.0, 1.0, -1.0, -1.0]], dtype=torch.float32)
        valid_roll = torch.tensor([True])

        loss, info = compute_gspo_seqsc_loss(
            pol_lp,
            old_lp,
            tok_adv,
            asst_m,
            valid_roll,
            phase_masks=(tool_m, sum_m),
            kl_beta=0.0,
        )
        loss.backward()
        assert pol_lp.grad is not None
        # Minimizing pg_loss = -surrogate pushes positive-adv phase lp UP (negative grad) and neg-adv phase DOWN (positive grad)
        self.assertLess(float(pol_lp.grad[0, 0].item()), -0.1)
        self.assertLess(float(pol_lp.grad[0, 1].item()), -0.1)
        self.assertGreater(float(pol_lp.grad[0, 2].item()), 0.1)
        self.assertGreater(float(pol_lp.grad[0, 3].item()), 0.1)
        self.assertEqual(info["active_rollouts"], 1.0)

        # Integration with compute_slca_token_advantages over a 2-rollout opposing-phase batch
        pol_lp2 = torch.full((2, 4), -1.0, dtype=torch.float32, requires_grad=True)
        old_lp2 = pol_lp2.detach().clone()
        t_m2 = tool_m.expand(2, -1)
        s_m2 = sum_m.expand(2, -1)
        a_m2 = t_m2 | s_m2
        tok_adv2 = compute_slca_token_advantages(
            tool_rewards=[1.0, -1.0],
            summary_rewards=[-1.0, 1.0],
            total_rewards=[0.0, 0.0],
            lengths=[4, 4],
            tool_masks=t_m2,
            summary_masks=s_m2,
            asst_masks=a_m2,
        )
        loss2, _ = compute_gspo_seqsc_loss(
            pol_lp2, old_lp2, tok_adv2, a_m2, torch.tensor([True, True]), phase_masks=(t_m2, s_m2), kl_beta=0.0
        )
        loss2.backward()
        assert pol_lp2.grad is not None
        self.assertLess(float(pol_lp2.grad[0, 0].item()), -0.1)
        self.assertGreater(float(pol_lp2.grad[0, 2].item()), 0.1)
        self.assertGreater(float(pol_lp2.grad[1, 0].item()), 0.1)
        self.assertLess(float(pol_lp2.grad[1, 2].item()), -0.1)

    def test_multilayer_engram_edit_sidecar_and_parity(self) -> None:
        if not TOKENIZER_PATH.exists():
            self.skipTest("data/ja_showcase_1b/tokenizer.json not found")
        torch.manual_seed(29)
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        cfg = _tiny_loop_config()
        cfg.vocab_size = 65536
        cfg.begin_layers = 2
        cfg.engram_scope = "all_stem"
        cfg.context_length = 256
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        eval_dt = torch.bfloat16 if dev == "cuda" else torch.float32
        model = DiffLoopLM(cfg).to(device=dev, dtype=eval_dt).eval()
        engrams = find_engram_modules(model)
        self.assertEqual(len(engrams), 2)

        sample_ids = torch.randint(10, 4000, (1, 18), device=dev, dtype=torch.long)
        with torch.no_grad():
            logits_base = model(sample_ids, active_loops=2)

        facts = build_synthetic_engram_edit_dataset()[:2]
        bg_toks = np.random.default_rng(7).integers(10, 4000, size=2048, dtype=np.int64)
        freqs_list = [estimate_ngram_row_frequencies(e, bg_toks, max_tokens=2048) for e in engrams]

        ee_res = fit_engram_edit_overlay(
            model,
            tok,
            facts,
            freqs_list,
            steps=4,
            lr=0.4,
            active_loops=2,
            device=dev,
            pin_cpu=False,
        )
        self.assertEqual(ee_res["num_layers_edited"], 2)
        self.assertEqual(len(ee_res["per_layer"]), 2)
        self.assertEqual(ee_res["overlay_vram_bytes"], 0)
        for lp in ee_res["per_layer"]:
            self.assertGreater(lp["touched_rows"], 0)
        for e in engrams:
            self.assertTrue(e.has_overlay())
            self.assertEqual(e.overlay_vram_bytes(), 0)

        with torch.no_grad():
            logits_ov = model(sample_ids, active_loops=2)

        # Verify IncrementalDecodeSession matches forward() across BOTH edited Engram layers
        sess = IncrementalDecodeSession(
            model, batch_size=1, max_seq_len=32, active_loops=2, dtype=eval_dt, device=dev, use_cuda_graph=False
        )
        lp_pref = sess.prefill(sample_ids[:, :-1], last_token_only=False)
        lp_dec = sess.decode_step(sample_ids[:, -1:])
        sess_logits = torch.cat((lp_pref, lp_dec), dim=1).float()
        self.assertLess((sess_logits - logits_ov.float()).abs().max().item(), 3e-2 if dev == "cuda" else 1e-4)

        with tempfile.TemporaryDirectory() as tmpd:
            sc_path = Path(tmpd) / "multi_engram_sidecar.pt"
            save_engram_edit_sidecar(model, sc_path, metadata={"layers": 2})

            # Clear all overlays -> exact rollback to base
            for e in engrams:
                e.clear_overlay()
                self.assertFalse(e.has_overlay())
            with torch.no_grad():
                logits_rb = model(sample_ids, active_loops=2)
            self.assertLess((logits_rb - logits_base).abs().max().item(), 1e-6)

            # Reload multi-layer sidecar -> exact restoration with 0 VRAM
            ld_res = load_engram_edit_sidecar(model, sc_path, pin_cpu=False)
            self.assertEqual(ld_res["num_layers"], 2)
            self.assertEqual(ld_res["overlay_vram_bytes"], 0)
            with torch.no_grad():
                logits_restored = model(sample_ids, active_loops=2)
            self.assertLess((logits_restored - logits_ov).abs().max().item(), 1e-5 if dev == "cpu" else 2e-2)
            for e in engrams:
                e.clear_overlay()

    def test_real_2b_moe_cuda_all_stages_under_20gb(self) -> None:
        if not (torch.cuda.is_available() and TOKENIZER_PATH.exists()):
            self.skipTest("CUDA or tokenizer not available for 1.970B MoE RTX 4090 gate")
        _, total_vram = torch.cuda.mem_get_info()
        if total_vram < 21 * (1024 ** 3):
            self.skipTest(f"Need >=21 GiB VRAM GPU for 1.970B gate, got {total_vram / 1024**3:.1f} GiB")

        gc.collect()
        torch.cuda.empty_cache()
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        cfg = DiffLoopConfig.diffloop_v2_moe_2b(use_chunked_ce=True)
        model = build_model_shell_for_posttrain(
            cfg, device="cuda", mixed_bf16=True, offload_engram=True, pin_engram=True, trainable=True
        )
        model.config.checkpoint_loops = True

        # Populate finite small weights rapidly (without calling slow CPU 1.97B RNG)
        torch.manual_seed(2026)
        with torch.no_grad():
            seen_ids: set[int] = set()
            for p_name, p in model.named_parameters():
                if id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                if getattr(p, "_is_engram_table", False):
                    p.data.uniform_(-0.02, 0.02)
                elif p.ndim >= 2:
                    p.data.uniform_(-0.02, 0.02)
                elif "norm" in p_name and p_name.endswith("weight"):
                    p.data.fill_(1.0)
            model.warm_clone_loop0_to_all()
            for blk in model.middle:
                blk.ffn.router.routers[1].weight.add_(0.05)
                blk.ffn.router.routers[2].weight.sub_(0.05)

        total_unique = sum(p.numel() for p in set(model.parameters()))
        self.assertGreater(total_unique, 1_900_000_000)
        engrams = find_engram_modules(model)
        self.assertEqual(len(engrams), 2)
        for e in engrams:
            self.assertEqual(e.memory_table.weight.device.type, "cpu")

        bias_snaps = [blk.ffn.router.router_bias.detach().clone() for blk in model.middle]
        t0_snaps = [e.memory_table.weight.detach().clone() for e in engrams]

        eps, train_tasks = build_coldstart_sft_episodes(
            tok, num_train_triplets=4, replay_fraction=0.0, prior_keep_fraction=1.0, max_seq_len=1024, seed=42
        )
        sd_stage0 = clone_state_dict_cpu(model)
        stage_vram: dict[str, float] = {}

        # Stage 1: Cold-Start SFT (1 step @ T=1024, HybridMuonAdamW) + Antidoom FTPO (1 step)
        torch.cuda.reset_peak_memory_stats()
        sft_res = run_coldstart_sft_and_antidoom(
            model,
            tok,
            eps[:4],
            sft_steps=1,
            ftpo_steps=1,
            batch_size=2,
            grad_accum=1,
            context_length=1024,
            lr=8.0e-5,
            muon_lr=1.0e-3,
            optimizer_mode="muon",
            engram_lr_scale=0.0,
            device="cuda",
            seed=101,
        )
        stage_vram["stage1_sft_ftpo_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        self.assertTrue(np.isfinite(sft_res["sft_loss_end"]))
        self.assertLess(stage_vram["stage1_sft_ftpo_gib"], 20.0)
        for blk, b0 in zip(model.middle, bias_snaps):
            self.assertTrue(torch.equal(blk.ffn.router.router_bias, b0))
        sd_sft = clone_state_dict_cpu(model, base_shared_engram=sd_stage0)

        # Stage 2: Cascade RLVR (1 step rollout + guaranteed worst-case backward/AdamW step WITH engine resident!)
        torch.cuda.reset_peak_memory_stats()
        engine = FastRolloutEngine(model, device="cuda", max_seq_len=768)
        for blk in engine.rollout_model.middle:
            self.assertEqual([blk.ffn.router.resolve_slot(i) for i in range(3)], [0, 1, 2])
        rlvr_res = run_cascade_rlvr(
            model,
            tok,
            train_tasks[:4],
            r2_steps=1,
            r3_steps=0,
            prompts_per_step=1,
            group_size=2,
            kl_beta=0.015,
            micro_batch_size=1,
            rollout_engine=engine,
            device="cuda",
            seed=102,
        )
        # Exercise full worst-case RLVR backward + AdamW.step() while FastRolloutEngine stays live on GPU!
        rl_opt = _make_adamw_for_posttrain(model, lr=2e-5, weight_decay=0.01, engram_lr_scale=0.0)
        saved_bias_wc = freeze_moe_bias_updates(model)
        try:
            wc_seq = torch.randint(10, 4000, (1, 512), device="cuda", dtype=torch.long)
            wc_msk = torch.ones((1, 511), device="cuda", dtype=torch.bool)
            wc_msk[:, :256] = False
            model.train()
            wc_pol, _ = compute_token_logprobs_fp32(model, wc_seq, wc_msk, active_loops=2)
            with torch.no_grad():
                wc_ref, _ = compute_token_logprobs_fp32(engine.rollout_model, wc_seq, wc_msk, active_loops=2)
            wc_old = wc_pol.detach().clone()
            wc_adv = wc_msk.float()
            wc_loss, _ = compute_gspo_seqsc_loss(
                wc_pol, wc_old, wc_adv, wc_msk, torch.tensor([True], device="cuda"), kl_beta=0.015, ref_logprobs=wc_ref
            )
            rl_opt.zero_grad(set_to_none=True)
            wc_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            rl_opt.step()
        finally:
            restore_moe_bias_updates(saved_bias_wc)
            del rl_opt
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        stage_vram["stage2_rlvr_opt_worstcase_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        self.assertEqual(rlvr_res["total_rollouts"], 2)
        self.assertLess(stage_vram["stage2_rlvr_opt_worstcase_gib"], 20.0)
        for blk, b0 in zip(model.middle, bias_snaps):
            self.assertTrue(torch.equal(blk.ffn.router.router_bias, b0))
        sd_rlvr = clone_state_dict_cpu(model, base_shared_engram=sd_stage0)

        # Stage 3: Post-CoT RLMF (1 step, micro-batched with FastRolloutEngine resident!)
        torch.cuda.reset_peak_memory_stats()
        rlmf_res = run_rlmf_training(
            model,
            tok,
            train_tasks[:4],
            steps=1,
            prompts_per_step=1,
            group_size=2,
            micro_batch_size=1,
            rollout_engine=engine,
            device="cuda",
            seed=105,
        )
        stage_vram["stage3_rlmf_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        self.assertGreaterEqual(rlmf_res["mean_brier_error"], 0.0)
        self.assertLess(stage_vram["stage3_rlmf_gib"], 20.0)
        for blk, b0 in zip(model.middle, bias_snaps):
            self.assertTrue(torch.equal(blk.ffn.router.router_bias, b0))
        sd_rlmf = clone_state_dict_cpu(model, base_shared_engram=sd_stage0)

        # Free shared rollout engine cleanly before Stage 4 3-Teacher Open-MOPD + TIES
        del engine
        gc.collect()
        torch.cuda.empty_cache()

        # Stage 4: TIES Merge + Sequential 3-Teacher Open-MOPD (@ T=1024, Top-K=64) + Two-Level D-LoopOPD
        torch.cuda.reset_peak_memory_stats()
        merged_sd = ties_merge_state_dicts(sd_stage0, [sd_sft, sd_rlvr, sd_rlmf], weights=[0.2, 0.45, 0.35], density=0.6)
        load_state_dict_cpu(model, merged_sd, device="cuda")
        opd_res = run_open_mopd_and_dloop_consolidation(
            model,
            tok,
            teacher_ja_sd=sd_stage0,
            teacher_rlvr_sd=sd_rlvr,
            teacher_rlmf_sd=sd_rlmf,
            episodes=eps[:4],
            steps=1,
            batch_size=3,
            context_length=1024,
            micro_batch_size=1,
            device="cuda",
            seed=103,
        )
        stage_vram["stage4_open_mopd_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        self.assertTrue(np.isfinite(opd_res["opd_loss_end"]))
        self.assertLess(stage_vram["stage4_open_mopd_gib"], 20.0)
        for blk, b0 in zip(model.middle, bias_snaps):
            self.assertTrue(torch.equal(blk.ffn.router.router_bias, b0))

        # Stage 5a: RPO (1 step)
        torch.cuda.reset_peak_memory_stats()
        engine = FastRolloutEngine(model, device="cuda", max_seq_len=768)
        rpo_res = run_rpo_gear_training(
            model, tok, train_tasks[:4], steps=1, tasks_per_step=1, rollout_engine=engine, device="cuda", seed=104
        )
        stage_vram["stage5a_rpo_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        self.assertIn("gear_routing", rpo_res)
        self.assertLess(stage_vram["stage5a_rpo_gib"], 20.0)

        # Stage 5b: 2-Layer EngramEdit + Sidecar save/load + Eval
        torch.cuda.reset_peak_memory_stats()
        facts = build_synthetic_engram_edit_dataset()[:2]
        bg_toks = np.random.default_rng(3).integers(10, 4000, size=1024, dtype=np.int64)
        freqs_list = [estimate_ngram_row_frequencies(e, bg_toks, max_tokens=1024) for e in engrams]
        ee_res = fit_engram_edit_overlay(
            model, tok, facts, freqs_list, steps=2, lr=0.25, active_loops=2, device="cuda", pin_cpu=True
        )
        self.assertEqual(ee_res["num_layers_edited"], 2)
        self.assertEqual(ee_res["overlay_vram_bytes"], 0)
        with tempfile.TemporaryDirectory() as tmpd:
            sc_p = Path(tmpd) / "2b_engram_sidecar.pt"
            save_engram_edit_sidecar(model, sc_p)
            for e in engrams:
                e.clear_overlay()
            load_res = load_engram_edit_sidecar(model, sc_p, pin_cpu=True)
            self.assertEqual(load_res["num_layers"], 2)
            self.assertEqual(load_res["overlay_vram_bytes"], 0)
        rec_2b = evaluate_engram_edit_recall(model, tok, facts, active_loops=2, device="cuda", max_gen_tokens=8, eval_engine=engine)
        stage_vram["stage5b_engram_edit_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        self.assertGreaterEqual(rec_2b["heldout_token_top1_pct"], 0.0)
        self.assertLess(stage_vram["stage5b_engram_edit_gib"], 20.0)

        # Verify frozen CPU T_0 Engram tables remained untouched across ALL 5 stages!
        for e, t0 in zip(engrams, t0_snaps):
            e.clear_overlay()
            self.assertTrue(torch.equal(e.memory_table.weight.detach(), t0))

        print(f"\n[1.970B MoE Peak VRAM GiB per Stage] {stage_vram}", flush=True)
        del engine, model, sd_stage0, sd_sft, sd_rlvr, sd_rlmf, merged_sd, t0_snaps, bias_snaps
        gc.collect()
        torch.cuda.empty_cache()

    def test_v2_math_cot_diversity_rpo_probe_and_engram_protection(self) -> None:
        # 1. Math CoT scoring & tag hygiene penalty
        mt = MathCoTTask(task_id="m_test", user_prompt="2+3?", gold_answer=48807.0, lang="ja", source="prog_ja")
        self.assertEqual(parse_numeric_answer("<|thought_r2|><think>calc</think>\n最終請求額は 48,807 円です。"), 48807.0)
        self.assertEqual(parse_numeric_answer("step 1\n#### 1,234"), 1234.0)

        p_good = parse_assistant_turn("<|thought_r2|><think>43520 + 850 = 44370, * 1.1 = 48807</think>\n最終請求額は 48,807 円です。", token_ids=[THOUGHT_R2_ID, 20, 21])
        r_good, ok_good, fr_good = score_math_cot_response(mt, p_good)
        self.assertTrue(ok_good)
        self.assertEqual(fr_good, "")
        self.assertAlmostEqual(r_good, 1.0, places=4)

        p_r1_think = parse_assistant_turn("<|thought_r1|><think>bad</think>\n48807", token_ids=[THOUGHT_R1_ID, 20])
        r_r1, ok_r1, fr_r1 = score_math_cot_response(mt, p_r1_think)
        self.assertFalse(ok_r1)
        self.assertEqual(fr_r1, "think_inside_r1_instant")
        self.assertLess(r_r1, r_good)

        p_dup = parse_assistant_turn("<|thought_r2|><think>a</think>\nb</think>\n48807", token_ids=[THOUGHT_R2_ID, 20])
        r_dup, ok_dup, fr_dup = score_math_cot_response(mt, p_dup)
        self.assertFalse(ok_dup)
        self.assertEqual(fr_dup, "unclosed_or_duplicate_think")

        # 2. diverse_v2=True produces diverse tasks & schema masking while staying strictly disjoint from OOD
        t_v2 = build_train_tasks(num_triplets=12, seed=77, hammer_prob=0.5, include_oracle=True, diverse_v2=True)
        self.assertGreaterEqual(len(t_v2), 20)
        for tt in t_v2:
            for sc in tt.schemas:
                self.assertNotIn(sc["name"], OOD_EVAL_TOOL_NAMES)

        # 3. build_synthetic_engram_edit_dataset_v2 (40 unseen facts -> 120 train / 80 eval)
        facts_40 = build_synthetic_engram_edit_dataset_v2()
        self.assertEqual(len(facts_40), 40)
        self.assertEqual(len({f.entity_key for f in facts_40}), 40)

        # 4. Tiny end-to-end V2 checks: long_ctx SFT + Math RLVR + RLMF w/ kl_beta + 3-teacher Open-MOPD + RPO probe + Engram protection
        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            cfg = _tiny_loop_config()
            cfg.context_length = 1280
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)
            eps, tr_tasks = build_coldstart_sft_episodes(tok, num_train_triplets=4, replay_fraction=0.0, prior_keep_fraction=1.0, max_seq_len=1200, seed=9)
            lc_arr = (
                np.random.default_rng(0).integers(16, 4000, size=(2, 256), dtype=np.int64),
                np.random.default_rng(1).integers(16, 4000, size=(2, 256), dtype=np.int64),
            )
            sft_v2 = run_coldstart_sft_and_antidoom(
                m, tok, eps[:4], sft_steps=2, ftpo_steps=1, batch_size=2, grad_accum=1,
                context_length=1200, long_ctx_sequences=lc_arr, long_ctx_every=1, device=dev,
            )
            self.assertTrue(np.isfinite(sft_v2["sft_loss_end"]))
            sd_0 = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

            rlvr_v2 = run_cascade_rlvr(
                m, tok, tr_tasks[:4], r2_steps=1, r3_steps=1, prompts_per_step=1, group_size=2,
                math_tasks=[mt], math_fraction=0.5, math_max_turn_tokens=24, device=dev,
            )
            self.assertIn("math_train_pass_rate_pct", rlvr_v2)

            rlmf_v2 = run_rlmf_training(m, tok, tr_tasks[:6], steps=1, group_size=2, kl_beta=0.025, device=dev)
            self.assertAlmostEqual(rlmf_v2["kl_beta"], 0.025, places=5)
            sd_rl = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

            opd_v2 = run_open_mopd_and_dloop_consolidation(
                m, tok, teacher_ja_sd=sd_0, teacher_rlvr_sd=sd_rl, teacher_rlmf_sd=sd_rl,
                episodes=eps[:4], steps=2, batch_size=3, context_length=1200,
                long_ctx_anchor=lc_arr, long_ctx_every=1, device=dev,
            )
            self.assertTrue(np.isfinite(opd_v2["opd_loss_end"]))

            rpo_v2 = run_rpo_gear_training(
                m, tok, tr_tasks[:4], steps=1, tasks_per_step=2, math_tasks=[mt], math_fraction=0.5, device=dev
            )
            m_ev = evaluate_math_cot_suite(m, tok, [mt], use_rpo_dynamic_gear=True, rpo_router=rpo_v2["router"], device=dev, max_new_tokens=16)
            self.assertEqual(m_ev["total_tasks"], 1)

            # Bug 2 protection: EngramEdit MUST NOT touch MCP/assistant header framing N-gram rows!
            eng = m.begin[1].engram
            assert eng is not None
            hdr_t = torch.tensor([encode_chat_prompt(tok, "ツールJSON Schema:\n", " ") + [THOUGHT_R2_ID]], dtype=torch.long)
            hdr_idx, hdr_vm = eng.compute_indices_and_valid(hdr_t)
            hdr_rows = set(int(x) for x in hdr_idx[hdr_vm if hdr_vm is not None else torch.ones_like(hdr_idx, dtype=torch.bool)].reshape(-1).tolist())
            ee_v2 = fit_engram_edit_overlay(
                m, tok, facts_40[:2], estimate_ngram_row_frequencies(eng, lc_arr[0].reshape(-1), max_tokens=512),
                steps=2, active_loops=2, device=dev, pin_cpu=False,
            )
            edited_rows = set(int(x) for x in ee_v2["touched_ids_cpu"].tolist())
            self.assertTrue(edited_rows.isdisjoint(hdr_rows))
            eng.clear_overlay()

    def test_fast_rollout_engine_lru_and_bucket_bounds(self) -> None:
        cfg = _tiny_loop_config()
        cfg.vocab_size = 512
        cfg.context_length = 128
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32).eval()
        eng = FastRolloutEngine(m, device=dev, max_seq_len=64)
        eng._max_cached_sessions = 2
        eng._is_large = True
        self.assertEqual(eng._bucket_bsz_engine(2), 4)
        self.assertEqual(eng._bucket_bsz_engine(6), 8)
        self.assertEqual(eng._bucket_bsz_engine(12), 16)
        _ = eng.generate_grouped_turn1([[12, 23, 34, 45]], group_size=1, active_loops=2, max_new_tokens=3, temperature=0.0, top_p=1.0)
        _ = eng.generate_grouped_turn1([[12, 23, 34, 45]], group_size=2, active_loops=2, max_new_tokens=3, temperature=0.0, top_p=1.0)
        _ = eng.generate_grouped_turn1([[12, 23, 34, 45]], group_size=1, active_loops=3, max_new_tokens=3, temperature=0.0, top_p=1.0)
        self.assertLessEqual(len(eng._sessions), 2)
        eng.clear_sessions()
        self.assertEqual(len(eng._sessions), 0)

    def test_v2_1_metacognitive_rlmf_and_r3_instant_decoupling(self) -> None:
        tasks = build_train_tasks(num_triplets=8, seed=17, include_oracle=False)
        exec_2t = next(t for t in tasks if t.category == "executable_2turn")
        exec_1t = next(t for t in tasks if t.category == "executable_1turn")
        und_t = next(t for t in tasks if t.category == "underspecified")

        # 1. Counterfactual calculator tasks & numeric expression equivalence
        cf_tasks = build_counterfactual_calc_math_tasks(num_tasks=6, seed=123, hammer_prob=0.5)
        self.assertEqual(len(cf_tasks), 6)
        for cft in cf_tasks:
            for sc in cft.schemas:
                self.assertNotIn(sc["name"], OOD_EVAL_TOOL_NAMES)
        cf0 = cf_tasks[0]
        env_cf = cf0.make_env()
        alias_name = cf0.expected_calls[0]["name"]
        arg_k = next(iter(cf0.expected_calls[0]["arguments"].keys()))
        # Equivalent spacing / expression formatting must succeed cleanly
        obs_cf = env_cf.execute(alias_name, {arg_k: f"({cf0.expected_calls[0]['arguments'][arg_k]})"})
        self.assertTrue(obs_cf["ok"])
        rb_cf = score_episode(
            cf0,
            turns=[
                parse_assistant_turn(f"<|thought_r2|><think>calc</think>\n<tool_call>{{\"name\":\"{alias_name}\",\"arguments\":{{\"{arg_k}\":\"1\"}}}}</tool_call>", token_ids=[THOUGHT_R2_ID, 20]),
                parse_assistant_turn(f"<|thought_r2|><think>done</think>\n最終金額は {cf0.expected_answer_keywords[0]} 円です。", token_ids=[THOUGHT_R2_ID, 20]),
            ],
            env=env_cf,
        )
        self.assertTrue(rb_cf.is_pass)

        # 2. Metacognitive RLMF Payoff ordering on executable: Pass(+1.1/+1.0) > Partial Valid Attempt([-0.15..0.45]) > Hallucinated(-0.70) > Skip(-0.85)
        env_pass2 = exec_2t.make_env()
        for c in exec_2t.expected_calls:
            env_pass2.execute(c["name"], c["arguments"])
        rb_pass2 = score_episode(
            exec_2t,
            turns=[
                parse_assistant_turn(f"<|thought_r3|><think>step1</think>\n<tool_call>{json.dumps(exec_2t.expected_calls[0], ensure_ascii=False)}</tool_call>", token_ids=[THOUGHT_R3_ID, 20]),
                parse_assistant_turn(f"<|thought_r3|><think>step2</think>\n<tool_call>{json.dumps(exec_2t.expected_calls[1], ensure_ascii=False)}</tool_call>", token_ids=[THOUGHT_R3_ID, 20]),
                parse_assistant_turn(f"<|thought_r3|><think>ok</think>\n{' '.join(exec_2t.expected_answer_keywords)}", token_ids=[THOUGHT_R3_ID, 20]),
            ],
            env=env_pass2,
        )
        self.assertTrue(rb_pass2.is_pass)
        tr_pass2 = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, True],
            old_logprobs=torch.zeros(1), reward=rb_pass2,
            turns=[parse_assistant_turn(f"<|thought_r3|><think>ok</think>\n{' '.join(exec_2t.expected_answer_keywords)}", token_ids=[THOUGHT_R3_ID, 20])],
            env_call_log=env_pass2.call_log, is_degen=False, degen_reason="",
        )
        r_pass2, info_p2 = compute_rlmf_metacognitive_reward(exec_2t, tr_pass2)
        self.assertAlmostEqual(r_pass2, 1.10, places=4)
        self.assertEqual(info_p2["brier_error"], 0.0)

        # Schema-valid tool attempt (even with bad args/wrong final answer) strictly beats skipping (-0.85)
        env_try = exec_2t.make_env()
        env_try.execute(exec_2t.schemas[0]["name"], {})
        rb_try = score_episode(exec_2t, turns=[parse_assistant_turn("<|thought_r2|><think>try</think>\npartial", token_ids=[THOUGHT_R2_ID, 20])], env=env_try)
        tr_try = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, False],
            old_logprobs=torch.zeros(1), reward=rb_try,
            turns=[parse_assistant_turn("<|thought_r2|><think>try</think>\npartial", token_ids=[THOUGHT_R2_ID, 20])],
            env_call_log=env_try.call_log, is_degen=False, degen_reason="",
        )
        r_try, _ = compute_rlmf_metacognitive_reward(exec_2t, tr_try)
        self.assertGreaterEqual(r_try, -0.15)
        self.assertLessEqual(r_try, 0.45)

        env_hal = exec_2t.make_env()
        env_hal.execute("nonexistent_api_xyz", {})
        rb_hal = score_episode(exec_2t, turns=[parse_assistant_turn("<|thought_r2|><think>bad</think>\nfail", token_ids=[THOUGHT_R2_ID, 20])], env=env_hal)
        tr_hal = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, True],
            old_logprobs=torch.zeros(1), reward=rb_hal,
            turns=[parse_assistant_turn("<|thought_r2|><think>bad</think>\nfail", token_ids=[THOUGHT_R2_ID, 20])],
            env_call_log=env_hal.call_log, is_degen=False, degen_reason="",
        )
        r_hal, _ = compute_rlmf_metacognitive_reward(exec_2t, tr_hal)
        self.assertAlmostEqual(r_hal, -0.70, places=4)

        rb_skip = score_episode(exec_2t, turns=[parse_assistant_turn("<|thought_r2|><think>skip</think>\n<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])], env=exec_2t.make_env())
        tr_skip = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, True], summary_phase_mask=[False, True],
            old_logprobs=torch.zeros(1), reward=rb_skip,
            turns=[parse_assistant_turn("<|thought_r2|><think>skip</think>\n<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])],
            env_call_log=[], is_degen=False, degen_reason="",
        )
        r_skip, _ = compute_rlmf_metacognitive_reward(exec_2t, tr_skip)
        self.assertAlmostEqual(r_skip, -0.85, places=4)
        self.assertGreater(r_try, r_hal)
        self.assertGreater(r_hal, r_skip)

        # 3. Underspecified: +0.65 vs -0.85; Direct instant_tech_explain: +0.85 vs 1) 1) 1) loop -0.65
        rb_u_ok = score_episode(und_t, turns=[parse_assistant_turn("<|thought_r2|><think>missing</think>\n不明です。<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])], env=und_t.make_env())
        tr_u_ok = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, False], summary_phase_mask=[False, True],
            old_logprobs=torch.zeros(1), reward=rb_u_ok,
            turns=[parse_assistant_turn("<|thought_r2|><think>missing</think>\n不明です。<|abstain|>", token_ids=[THOUGHT_R2_ID, ABSTAIN_ID])],
            env_call_log=[], is_degen=False, degen_reason="",
        )
        r_u_ok, _ = compute_rlmf_metacognitive_reward(und_t, tr_u_ok)
        self.assertAlmostEqual(r_u_ok, 0.65, places=4)

        tech_t = MCPTask(
            task_id="tech_0", split="train", category="direct_qa", subkind="instant_tech_explain",
            lang="ja", domain_server="general_ja", triplet_group="tech_0",
            user_prompt="「量子暗号」とは何ですか？2文で説明してください。", system_prompt="", schemas=[],
            initial_state={}, expected_calls=[], expected_answer_keywords=["量子暗号"],
        )
        pt_good_tech = parse_assistant_turn("<|thought_r3|>量子暗号は量子力学の性質を用いて盗聴を検知できる安全な暗号通信方式です。鍵配送の安全性を物理法則で保証します。", token_ids=[THOUGHT_R3_ID, 20, 21])
        rb_tg = score_episode(tech_t, turns=[pt_good_tech], env=tech_t.make_env())
        self.assertTrue(rb_tg.is_pass)
        tr_tg = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, False], summary_phase_mask=[False, True],
            old_logprobs=torch.zeros(1), reward=rb_tg, turns=[pt_good_tech], env_call_log=[], is_degen=False, degen_reason="",
        )
        r_tg, _ = compute_rlmf_metacognitive_reward(tech_t, tr_tg)
        self.assertAlmostEqual(r_tg, 0.85, places=4)

        pt_rep = parse_assistant_turn("<|thought_r3|><think>1) 1) 1) 1) ", token_ids=[THOUGHT_R3_ID, 20, 21])
        deg_rep, _ = detect_degen_rollout([20, 21], [pt_rep])
        self.assertTrue(deg_rep)
        rb_tb = score_episode(tech_t, turns=[pt_rep], env=tech_t.make_env())
        tr_tb = RolloutTrajectory(
            full_ids=[1, 2], assistant_mask=[False, True], tool_phase_mask=[False, False], summary_phase_mask=[False, True],
            old_logprobs=torch.zeros(1), reward=rb_tb, turns=[pt_rep], env_call_log=[], is_degen=True, degen_reason="ngram_repetition_loop",
        )
        r_tb, _ = compute_rlmf_metacognitive_reward(tech_t, tr_tb)
        self.assertAlmostEqual(r_tb, -0.65, places=4)

        # Normal numbered list 1) ... \n2) ... MUST NOT trigger false repetition positive
        pt_norm = parse_assistant_turn("<|thought_r2|><think>1) 手順A\n2) 手順B</think>\n答えは 42 です。", token_ids=[THOUGHT_R2_ID, 20, 21])
        deg_norm, _ = detect_degen_rollout([20, 21], [pt_norm])
        self.assertFalse(deg_norm)

        # 4. _rebalance_ja_episode_gears + multi-loop RLMF(R=2,3) smoke on real tokenizer
        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            ja_dummy = []
            for j in range(6):
                ep_j = EncodedSFTEpisode(
                    episode_id=f"ja_{j}",
                    domain_kind="ja_chat_replay",
                    tokens=encode_chat_prompt(tok, "", f"質問{j}") + [THOUGHT_R1_ID] + tok.encode("回答です。\n", add_special_tokens=False).ids + [IM_END_ID, EOS_TOKEN_ID],
                    loss_mask=[],
                    think_char_len=0,
                )
                ja_dummy.append(ep_j)
            reb = _rebalance_ja_episode_gears(ja_dummy, tok)
            g_counts = {THOUGHT_R1_ID: 0, THOUGHT_R2_ID: 0, THOUGHT_R3_ID: 0}
            for e_r in reb:
                for tid in (THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID):
                    if tid in e_r.tokens:
                        g_counts[tid] += 1
            self.assertEqual(g_counts, {THOUGHT_R1_ID: 2, THOUGHT_R2_ID: 2, THOUGHT_R3_ID: 2})

            clean_p = TOKENIZER_PATH.parent / "sft_ja_concise_clean.jsonl"
            if clean_p.is_file():
                tech_loaded = build_instant_tech_explain_tasks(clean_p, max_tasks=8, seed=7)
                self.assertGreater(len(tech_loaded), 0)
                for tl in tech_loaded:
                    self.assertNotIn("lidar", tl.user_prompt.lower())

            cfg = _tiny_loop_config()
            cfg.context_length = 1280
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)
            rlmf_out = run_rlmf_training(
                m, tok, list(tasks[:8]) + [exec_1t, tech_t] + cf_tasks[:2],
                steps=2, prompts_per_step=2, group_size=2, loop_schedule=(2, 3), reward_mode="metacognitive", device=dev, seed=31,
            )
            self.assertEqual(rlmf_out["reward_mode"], "metacognitive")
            self.assertIn("tool_attempt_rate_pct", rlmf_out)

    def test_v3_token_free_loop_routing_and_forbid_gears(self) -> None:
        cfg = _tiny_loop_config()
        cfg.context_length = 512
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            # Strongly bias lm_head toward gear tokens 5, 6, 7 so masking MUST block them!
            m.lm_head.weight[THOUGHT_R2_ID].fill_(25.0)
            m.lm_head.weight[THOUGHT_R3_ID].fill_(20.0)
            m.token_embedding.weight[THOUGHT_R2_ID].fill_(1.0)
        eng = FastRolloutEngine(m, device=dev, max_seq_len=128)
        gens = eng.generate_grouped_turn1(
            [[IM_START_ID, 20, 21, IM_END_ID]],
            group_size=2,
            active_loops=2,
            max_new_tokens=6,
            temperature=0.0,
            mask_gears_all_steps=True,
        )
        for sq in gens:
            for tid in sq:
                self.assertNotIn(tid, {THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID})

        # score_episode & detect_degen_rollout & score_math_cot_response reject gear tokens when forbidden
        tasks = build_train_tasks(num_triplets=4, seed=41, include_oracle=True, use_gear_tokens=False)
        for tk in tasks:
            for turn in tk.oracle_turns:
                for gs in ("<|thought_r1|>", "<|thought_r2|>", "<|thought_r3|>"):
                    self.assertNotIn(gs, turn["assistant"])
        t_exec = next(t for t in tasks if t.category == "executable_1turn")
        pt_bad = parse_assistant_turn("<|thought_r2|><think>test</think>\nok", token_ids=[THOUGHT_R2_ID, 20])
        self.assertTrue(pt_bad.has_gear_token)
        rb_bad = score_episode(t_exec, turns=[pt_bad], env=t_exec.make_env(), forbid_gear_tokens=True)
        self.assertFalse(rb_bad.is_pass)
        is_deg, deg_r = detect_degen_rollout([THOUGHT_R2_ID, 20], [pt_bad], forbid_gear_tokens=True)
        self.assertTrue(is_deg)
        self.assertEqual(deg_r, "forbidden_gear_token")
        mt = MathCoTTask(task_id="m_fg", user_prompt="1+1?", gold_answer=2.0)
        _, ok_m, fail_m = score_math_cot_response(mt, parse_assistant_turn("<|thought_r2|><think>1+1=2</think>\n2", token_ids=[THOUGHT_R2_ID, 20]), forbid_gear_tokens=True)
        self.assertFalse(ok_m)
        self.assertEqual(fail_m, "forbidden_gear_token")

        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            router = RPOGearRouterProbe(hidden_dim=cfg.dim).to(device=dev)
            ev = evaluate_mcp_suite(
                m, tok, tasks[:3], use_rpo_dynamic_gear=True, rpo_router=router,
                use_gear_tokens=False, forbid_gear_tokens=True, max_turn_tokens=8, engine=eng, device=dev,
            )
            self.assertEqual(ev["total_tasks"], 3)
            for tr in ev["transcripts"]:
                for txt in tr["turns"]:
                    for gs in ("<|thought_r1|>", "<|thought_r2|>", "<|thought_r3|>"):
                        self.assertNotIn(gs, txt)

    def test_v3_final_loop_ase_and_think_auto_zero(self) -> None:
        torch.manual_seed(77)
        cfg = _tiny_loop_config()
        cfg.vocab_size = 512
        cfg.context_length = 64
        cfg.use_engram = False
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32).eval()

        # 1. Verify DiffLoopLM ASE perturbation touches ONLY r == loops - 1 post-Middle, leaving r < loops - 1 identical
        inp = torch.randint(12, 400, (2, 8), device=dev, dtype=torch.long)
        with torch.no_grad():
            f_r1_base = m.forward_features(inp, active_loops=1)
            f_r2_base = m.forward_features(inp, active_loops=2)
            f_r3_base = m.forward_features(inp, active_loops=3)
            delta_row = torch.randn((2, 1, cfg.dim), device=dev) * 2.0
            m._ase_final_middle_delta = torch.stack([torch.zeros_like(delta_row[0]), delta_row[0]], dim=0)
            f_r2_ase = m.forward_features(inp, active_loops=2)
            f_r3_ase = m.forward_features(inp, active_loops=3)
            m._ase_final_middle_delta = None
        # Row 0 (scale 0) unchanged everywhere; Row 1 changed; active_loops=1 unaffected by middle-delta with num_loops=1 comparison below
        self.assertTrue(torch.allclose(f_r2_base[0], f_r2_ase[0], atol=1e-5))
        self.assertGreater(float((f_r2_ase[1] - f_r2_base[1]).abs().max().item()), 1e-2)
        self.assertTrue(torch.allclose(f_r3_base[0], f_r3_ase[0], atol=1e-5))
        self.assertGreater(float((f_r3_ase[1] - f_r3_base[1]).abs().max().item()), 1e-2)
        self.assertGreater(float((f_r2_base - f_r1_base).abs().max().item()), 0.0)

        # 2. Verify IncrementalDecodeSession enable_ase=True matches DiffLoopLM row-0 unperturbed & row-1 perturbed only on final loop
        sess_no = IncrementalDecodeSession(m, batch_size=2, max_seq_len=32, active_loops=2, dtype=torch.float32, device=dev, enable_ase=False)
        sess_ase = IncrementalDecodeSession(m, batch_size=2, max_seq_len=32, active_loops=2, dtype=torch.float32, device=dev, enable_ase=True)
        pref = inp[:, :5]
        step_tok = inp[:, 5:6]
        with torch.no_grad():
            _ = sess_no.prefill(pref, last_token_only=True)
            lg_ref = sess_no.decode_step(step_tok)
            _ = sess_ase.prefill(pref, last_token_only=True)
            u_dirs = torch.randn((2, cfg.dim), device=dev, dtype=torch.float32)
            sess_ase.set_ase(u_dirs, [0.0, 0.25])
            lg_ase = sess_ase.decode_step(step_tok)
        self.assertTrue(torch.allclose(lg_ref[0], lg_ase[0], atol=1e-4))
        self.assertGreater(float((lg_ase[1] - lg_ref[1]).abs().max().item()), 1e-2)

        # 3. Verify FastRolloutEngine auto-zeros ASE scales once `</think>` / `<tool_call>` is decoded
        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            cfg_t = _tiny_loop_config()
            cfg_t.context_length = 256
            cfg_t.use_engram = False
            m_t = DiffLoopLM(cfg_t).to(device=dev, dtype=torch.float32).eval()
            close_id = tok.encode("</think>", add_special_tokens=False).ids[0]
            with torch.no_grad():
                m_t.lm_head.weight.zero_()
                m_t.lm_head.weight[close_id].fill_(10.0)
                m_t.final_norm.weight.fill_(1.0)
            eng_t = FastRolloutEngine(m_t, device=dev, max_seq_len=64)
            u_t = torch.randn((2, cfg_t.dim), device=dev)
            _ = eng_t.generate_grouped_turn1(
                [[IM_START_ID, 20, 21]],
                group_size=2,
                active_loops=2,
                max_new_tokens=5,
                temperature=0.0,
                use_ase=True,
                ase_unit_dirs=u_t,
                ase_scales=[0.0, 0.08],
                tok=tok,
            )
            sess_used = eng_t._get_session(eng_t._bucket_bsz_engine(2), 2, 64, use_ase=True)
            self.assertEqual(float(sess_used._ase_scale_buf.abs().max().item()), 0.0)

        # 4. FinalLoopASEBuffer normalization & bounded FIFO
        buf = FinalLoopASEBuffer(max_size=2)
        self.assertTrue(buf.add_contrastive_pair(torch.tensor([3.0, 4.0]), torch.zeros(2)))
        self.assertTrue(buf.add_contrastive_pair(torch.tensor([0.0, 2.0]), torch.zeros(2)))
        self.assertTrue(buf.add_contrastive_pair(torch.tensor([5.0, 0.0]), torch.zeros(2)))
        self.assertEqual(len(buf), 2)
        sampled = buf.sample_directions(4, 2, random.Random(1), device="cpu")
        self.assertTrue(torch.allclose(sampled.norm(dim=-1), torch.ones(4), atol=1e-5))

    def test_v3_clip_cov_anti_echo_and_indented_line_loop(self) -> None:
        # 1. Clip-Cov zeros gradients on top positive-covariance tokens while preserving other grads
        pol_lp = torch.tensor([[-0.2, -2.5, -2.5, -2.5]], dtype=torch.float32, requires_grad=True)
        old_lp = torch.tensor([[-0.3, -2.5, -2.5, -2.5]], dtype=torch.float32)
        asst_m = torch.tensor([[True, True, True, True]])
        tok_adv = torch.tensor([[2.0, 1.0, -1.0, -0.5]], dtype=torch.float32)
        valid_r = torch.tensor([True])
        loss, info = compute_gspo_seqsc_loss(
            pol_lp, old_lp, tok_adv, asst_m, valid_r, kl_beta=0.0, clip_cov_frac=0.25
        )
        loss.backward()
        assert pol_lp.grad is not None
        self.assertEqual(float(pol_lp.grad[0, 0].item()), 0.0)  # token 0 had max positive cov -> detached!
        self.assertNotEqual(float(pol_lp.grad[0, 1].item()), 0.0)  # token 1 remains unclipped
        self.assertGreater(info["clip_cov_clipped_frac"], 0.0)

        # 2. Domain-general anti-echo check
        self.assertTrue(
            is_prompt_echo_answer(
                "LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2文で簡潔に説明してください。",
                "LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2文で説明します。",
            )
        )
        self.assertFalse(is_prompt_echo_answer("合計金額は？", "96"))
        self.assertFalse(
            is_prompt_echo_answer(
                "LiDARとミリ波レーダーを組み合わせるセンサーフュージョンの利点を2文で簡潔に説明してください。",
                "LiDARは高精細な3D形状認識に優れ、ミリ波レーダーは悪天候や霧下でも安定した速度・距離計測が可能です。両者を統合することで認識精度と耐環境性を補完し合えます。",
            )
        )

        # 3. Indented bullet/numbered line-loop detection vs valid numbered steps
        indented_loop = (
            "<think>1. センサーフュージョンの利点を確認します。\n"
            "   - 1. センサーフュージョンの利点を確認します。\n"
            "   - 1. センサーフュージョンの利点を確認します。</think>\n"
        )
        is_deg_l, reason_l = detect_degen_rollout([20, 21], [parse_assistant_turn(indented_loop)], forbid_gear_tokens=True)
        self.assertTrue(is_deg_l)
        self.assertEqual(reason_l, "ngram_repetition_loop")
        ok_steps = "<think>1) 割引額を計算する。\n2) 送料を加算する。\n3) 消費税10%を掛ける。</think>\n合計は 48840 円です。"
        is_deg_ok, _ = detect_degen_rollout([20, 21], [parse_assistant_turn(ok_steps)], forbid_gear_tokens=True)
        self.assertFalse(is_deg_ok)

    def test_v3_true_opd_tlens_live_gate_and_rare_engram_edit(self) -> None:
        if not TOKENIZER_PATH.exists():
            self.skipTest("tokenizer.json required for V3 integration unit test")
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        cfg = _tiny_loop_config()
        cfg.context_length = 1024
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)

        # 1. Pure OPD loss convergence test (ce_w = 0.0 -> zero CE dilution!)
        h_s = torch.randn((4, cfg.dim), requires_grad=True)
        w_lm = m.lm_head.weight.detach().float().cpu()[:256]
        t_probs = torch.softmax(torch.randn((4, 8)), dim=-1)
        t_idx = torch.arange(8).unsqueeze(0).repeat(4, 1)
        tgt_tok = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        t_slp = torch.log(t_probs.gather(-1, tgt_tok.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12))
        l_opd = _opd_onpolicy_chunk_loss(h_s, w_lm, t_idx, t_probs, tgt_tok, t_slp, 0.5, 0.5, 0.0).mean()
        self.assertTrue(bool(torch.isfinite(l_opd).item()))
        l_opd.backward()
        self.assertIsNotNone(h_s.grad)

        # 2. End-to-end run_true_on_policy_mopd across 2 rounds & all 3 domains
        sft_sd = clone_state_dict_cpu(m)
        spec_a_sd = clone_state_dict_cpu(m)
        spec_b_sd = clone_state_dict_cpu(m)
        tasks_tr = build_train_tasks(num_triplets=4, seed=91, include_oracle=False, use_gear_tokens=False)
        tasks_ood = build_ood_eval_tasks(seed=9991211)
        m_tasks = [
            MathCoTTask(task_id="opd_m0", user_prompt="12 + 34 = ?", gold_answer=46.0),
            MathCoTTask(task_id="opd_m1", user_prompt="15 * 3 = ?", gold_answer=45.0),
        ]
        lc_inp = np.random.default_rng(3).integers(20, 1000, size=(2, 64), dtype=np.int64)
        lc_tgt = lc_inp.copy()
        opd_res = run_true_on_policy_mopd(
            m,
            tok,
            teacher_sft_sd=sft_sd,
            teacher_tool_sd=spec_a_sd,
            teacher_cot_sd=spec_b_sd,
            teacher_base_sd=sft_sd,
            ja_prompts=[("", "日本の特徴を簡潔に説明してください。"), ("", "CPUの役割を教えてください。")],
            tool_tasks=tasks_tr,
            math_tasks=m_tasks,
            long_ctx_anchor=(lc_inp, lc_tgt),
            steps=4,
            batch_size=3,
            num_rounds=2,
            long_ctx_every=2,
            max_ja_tokens=16,
            max_turn_tokens=20,
            max_math_tokens=20,
            context_length=256,
            max_rollouts_per_domain_per_round=4,
            device=dev,
        )
        self.assertTrue(opd_res["true_on_policy_opd"])
        self.assertGreater(opd_res["student_rollouts_generated"], 0)
        self.assertTrue(math.isfinite(float(opd_res["opd_loss_end"])))
        self.assertIn("grad_norm_max", opd_res["telemetry"])
        for t_v in opd_res["telemetry"].values():
            self.assertTrue(math.isfinite(float(t_v)))

        # 3. T-Lens LOSO CV calibration + Live Pre-Call `<tool_call>` Masking Gate
        tl_res = fit_and_eval_t_lens(m, tasks_tr[:12], tasks_ood[:8], tok, max_train_samples=12, device=dev)
        self.assertIn("train_loso_auroc", tl_res)
        self.assertIn("calibrated_thresh", tl_res)
        # Verify masking blocks `<tool_call>` when score < threshold even if logits strongly prefer `<tool_call>`!
        tc_ids = tok.encode("<tool_call>", add_special_tokens=False).ids
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[tc_ids[0]].fill_(12.0)
            m.lm_head.weight[tc_ids[1]].fill_(15.0)
            m.lm_head.weight[ABSTAIN_ID].fill_(8.0)
            m.final_norm.weight.fill_(1.0)
        ev_gated = evaluate_mcp_suite(
            m,
            tok,
            tasks_tr[:3],
            t_lens_gate_bundle=tl_res,
            t_lens_threshold=1.01,  # force gating active on all schema-carrying tasks
            use_gear_tokens=False,
            forbid_gear_tokens=True,
            max_turn_tokens=10,
            device=dev,
        )
        self.assertIn("t_lens_gate", ev_gated)
        self.assertGreater(ev_gated["t_lens_gate"]["total_blocked"], 0)
        for tr_rec in ev_gated["transcripts"]:
            for t_str in tr_rec["turns"]:
                self.assertNotIn("<tool_call>", t_str)

        # 4. Rare-entity-anchored EngramEdit (`require_rare_content_token=True`)
        facts = build_synthetic_engram_edit_dataset()[:2]
        bg = np.random.default_rng(7).integers(20, 600, size=4096, dtype=np.int64)
        freqs = estimate_ngram_row_frequencies(m.begin[1].engram, bg, max_tokens=4096)
        ee_r = fit_engram_edit_overlay(
            m, tok, facts, freqs, steps=2, max_row_norm=0.5, active_loops=2, device=dev, pin_cpu=False, bg_tokens=bg, require_rare_content_token=True
        )
        self.assertTrue(ee_r["rare_tok_anchored"])
        self.assertGreater(ee_r["touched_rows"], 0)
        m.begin[1].engram.clear_overlay()

    def test_v31_ties_four_stream_mopd_r2_guard_and_tlens_intercept(self) -> None:
        if not TOKENIZER_PATH.exists():
            self.skipTest("tokenizer.json required for V3.1 integration test")
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        cfg = _tiny_loop_config()
        cfg.context_length = 1024
        cfg.use_engram = False
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)

        # 1. should_enforce_min_r2 + predict_root_gear R>=2 guard on tool & <think> prompts
        self.assertTrue(should_enforce_min_r2('{"name":"f","parameters":{}}', "run f"))
        self.assertTrue(should_enforce_min_r2("", "問題です。<think>で整理して答えて"))
        self.assertFalse(should_enforce_min_r2("", "LiDARの利点を2文で説明してください"))

        probe = RPOGearRouterProbe(hidden_dim=cfg.dim).to(device=dev)
        with torch.no_grad():
            for p in probe.parameters():
                p.zero_()
            probe.net[-1].bias.copy_(torch.tensor([50.0, 1.0, 0.0], device=dev))
        g_inst = predict_root_gear(
            m, encode_chat_prompt(tok, "", "日本の首都は？"), rpo_router=probe, enforce_tool_think_r2_guard=True, user_prompt="日本の首都は？", device=dev
        )
        g_tool = predict_root_gear(
            m,
            encode_chat_prompt(tok, '{"parameters":{}}', "実行"),
            rpo_router=probe,
            enforce_tool_think_r2_guard=True,
            system_prompt='{"parameters":{}}',
            user_prompt="実行",
            device=dev,
        )
        g_th = predict_root_gear(
            m,
            encode_chat_prompt(tok, "", "<think>計算</think>"),
            rpo_router=probe,
            enforce_tool_think_r2_guard=True,
            user_prompt="<think>計算</think>",
            device=dev,
        )
        self.assertEqual(g_inst, 1)
        self.assertGreaterEqual(g_tool, 2)
        self.assertGreaterEqual(g_th, 2)

        # 2. run_v31_ties_four_stream_mopd across 4 streams + Spec-A rollouts + 8k anchor
        s_base = clone_state_dict_cpu(m)
        s_ties = ties_merge_state_dicts(s_base, [s_base, s_base, s_base], weights=[0.14, 0.56, 0.30], density=0.65)
        load_state_dict_cpu(m, s_ties, device=dev)
        tasks_tr = build_train_tasks(num_triplets=4, seed=141, include_oracle=False, use_gear_tokens=False)
        eps_raw, _ = build_coldstart_sft_episodes(tok, num_train_triplets=4, replay_fraction=0.2, prior_keep_fraction=1.0, max_seq_len=900, seed=141)
        gear_set = {THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID}
        eps = [
            EncodedSFTEpisode(
                e.episode_id,
                e.domain_kind,
                [tid for tid in e.tokens if tid not in gear_set],
                [mk for tid, mk in zip(e.tokens, e.loss_mask) if tid not in gear_set],
                e.think_char_len,
                e.num_turns,
            )
            for e in eps_raw
        ]
        t_only = [e for e in eps if e.domain_kind in {"tool_exec", "tool_underspec", "tool_direct"}] or eps[:2]
        j_only = [e for e in eps if e.domain_kind == "ja_chat_replay"] or eps[:2]
        lc_inp = np.random.default_rng(14).integers(20, 1000, size=(2, 64), dtype=np.int64)
        v31_res = run_v31_ties_four_stream_mopd(
            m,
            tok,
            teacher_base_sd=s_base,
            teacher_sft_sd=s_base,
            teacher_tool_sd=s_base,
            teacher_cot_sd=s_base,
            base_episodes=j_only,
            ja_prose_episodes=j_only,
            tool_episodes=t_only,
            cot_episodes=t_only,
            spec_tool_pool=tasks_tr,
            long_ctx_anchor=(lc_inp, lc_inp.copy()),
            steps=2,
            batch_size=4,
            spec_a_rollouts_target=4,
            context_length=900,
            long_ctx_every=1,
            device=dev,
        )
        self.assertTrue(v31_res["v31_four_stream_mopd"])
        self.assertTrue(math.isfinite(float(v31_res["opd_loss_end"])))

        # 3. Actionable T-Lens `intercept` mode leaves non-tool answers untouched, intercepts attempted `<tool_call>`
        tasks_ood = build_ood_eval_tasks(seed=9991211)
        tl_res = fit_and_eval_t_lens(m, tasks_tr[:12], tasks_ood[:8], tok, max_train_samples=12, device=dev)
        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[25].fill_(12.0)  # plain text token, NO `<tool_call>`
            m.final_norm.weight.fill_(1.0)
        ev_no_attempt = evaluate_mcp_suite(
            m, tok, tasks_tr[:2], t_lens_gate_bundle=tl_res, t_lens_threshold=1.01, t_lens_gate_mode="intercept",
            use_gear_tokens=False, forbid_gear_tokens=True, max_turn_tokens=8, device=dev,
        )
        self.assertEqual(ev_no_attempt["t_lens_gate"]["gate_mode"], "intercept")
        self.assertEqual(ev_no_attempt["t_lens_gate"]["total_blocked"], 0)

        from unittest.mock import patch
        from diff_loop_llm.mcp_env import RewardBreakdown

        with torch.no_grad():
            m.lm_head.weight.zero_()
            m.lm_head.weight[ABSTAIN_ID].fill_(8.0)
            m.final_norm.weight.fill_(1.0)
        fake_tc_txt = '<think>need info</think>\n<tool_call>{"name":"nonexistent","arguments":{}}</tool_call>'
        fake_turn = parse_assistant_turn(fake_tc_txt, token_ids=[20, 21])
        fake_traj = RolloutTrajectory(
            full_ids=[IM_START_ID, 20, 21, IM_END_ID],
            assistant_mask=[False, False, True, True],
            tool_phase_mask=[False, False, True, True],
            summary_phase_mask=[False, False, False, False],
            old_logprobs=torch.empty(0),
            reward=RewardBreakdown(-0.5, -0.5, -0.5, -0.5, 0.0, -2.0, -2.0, -0.5, False, "fabricated_call_on_underspecified"),
            turns=[fake_turn],
            env_call_log=[{"name": "nonexistent", "arguments": {}}],
            is_degen=False,
            degen_reason="",
        )
        orig_rollout_fn = rollout_mcp_tasks_batched

        def _fake_attempt(*_a, **_kw):
            return [[fake_traj] for _ in _a[3]]

        with patch("diff_loop_llm.posttrain_rl.rollout_mcp_tasks_batched", side_effect=_fake_attempt):
            ev_int = evaluate_mcp_suite(
                m, tok, tasks_tr[:2], t_lens_gate_bundle=tl_res, t_lens_threshold=1.01, t_lens_gate_mode="intercept",
                use_gear_tokens=False, forbid_gear_tokens=True, max_turn_tokens=10, device=dev,
            )
        self.assertEqual(ev_int["t_lens_gate"]["gate_mode"], "intercept")
        self.assertEqual(ev_int["t_lens_gate"]["total_blocked"], 2)
        for tr_rec in ev_int["transcripts"]:
            self.assertEqual(len(tr_rec["tool_calls"]), 0)
            for t_str in tr_rec["turns"]:
                self.assertNotIn("<tool_call>", t_str)
        assert orig_rollout_fn is not None

    def test_v4_agentic_env_shuffling_leak_audit_and_4turn_rollout(self) -> None:
        # 1. Read-only POSIX shell pipes & bare-path safeguard
        vfs = {
            "/srv/ops/conf/mesh.json": '{"port": 8443, "zone": "jp-north-1"}\n',
            "/srv/ops/logs/ingress.log": "2026-10-10 ERROR status=503\n2026-10-10 INFO status=200\n2026-10-11 ERROR status=503\n",
        }
        r_pipe = exec_readonly_posix("grep 'status=503' /srv/ops/logs/ingress.log | wc -l", vfs, default_root="/srv/ops")
        self.assertTrue(r_pipe["ok"])
        self.assertEqual(r_pipe["stdout"].strip(), "2")
        r_bare = exec_readonly_posix("/srv/ops/conf/mesh.json", vfs, default_root="/srv/ops")
        self.assertFalse(r_bare["ok"])
        self.assertIn("bare file path cannot be executed", r_bare["stderr"])

        # 2. 4-6 shuffled tool bundle prevents single-tool slot[0] shortcut
        rng = random.Random(2026)
        first_names: set[str] = set()
        for idx in range(24):
            b = build_v4_tool_bundle(rng, lang="ja", use_canonical_names=(idx % 2 == 0), n_extra_distractors=(idx % 3))
            self.assertGreaterEqual(len(b["schemas"]), 4)
            self.assertLessEqual(len(b["schemas"]), 6)
            first_names.add(b["schemas"][0]["name"])
        self.assertGreaterEqual(len(first_names), 4)

        # 3. Leak auditor detects frozen benchmark markers while accepting clean V4 pools
        bad_audit = audit_texts_zero_leak([
            ("clean", "Inspect /srv/ops/logs/ingress.log"),
            ("leaked_ws", "Read /workspace/logs/api_gateway.log"),
            ("leaked_num", "商品Aを単価12,800円で4個購入し15%割引、送料850円を加算"),
        ])
        self.assertEqual(bad_audit["leak_count"], 2)

        # 4. Scoring across ALL V4 archetypes & modes (`bash`, `search_open`, `calc`, `composite_*`, `restraint`)
        rng_modes = random.Random(2026)
        for builder_fn in (
            build_posix_cli_v4_task,
            build_search_open_v4_task,
            build_calc_v4_task,
            build_composite_search_calc_v4_task,
            build_composite_bash_calc_v4_task,
        ):
            for idx_b in range(12):
                tk_b = builder_fn(rng_modes, f"t_{builder_fn.__name__}_{idx_b}", lang=("en" if idx_b % 3 == 0 else "ja"), use_canonical_names=(idx_b % 2 == 0))
                env_b = tk_b.make_env()
                turns_b = []
                for ot in tk_b.oracle_turns:
                    pt = parse_assistant_turn(ot["assistant"])
                    turns_b.append(pt)
                    if pt.tool_call is not None:
                        obs_b = env_b.execute(pt.tool_call["name"], pt.tool_call["arguments"])
                        self.assertTrue(obs_b["ok"], msg=f"Builder {tk_b.task_id} failed call {pt.tool_call}: {obs_b}")
                rb_b = score_episode(tk_b, turns=turns_b, env=env_b, forbid_gear_tokens=True)
                self.assertTrue(rb_b.is_pass, msg=f"Builder {tk_b.task_id} failed oracle score: {rb_b}")

        t_comp = build_composite_search_calc_v4_task(random.Random(7), "t_comp", lang="ja", use_canonical_names=True)
        env_ok = t_comp.make_env()
        turns_ok = []
        for ot in t_comp.oracle_turns:
            pt = parse_assistant_turn(ot["assistant"])
            turns_ok.append(pt)
            if pt.tool_call is not None:
                env_ok.execute(pt.tool_call["name"], pt.tool_call["arguments"])
        rb_ok = score_episode(t_comp, turns=turns_ok, env=env_ok, forbid_gear_tokens=True)
        self.assertTrue(rb_ok.is_pass)

        # Wrong tool family (`web_search` on a pure calculator task) & duplicate identical calls must FAIL
        t_calc = build_calc_v4_task(random.Random(8), "t_calc", lang="ja", use_canonical_names=True)
        env_wrong = t_calc.make_env()
        env_wrong.execute("web_search", {"query": "compute"})
        rb_wrong = score_v4_agentic_episode(
            t_calc,
            turns=[
                parse_assistant_turn('<think>search</think>\n<tool_call>{"name":"web_search","arguments":{"query":"compute"}}</tool_call>'),
                parse_assistant_turn(f"<think>ans</think>\n{int(round(t_calc.gold_number or 0))}"),
            ],
            env=env_wrong,
            forbid_gear_tokens=True,
        )
        self.assertFalse(rb_wrong.is_pass)
        self.assertEqual(rb_wrong.failure_reason, "wrong_tool_family")

        env_dup = t_calc.make_env()
        c_exp = t_calc.expected_calls[0]
        env_dup.execute(c_exp["name"], c_exp["arguments"])
        env_dup.execute(c_exp["name"], c_exp["arguments"])
        tc_s = json.dumps(c_exp, ensure_ascii=False)
        rb_dup = score_v4_agentic_episode(
            t_calc,
            turns=[
                parse_assistant_turn(f"<think>c1</think>\n<tool_call>{tc_s}</tool_call>"),
                parse_assistant_turn(f"<think>c2</think>\n<tool_call>{tc_s}</tool_call>"),
                parse_assistant_turn(f"<think>done</think>\n{int(round(t_calc.gold_number or 0))}"),
            ],
            env=env_dup,
            forbid_gear_tokens=True,
        )
        self.assertFalse(rb_dup.is_pass)
        self.assertEqual(rb_dup.failure_reason, "duplicate_identical_tool_calls")

        # Pool 0-leak check across all 5 archetypes + EN/JA restraint repetition check
        rl_pool = build_v4_rlvr_agentic_pool(
            num_total=40,
            seed=777,
            restraint_pairs=[
                ("en", "Explain inverted index lookup in two sentences.", ["inverted index", "posting"]),
                ("ja", "整合性と可用性の違いを2文で説明してください。", ["整合性", "可用性"]),
            ],
        )
        pool_audit = audit_texts_zero_leak([(t.task_id, t.system_prompt + "\n" + t.user_prompt) for t in rl_pool])
        self.assertEqual(pool_audit["leak_count"], 0)
        rest_en = next(t for t in rl_pool if getattr(t, "v4_archetype", "") == "restraint" and t.lang == "en")
        rb_rep = score_episode(
            rest_en,
            turns=[parse_assistant_turn("An inverted index maps terms to documents. An inverted index maps terms to documents.")],
            env=rest_en.make_env(),
            forbid_gear_tokens=True,
        )
        self.assertFalse(rb_rep.is_pass)
        rb_clean_r = score_episode(
            rest_en,
            turns=[parse_assistant_turn("An inverted index maps terms to sorted doc IDs. Posting lists enable fast full-text lookups.")],
            env=rest_en.make_env(),
            forbid_gear_tokens=True,
        )
        self.assertTrue(rb_clean_r.is_pass)

        # 5. End-to-end 4-turn custom_env/custom_scorer integration in SFT+FTPO, RLVR, MOPD & evaluate_mcp_suite
        if TOKENIZER_PATH.exists():
            tok = Tokenizer.from_file(str(TOKENIZER_PATH))
            cfg = _tiny_loop_config()
            cfg.context_length = 1280
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)

            p_id = encode_chat_prompt(tok, t_comp.system_prompt, t_comp.user_prompt)
            ch_id = tok.encode(t_comp.oracle_turns[0]["assistant"] + "\n", add_special_tokens=False).ids + [IM_END_ID]
            rj_id = tok.encode('<think>bad</think>\n<tool_call>{"name":"python_calc","arguments":{"expression":"1+1"}}</tool_call>\n', add_special_tokens=False).ids + [IM_END_ID]
            extra_ftpo = [{"prompt_ids": p_id, "chosen_ids": ch_id, "rejected_ids": rj_id}]

            eps_raw, _ = build_coldstart_sft_episodes(tok, num_train_triplets=4, replay_fraction=0.2, prior_keep_fraction=1.0, max_seq_len=1024, seed=81)
            gear_set = {THOUGHT_R1_ID, THOUGHT_R2_ID, THOUGHT_R3_ID}
            eps = [
                EncodedSFTEpisode(
                    e.episode_id, e.domain_kind,
                    [tid for tid in e.tokens if tid not in gear_set],
                    [mk for tid, mk in zip(e.tokens, e.loss_mask) if tid not in gear_set],
                    e.think_char_len, e.num_turns,
                )
                for e in eps_raw
            ]
            sft_res = run_coldstart_sft_and_antidoom(
                m, tok, eps[:4], sft_steps=1, ftpo_steps=1, batch_size=2, grad_accum=1,
                context_length=1024, use_gear_tokens=False, extra_ftpo_pairs=extra_ftpo, device=dev,
            )
            self.assertTrue(math.isfinite(sft_res["sft_loss_end"]))

            rl_v4 = run_cascade_rlvr(
                m, tok, rl_pool[:4], r2_steps=1, r3_steps=0, prompts_per_step=1, group_size=2,
                max_turns=4, max_turn_tokens=20, use_gear_tokens=False, forbid_gear_tokens=True,
                clip_cov_frac=0.02, device=dev,
            )
            self.assertIn("train_pass_rate_pct", rl_v4)

            sd_b = clone_state_dict_cpu(m)
            j_only = [e for e in eps if e.domain_kind == "ja_chat_replay"] or eps[:2]
            t_only = [e for e in eps if e.domain_kind != "ja_chat_replay"] or eps[:2]
            opd_v4 = run_v31_ties_four_stream_mopd(
                m, tok,
                teacher_base_sd=sd_b, teacher_sft_sd=sd_b, teacher_tool_sd=sd_b, teacher_cot_sd=sd_b,
                base_episodes=j_only, ja_prose_episodes=j_only, tool_episodes=t_only, cot_episodes=t_only,
                spec_tool_pool=rl_pool[:4], steps=1, batch_size=4, stream_counts=(1, 1, 1, 1),
                spec_a_rollouts_target=2, max_turns=4, max_turn_tokens=16, context_length=1024, device=dev,
            )
            self.assertTrue(math.isfinite(float(opd_v4["opd_loss_end"])))

            ev_v4 = evaluate_mcp_suite(
                m, tok, [t_comp, rest_en], max_turns=4, max_turn_tokens=16,
                use_gear_tokens=False, forbid_gear_tokens=True, device=dev,
            )
            self.assertEqual(ev_v4["total_tasks"], 2)


if __name__ == "__main__":
    unittest.main()
