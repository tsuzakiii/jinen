from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_posttrain_v5_data as p5  # noqa: E402
from diff_loop_llm import DiffLoopConfig, DiffLoopLM  # noqa: E402
from diff_loop_llm.mcp_env import EOS_TOKEN_ID, IM_END_ID, IM_START_ID, PAD_ID  # noqa: E402
from diff_loop_llm.posttrain_rl import (  # noqa: E402
    EncodedSFTEpisode,
    clone_state_dict_cpu,
    run_v31_ties_four_stream_mopd,
)
from diff_loop_llm.v5_leak_guard import V5BenchmarkLeakGuard  # noqa: E402


TOKENIZER_PATH = ROOT / "runs" / "diffloop_2b_h100" / "tokenizer.json"


class TestV5Pipeline(unittest.TestCase):
    def test_v5_leak_guard_catches_all_suites_and_passes_clean(self) -> None:
        guard = V5BenchmarkLeakGuard(ROOT, load_hf=False)
        guard.idx45.add("humaneval:HumanEval/0", "Check if in given list of numbers, are any two numbers closer to each other than given threshold.")
        guard.idx40.add("ifeval_en:10", "Write a 300+ word summary of the Wikipedia page on artificial intelligence without using any commas.")
        guard.idx40.add("m_ifeval_ja:20", "日本の四季について、必ず漢字を50文字以上含め、かつ句点を使わずに説明してください。")
        guard.idx40.add("bfcl:simple_5", "Solve the quadratic equation 3x^2 - 11x - 4 = 0 using the quadratic solver tool.")
        guard.code_entrypoints["has_close_elements"] = "humaneval:HumanEval/0"

        # 1. Clean text passes
        self.assertIsNone(guard.check_text("データベースにインデックスを貼ると検索が速くなる仕組みについて説明します。"))
        # 2. Frozen external 64-task blacklist caught
        self.assertIsNotNone(guard.check_text("Read /workspace/logs/api_gateway.log right now."))
        # 3. Coding entrypoint signature caught
        self.assertIsNotNone(guard.check_text("def has_close_elements(nums, th):\n    return False"))
        # 4. IFEval / M-IFEval-Ja / BFCL prompt substring caught
        self.assertIsNotNone(guard.check_text("Please write a 300+ word summary of the Wikipedia page on artificial intelligence without using any commas."))
        self.assertIsNotNone(guard.check_text("日本の四季について、必ず漢字を50文字以上含め、かつ句点を使わずに説明してください。"))
        self.assertIsNotNone(guard.check_text("Solve the quadratic equation 3x^2 - 11x - 4 = 0 using the quadratic solver tool."))
        # 5. RULER unseen haystack & markers caught
        self.assertIsNotNone(guard.check_text("In distributed storage engines, write-ahead logs ensure durability across sudden power failures before pages flush."))
        self.assertIsNotNone(guard.check_text("【特記事項】システム監査用の承認パスコードは 12345 です。"))

    def test_v5_prose_filters_and_tool_parsers(self) -> None:
        guard = V5BenchmarkLeakGuard(ROOT, load_hf=False)
        # Meta-refusal, numbered countdown collapse, <think> leak, simplified Chinese rejected
        self.assertTrue(p5._is_bad_prose_v5("メールを書いて", "申し訳ありませんが、私は日本語の文章を書くのが得意ではありません。", guard, lang="ja"))
        self.assertTrue(p5._is_bad_prose_v5("情景を描写して", "<think>整理します</think>\n静かな夜だった。", guard, lang="ja"))
        self.assertTrue(p5._is_bad_prose_v5("小説を書いて", "1. 2019年の冬。\n2. 2019年の夏。\n3. 2018年の秋。\n4. 2017年の春。", guard, lang="ja"))
        self.assertTrue(p5._is_bad_prose_v5("説明して", "这是中文回答，不是日语。这们为说时进还样。", guard, lang="ja"))

        good_mail = "件名：打ち合わせ日程変更のお願い\n\n佐藤様\n\nお世話になっております。来週火曜の会議につきまして、木曜午後に変更いただけますでしょうか。何卒よろしくお願い申し上げます。"
        self.assertFalse(p5._is_bad_prose_v5("メールを書いて", good_mail, guard, lang="ja"))

        # ToolACE parser handles names with spaces and multiple calls
        parsed = p5._parse_toolace_calls(
            '[Market Trends API(trend_type="MARKET_INDEXES", country="us"), SEC Filings(identifier="aapl")]',
            {"Market Trends API", "SEC Filings"},
        )
        self.assertEqual(
            parsed,
            [
                {"name": "Market Trends API", "arguments": {"trend_type": "MARKET_INDEXES", "country": "us"}},
                {"name": "SEC Filings", "arguments": {"identifier": "aapl"}},
            ],
        )

        # APIGen flat parameters normalized into standard OpenAI JSON schema
        norm = p5._normalize_v5_schema(
            {
                "name": "t3ma",
                "description": "Fetch T3MA",
                "parameters": {
                    "symbol": {"type": "str", "description": "Ticker"},
                    "time_period": {"type": "int, optional", "default": 9, "description": "Window"},
                },
            },
            guard,
        )
        assert norm is not None
        self.assertEqual(norm["parameters"]["type"], "object")
        self.assertEqual(norm["parameters"]["properties"]["symbol"]["type"], "string")
        self.assertEqual(norm["parameters"]["properties"]["time_period"]["type"], "integer")
        self.assertEqual(norm["parameters"]["required"], ["symbol"])

    def test_v5_stage3_chat_vs_raw_long_ctx_teacher_routing(self) -> None:
        if not TOKENIZER_PATH.exists():
            self.skipTest("tokenizer.json not found")
        tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        cfg = DiffLoopConfig(
            vocab_size=65536,
            dim=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            context_length=256,
            begin_layers=1,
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
            multi_exit_residuals=True,
            residual_mode="diff_attn_res",
            use_xtoken_bridge=False,
            use_engram=False,
            use_eos_doc_reset=True,
            eos_token_id=EOS_TOKEN_ID,
            use_chunked_ce=False,
        )
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = DiffLoopLM(cfg).to(device=dev, dtype=torch.float32)

        # Base teacher favors token 50; SFT teacher favors token 60
        base_sd = clone_state_dict_cpu(m)
        sft_sd = clone_state_dict_cpu(m)
        sft_sd["lm_head.weight"][60].fill_(4.0)
        sft_sd["token_embedding.weight"][60].fill_(4.0)

        ep_chat = EncodedSFTEpisode("c0", "ja_chat_replay", [IM_START_ID, 20, 21, IM_END_ID, 30, 31, IM_END_ID, EOS_TOKEN_ID], [False, False, False, False, True, True, True, False], 0, 1)
        ep_tool = EncodedSFTEpisode("t0", "tool_exec", [IM_START_ID, 22, 23, IM_END_ID, 32, 33, IM_END_ID, EOS_TOKEN_ID], [False, False, False, False, True, True, True, False], 10, 1)

        # 2 long_ctx anchors: row 0 = raw (no IM_START/IM_END), row 1 = chat NIAH (has IM_START + IM_END)
        lc_inp = np.full((2, 32), PAD_ID, dtype=np.int64)
        lc_tgt = np.full((2, 32), -100, dtype=np.int64)
        lc_inp[0, :16] = np.arange(100, 116)
        lc_tgt[0, :15] = np.arange(101, 116)
        lc_inp[1, :16] = np.array([IM_START_ID, 40, 41, IM_END_ID, IM_START_ID, 42, 60, IM_END_ID, EOS_TOKEN_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID])
        lc_tgt[1, 5:8] = np.array([60, IM_END_ID, -100])

        res = run_v31_ties_four_stream_mopd(
            m,
            tok,
            teacher_base_sd=base_sd,
            teacher_sft_sd=sft_sd,
            teacher_tool_sd=sft_sd,
            teacher_cot_sd=sft_sd,
            base_episodes=[ep_chat],
            ja_prose_episodes=[ep_chat],
            tool_episodes=[ep_tool],
            cot_episodes=[ep_tool],
            spec_tool_pool=[],
            long_ctx_anchor=(lc_inp, lc_tgt),
            steps=2,
            batch_size=4,
            stream_counts=(1, 1, 1, 1),
            spec_a_rollouts_target=0,
            context_length=64,
            long_ctx_every=1,
            device=dev,
        )
        self.assertTrue(res["v31_four_stream_mopd"])
        self.assertTrue(np.isfinite(float(res["opd_loss_end"])))


if __name__ == "__main__":
    unittest.main()
