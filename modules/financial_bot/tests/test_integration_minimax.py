"""
Integration tests for MiniMax cloud LLM provider.

These tests call the actual MiniMax API and require a valid MINIMAX_API_KEY
environment variable. They are skipped if the key is not set.

Run with:
    MINIMAX_API_KEY=<your-key> pytest tests/test_integration_minimax.py -v
"""

import os

import pytest

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")
skip_no_key = pytest.mark.skipif(
    not MINIMAX_API_KEY, reason="MINIMAX_API_KEY not set"
)


@skip_no_key
class TestMiniMaxIntegration:
    """Integration tests that call the real MiniMax API."""

    def test_basic_completion(self):
        from financial_bot.cloud_llm import CloudLLM

        llm = CloudLLM(
            provider="minimax",
            model="MiniMax-M2.7",
            api_key=MINIMAX_API_KEY,
            temperature=0.7,
            max_tokens=500,
        )
        result = llm("What is 2 + 2? Answer with just the number.")
        assert "4" in result

    def test_financial_question(self):
        from financial_bot.cloud_llm import CloudLLM

        llm = CloudLLM(
            provider="minimax",
            model="MiniMax-M2.7",
            api_key=MINIMAX_API_KEY,
            temperature=0.7,
            max_tokens=1024,
        )
        result = llm(
            "You are a financial advisor. A 30 year old investor asks: "
            "Should I diversify my portfolio? Give a brief answer."
        )
        assert len(result) > 10
        assert isinstance(result, str)

    def test_build_cloud_pipeline(self):
        from financial_bot.models import build_cloud_pipeline

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("MINIMAX_API_KEY", MINIMAX_API_KEY)
            llm, streamer = build_cloud_pipeline(provider="minimax")

        assert streamer is None
        assert llm.provider == "minimax"

        result = llm("Say hello in one word.")
        assert len(result) > 0
