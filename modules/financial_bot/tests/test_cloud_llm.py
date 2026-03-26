"""Unit tests for the CloudLLM provider and supporting modules."""

import json
import os
import re
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# CloudLLM
# ---------------------------------------------------------------------------

class TestCloudLLM:
    """Tests for the CloudLLM LangChain wrapper."""

    def _make_llm(self, **kwargs):
        from financial_bot.cloud_llm import CloudLLM

        defaults = dict(
            provider="minimax",
            model="MiniMax-M2.7",
            api_key="test-key-123",
            api_base="https://api.minimax.io/v1",
            temperature=0.7,
            max_tokens=500,
        )
        defaults.update(kwargs)
        return CloudLLM(**defaults)

    def test_llm_type(self):
        llm = self._make_llm()
        assert llm._llm_type == "cloud-minimax"

    def test_llm_type_custom_provider(self):
        llm = self._make_llm(provider="openai")
        assert llm._llm_type == "cloud-openai"

    def test_identifying_params(self):
        llm = self._make_llm()
        params = llm._identifying_params
        assert params["provider"] == "minimax"
        assert params["model"] == "MiniMax-M2.7"
        assert params["temperature"] == 0.7
        assert params["max_tokens"] == 500
        # api_key should NOT be in identifying params
        assert "api_key" not in params

    @patch("financial_bot.cloud_llm.requests.post")
    def test_call_success(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Buy diversified index funds."}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm()
        result = llm("What should I invest in?")

        assert result == "Buy diversified index funds."
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[0][0] == "https://api.minimax.io/v1/chat/completions"
        payload = call_args[1]["json"]
        assert payload["model"] == "MiniMax-M2.7"
        assert payload["messages"] == [
            {"role": "user", "content": "What should I invest in?"}
        ]

    @patch("financial_bot.cloud_llm.requests.post")
    def test_call_with_stop_sequences(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Answer here."}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm()
        llm._call("prompt", stop=["STOP"])

        payload = mock_post.call_args[1]["json"]
        assert payload["stop"] == ["STOP"]

    @patch("financial_bot.cloud_llm.requests.post")
    def test_call_without_stop_sequences(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "response"}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm()
        llm._call("prompt")

        payload = mock_post.call_args[1]["json"]
        assert "stop" not in payload

    @patch("financial_bot.cloud_llm.requests.post")
    def test_temperature_clamping_low(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm(temperature=0.0)
        llm._call("test")

        payload = mock_post.call_args[1]["json"]
        assert payload["temperature"] == 0.01  # clamped from 0.0

    @patch("financial_bot.cloud_llm.requests.post")
    def test_temperature_clamping_high(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm(temperature=2.0)
        llm._call("test")

        payload = mock_post.call_args[1]["json"]
        assert payload["temperature"] == 1.0  # clamped from 2.0

    @patch("financial_bot.cloud_llm.requests.post")
    def test_thinking_tags_stripped(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "<think>Let me think about this...</think>The answer is 42."
                    }
                }
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm()
        result = llm._call("What is the answer?")
        assert result == "The answer is 42."

    @patch("financial_bot.cloud_llm.requests.post")
    def test_multiline_thinking_tags_stripped(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "<think>\nI need to reason carefully.\nStep 1: ...\nStep 2: ...\n</think>\nFinal answer here."
                    }
                }
            ]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm()
        result = llm._call("Complex question")
        assert result == "Final answer here."

    @patch("financial_bot.cloud_llm.requests.post")
    def test_authorization_header(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "ok"}}]
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        llm = self._make_llm(api_key="my-secret-key")
        llm._call("test")

        headers = mock_post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer my-secret-key"

    @patch("financial_bot.cloud_llm.requests.post")
    def test_http_error_raised(self, mock_post):
        import requests as req

        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = req.HTTPError("401 Unauthorized")
        mock_post.return_value = mock_response

        llm = self._make_llm()
        with pytest.raises(req.HTTPError):
            llm._call("test")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants:
    """Tests for provider-related constants."""

    def test_default_provider_is_huggingface(self):
        # Reimport with clean env
        with patch.dict(os.environ, {}, clear=False):
            if "LLM_PROVIDER" in os.environ:
                del os.environ["LLM_PROVIDER"]
            import importlib
            from financial_bot import constants
            importlib.reload(constants)
            assert constants.LLM_PROVIDER == "huggingface"

    def test_provider_from_env(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "minimax"}):
            import importlib
            from financial_bot import constants
            importlib.reload(constants)
            assert constants.LLM_PROVIDER == "minimax"

    def test_minimax_constants_exist(self):
        from financial_bot import constants

        assert hasattr(constants, "MINIMAX_API_BASE")
        assert hasattr(constants, "MINIMAX_MODEL_ID")
        assert hasattr(constants, "MINIMAX_MODEL_HIGHSPEED_ID")
        assert constants.MINIMAX_API_BASE == "https://api.minimax.io/v1"
        assert constants.MINIMAX_MODEL_ID == "MiniMax-M2.7"
        assert constants.MINIMAX_MODEL_HIGHSPEED_ID == "MiniMax-M2.7-highspeed"


# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------

class TestChatTemplate:
    """Tests for the chat prompt template."""

    def test_chat_template_registered(self):
        from financial_bot.template import get_llm_template

        template = get_llm_template("chat")
        assert template is not None
        assert template.name == "chat"

    def test_chat_template_format_infer(self):
        from financial_bot.template import get_llm_template

        template = get_llm_template("chat")
        result = template.format_infer(
            {
                "user_context": "I am a 30 year old investor.",
                "news_context": "Tech stocks are rising.",
                "chat_history": "",
                "question": "Should I buy AAPL?",
            }
        )
        prompt = result["prompt"]
        assert "I am a 30 year old investor." in prompt
        assert "Tech stocks are rising." in prompt
        assert "Should I buy AAPL?" in prompt

    def test_chat_template_no_eos(self):
        from financial_bot.template import get_llm_template

        template = get_llm_template("chat")
        assert template.eos == ""

    def test_falcon_template_still_works(self):
        from financial_bot.template import get_llm_template

        template = get_llm_template("falcon")
        assert template is not None
        assert template.name == "falcon"
        assert template.eos == "<|endoftext|>"


# ---------------------------------------------------------------------------
# Models — build_cloud_pipeline
# ---------------------------------------------------------------------------

class TestBuildCloudPipeline:
    """Tests for the cloud pipeline builder."""

    @patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"})
    def test_build_minimax_pipeline(self):
        from financial_bot.models import build_cloud_pipeline

        llm, streamer = build_cloud_pipeline(provider="minimax")
        assert streamer is None
        assert llm.provider == "minimax"
        assert llm.model == "MiniMax-M2.7"
        assert llm.api_key == "test-key"

    @patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"})
    def test_build_minimax_custom_model(self):
        from financial_bot.models import build_cloud_pipeline

        llm, _ = build_cloud_pipeline(
            provider="minimax", model="MiniMax-M2.7-highspeed"
        )
        assert llm.model == "MiniMax-M2.7-highspeed"

    @patch.dict(os.environ, {"MINIMAX_API_KEY": "test-key"})
    def test_build_cloud_pipeline_custom_params(self):
        from financial_bot.models import build_cloud_pipeline

        llm, _ = build_cloud_pipeline(
            provider="minimax", max_new_tokens=200, temperature=0.5
        )
        assert llm.max_tokens == 200
        assert llm.temperature == 0.5

    def test_build_cloud_pipeline_missing_key(self):
        from financial_bot.models import build_cloud_pipeline

        with patch.dict(os.environ, {}, clear=False):
            if "MINIMAX_API_KEY" in os.environ:
                del os.environ["MINIMAX_API_KEY"]
            with pytest.raises(ValueError, match="API key not found"):
                build_cloud_pipeline(provider="minimax")

    def test_build_cloud_pipeline_unsupported_provider(self):
        from financial_bot.models import build_cloud_pipeline

        with pytest.raises(ValueError, match="Unsupported cloud provider"):
            build_cloud_pipeline(provider="unknown_provider")


# ---------------------------------------------------------------------------
# Models — build_llm_pipeline (factory)
# ---------------------------------------------------------------------------

class TestBuildLLMPipeline:
    """Tests for the LLM pipeline factory function."""

    @patch("financial_bot.models.build_cloud_pipeline")
    def test_factory_dispatches_to_cloud(self, mock_cloud):
        from financial_bot.models import build_llm_pipeline

        mock_cloud.return_value = (MagicMock(), None)
        build_llm_pipeline(llm_provider="minimax")
        mock_cloud.assert_called_once()

    @patch("financial_bot.models.build_huggingface_pipeline")
    def test_factory_dispatches_to_huggingface(self, mock_hf):
        from financial_bot.models import build_llm_pipeline

        mock_hf.return_value = (MagicMock(), None)
        build_llm_pipeline(llm_provider="huggingface")
        mock_hf.assert_called_once()


# ---------------------------------------------------------------------------
# Chains — FinancialBotQAChain accepts BaseLLM
# ---------------------------------------------------------------------------

class TestFinancialBotQAChainLLMField:
    """Tests that FinancialBotQAChain accepts any BaseLLM, not just HuggingFacePipeline."""

    def test_accepts_cloud_llm(self):
        from financial_bot.chains import FinancialBotQAChain
        from financial_bot.cloud_llm import CloudLLM
        from financial_bot.template import get_llm_template

        llm = CloudLLM(
            provider="minimax",
            model="MiniMax-M2.7",
            api_key="test-key",
        )
        template = get_llm_template("chat")

        chain = FinancialBotQAChain(llm=llm, template=template)
        assert chain.llm is llm

    def test_chain_calls_llm(self):
        from financial_bot.chains import FinancialBotQAChain
        from financial_bot.cloud_llm import CloudLLM
        from financial_bot.template import get_llm_template

        llm = CloudLLM(
            provider="minimax",
            model="MiniMax-M2.7",
            api_key="test-key",
        )

        template = get_llm_template("chat")
        chain = FinancialBotQAChain(llm=llm, template=template)

        inputs = {
            "about_me": "I am a 30 year old investor.",
            "question": "Should I buy stocks?",
            "context": "Market is bullish.",
            "chat_history": "",
        }

        with patch("financial_bot.cloud_llm.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.json.return_value = {
                "choices": [{"message": {"content": "Great investment advice here."}}]
            }
            mock_response.raise_for_status = MagicMock()
            mock_post.return_value = mock_response

            result = chain._call(inputs)
            assert "answer" in result
            assert "Great investment advice here." in result["answer"]
            mock_post.assert_called_once()
