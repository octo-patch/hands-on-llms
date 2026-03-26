"""
Cloud LLM provider for using cloud-based language models (e.g., MiniMax)
as alternatives to local HuggingFace models in the financial bot pipeline.

MiniMax provides an OpenAI-compatible API at https://api.minimax.io/v1,
enabling users without local GPUs to run the financial bot using cloud inference.
"""

import logging
import re
from typing import Any, List, Mapping, Optional

import requests
from langchain.llms.base import LLM

logger = logging.getLogger(__name__)


class CloudLLM(LLM):
    """A LangChain LLM wrapper for cloud-based OpenAI-compatible APIs.

    This class enables the financial bot to use cloud LLM providers like MiniMax
    instead of requiring a local GPU with a fine-tuned HuggingFace model.

    Attributes:
        provider: The cloud provider name (e.g., "minimax").
        model: The model ID to use (e.g., "MiniMax-M2.7").
        api_key: The API key for authentication.
        api_base: The base URL for the API endpoint.
        temperature: Sampling temperature. MiniMax requires (0.0, 1.0].
        max_tokens: Maximum number of tokens to generate.
    """

    provider: str = "minimax"
    model: str = "MiniMax-M2.7"
    api_key: str = ""
    api_base: str = "https://api.minimax.io/v1"
    temperature: float = 0.7
    max_tokens: int = 500

    @property
    def _llm_type(self) -> str:
        return f"cloud-{self.provider}"

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base": self.api_base,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """Call the cloud LLM API with the given prompt.

        Args:
            prompt: The text prompt to send to the model.
            stop: Optional list of stop sequences.

        Returns:
            The generated text response.

        Raises:
            requests.HTTPError: If the API request fails.
            KeyError: If the response format is unexpected.
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # MiniMax requires temperature in (0.0, 1.0]
        temperature = max(0.01, min(self.temperature, 1.0))

        data: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        if stop:
            data["stop"] = stop

        logger.debug(f"Calling {self.provider} API: model={self.model}")

        response = requests.post(
            f"{self.api_base}/chat/completions",
            headers=headers,
            json=data,
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()

        content = result["choices"][0]["message"]["content"]

        # Strip thinking tags if present (MiniMax M2.5+ may include them)
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        return content
