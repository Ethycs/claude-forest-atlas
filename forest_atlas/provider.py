#!/usr/bin/env python3
"""
Model providers for Forest Atlas.
Includes the ModelProvider protocol, OllamaProvider, and MockModelProvider.
"""

import logging
import os
import re
from typing import Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class ModelProvider(Protocol):
    """Protocol for text generation backends."""

    def generate(self, prompt: str, max_tokens: int = 100, **kwargs) -> str: ...


class OllamaProvider:
    """ModelProvider backed by the Ollama HTTP API."""

    def __init__(
        self,
        model: str = "qwq:32b",
        host: Optional[str] = None,
        num_ctx: int = 8192,
    ):
        import ollama

        self.model = model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        self.num_ctx = num_ctx
        self.client = ollama.Client(host=self.host)

        try:
            models = [m.model for m in self.client.list().models]
            if model not in models:
                available = ", ".join(models[:10])
                raise ValueError(f"Model '{model}' not found. Available: {available}")
            logger.info(f"OllamaProvider: connected to {self.host}, model={model}")
        except Exception as e:
            if "not found" in str(e):
                raise
            raise ConnectionError(f"Cannot reach Ollama at {self.host}: {e}") from e

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            stream=False,
            options={
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
                "temperature": kwargs.get("temperature", 0.7),
            },
        )
        text = response.response
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text


class MockModelProvider:
    """Mock provider for testing."""

    def __init__(self, prefix: str = "Mock response"):
        self.prefix = prefix
        self.call_count = 0

    def generate(self, prompt: str, max_tokens: int = 100, **kwargs) -> str:
        self.call_count += 1
        return f"{self.prefix} #{self.call_count}: {prompt[:80]}..."
