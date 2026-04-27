#!/usr/bin/env python3
"""LiteLLM provider -- works with any API via OPENAI_API_KEY."""

import logging
import os
import re

logger = logging.getLogger(__name__)


class LiteLLMProvider:
    """ModelProvider backed by litellm (OpenAI-compatible)."""

    def __init__(self, model: str = "gpt-4o-mini"):
        import litellm
        self.model = model
        self._litellm = litellm
        logger.info(f"LiteLLMProvider: model={model}")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        response = self._litellm.completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=kwargs.get("temperature", 0.7),
        )
        text = response.choices[0].message.content
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text
