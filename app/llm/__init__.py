"""Interfaces e implementações de provedores LLM."""

from app.llm.base import LLMClient, LLMError
from app.llm.openai_compat import OpenAICompatibleClient

__all__ = ["LLMClient", "LLMError", "OpenAICompatibleClient"]
