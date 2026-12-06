"""Cliente LLM compatível com APIs no formato OpenAI (DeepSeek, Groq etc.)."""

from typing import Any

from openai import AsyncOpenAI

from app.config import get_settings
from app.llm.base import LLMClient, LLMError

_REQUEST_TIMEOUT_SECONDS = 20.0


class OpenAICompatibleClient(LLMClient):
    """Cliente que solicita respostas JSON a um provedor compatível com OpenAI."""

    def __init__(self) -> None:
        settings = get_settings()
        self.provider = settings.llm_provider.strip().lower()
        self.base_url = settings.llm_base_url
        self.model = settings.llm_model
        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=_REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )

    def _provider_options(self) -> dict[str, Any]:
        if self.provider == "deepseek":
            # O modo de raciocínio da DeepSeek vem habilitado por padrão. Na API
            # compatível com OpenAI ele é controlado via extra_body com
            # {"thinking": {"type": "disabled"}}. Provedores como o Groq não
            # aceitam esse campo e retornam HTTP 400.
            # Referência: https://api-docs.deepseek.com/guides/thinking_mode
            return {"extra_body": {"thinking": {"type": "disabled"}}}

        if self.provider == "groq":
            # Modelos gpt-oss do Groq aceitam reasoning_effort em vez de thinking.
            return {"reasoning_effort": "low"}

        return {}

    async def complete_json(self, system: str, user: str) -> str:
        """Retorna o JSON bruto do LLM, convertendo falhas em LLMError."""
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "timeout": _REQUEST_TIMEOUT_SECONDS,
        }
        request.update(self._provider_options())

        try:
            response = await self._client.chat.completions.create(**request)
            content = response.choices[0].message.content
        except Exception as e:
            status_code = getattr(e, "status_code", None)
            status = (
                f"HTTP {status_code}"
                if status_code is not None
                else "sem status HTTP"
            )
            raise LLMError(
                f"Falha ao chamar o provedor LLM: {type(e).__name__} ({status})."
            ) from e

        if not content or not content.strip():
            raise LLMError("O provedor LLM retornou uma resposta vazia.")
        return content
