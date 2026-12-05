"""Cliente LLM para a API da DeepSeek via SDK compatível com OpenAI."""

from openai import AsyncOpenAI

from app.config import get_settings
from app.llm.base import LLMClient, LLMError

_REQUEST_TIMEOUT_SECONDS = 20.0


class DeepSeekClient(LLMClient):
    """Cliente que solicita respostas JSON ao modelo configurado da DeepSeek."""

    def __init__(self) -> None:
        settings = get_settings()
        self._model = settings.llm_model
        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )

    async def complete_json(self, system: str, user: str) -> str:
        """Retorna o JSON bruto do LLM, convertendo falhas em LLMError."""
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=0,
                timeout=_REQUEST_TIMEOUT_SECONDS,
                # O modo de raciocínio da DeepSeek vem habilitado por padrão.
                # Na API compatível com OpenAI, ele é controlado via extra_body
                # com {"thinking": {"type": "disabled"}}; assim a classificação
                # fica determinística e o temperature passa a valer.
                # Referência: https://api-docs.deepseek.com/guides/thinking_mode
                extra_body={"thinking": {"type": "disabled"}},
            )
            content = response.choices[0].message.content
        except Exception as exc:
            raise LLMError("Falha ao chamar o provedor LLM.") from exc

        if not content or not content.strip():
            raise LLMError("O provedor LLM retornou uma resposta vazia.")
        return content
