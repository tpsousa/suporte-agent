"""Testes do cliente LLM compatível com múltiplos provedores."""

from types import SimpleNamespace
from typing import Any

import pytest

from app.llm import openai_compat
from app.llm.base import LLMError
from app.llm.openai_compat import OpenAICompatibleClient


class _FakeCompletions:
    def __init__(self, response: Any, error: Exception | None) -> None:
        self._response = response
        self._error = error
        self.kwargs: dict[str, Any] | None = None

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self._error is not None:
            raise self._error
        return self._response


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeAsyncOpenAI:
    def __init__(
        self,
        init_kwargs: dict[str, Any],
        response: Any,
        error: Exception | None,
    ) -> None:
        self.init_kwargs = init_kwargs
        self.chat = _FakeChat(_FakeCompletions(response, error))


def _settings(provider: str) -> SimpleNamespace:
    return SimpleNamespace(
        llm_provider=provider,
        llm_base_url="https://example.test/v1",
        llm_model="modelo-teste",
        llm_api_key="chave-secreta",
    )


def _install_fake_openai(
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider: str,
    response: Any = None,
    error: Exception | None = None,
) -> list[_FakeAsyncOpenAI]:
    created: list[_FakeAsyncOpenAI] = []

    def factory(**kwargs: Any) -> _FakeAsyncOpenAI:
        instance = _FakeAsyncOpenAI(kwargs, response, error)
        created.append(instance)
        return instance

    monkeypatch.setattr(openai_compat, "get_settings", lambda: _settings(provider))
    monkeypatch.setattr(openai_compat, "AsyncOpenAI", factory)
    return created


def _response(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


async def test_deepseek_sends_thinking_only_for_deepseek(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_openai(
        monkeypatch,
        provider="deepseek",
        response=_response('{"ok": true}'),
    )
    client = OpenAICompatibleClient()

    result = await client.complete_json("system", "user")

    assert result == '{"ok": true}'
    kwargs = created[0].chat.completions.kwargs
    assert kwargs is not None
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "reasoning_effort" not in kwargs
    assert created[0].init_kwargs["max_retries"] == 0
    assert created[0].init_kwargs["timeout"] == 20.0


async def test_groq_sends_reasoning_effort_without_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_openai(
        monkeypatch,
        provider="groq",
        response=_response('{"ok": true}'),
    )
    client = OpenAICompatibleClient()

    await client.complete_json("system", "user")

    kwargs = created[0].chat.completions.kwargs
    assert kwargs is not None
    assert kwargs["reasoning_effort"] == "low"
    assert "extra_body" not in kwargs


async def test_other_providers_send_no_provider_specific_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = _install_fake_openai(
        monkeypatch,
        provider="outro",
        response=_response('{"ok": true}'),
    )
    client = OpenAICompatibleClient()

    await client.complete_json("system", "user")

    kwargs = created[0].chat.completions.kwargs
    assert kwargs is not None
    assert "extra_body" not in kwargs
    assert "reasoning_effort" not in kwargs


class _ProviderError(Exception):
    status_code = 400


async def test_llm_error_preserves_cause_and_reports_type_and_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_error = _ProviderError("detalhes internos")
    _install_fake_openai(
        monkeypatch,
        provider="groq",
        error=provider_error,
    )
    client = OpenAICompatibleClient()

    with pytest.raises(LLMError) as exc_info:
        await client.complete_json("system", "mensagem do cliente")

    error = exc_info.value
    assert error.__cause__ is provider_error
    message = str(error)
    assert "_ProviderError" in message
    assert "HTTP 400" in message
    assert "chave-secreta" not in message
    assert "mensagem do cliente" not in message


async def test_empty_response_raises_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_openai(
        monkeypatch,
        provider="deepseek",
        response=_response("   "),
    )
    client = OpenAICompatibleClient()

    with pytest.raises(LLMError):
        await client.complete_json("system", "user")
