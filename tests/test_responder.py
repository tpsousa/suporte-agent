"""Testes da geração de resposta e do tratamento de falhas do LLM."""

import json
import logging

import pytest

from app.agent.intent import Intent
from app.agent.responder import (
    ResponseAction,
    _build_user_prompt,
    generate_reply,
)
from app.llm.base import LLMError
from app.memory.session import Session, Turn


class _HttpError(Exception):
    status_code = 429


class ErrorLLM:
    """Cliente que sempre falha com um erro HTTP embrulhado em LLMError."""

    async def complete_json(self, system: str, user: str) -> str:
        try:
            raise _HttpError("too many requests")
        except _HttpError as error:
            raise LLMError("falha no provedor") from error


class InvalidJSONLLM:
    async def complete_json(self, system: str, user: str) -> str:
        return "isto não é json"


class ValidLLM:
    async def complete_json(self, system: str, user: str) -> str:
        return json.dumps(
            {
                "action": "give_steps",
                "reply": "Reinicie o roteador.",
                "summary": "Cliente com lentidão.",
            }
        )


def test_user_prompt_has_clear_roles_and_no_duplicate_current_message() -> None:
    session = Session(
        session_id="s1",
        intent=Intent.INTERNET_LENTA,
        history=[
            Turn(role="cliente", texto="minha internet está lenta"),
            Turn(role="agente", texto="Você está usando Wi-Fi ou cabo?"),
            Turn(role="cliente", texto="wifi"),
        ],
    )

    prompt = _build_user_prompt(session, "wifi", [])

    assert "Cliente: minha internet está lenta" in prompt
    assert "Agente: Você está usando Wi-Fi ou cabo?" in prompt
    assert "Mensagem atual do cliente: wifi" in prompt
    assert "Cliente: wifi" not in prompt


async def test_llm_error_returns_failed_decision_and_logs_safe_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    message = "meu cpf é 529.982.247-25 e quero reembolso"

    with caplog.at_level(logging.WARNING):
        decision = await generate_reply(
            Session(session_id="s1"),
            message,
            [],
            ErrorLLM(),
        )

    assert decision.failed is True
    assert decision.action == ResponseAction.ESCALATE
    assert "response_failed reason=llm_error" in caplog.text
    assert "error_type=_HttpError" in caplog.text
    assert "status=HTTP 429" in caplog.text
    assert "529.982.247-25" not in caplog.text
    assert "quero reembolso" not in caplog.text


async def test_invalid_json_after_retry_returns_failed_decision(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        decision = await generate_reply(
            Session(session_id="s1"),
            "minha internet está lenta",
            [],
            InvalidJSONLLM(),
        )

    assert decision.failed is True
    assert decision.action == ResponseAction.ESCALATE
    assert "reason=invalid_json attempts=2" in caplog.text


async def test_valid_response_is_not_marked_as_failed() -> None:
    decision = await generate_reply(
        Session(session_id="s1"),
        "minha internet está lenta",
        [],
        ValidLLM(),
    )

    assert decision.failed is False
    assert decision.action == ResponseAction.GIVE_STEPS
