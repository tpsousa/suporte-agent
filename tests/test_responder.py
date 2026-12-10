"""Testes da geração de resposta e do tratamento de falhas do LLM."""

import json
import logging

import pytest

from app.agent.responder import ResponseAction, generate_reply
from app.llm.base import LLMError
from app.memory.session import Session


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
