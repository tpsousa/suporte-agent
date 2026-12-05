"""Testes do classificador de intenção, sem chamadas à API real."""

import json
import logging

import pytest
from pydantic import ValidationError

from app.agent.intent import (
    Intent,
    IntentResult,
    Sentiment,
    classify_intent,
    should_escalate,
)
from app.agent.prompts import INTENT_SYSTEM_PROMPT
from app.llm.base import LLMError


class FakeLLM:
    """Cliente LLM falso que devolve respostas pré-configuradas."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str]] = []

    async def complete_json(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _payload(
    intent: str = "sem_internet",
    confidence: float = 0.9,
    sentiment: str = "negativo",
    asked_for_human: bool = False,
) -> str:
    return json.dumps(
        {
            "intent": intent,
            "confidence": confidence,
            "sentiment": sentiment,
            "asked_for_human": asked_for_human,
        }
    )


def _result(
    *,
    intent: Intent = Intent.SEM_INTERNET,
    confidence: float = 0.9,
    sentiment: Sentiment = "neutro",
    asked_for_human: bool = False,
    failed: bool = False,
) -> IntentResult:
    return IntentResult(
        intent=intent,
        confidence=confidence,
        sentiment=sentiment,
        asked_for_human=asked_for_human,
        failed=failed,
    )


async def test_valid_json_returns_intent_result() -> None:
    llm = FakeLLM([_payload()])

    result = await classify_intent("Minha internet caiu", llm)

    assert result.intent == Intent.SEM_INTERNET
    assert result.confidence == pytest.approx(0.9)
    assert result.sentiment == "negativo"
    assert result.asked_for_human is False
    assert result.failed is False
    assert len(llm.calls) == 1


async def test_invalid_json_then_valid_json_retries_once() -> None:
    llm = FakeLLM(
        [
            "isto não é json",
            _payload(
                intent="internet_lenta",
                confidence=0.8,
                sentiment="neutro",
            ),
        ]
    )

    result = await classify_intent("A internet está lenta", llm)

    assert result.intent == Intent.INTERNET_LENTA
    assert result.failed is False
    assert len(llm.calls) == 2


async def test_invalid_json_twice_returns_safe_result() -> None:
    llm = FakeLLM(
        [
            "isto não é json",
            '{"intent": "inexistente"}',
        ]
    )

    result = await classify_intent("Minha internet caiu", llm)

    assert result == IntentResult(
        intent=Intent.OUTROS,
        confidence=0.0,
        sentiment="neutro",
        asked_for_human=False,
        failed=True,
    )
    assert len(llm.calls) == 2


async def test_llm_error_returns_safe_result() -> None:
    llm = FakeLLM([LLMError("timeout")])

    result = await classify_intent("Minha internet caiu", llm)

    assert result.failed is True
    assert result.intent == Intent.OUTROS
    assert result.confidence == 0.0
    assert len(llm.calls) == 1


async def test_message_is_masked_before_being_sent_to_llm() -> None:
    llm = FakeLLM([_payload()])
    message = "Meu CPF é 529.982.247-25"

    await classify_intent(message, llm)

    system, user = llm.calls[0]
    assert system == INTENT_SYSTEM_PROMPT
    assert user == "Meu CPF é [CPF_1]"
    assert "529.982.247-25" not in user


async def test_logs_do_not_contain_the_original_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = FakeLLM([_payload()])
    message = "Meu CPF é 529.982.247-25"

    with caplog.at_level(logging.INFO):
        await classify_intent(message, llm)

    assert "intent=sem_internet" in caplog.text
    assert "confidence=0.90" in caplog.text
    assert "reason=classified" in caplog.text
    assert "529.982.247-25" not in caplog.text


def test_should_escalate_for_each_trigger() -> None:
    threshold = 0.7

    assert should_escalate(_result(failed=True), threshold)
    assert should_escalate(_result(confidence=0.69), threshold)
    assert not should_escalate(_result(confidence=0.7), threshold)
    assert should_escalate(_result(asked_for_human=True), threshold)
    assert should_escalate(_result(sentiment="muito_negativo"), threshold)
    assert should_escalate(_result(intent=Intent.RECLAMACAO), threshold)
    assert not should_escalate(_result(), threshold)


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_outside_range_is_rejected(confidence: float) -> None:
    with pytest.raises(ValidationError):
        IntentResult(
            intent=Intent.OUTROS,
            confidence=confidence,
            sentiment="neutro",
            asked_for_human=False,
        )
