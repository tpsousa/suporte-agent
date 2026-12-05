"""Classificação de intenções das mensagens dos clientes."""

import logging
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from app.agent.prompts import INTENT_SYSTEM_PROMPT
from app.llm.base import LLMClient, LLMError
from app.privacy import mask_pii


class Intent(str, Enum):
    """Intenções suportadas pelo agente."""

    SEM_INTERNET = "sem_internet"
    INTERNET_LENTA = "internet_lenta"
    FATURA_BOLETO = "fatura_boleto"
    MUDANCA_PLANO = "mudanca_plano"
    RECLAMACAO = "reclamacao"
    OUTROS = "outros"


Sentiment = Literal["positivo", "neutro", "negativo", "muito_negativo"]


class IntentResult(BaseModel):
    """Resultado validado da classificação de intenção."""

    intent: Intent
    confidence: float = Field(ge=0.0, le=1.0)
    sentiment: Sentiment
    asked_for_human: bool
    failed: bool = False


logger = logging.getLogger(__name__)


def _safe_result() -> IntentResult:
    return IntentResult(
        intent=Intent.OUTROS,
        confidence=0.0,
        sentiment="neutro",
        asked_for_human=False,
        failed=True,
    )


async def classify_intent(message: str, llm: LLMClient) -> IntentResult:
    """Classifica a intenção da mensagem após mascarar dados pessoais."""
    masked_message = mask_pii(message).text

    for attempt in (1, 2):
        try:
            raw_json = await llm.complete_json(INTENT_SYSTEM_PROMPT, masked_message)
        except LLMError:
            logger.warning(
                "intent=%s confidence=%.2f reason=llm_error attempt=%d",
                Intent.OUTROS.value,
                0.0,
                attempt,
            )
            return _safe_result()

        try:
            result = IntentResult.model_validate_json(raw_json)
        except (ValidationError, ValueError):
            logger.warning(
                "intent=%s confidence=%.2f reason=invalid_json attempt=%d",
                Intent.OUTROS.value,
                0.0,
                attempt,
            )
            continue

        reason = "classified" if attempt == 1 else "classified_after_retry"
        logger.info(
            "intent=%s confidence=%.2f reason=%s",
            result.intent.value,
            result.confidence,
            reason,
        )
        return result

    logger.warning(
        "intent=%s confidence=%.2f reason=invalid_json",
        Intent.OUTROS.value,
        0.0,
    )
    return _safe_result()


def should_escalate(result: IntentResult, threshold: float) -> bool:
    """Indica se o atendimento deve ser escalado para um humano."""
    return (
        result.failed
        or result.confidence < threshold
        or result.asked_for_human
        or result.sentiment == "muito_negativo"
        or result.intent == Intent.RECLAMACAO
    )
