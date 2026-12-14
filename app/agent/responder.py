"""Geração de respostas do agente a partir do contexto recuperado."""

import logging
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, ValidationError

from app.agent.prompts import RESPONSE_SYSTEM_PROMPT
from app.llm.base import LLMClient, LLMError
from app.memory.session import Session
from app.privacy import mask_pii
from app.rag.retriever import Chunk

logger = logging.getLogger(__name__)

HISTORY_LIMIT = 6
DEFAULT_ESCALATION_REPLY = (
    "Vou te encaminhar para um atendente para te ajudar melhor."
)
DEFAULT_ESCALATION_SUMMARY = (
    "Falha técnica ao gerar a resposta; encaminhar para atendimento humano."
)


class ResponseAction(str, Enum):
    """Ações que o LLM de resposta pode escolher."""

    ASK_DIAGNOSTIC = "ask_diagnostic"
    GIVE_STEPS = "give_steps"
    ESCALATE = "escalate"
    CLOSE_RESOLVED = "close_resolved"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class AgentDecision:
    """Decisão validada do LLM de resposta."""

    action: ResponseAction
    reply: str
    summary: str
    failed: bool = False


class _DecisionPayload(BaseModel):
    """Formato esperado da saída JSON do LLM de resposta."""

    action: ResponseAction
    reply: str
    summary: str


def _build_user_prompt(
    session: Session,
    message: str,
    chunks: list[Chunk],
) -> str:
    """Monta o prompt com histórico, intent e contexto, mascarando PII."""
    history = session.history[-HISTORY_LIMIT:]
    # A mensagem atual pode já ter sido registrada no histórico; evitamos
    # repeti-la duas vezes no prompt.
    if (
        history
        and history[-1].role == "cliente"
        and history[-1].texto == message
    ):
        history = history[:-1]

    role_labels = {"cliente": "Cliente", "agente": "Agente"}
    lines = ["Histórico recente da conversa:"]
    if history:
        lines.extend(
            f"{role_labels.get(turn.role, turn.role)}: {turn.texto}"
            for turn in history
        )
    else:
        lines.append("(sem histórico)")

    intent = session.intent.value if session.intent is not None else "desconhecida"
    lines.extend(
        [
            "",
            f"Intenção: {intent}",
            "",
            "Contexto da base de conhecimento:",
        ]
    )
    if chunks:
        lines.extend(
            f"[{index}] ({chunk.secao}) {chunk.texto}"
            for index, chunk in enumerate(chunks, start=1)
        )
    else:
        lines.append("(sem contexto)")

    lines.extend(["", f"Mensagem atual do cliente: {message}"])
    return mask_pii("\n".join(lines)).text


def _fallback_decision() -> AgentDecision:
    return AgentDecision(
        action=ResponseAction.ESCALATE,
        reply=DEFAULT_ESCALATION_REPLY,
        summary=DEFAULT_ESCALATION_SUMMARY,
        failed=True,
    )


def _error_details(error: LLMError) -> tuple[str, str]:
    """Extrai tipo e status HTTP sem depender do texto da exceção."""
    source = error.__cause__ if error.__cause__ is not None else error
    error_type = type(source).__name__
    status_code = getattr(source, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "status_code", None)
    status = (
        f"HTTP {status_code}"
        if status_code is not None
        else "sem status HTTP"
    )
    return error_type, status


async def generate_reply(
    session: Session,
    message: str,
    chunks: list[Chunk],
    llm: LLMClient,
) -> AgentDecision:
    """Gera uma decisão de resposta, com 1 retry em caso de JSON inválido."""
    user_prompt = _build_user_prompt(session, message, chunks)

    for attempt in (1, 2):
        try:
            raw_json = await llm.complete_json(
                RESPONSE_SYSTEM_PROMPT,
                user_prompt,
            )
        except LLMError as error:
            error_type, status = _error_details(error)
            logger.warning(
                "response_failed reason=llm_error attempt=%d "
                "error_type=%s status=%s",
                attempt,
                error_type,
                status,
            )
            return _fallback_decision()

        try:
            payload = _DecisionPayload.model_validate_json(raw_json)
        except (ValidationError, ValueError):
            logger.warning(
                "response_failed reason=invalid_json attempt=%d",
                attempt,
            )
            continue

        return AgentDecision(
            action=payload.action,
            reply=payload.reply,
            summary=payload.summary,
        )

    logger.warning("response_failed reason=invalid_json attempts=2")
    return _fallback_decision()
