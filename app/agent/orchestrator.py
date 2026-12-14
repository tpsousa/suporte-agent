"""Orquestração do fluxo de atendimento do agente."""

import logging
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime

from app.agent.intent import (
    Intent,
    IntentResult,
    classify_intent,
    should_escalate,
)
from app.agent.responder import (
    AgentDecision,
    ResponseAction,
    generate_reply,
)
from app.agent.safety import keyword_escalation_reason
from app.config import Settings
from app.llm.base import LLMClient
from app.memory.session import Session, SessionState, SessionStore, Turn
from app.rag.embeddings import Embedder
from app.rag.retriever import FAQ_INTENT, Chunk, retrieve
from app.tickets.service import TicketService

logger = logging.getLogger(__name__)

ESCALATION_REPLY = (
    "Vou te encaminhar para um atendente para te ajudar melhor."
)
ALREADY_ESCALATED_REPLY = (
    "Seu atendimento já foi encaminhado para um atendente. "
    "Por favor, aguarde o contato."
)
TICKET_ACK_REPLY = "Anotei aqui e já repassei ao atendente."
OUT_OF_SCOPE_REPLY = (
    "Sou o assistente virtual e cuido de assuntos de internet, fatura e planos. "
    "Se quiser, posso te encaminhar para um atendente."
)
LOOP_SIMILARITY_THRESHOLD = 0.7


def normalize_text(text: str) -> str:
    """Normaliza para comparação: minúsculas, sem acentos e sem pontuação."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    without_punctuation = re.sub(r"[^\w\s]", "", without_accents)
    return " ".join(without_punctuation.split())


def word_similarity(first: str, second: str) -> float:
    """Similaridade de Jaccard entre as palavras dos dois textos."""
    words_first = set(normalize_text(first).split())
    words_second = set(normalize_text(second).split())
    if not words_first and not words_second:
        return 1.0
    if not words_first or not words_second:
        return 0.0
    return len(words_first & words_second) / len(words_first | words_second)


@dataclass(frozen=True)
class AgentResult:
    """Resultado de uma mensagem processada pelo orquestrador."""

    reply: str
    action: ResponseAction
    escalated: bool
    escalation_reason: str | None
    summary: str | None
    intent: Intent | None


def _intent_value(intent: Intent | None) -> str:
    return intent.value if intent is not None else "none"


class Orchestrator:
    """Coordena sessão, classificação, busca e geração de resposta."""

    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder,
        store: SessionStore,
        settings: Settings,
        tickets: TicketService | None = None,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._store = store
        self._settings = settings
        self._tickets = tickets
        if self._tickets is None and hasattr(settings, "database_url"):
            try:
                self._tickets = TicketService(settings)
            except Exception:
                logger.exception("ticket_service_init_failed")

    async def handle_message(self, session_id: str, message: str) -> AgentResult:
        """Processa uma mensagem sem nunca levantar exceção ao chamador."""
        try:
            return await self._handle_message(session_id, message)
        except Exception:
            logger.exception("agent_failed reason=unexpected_error")
            return self._safe_escalation(session_id)

    async def _handle_message(
        self,
        session_id: str,
        message: str,
    ) -> AgentResult:
        session = self._store.get(session_id)
        if session is None:
            session = Session(session_id=session_id)

        if session.state == SessionState.ESCALATED:
            escalated_result = self._handle_escalated_session(
                session,
                message,
            )
            if escalated_result is not None:
                return escalated_result

        reason = keyword_escalation_reason(message)
        if reason is not None:
            self._record_client_turn(session, message)
            return self._escalate(session, reason)

        self._record_client_turn(session, message)

        if session.intent is None:
            intent_result = await classify_intent(message, self._llm)
            session.intent = intent_result.intent
            reason = self._intent_escalation_reason(intent_result)
            if reason is not None:
                return self._escalate(session, reason)

        if session.intent == Intent.OUTROS:
            return await self._handle_out_of_scope(session, message)

        if self._has_diagnostic_loop(session):
            return self._escalate(session, "loop_de_diagnostico")

        chunks = retrieve(message, session.intent, self._embedder)
        if not chunks:
            return self._escalate(session, "sem_contexto")

        top = chunks[0]
        if top.escalar:
            return self._escalate(
                session,
                "tema_de_escalonamento",
                score=top.score,
            )

        return await self._respond_with_llm(session, message, chunks)

    def _handle_escalated_session(
        self,
        session: Session,
        message: str,
    ) -> AgentResult | None:
        """Trata mensagens de uma sessão já escalada.

        Retorna None quando o ticket foi fechado e a conversa deve recomeçar.
        """
        ticket = None
        latest = None
        if self._tickets is not None:
            try:
                ticket = self._tickets.get_open_ticket(session.session_id)
                latest_getter = getattr(
                    self._tickets,
                    "get_latest_ticket",
                    None,
                )
                if ticket is None and latest_getter is not None:
                    latest = latest_getter(session.session_id)
            except Exception:
                logger.exception(
                    "ticket_lookup_failed session=%s",
                    session.session_id,
                )
                ticket = None
                latest = None

        if latest is not None and latest.status == "fechado":
            logger.info(
                "session=%s state=new reason=ticket_fechado",
                session.session_id,
            )
            session.state = SessionState.NEW
            session.intent = None
            session.history = []
            session.turns = 0
            session.created_at = datetime.now(UTC)
            self._store.save(session)
            return None

        if ticket is None:
            return AgentResult(
                reply=ALREADY_ESCALATED_REPLY,
                action=ResponseAction.ESCALATE,
                escalated=True,
                escalation_reason="ja_escalado",
                summary=None,
                intent=session.intent,
            )

        self._record_client_turn(session, message)
        reply = TICKET_ACK_REPLY
        self._record_agent_turn(session, reply)
        self._store.save(session)

        try:
            self._tickets.append_message(ticket.id, "cliente", message)
        except Exception:
            logger.exception(
                "ticket_append_failed ticket_id=%d",
                ticket.id,
            )

        self._log_decision(
            session,
            ResponseAction.ESCALATE,
            "ja_escalado",
            None,
        )
        return AgentResult(
            reply=reply,
            action=ResponseAction.ESCALATE,
            escalated=True,
            escalation_reason="ja_escalado",
            summary=None,
            intent=session.intent,
        )

    async def _handle_out_of_scope(
        self,
        session: Session,
        message: str,
    ) -> AgentResult:
        chunks = retrieve(
            message,
            session.intent,
            self._embedder,
            min_score=self._settings.rag_min_score_outros,
        )
        chunks = [chunk for chunk in chunks if chunk.intent == FAQ_INTENT]
        if chunks:
            return await self._respond_with_llm(session, message, chunks)

        if session.turns >= self._settings.max_turns:
            return self._escalate(session, "limite_de_turnos")

        reply = OUT_OF_SCOPE_REPLY
        self._record_agent_turn(session, reply)
        self._store.save(session)
        self._log_decision(
            session,
            ResponseAction.OUT_OF_SCOPE,
            "fora_de_escopo",
            None,
        )
        return AgentResult(
            reply=reply,
            action=ResponseAction.OUT_OF_SCOPE,
            escalated=False,
            escalation_reason=None,
            summary=None,
            intent=session.intent,
        )

    async def _respond_with_llm(
        self,
        session: Session,
        message: str,
        chunks: list[Chunk],
    ) -> AgentResult:
        was_awaiting = session.state == SessionState.AWAITING_CONFIRMATION
        decision: AgentDecision = await generate_reply(
            session,
            message,
            chunks,
            self._llm,
        )
        top_score = chunks[0].score if chunks else None

        if decision.action == ResponseAction.ESCALATE:
            reason = "llm_falhou" if decision.failed else "llm_escalate"
            return self._escalate(
                session,
                reason,
                reply=decision.reply or ESCALATION_REPLY,
                summary=decision.summary,
                score=top_score,
            )

        if was_awaiting and decision.action == ResponseAction.GIVE_STEPS:
            return self._escalate(
                session,
                "problema_persistente",
                score=top_score,
            )

        next_state = self._state_for_action(decision.action)
        if (
            next_state != SessionState.RESOLVED
            and session.turns >= self._settings.max_turns
        ):
            return self._escalate(
                session,
                "limite_de_turnos",
                score=top_score,
            )

        session.state = next_state
        self._record_agent_turn(session, decision.reply)
        self._store.save(session)
        self._log_decision(
            session,
            decision.action,
            "ok",
            top_score,
        )
        return AgentResult(
            reply=decision.reply,
            action=decision.action,
            escalated=False,
            escalation_reason=None,
            summary=decision.summary,
            intent=session.intent,
        )

    @staticmethod
    def _has_diagnostic_loop(session: Session) -> bool:
        """Detecta duas perguntas de diagnóstico praticamente iguais."""
        if session.state != SessionState.DIAGNOSING:
            return False
        agent_replies = [
            turn.texto
            for turn in session.history
            if turn.role == "agente"
        ]
        if len(agent_replies) < 2:
            return False
        return (
            word_similarity(agent_replies[-2], agent_replies[-1])
            >= LOOP_SIMILARITY_THRESHOLD
        )

    def _intent_escalation_reason(
        self,
        result: IntentResult,
    ) -> str | None:
        if not should_escalate(
            result,
            self._settings.intent_confidence_threshold,
        ):
            return None
        if result.failed:
            return "llm_failed"
        if result.confidence < self._settings.intent_confidence_threshold:
            return "baixa_confianca"
        if result.asked_for_human:
            return "pediu_humano"
        if result.sentiment == "muito_negativo":
            return "sentimento_muito_negativo"
        return "reclamacao"

    @staticmethod
    def _state_for_action(action: ResponseAction) -> SessionState:
        if action == ResponseAction.ASK_DIAGNOSTIC:
            return SessionState.DIAGNOSING
        if action == ResponseAction.GIVE_STEPS:
            return SessionState.AWAITING_CONFIRMATION
        if action == ResponseAction.CLOSE_RESOLVED:
            return SessionState.RESOLVED
        if action == ResponseAction.OUT_OF_SCOPE:
            return SessionState.NEW
        return SessionState.ESCALATED

    @staticmethod
    def _record_client_turn(session: Session, message: str) -> None:
        session.history.append(Turn(role="cliente", texto=message))
        session.turns += 1

    @staticmethod
    def _record_agent_turn(session: Session, reply: str) -> None:
        session.history.append(Turn(role="agente", texto=reply))

    def _escalate(
        self,
        session: Session,
        reason: str,
        *,
        reply: str = ESCALATION_REPLY,
        summary: str | None = None,
        score: float | None = None,
    ) -> AgentResult:
        session.state = SessionState.ESCALATED
        self._record_agent_turn(session, reply)
        effective_summary = summary or self._deterministic_summary(
            session,
            reason,
        )
        self._store.save(session)
        self._create_ticket(session, reason, effective_summary)
        self._log_decision(
            session,
            ResponseAction.ESCALATE,
            reason,
            score,
        )
        return AgentResult(
            reply=reply,
            action=ResponseAction.ESCALATE,
            escalated=True,
            escalation_reason=reason,
            summary=effective_summary,
            intent=session.intent,
        )

    @staticmethod
    def _deterministic_summary(session: Session, reason: str) -> str:
        """Monta um resumo quando o LLM não forneceu um."""
        intent = _intent_value(session.intent)
        client_messages = [
            turn.texto
            for turn in session.history
            if turn.role == "cliente"
        ][-2:]
        detail = " | ".join(client_messages) or "sem mensagens do cliente"
        summary = (
            f"Atendimento escalado por {reason} (intent {intent}). "
            f"Últimas mensagens do cliente: {detail}"
        )
        return summary[:500]

    def _create_ticket(
        self,
        session: Session,
        reason: str,
        summary: str,
    ) -> None:
        if self._tickets is None:
            return
        categoria = (
            session.intent.value
            if session.intent is not None
            else "nao_classificado"
        )
        try:
            self._tickets.create_ticket(
                session_id=session.session_id,
                customer_ref=session.session_id,
                categoria=categoria,
                motivo=reason,
                resumo=summary,
                historico=list(session.history),
            )
        except Exception:
            logger.exception(
                "ticket_creation_failed reason=%s",
                reason,
            )

    def _safe_escalation(self, session_id: str) -> AgentResult:
        intent: Intent | None = None
        summary = (
            "Falha técnica no atendimento; encaminhar para atendimento "
            "humano."
        )
        session: Session | None = None
        try:
            session = self._store.get(session_id)
            if session is None:
                session = Session(session_id=session_id)
            intent = session.intent
            session.state = SessionState.ESCALATED
            self._store.save(session)
        except Exception:
            logger.exception("agent_failed reason=internal_escalation")

        if session is not None:
            self._create_ticket(session, "erro_interno", summary)

        return AgentResult(
            reply=ESCALATION_REPLY,
            action=ResponseAction.ESCALATE,
            escalated=True,
            escalation_reason="erro_interno",
            summary=summary,
            intent=intent,
        )

    @staticmethod
    def _log_decision(
        session: Session,
        action: ResponseAction,
        reason: str,
        score: float | None,
    ) -> None:
        logger.info(
            "intent=%s action=%s reason=%s state=%s top1_score=%s",
            _intent_value(session.intent),
            action.value,
            reason,
            session.state.value,
            f"{score:.3f}" if score is not None else "none",
        )
