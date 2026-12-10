"""Testes de integração entre orquestrador e tickets em SQLite."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.agent.orchestrator as orchestrator_module
from app.agent.intent import Intent
from app.agent.orchestrator import (
    ESCALATION_REPLY,
    OUT_OF_SCOPE_REPLY,
    TICKET_ACK_REPLY,
    Orchestrator,
)
from app.memory.session import InMemorySessionStore, SessionState
from app.rag.retriever import Chunk
from app.tickets.service import TicketService


class FakeLLM:
    """Cliente LLM roteirizado que registra as chamadas."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def complete_json(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self._responses:
            raise AssertionError("FakeLLM sem resposta roteirizada")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class NoopEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return []

    def embed_query(self, text: str) -> list[float]:
        return []


class FailingTicketService:
    """Ticket service que falha em todas as operações."""

    def create_ticket(self, **kwargs: object) -> None:
        raise RuntimeError("falha no banco")

    def get_open_ticket(self, session_id: str) -> None:
        return None

    def get_latest_ticket(self, session_id: str) -> None:
        return None

    def append_message(self, ticket_id: int, role: str, texto: str) -> None:
        raise RuntimeError("falha no banco")


def _settings(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        database_url=f"sqlite:///{tmp_path / 'app.db'}",
        ticket_salt="salt-de-teste",
        app_env="test",
        session_ttl_minutes=120,
        chroma_path=str(tmp_path / "chroma"),
        rag_min_score=0.30,
        rag_min_score_outros=0.50,
        max_turns=6,
        intent_confidence_threshold=0.70,
    )


def _intent_json(intent: str = "internet_lenta") -> str:
    return json.dumps(
        {
            "intent": intent,
            "confidence": 0.95,
            "sentiment": "negativo",
            "asked_for_human": False,
        }
    )


def _decision_json(
    action: str,
    reply: str,
    summary: str,
) -> str:
    return json.dumps(
        {"action": action, "reply": reply, "summary": summary}
    )


def _build(
    tmp_path: Path,
    llm: FakeLLM,
    *,
    tickets: object | None = None,
) -> tuple[Orchestrator, TicketService | object, InMemorySessionStore]:
    settings = _settings(tmp_path)
    service = tickets if tickets is not None else TicketService(settings)
    store = InMemorySessionStore()
    orchestrator = Orchestrator(
        llm=llm,
        embedder=NoopEmbedder(),
        store=store,
        settings=settings,
        tickets=service,
    )
    return orchestrator, service, store


async def test_escalation_creates_ticket_with_summary_and_history(
    tmp_path: Path,
) -> None:
    orchestrator, service, _ = _build(tmp_path, FakeLLM([]))

    result = await orchestrator.handle_message(
        "s1",
        "quero reembolso do valor 987654",
    )

    assert result.escalated is True
    assert isinstance(service, TicketService)
    ticket = service.get_open_ticket("s1")
    assert ticket is not None
    assert ticket.categoria == "nao_classificado"
    assert ticket.motivo_escalonamento == "reembolso"
    assert result.summary == ticket.resumo
    assert "Atendimento escalado por" in ticket.resumo

    messages = service.list_messages(ticket.id)
    assert messages[0].role == "cliente"
    assert messages[0].texto == "quero reembolso do valor 987654"
    assert messages[-1].role == "agente"
    assert messages[-1].texto == ESCALATION_REPLY


async def test_message_after_escalation_is_appended_without_llm(
    tmp_path: Path,
) -> None:
    llm = FakeLLM([])
    orchestrator, service, _ = _build(tmp_path, llm)
    await orchestrator.handle_message("s1", "quero reembolso")
    assert isinstance(service, TicketService)
    ticket = service.get_open_ticket("s1")
    assert ticket is not None
    before = len(service.list_messages(ticket.id))

    result = await orchestrator.handle_message(
        "s1",
        "alguma novidade sobre o meu caso?",
    )

    assert result.reply == TICKET_ACK_REPLY
    assert result.escalated is True
    assert llm.calls == []
    messages = service.list_messages(ticket.id)
    assert len(messages) == before + 1
    assert messages[-1].role == "cliente"
    assert messages[-1].texto == "alguma novidade sobre o meu caso?"


async def test_closed_ticket_reopens_session_as_new(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = FakeLLM([_intent_json("outros")])
    orchestrator, service, store = _build(tmp_path, llm)
    await orchestrator.handle_message("s1", "quero reembolso")

    assert isinstance(service, TicketService)
    ticket = service.get_open_ticket("s1")
    assert ticket is not None
    service.close_ticket(ticket.id)

    monkeypatch.setattr(
        orchestrator_module,
        "retrieve",
        lambda *args, **kwargs: [],
    )
    result = await orchestrator.handle_message(
        "s1",
        "qual a previsão do tempo para amanhã?",
    )

    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.NEW
    assert session.intent == Intent.OUTROS
    assert result.reply == OUT_OF_SCOPE_REPLY
    assert result.escalated is False
    assert service.get_open_ticket("s1") is None


async def test_ticket_creation_failure_does_not_break_escalation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    orchestrator, _, store = _build(
        tmp_path,
        FakeLLM([]),
        tickets=FailingTicketService(),
    )

    with caplog.at_level(logging.ERROR):
        result = await orchestrator.handle_message(
            "s1",
            "quero reembolso do valor 987654",
        )

    assert result.escalated is True
    assert result.reply == ESCALATION_REPLY
    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.ESCALATED
    assert "987654" not in caplog.text


async def test_use_llm_summary_when_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = "Cliente quer suporte sobre a lentidão."
    llm = FakeLLM(
        [
            _intent_json("internet_lenta"),
            _decision_json(
                "escalate",
                "Vou encaminhar seu caso.",
                summary,
            ),
        ]
    )
    monkeypatch.setattr(
        orchestrator_module,
        "retrieve",
        lambda *args, **kwargs: [
            Chunk(
                texto="Reinicie o roteador.",
                intent="internet_lenta",
                titulo="Internet lenta",
                secao="Reinício",
                score=0.9,
                escalar=False,
            )
        ],
    )
    orchestrator, service, _ = _build(tmp_path, llm)

    result = await orchestrator.handle_message(
        "s1",
        "minha internet está lenta",
    )

    assert result.escalated is True
    assert result.summary == summary
    assert isinstance(service, TicketService)
    ticket = service.get_open_ticket("s1")
    assert ticket is not None
    assert ticket.resumo == summary
    assert ticket.motivo_escalonamento == "llm_escalate"
    messages = service.list_messages(ticket.id)
    assert messages[-1].texto == "Vou encaminhar seu caso."
