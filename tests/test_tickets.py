"""Testes do serviço de tickets e do store SQLite de sessões."""

import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.agent.intent import Intent
from app.config import sqlite_path
from app.memory.session import (
    Session,
    SessionState,
    SqliteSessionStore,
    Turn,
)
from app.tickets.service import TicketService


def _settings(
    tmp_path: Path,
    *,
    ttl_minutes: int = 120,
) -> SimpleNamespace:
    return SimpleNamespace(
        database_url=f"sqlite:///{tmp_path / 'app.db'}",
        ticket_salt="salt-de-teste",
        app_env="test",
        session_ttl_minutes=ttl_minutes,
    )


def test_create_ticket_with_messages_and_append(tmp_path: Path) -> None:
    service = TicketService(_settings(tmp_path))

    ticket = service.create_ticket(
        session_id="s1",
        customer_ref="11999998888",
        categoria="internet_lenta",
        motivo="sem_contexto",
        resumo="Cliente sem contexto para a dúvida.",
        historico=[
            Turn(role="cliente", texto="minha internet está lenta"),
            Turn(role="agente", texto="Reinicie o roteador."),
        ],
    )

    assert ticket.id > 0
    assert ticket.status == "aberto"
    assert ticket.motivo_escalonamento == "sem_contexto"
    messages = service.list_messages(ticket.id)
    assert [(message.role, message.texto) for message in messages] == [
        ("cliente", "minha internet está lenta"),
        ("agente", "Reinicie o roteador."),
    ]

    message_id = service.append_message(
        ticket.id,
        "cliente",
        "ainda estou sem internet",
    )

    assert message_id > 0
    messages = service.list_messages(ticket.id)
    assert messages[-1].role == "cliente"
    assert messages[-1].texto == "ainda estou sem internet"


def test_create_ticket_does_not_duplicate_open_ticket(
    tmp_path: Path,
) -> None:
    service = TicketService(_settings(tmp_path))

    first = service.create_ticket(
        "s1",
        "11999998888",
        "internet_lenta",
        "sem_contexto",
        "Primeiro resumo.",
        [
            Turn(role="cliente", texto="minha internet está lenta"),
            Turn(role="agente", texto="Reinicie o roteador."),
        ],
    )
    second = service.create_ticket(
        "s1",
        "11999998888",
        "internet_lenta",
        "problema_persistente",
        "Segundo resumo.",
        [
            Turn(role="cliente", texto="minha internet está lenta"),
            Turn(role="agente", texto="Reinicie o roteador."),
            Turn(role="cliente", texto="continua lenta"),
        ],
    )

    assert second.id == first.id
    assert len(service.list_tickets()) == 1
    assert second.resumo == "Segundo resumo."
    messages = service.list_messages(first.id)
    assert [message.texto for message in messages] == [
        "minha internet está lenta",
        "Reinicie o roteador.",
        "continua lenta",
    ]


def test_customer_ref_is_salted_hash_without_original_value(
    tmp_path: Path,
) -> None:
    service = TicketService(_settings(tmp_path))
    identifier = "11999998888"

    ticket = service.create_ticket(
        "s1",
        identifier,
        "outros",
        "pediu_humano",
        "Resumo.",
        [],
    )
    other = service.create_ticket(
        "s2",
        identifier,
        "outros",
        "pediu_humano",
        "Resumo.",
        [],
    )

    assert ticket.customer_ref != identifier
    assert identifier not in ticket.customer_ref
    assert len(ticket.customer_ref) == 64
    assert all(char in "0123456789abcdef" for char in ticket.customer_ref)
    assert ticket.customer_ref == other.customer_ref


def test_close_ticket_and_filter_by_status(tmp_path: Path) -> None:
    service = TicketService(_settings(tmp_path))
    ticket = service.create_ticket(
        "s1",
        "11999998888",
        "outros",
        "pediu_humano",
        "Resumo.",
        [],
    )

    closed = service.close_ticket(ticket.id)

    assert closed is not None
    assert closed.status == "fechado"
    assert service.get_open_ticket("s1") is None
    assert service.get_latest_ticket("s1") is not None
    assert service.get_latest_ticket("s1").status == "fechado"
    assert [item.id for item in service.list_tickets("fechado")] == [
        ticket.id
    ]
    assert service.list_tickets("aberto") == []


def test_ticket_service_requires_salt_in_production(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    settings.ticket_salt = ""
    settings.app_env = "prod"

    with pytest.raises(ValueError):
        TicketService(settings)


def test_ticket_service_uses_dev_salt_with_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings(tmp_path)
    settings.ticket_salt = ""
    settings.app_env = "dev"

    with caplog.at_level(logging.WARNING):
        service = TicketService(settings)

    assert "ticket_salt_missing" in caplog.text
    ticket = service.create_ticket(
        "s1",
        "11999998888",
        "outros",
        "pediu_humano",
        "Resumo.",
        [],
    )
    assert ticket.customer_ref == service.hash_customer_ref("11999998888")


def test_sqlite_session_store_round_trip(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = SqliteSessionStore(settings)
    session = Session(
        session_id="s1",
        state=SessionState.DIAGNOSING,
        intent=Intent.INTERNET_LENTA,
        history=[
            Turn(role="cliente", texto="minha internet está lenta"),
            Turn(role="agente", texto="Reinicie o roteador."),
        ],
        turns=2,
    )

    store.save(session)
    loaded = store.get("s1")

    assert loaded is not None
    assert loaded.session_id == "s1"
    assert loaded.state == SessionState.DIAGNOSING
    assert loaded.intent == Intent.INTERNET_LENTA
    assert loaded.history == session.history
    assert loaded.turns == 2
    assert loaded.created_at == session.created_at


def test_sqlite_session_store_expires_after_ttl(tmp_path: Path) -> None:
    settings = _settings(tmp_path, ttl_minutes=120)
    store = SqliteSessionStore(settings)
    store.save(Session(session_id="s1", turns=1))

    db_path = sqlite_path(settings.database_url)
    old_timestamp = (datetime.now(UTC) - timedelta(minutes=121)).isoformat()
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE sessions SET atualizado_em = ? WHERE session_id = ?",
            (old_timestamp, "s1"),
        )

    assert store.get("s1") is None

    with sqlite3.connect(db_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM sessions"
        ).fetchone()[0]
    assert count == 0

    new_session = Session(session_id="s1", turns=1)
    store.save(new_session)
    assert store.get("s1") is not None
