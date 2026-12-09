"""Testes das funções puras do simulador de chat, sem rede e sem LLM."""

import importlib.util
from pathlib import Path

import pytest

from app.agent.intent import Intent
from app.agent.orchestrator import AgentResult
from app.agent.responder import ResponseAction
from app.memory.session import Session, SessionState, Turn

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "chat_cli.py"
_SPEC = importlib.util.spec_from_file_location("chat_cli_under_test", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
chat_cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chat_cli)


def _result(
    *,
    escalated: bool = False,
    escalation_reason: str | None = None,
    summary: str | None = None,
    intent: Intent = Intent.INTERNET_LENTA,
) -> AgentResult:
    return AgentResult(
        reply="Resposta do agente.",
        action=(
            ResponseAction.ESCALATE
            if escalated
            else ResponseAction.ASK_DIAGNOSTIC
        ),
        escalated=escalated,
        escalation_reason=escalation_reason,
        summary=summary,
        intent=intent,
    )


def _session() -> Session:
    return Session(
        session_id="s1",
        state=SessionState.DIAGNOSING,
        intent=Intent.INTERNET_LENTA,
        turns=2,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/novo", chat_cli.Command.NEW),
        (" /DEBUG ", chat_cli.Command.DEBUG),
        ("/historico", chat_cli.Command.HISTORY),
        ("/sair", chat_cli.Command.EXIT),
        ("oi", None),
        ("/desconhecido", None),
        ("", None),
    ],
)
def test_parse_command(text: str, expected: object) -> None:
    assert chat_cli.parse_command(text) == expected


def test_is_command_detects_slash_prefix() -> None:
    assert chat_cli.is_command(" /novo") is True
    assert chat_cli.is_command("minha internet caiu") is False


def test_format_debug_panel_shows_required_fields() -> None:
    panel = chat_cli.format_debug_panel(_result(), _session(), 1.234)

    assert "intent: internet_lenta" in panel
    assert "action: ask_diagnostic" in panel
    assert "state: diagnosing" in panel
    assert "turnos: 2" in panel
    assert "escalated: False" in panel
    assert "escalation_reason: none" in panel
    assert "tempo: 1.23s" in panel
    assert "[TICKET SIMULADO]" not in panel


def test_format_debug_panel_shows_ticket_when_escalated() -> None:
    result = _result(
        escalated=True,
        escalation_reason="pedido de reembolso",
        summary="Cliente pediu reembolso.",
        intent=Intent.FATURA_BOLETO,
    )
    session = Session(
        session_id="s1",
        state=SessionState.ESCALATED,
        intent=Intent.FATURA_BOLETO,
        turns=1,
    )

    panel = chat_cli.format_debug_panel(result, session, 0.5)

    assert "escalated: True" in panel
    assert "escalation_reason: pedido de reembolso" in panel
    assert "resumo: Cliente pediu reembolso." in panel
    assert (
        "[TICKET SIMULADO] categoria=fatura_boleto "
        "motivo=pedido de reembolso"
    ) in panel


def test_format_history_lists_turns() -> None:
    session = _session()
    session.history = [
        Turn(role="cliente", texto="minha internet caiu"),
        Turn(role="agente", texto="Reinicie o roteador."),
    ]

    history = chat_cli.format_history(session)

    assert "Cliente: minha internet caiu" in history
    assert "Agente: Reinicie o roteador." in history


def test_format_history_handles_empty_session() -> None:
    assert chat_cli.format_history(None) == "Histórico vazio."
    assert chat_cli.format_history(_session()) == "Histórico vazio."


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("RateLimitError (HTTP 429)", True),
        ("Too many requests", True),
        ("tokens per minute exceeded", True),
        ("Falha de conexão", False),
    ],
)
def test_is_rate_limit_error(message: str, expected: bool) -> None:
    error = chat_cli.LLMError(message)
    assert chat_cli.is_rate_limit_error(error) is expected
