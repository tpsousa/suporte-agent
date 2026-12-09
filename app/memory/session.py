"""Armazenamento e recuperação de sessões de atendimento."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Literal, Protocol

from app.agent.intent import Intent

TurnRole = Literal["cliente", "agente"]


class SessionState(str, Enum):
    """Estados possíveis de uma sessão de atendimento."""

    NEW = "new"
    DIAGNOSING = "diagnosing"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    ESCALATED = "escalated"
    RESOLVED = "resolved"


@dataclass(frozen=True)
class Turn:
    """Uma mensagem trocada na conversa, com o texto original."""

    role: TurnRole
    texto: str


@dataclass
class Session:
    """Estado e histórico de uma conversa com o cliente."""

    session_id: str
    state: SessionState = SessionState.NEW
    intent: Intent | None = None
    history: list[Turn] = field(default_factory=list)
    turns: int = 0
    created_at: datetime = field(
        default_factory=lambda: datetime.now(UTC)
    )


class SessionStore(Protocol):
    """Contrato de persistência das sessões."""

    def get(self, session_id: str) -> Session | None:
        """Retorna a sessão existente ou None."""
        ...

    def save(self, session: Session) -> None:
        """Persiste a sessão informada."""
        ...


class InMemorySessionStore:
    """Armazena sessões em memória, adequado para testes e para o MVP."""

    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id)

    def save(self, session: Session) -> None:
        self._sessions[session.session_id] = session
