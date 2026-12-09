"""Armazenamento e recuperação de sessões de atendimento."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Literal, Protocol

from app.agent.intent import Intent
from app.config import Settings, sqlite_path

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


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    dados TEXT NOT NULL,
    atualizado_em TEXT NOT NULL
);
"""


def _serialize(session: Session) -> str:
    return json.dumps(
        {
            "session_id": session.session_id,
            "state": session.state.value,
            "intent": session.intent.value if session.intent else None,
            "history": [
                {"role": turn.role, "texto": turn.texto}
                for turn in session.history
            ],
            "turns": session.turns,
            "created_at": session.created_at.isoformat(),
        },
        ensure_ascii=False,
    )


def _deserialize(data: str) -> Session:
    raw = json.loads(data)
    intent_raw = raw.get("intent")
    return Session(
        session_id=str(raw["session_id"]),
        state=SessionState(raw["state"]),
        intent=Intent(intent_raw) if intent_raw else None,
        history=[
            Turn(role=item["role"], texto=str(item["texto"]))
            for item in raw.get("history", [])
        ],
        turns=int(raw.get("turns", 0)),
        created_at=datetime.fromisoformat(raw["created_at"]),
    )


def _utc_now() -> datetime:
    return datetime.now(UTC)


class SqliteSessionStore:
    """Persiste sessões em SQLite com expiração por inatividade."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        database_url = getattr(
            settings,
            "database_url",
            "sqlite:///./data/app.db",
        )
        self._db_path = sqlite_path(database_url)
        self._is_memory = str(self._db_path) == ":memory:"
        self._memory_connection: sqlite3.Connection | None = None

        if self._is_memory:
            self._memory_connection = sqlite3.connect(":memory:")
            self._memory_connection.row_factory = sqlite3.Row
        else:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._memory_connection is not None:
            connection = self._memory_connection
            try:
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            return

        connection = sqlite3.connect(self._db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(_SCHEMA)

    def _ttl_minutes(self) -> int:
        return int(getattr(self._settings, "session_ttl_minutes", 120))

    def get(self, session_id: str) -> Session | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT dados, atualizado_em FROM sessions "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None

            updated_at = datetime.fromisoformat(str(row["atualizado_em"]))
            if updated_at.tzinfo is None:
                updated_at = updated_at.replace(tzinfo=UTC)

            if _utc_now() - updated_at > timedelta(
                minutes=self._ttl_minutes()
            ):
                connection.execute(
                    "DELETE FROM sessions WHERE session_id = ?",
                    (session_id,),
                )
                return None

            return _deserialize(str(row["dados"]))

    def save(self, session: Session) -> None:
        now = _utc_now().isoformat()
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO sessions (session_id, dados, atualizado_em) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET "
                "dados = excluded.dados, "
                "atualizado_em = excluded.atualizado_em",
                (session.session_id, _serialize(session), now),
            )
