"""Serviço de criação e gestão de tickets em SQLite."""

import hashlib
import logging
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.config import (
    DEV_TICKET_SALT,
    PRODUCTION_ENVS,
    Settings,
    sqlite_path,
)
from app.memory.session import Turn

logger = logging.getLogger(__name__)

TICKET_STATUSES = ("aberto", "em_atendimento", "fechado")
MESSAGE_ROLES = ("cliente", "agente", "sistema")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    customer_ref TEXT NOT NULL,
    categoria TEXT NOT NULL,
    motivo_escalonamento TEXT,
    resumo TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'aberto',
    criado_em TEXT NOT NULL,
    atualizado_em TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tickets_session_status
    ON tickets (session_id, status);

CREATE TABLE IF NOT EXISTS ticket_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    texto TEXT NOT NULL,
    criado_em TEXT NOT NULL,
    FOREIGN KEY (ticket_id) REFERENCES tickets (id)
);

CREATE INDEX IF NOT EXISTS idx_ticket_messages_ticket
    ON ticket_messages (ticket_id);
"""


@dataclass(frozen=True)
class Ticket:
    """Ticket de atendimento humano."""

    id: int
    session_id: str
    customer_ref: str
    categoria: str
    motivo_escalonamento: str | None
    resumo: str
    status: str
    criado_em: str
    atualizado_em: str


@dataclass(frozen=True)
class TicketMessage:
    """Mensagem associada a um ticket."""

    id: int
    ticket_id: int
    role: str
    texto: str
    criado_em: str


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _row_to_ticket(row: sqlite3.Row) -> Ticket:
    return Ticket(
        id=int(row["id"]),
        session_id=str(row["session_id"]),
        customer_ref=str(row["customer_ref"]),
        categoria=str(row["categoria"]),
        motivo_escalonamento=row["motivo_escalonamento"],
        resumo=str(row["resumo"]),
        status=str(row["status"]),
        criado_em=str(row["criado_em"]),
        atualizado_em=str(row["atualizado_em"]),
    )


def _row_to_message(row: sqlite3.Row) -> TicketMessage:
    return TicketMessage(
        id=int(row["id"]),
        ticket_id=int(row["ticket_id"]),
        role=str(row["role"]),
        texto=str(row["texto"]),
        criado_em=str(row["criado_em"]),
    )


HistoryItem = Turn | tuple[str, str] | Mapping[str, str]


def _normalize_history(
    historico: Iterable[HistoryItem],
) -> list[tuple[str, str]]:
    normalized: list[tuple[str, str]] = []
    for item in historico:
        if isinstance(item, Turn):
            normalized.append((item.role, item.texto))
        elif isinstance(item, Mapping):
            normalized.append((str(item["role"]), str(item["texto"])))
        else:
            role, texto = item
            normalized.append((str(role), str(texto)))
    return normalized


class TicketService:
    """Persiste tickets e mensagens em SQLite usando a biblioteca padrão."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._salt = self._resolve_salt()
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

    def _resolve_salt(self) -> str:
        salt = str(getattr(self._settings, "ticket_salt", "") or "").strip()
        if salt:
            return salt

        app_env = str(getattr(self._settings, "app_env", "dev")).strip().lower()
        if app_env in PRODUCTION_ENVS:
            raise ValueError(
                "TICKET_SALT é obrigatório no ambiente de produção."
            )

        logger.warning(
            "ticket_salt_missing using_dev_default app_env=%s",
            app_env,
        )
        return DEV_TICKET_SALT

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

    def hash_customer_ref(self, customer_ref: str) -> str:
        """Gera o hash SHA-256 do identificador com o salt configurado."""
        return hashlib.sha256(
            f"{self._salt}{customer_ref}".encode()
        ).hexdigest()

    def _append_history(
        self,
        connection: sqlite3.Connection,
        ticket_id: int,
        historico: Iterable[HistoryItem],
    ) -> None:
        messages = _normalize_history(historico)
        if not messages:
            return

        rows = connection.execute(
            "SELECT role, texto FROM ticket_messages "
            "WHERE ticket_id = ? ORDER BY id ASC",
            (ticket_id,),
        ).fetchall()
        existing = [(str(row["role"]), str(row["texto"])) for row in rows]

        if len(messages) >= len(existing) and messages[: len(existing)] == existing:
            pending = messages[len(existing) :]
        elif len(messages) < len(existing):
            pending = []
        else:
            pending = messages

        now = _utc_now()
        connection.executemany(
            "INSERT INTO ticket_messages "
            "(ticket_id, role, texto, criado_em) VALUES (?, ?, ?, ?)",
            [
                (ticket_id, role, texto, now)
                for role, texto in pending
            ],
        )

    def create_ticket(
        self,
        session_id: str,
        customer_ref: str,
        categoria: str,
        motivo: str | None,
        resumo: str | None,
        historico: Iterable[HistoryItem],
    ) -> Ticket:
        """Cria um ticket aberto ou acrescenta mensagens a um já existente."""
        now = _utc_now()
        hashed_ref = self.hash_customer_ref(customer_ref)

        with self._connection() as connection:
            existing = connection.execute(
                "SELECT * FROM tickets "
                "WHERE session_id = ? AND status != 'fechado' "
                "ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()

            if existing is not None:
                ticket_id = int(existing["id"])
                connection.execute(
                    "UPDATE tickets SET motivo_escalonamento = ?, "
                    "resumo = ?, atualizado_em = ? WHERE id = ?",
                    (motivo, resumo or "", now, ticket_id),
                )
                self._append_history(connection, ticket_id, historico)
                row = connection.execute(
                    "SELECT * FROM tickets WHERE id = ?",
                    (ticket_id,),
                ).fetchone()
                return _row_to_ticket(row)

            cursor = connection.execute(
                "INSERT INTO tickets "
                "(session_id, customer_ref, categoria, motivo_escalonamento, "
                "resumo, status, criado_em, atualizado_em) "
                "VALUES (?, ?, ?, ?, ?, 'aberto', ?, ?)",
                (
                    session_id,
                    hashed_ref,
                    categoria,
                    motivo,
                    resumo or "",
                    now,
                    now,
                ),
            )
            ticket_id = int(cursor.lastrowid)
            self._append_history(connection, ticket_id, historico)
            row = connection.execute(
                "SELECT * FROM tickets WHERE id = ?",
                (ticket_id,),
            ).fetchone()
            return _row_to_ticket(row)

    def append_message(
        self,
        ticket_id: int,
        role: str,
        texto: str,
    ) -> int:
        """Acrescenta uma mensagem ao ticket e retorna o id gerado."""
        if role not in MESSAGE_ROLES:
            raise ValueError(f"Role inválido para mensagem: {role}")

        now = _utc_now()
        with self._connection() as connection:
            ticket = connection.execute(
                "SELECT id FROM tickets WHERE id = ?",
                (ticket_id,),
            ).fetchone()
            if ticket is None:
                raise ValueError(f"Ticket não encontrado: {ticket_id}")

            cursor = connection.execute(
                "INSERT INTO ticket_messages "
                "(ticket_id, role, texto, criado_em) VALUES (?, ?, ?, ?)",
                (ticket_id, role, texto, now),
            )
            connection.execute(
                "UPDATE tickets SET atualizado_em = ? WHERE id = ?",
                (now, ticket_id),
            )
            return int(cursor.lastrowid)

    def get_ticket(self, ticket_id: int) -> Ticket | None:
        """Retorna um ticket pelo id."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM tickets WHERE id = ?",
                (ticket_id,),
            ).fetchone()
            return _row_to_ticket(row) if row is not None else None

    def get_open_ticket(self, session_id: str) -> Ticket | None:
        """Retorna o ticket não fechado mais recente da sessão."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM tickets "
                "WHERE session_id = ? AND status != 'fechado' "
                "ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            return _row_to_ticket(row) if row is not None else None

    def get_latest_ticket(self, session_id: str) -> Ticket | None:
        """Retorna o ticket mais recente da sessão, inclusive fechado."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM tickets WHERE session_id = ? "
                "ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            return _row_to_ticket(row) if row is not None else None

    def close_ticket(self, ticket_id: int) -> Ticket | None:
        """Marca o ticket como fechado."""
        now = _utc_now()
        with self._connection() as connection:
            connection.execute(
                "UPDATE tickets SET status = 'fechado', atualizado_em = ? "
                "WHERE id = ?",
                (now, ticket_id),
            )
            row = connection.execute(
                "SELECT * FROM tickets WHERE id = ?",
                (ticket_id,),
            ).fetchone()
            return _row_to_ticket(row) if row is not None else None

    def list_tickets(self, status: str | None = None) -> list[Ticket]:
        """Lista tickets, opcionalmente filtrando por status."""
        query = "SELECT * FROM tickets"
        params: tuple[str, ...] = ()
        if status is not None:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY id ASC"

        with self._connection() as connection:
            rows = connection.execute(query, params).fetchall()
            return [_row_to_ticket(row) for row in rows]

    def list_messages(self, ticket_id: int) -> list[TicketMessage]:
        """Lista as mensagens de um ticket em ordem cronológica."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM ticket_messages WHERE ticket_id = ? "
                "ORDER BY id ASC",
                (ticket_id,),
            ).fetchall()
            return [_row_to_message(row) for row in rows]
