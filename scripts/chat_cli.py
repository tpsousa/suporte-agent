"""Simulador de chat no terminal usando o orquestrador real."""

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError

from app.agent.orchestrator import AgentResult, Orchestrator
from app.config import Settings, get_settings
from app.llm.base import LLMClient, LLMError
from app.llm.openai_compat import OpenAICompatibleClient
from app.memory.session import InMemorySessionStore, Session
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.ingest import COLLECTION_NAME

RATE_LIMIT_MESSAGE = (
    "Limite de tokens por minuto atingido no provedor. "
    "Aguarde alguns instantes e envie a mensagem novamente."
)
TRANSCRIPT_WARNING = (
    "Atenção: o arquivo de transcript conterá texto real de cliente. "
    "Não versione esse arquivo; a pasta data/ já está no .gitignore."
)
UNKNOWN_COMMAND_MESSAGE = (
    "Comando desconhecido. Use /novo, /debug, /historico ou /sair."
)
RATE_LIMIT_MARKERS = (
    "429",
    "rate limit",
    "ratelimit",
    "rate_limit",
    "too many requests",
    "tokens per min",
    "tpm",
    "quota",
    "resource_exhausted",
)


class Command(str, Enum):
    """Comandos disponíveis no simulador."""

    NEW = "/novo"
    DEBUG = "/debug"
    HISTORY = "/historico"
    EXIT = "/sair"


def parse_command(text: str) -> Command | None:
    """Converte uma linha em comando, ou None se não for um comando conhecido."""
    normalized = text.strip().lower()
    for command in Command:
        if normalized == command.value:
            return command
    return None


def is_command(text: str) -> bool:
    """Indica se a linha parece um comando (começa com barra)."""
    return text.strip().startswith("/")


def is_rate_limit_error(error: LLMError) -> bool:
    """Identifica erros de limite de uso/tokens por minuto."""
    message = str(error).lower()
    return any(marker in message for marker in RATE_LIMIT_MARKERS)


def format_debug_panel(
    result: AgentResult,
    session: Session | None,
    elapsed_seconds: float,
) -> str:
    """Monta o painel de depuração exibido após cada resposta."""
    intent = result.intent.value if result.intent is not None else "none"
    state = session.state.value if session is not None else "desconhecida"
    turns = session.turns if session is not None else 0

    lines = [
        "--- depuração ---",
        f"intent: {intent}",
        f"action: {result.action.value}",
        f"state: {state}",
        f"turnos: {turns}",
        f"escalated: {result.escalated}",
        f"escalation_reason: {result.escalation_reason or 'none'}",
        f"tempo: {elapsed_seconds:.2f}s",
    ]
    if result.escalated:
        lines.append(f"resumo: {result.summary or 'none'}")
        reason = result.escalation_reason or "none"
        lines.append(
            f"[TICKET SIMULADO] categoria={intent} motivo={reason}"
        )
    lines.append("-----------------")
    return "\n".join(lines)


def format_history(session: Session | None) -> str:
    """Formata o histórico da sessão para exibição no terminal."""
    if session is None or not session.history:
        return "Histórico vazio."
    labels = {"cliente": "Cliente", "agente": "Agente"}
    return "\n".join(
        f"{labels.get(turn.role, turn.role)}: {turn.texto}"
        for turn in session.history
    )


def append_transcript(
    path: Path,
    session_id: str,
    role: str,
    text: str,
    **extra: object,
) -> None:
    """Acrescenta uma linha JSONL ao arquivo de transcript."""
    record: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        "role": role,
        "texto": text,
    }
    record.update(extra)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


class _ErrorTrackingLLM:
    """Guarda o último LLMError para o CLI detectar limite de uso."""

    def __init__(self, client: LLMClient) -> None:
        self._client = client
        self.last_error: LLMError | None = None

    async def complete_json(self, system: str, user: str) -> str:
        try:
            return await self._client.complete_json(system, user)
        except LLMError as error:
            self.last_error = error
            raise


def rag_chunk_count(chroma_path: str) -> int:
    """Retorna a quantidade de chunks da coleção, ou 0 se ela não existir."""
    client = chromadb.PersistentClient(path=chroma_path)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except NotFoundError:
        return 0
    return collection.count()


def _new_session_id() -> str:
    return f"cli-{uuid.uuid4().hex[:8]}"


def _read_line(prompt: str) -> str | None:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _print_startup(settings: Settings, chunk_count: int) -> None:
    print(f"Provider: {settings.llm_provider}")
    print(f"Model: {settings.llm_model}")
    if chunk_count > 0:
        print(f"RAG: {chunk_count} chunks na coleção '{COLLECTION_NAME}'.")
    else:
        print("RAG: base não ingerida (coleção vazia ou inexistente).")
        print(
            "Execute `uv run python -m app.rag.ingest` antes de usar o "
            "simulador."
        )


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    chunk_count = rag_chunk_count(settings.chroma_path)
    _print_startup(settings, chunk_count)
    if chunk_count == 0:
        return 1

    transcript_path = Path(args.transcript) if args.transcript else None
    if transcript_path is not None:
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        print(TRANSCRIPT_WARNING)
        print(f"Transcript: {transcript_path}")

    llm = OpenAICompatibleClient()
    tracking_llm = _ErrorTrackingLLM(llm)
    store = InMemorySessionStore()
    orchestrator = Orchestrator(
        llm=tracking_llm,
        embedder=FastEmbedEmbedder(),
        store=store,
        settings=settings,
    )

    session_id = _new_session_id()
    debug_enabled = True
    print(f"Sessão: {session_id}")
    print("Digite /novo, /debug, /historico ou /sair para controlar a sessão.")
    print()

    while True:
        line = _read_line("Você: ")
        if line is None:
            print("Até mais!")
            return 0

        text = line.strip()
        if not text:
            continue

        command = parse_command(text)
        if command is Command.EXIT:
            print("Até mais!")
            return 0
        if command is Command.NEW:
            session_id = _new_session_id()
            print(f"Nova sessão: {session_id}")
            continue
        if command is Command.DEBUG:
            debug_enabled = not debug_enabled
            print(f"Painel de depuração {'ligado' if debug_enabled else 'desligado'}.")
            continue
        if command is Command.HISTORY:
            print(format_history(store.get(session_id)))
            continue
        if command is None and is_command(text):
            print(UNKNOWN_COMMAND_MESSAGE)
            continue

        if transcript_path is not None:
            append_transcript(transcript_path, session_id, "cliente", text)

        tracking_llm.last_error = None
        started = time.perf_counter()
        result = await orchestrator.handle_message(session_id, text)
        elapsed = time.perf_counter() - started

        print(f"Agente: {result.reply}")
        if debug_enabled:
            print(format_debug_panel(result, store.get(session_id), elapsed))

        if transcript_path is not None:
            append_transcript(
                transcript_path,
                session_id,
                "agente",
                result.reply,
                intent=result.intent.value if result.intent else None,
                action=result.action.value,
                escalated=result.escalated,
                escalation_reason=result.escalation_reason,
            )

        if (
            tracking_llm.last_error is not None
            and is_rate_limit_error(tracking_llm.last_error)
        ):
            print(RATE_LIMIT_MESSAGE)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Simulador de chat no terminal do Suporte Agent."
    )
    parser.add_argument(
        "--transcript",
        metavar="ARQUIVO",
        default=None,
        help="Grava a conversa em JSONL no arquivo informado.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("\nAté mais!")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
