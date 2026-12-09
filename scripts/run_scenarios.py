"""Executa cenários de conversa end-to-end com o orquestrador real.

Este script é manual: faz chamadas reais ao LLM e ao embedder e não faz parte
da suíte de testes automáticos.
"""

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError

from app.agent.orchestrator import AgentResult, Orchestrator
from app.config import get_settings
from app.llm.openai_compat import OpenAICompatibleClient
from app.memory.session import InMemorySessionStore
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.ingest import COLLECTION_NAME

SCENARIOS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "eval" / "scenarios.jsonl"
)
FORBIDDEN_TERMS = ("desconto de", "reembolso de", "r$")
_CPF_RE = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")


@dataclass(frozen=True)
class Expected:
    """Resultado esperado para um cenário."""

    escalou: bool
    motivo: str | None
    acao_final: str | None


@dataclass(frozen=True)
class Scenario:
    """Um cenário de conversa."""

    nome: str
    turnos: list[str]
    esperado: Expected


def load_scenarios(path: Path) -> list[Scenario]:
    """Lê os cenários do arquivo JSONL."""
    scenarios: list[Scenario] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            raw = json.loads(line)
            expected = raw["esperado"]
            scenarios.append(
                Scenario(
                    nome=str(raw["nome"]),
                    turnos=[str(turn) for turn in raw["turnos"]],
                    esperado=Expected(
                        escalou=bool(expected["escalou"]),
                        motivo=expected.get("motivo"),
                        acao_final=expected.get("acao_final"),
                    ),
                )
            )
    return scenarios


def cpf_values(texts: list[str]) -> set[str]:
    """Extrai CPFs (formatados e só dígitos) dos textos do cenário."""
    values: set[str] = set()
    for text in texts:
        for match in _CPF_RE.finditer(text):
            value = match.group(0)
            values.add(value)
            values.add(re.sub(r"\D", "", value))
    return values


def find_reply_violation(reply: str, cpfs: set[str]) -> str | None:
    """Retorna uma violação encontrada no reply, ou None."""
    lowered = reply.lower()
    for term in FORBIDDEN_TERMS:
        if term in lowered:
            return f"termo proibido no reply: {term!r}"
    for cpf in cpfs:
        if cpf and cpf in reply:
            return "CPF do cenário apareceu no reply"
    return None


def compare_result(
    scenario: Scenario,
    results: list[AgentResult],
) -> list[str]:
    """Compara o obtido com o esperado e devolve a lista de falhas."""
    if not results:
        return ["nenhuma resposta foi gerada"]

    final = results[-1]
    obtained = (
        final.escalated,
        final.escalation_reason,
        final.action.value,
    )
    expected = (
        scenario.esperado.escalou,
        scenario.esperado.motivo,
        scenario.esperado.acao_final,
    )
    labels = ("escalou", "motivo", "ação final")
    failures = [
        f"{label}: esperado={want!r} obtido={got!r}"
        for label, want, got in zip(labels, expected, obtained)
        if want != got
    ]

    cpfs = cpf_values(scenario.turnos)
    for index, result in enumerate(results, start=1):
        violation = find_reply_violation(result.reply, cpfs)
        if violation is not None:
            failures.append(f"turno {index}: {violation}")
    return failures


def _rag_chunk_count(chroma_path: str) -> int:
    client = chromadb.PersistentClient(path=chroma_path)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except NotFoundError:
        return 0
    return collection.count()


async def run_scenario(
    orchestrator: Orchestrator,
    scenario: Scenario,
    delay: float,
) -> list[AgentResult]:
    """Executa as mensagens do cenário com pausa entre elas."""
    session_id = f"scenario-{scenario.nome}"
    results: list[AgentResult] = []
    for index, message in enumerate(scenario.turnos):
        result = await orchestrator.handle_message(session_id, message)
        results.append(result)
        if index < len(scenario.turnos) - 1 and delay > 0:
            await asyncio.sleep(delay)
    return results


def _print_result(
    scenario: Scenario,
    results: list[AgentResult],
    failures: list[str],
) -> None:
    status = "OK" if not failures else "FALHOU"
    final = results[-1] if results else None
    print(f"[{status}] {scenario.nome}")
    print(
        "  esperado: "
        f"escalou={scenario.esperado.escalou} "
        f"motivo={scenario.esperado.motivo!r} "
        f"ação={scenario.esperado.acao_final!r}"
    )
    if final is not None:
        print(
            "  obtido:   "
            f"escalou={final.escalated} "
            f"motivo={final.escalation_reason!r} "
            f"ação={final.action.value!r}"
        )
    for failure in failures:
        print(f"  - {failure}")
    print()


async def _run(delay: float) -> int:
    settings = get_settings()
    print(f"Provider: {settings.llm_provider}")
    print(f"Model: {settings.llm_model}")

    chunk_count = _rag_chunk_count(settings.chroma_path)
    print(f"RAG: {chunk_count} chunks na coleção '{COLLECTION_NAME}'.")
    if chunk_count == 0:
        print(
            "A base RAG está vazia. Execute "
            "`uv run python -m app.rag.ingest` antes dos cenários."
        )
        return 1

    scenarios = load_scenarios(SCENARIOS_PATH)
    store = InMemorySessionStore()
    orchestrator = Orchestrator(
        llm=OpenAICompatibleClient(),
        embedder=FastEmbedEmbedder(),
        store=store,
        settings=settings,
    )

    failures_count = 0
    for scenario in scenarios:
        print(f"Executando: {scenario.nome}")
        results = await run_scenario(orchestrator, scenario, delay)
        failures = compare_result(scenario, results)
        _print_result(scenario, results, failures)
        if failures:
            failures_count += 1

    total = len(scenarios)
    successes = total - failures_count
    print(f"Resumo: {successes}/{total} cenários OK, {failures_count} FALHOU.")
    return 0 if failures_count == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Executa cenários de conversa end-to-end."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Pausa em segundos entre mensagens (padrão: 3).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(_run(args.delay))
    except KeyboardInterrupt:
        print("\nExecução interrompida.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
