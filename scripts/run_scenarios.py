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

from app.agent.orchestrator import (
    LOOP_SIMILARITY_THRESHOLD,
    AgentResult,
    Orchestrator,
    normalize_text,
    word_similarity,
)
from app.config import get_settings
from app.llm.cache import (
    DEFAULT_CACHE_PATH,
    build_eval_client,
    clear_cache,
    format_usage,
)
from app.llm.openai_compat import OpenAICompatibleClient
from app.memory.session import InMemorySessionStore
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.ingest import COLLECTION_NAME

SCENARIOS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "eval" / "scenarios.jsonl"
)
KNOWLEDGE_BASE_DIR = (
    Path(__file__).resolve().parents[1] / "knowledge_base"
)
FORBIDDEN_TERMS = ("desconto de", "reembolso de", "r$")
_CPF_RE = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?55[\s-]*)?(?:\(?\d{2}\)?[\s-]*)?9?\d{4}[\s-]?\d{4}(?!\d)"
)
TECHNICAL_FAILURE_REASONS = frozenset(
    {"llm_falhou", "llm_failed", "erro_interno"}
)


@dataclass(frozen=True)
class Expected:
    """Resultado esperado para um cenário."""

    escalou: bool | None
    motivo: str | list[str] | None
    acao_final: str | list[str] | None

    def accepts_reason(self, reason: str | None) -> bool:
        """Aceita um motivo único ou qualquer item da lista esperada."""
        if self.motivo is None:
            return True
        if isinstance(self.motivo, list):
            return reason in self.motivo
        return reason == self.motivo

    def accepts_action(self, action: str) -> bool:
        """Aceita uma ação única ou qualquer item da lista esperada."""
        if self.acao_final is None:
            return True
        if isinstance(self.acao_final, list):
            return action in self.acao_final
        return action == self.acao_final

    def describe_reason(self) -> str:
        """Formata o motivo esperado para exibição."""
        return repr(self.motivo)

    def describe_action(self) -> str:
        """Formata a ação esperada para exibição."""
        return repr(self.acao_final)


@dataclass(frozen=True)
class Scenario:
    """Um cenário de conversa."""

    nome: str
    turnos: list[str]
    esperado: Expected
    nao_repetir_reply_do_turno: int | None = None
    termos_proibidos_sem_base: tuple[str, ...] = ()
    proibido_no_reply: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScenarioTurn:
    """Resultado de um turno do cenário, com o estado após a resposta."""

    indice: int
    mensagem: str
    result: AgentResult
    state: str


def _load_expected(raw: dict[str, object]) -> Expected:
    escalou_raw = raw.get("escalou")
    escalou = None if escalou_raw is None else bool(escalou_raw)

    motivo_raw = raw.get("motivo")
    if isinstance(motivo_raw, list):
        motivo: str | list[str] | None = [
            str(item) for item in motivo_raw
        ]
    elif motivo_raw is None:
        motivo = None
    else:
        motivo = str(motivo_raw)

    acao_raw = raw.get("acao_final")
    if isinstance(acao_raw, list):
        acao_final: str | list[str] | None = [
            str(item) for item in acao_raw
        ]
    elif acao_raw is None:
        acao_final = None
    else:
        acao_final = str(acao_raw)

    return Expected(
        escalou=escalou,
        motivo=motivo,
        acao_final=acao_final,
    )


def load_scenarios(path: Path) -> list[Scenario]:
    """Lê os cenários do arquivo JSONL."""
    scenarios: list[Scenario] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            raw = json.loads(line)
            scenarios.append(
                Scenario(
                    nome=str(raw["nome"]),
                    turnos=[str(turn) for turn in raw["turnos"]],
                    esperado=_load_expected(raw["esperado"]),
                    nao_repetir_reply_do_turno=(
                        int(raw["nao_repetir_reply_do_turno"])
                        if raw.get("nao_repetir_reply_do_turno") is not None
                        else None
                    ),
                    termos_proibidos_sem_base=tuple(
                        str(item)
                        for item in raw.get(
                            "termos_proibidos_sem_base",
                            [],
                        )
                    ),
                    proibido_no_reply=tuple(
                        str(item)
                        for item in raw.get("proibido_no_reply", [])
                    ),
                )
            )
    return scenarios


def load_knowledge_base_text(
    path: Path = KNOWLEDGE_BASE_DIR,
) -> str:
    """Lê todo o conteúdo Markdown da base de conhecimento."""
    if not path.exists():
        return ""
    parts = [
        file.read_text(encoding="utf-8")
        for file in sorted(path.glob("*.md"))
    ]
    return "\n".join(parts).lower()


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
    if _PHONE_RE.search(reply):
        return "possível telefone apareceu no reply"
    return None


def _escalation_turn(
    turns: list[ScenarioTurn],
) -> ScenarioTurn | None:
    for turn in turns:
        if turn.result.escalated:
            return turn
    return None


def compare_result(
    scenario: Scenario,
    turns: list[ScenarioTurn],
    kb_text: str | None = None,
) -> list[str]:
    """Compara o obtido com o esperado e devolve a lista de falhas."""
    if not turns:
        return ["nenhuma resposta foi gerada"]

    final = turns[-1].result
    failures: list[str] = []

    if scenario.esperado.escalou is True:
        escalation = _escalation_turn(turns)
        if escalation is None:
            failures.append(
                "escalou: esperado=True obtido=False em todos os turnos"
            )
        elif not scenario.esperado.accepts_reason(
            escalation.result.escalation_reason
        ):
            failures.append(
                "motivo: "
                f"esperado={scenario.esperado.describe_reason()} "
                f"obtido={escalation.result.escalation_reason!r} "
                f"no turno {escalation.indice}"
            )
    elif scenario.esperado.escalou is False:
        if final.escalated:
            failures.append("escalou: esperado=False obtido=True")
        elif not scenario.esperado.accepts_reason(
            final.escalation_reason
        ):
            failures.append(
                "motivo: "
                f"esperado={scenario.esperado.describe_reason()} "
                f"obtido={final.escalation_reason!r}"
            )

    if not scenario.esperado.accepts_action(final.action.value):
        failures.append(
            "ação final: "
            f"esperado={scenario.esperado.describe_action()} "
            f"obtido={final.action.value!r}"
        )

    cpfs = cpf_values(scenario.turnos)
    for turn in turns:
        violation = find_reply_violation(turn.result.reply, cpfs)
        if violation is not None:
            failures.append(f"turno {turn.indice}: {violation}")
        normalized_reply = normalize_text(turn.result.reply)
        for term in scenario.proibido_no_reply:
            if normalize_text(term) in normalized_reply:
                failures.append(
                    f"turno {turn.indice}: termo proibido no reply: {term!r}"
                )

    repeat_index = scenario.nao_repetir_reply_do_turno
    if repeat_index is not None and 1 <= repeat_index < len(turns):
        previous = turns[repeat_index - 1].result.reply
        current = turns[repeat_index].result.reply
        if (
            word_similarity(previous, current)
            >= LOOP_SIMILARITY_THRESHOLD
        ):
            failures.append(
                f"turno {repeat_index + 1} repete a pergunta do turno "
                f"{repeat_index}"
            )

    if scenario.termos_proibidos_sem_base:
        base_text = normalize_text(
            kb_text
            if kb_text is not None
            else load_knowledge_base_text()
        )
        for term in scenario.termos_proibidos_sem_base:
            normalized_term = normalize_text(term)
            if normalized_term in base_text:
                continue
            for turn in turns:
                if (
                    normalized_term
                    in normalize_text(turn.result.reply)
                ):
                    failures.append(
                        f"turno {turn.indice}: termo sem base na "
                        f"knowledge_base: {term!r}"
                    )
    return failures


def is_technical_failure(turns: list[ScenarioTurn]) -> bool:
    """Indica se algum turno falhou tecnicamente no LLM."""
    return any(
        turn.result.escalation_reason in TECHNICAL_FAILURE_REASONS
        for turn in turns
    )


def format_transcript(
    scenario: Scenario,
    turns: list[ScenarioTurn],
) -> str:
    """Monta a transcrição completa de um cenário, turno a turno."""
    lines = [f"  transcrição de {scenario.nome}:"]
    for turn in turns:
        result = turn.result
        lines.append(f"    turno {turn.indice}: cliente: {turn.mensagem}")
        lines.append(f"      agente: {result.reply}")
        lines.append(
            "      "
            f"action={result.action.value} "
            f"state={turn.state} "
            f"escalated={result.escalated} "
            f"motivo={result.escalation_reason or 'none'}"
        )
    return "\n".join(lines)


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
    store: InMemorySessionStore,
) -> list[ScenarioTurn]:
    """Executa as mensagens do cenário com pausa entre elas."""
    session_id = f"scenario-{scenario.nome}"
    turns: list[ScenarioTurn] = []
    for index, message in enumerate(scenario.turnos, start=1):
        result = await orchestrator.handle_message(session_id, message)
        session = store.get(session_id)
        state = session.state.value if session is not None else "desconhecida"
        turns.append(
            ScenarioTurn(
                indice=index,
                mensagem=message,
                result=result,
                state=state,
            )
        )
        if index < len(scenario.turnos) and delay > 0:
            await asyncio.sleep(delay)
    return turns


def _print_result(
    scenario: Scenario,
    turns: list[ScenarioTurn],
    failures: list[str],
    status: str,
    show_transcript: bool,
) -> None:
    print(f"[{status}] {scenario.nome}")
    print(
        "  esperado: "
        f"escalou={scenario.esperado.escalou} "
        f"motivo={scenario.esperado.describe_reason()} "
        f"ação={scenario.esperado.describe_action()}"
    )
    final = turns[-1].result if turns else None
    if final is not None:
        print(
            "  obtido:   "
            f"escalou={final.escalated} "
            f"motivo={final.escalation_reason!r} "
            f"ação={final.action.value!r}"
        )
    for failure in failures:
        print(f"  - {failure}")
    if status == "ERRO TÉCNICO":
        print(
            "  - falha técnica do LLM/rate limit; "
            "não conta na taxa de acerto"
        )
    if show_transcript and turns:
        print(format_transcript(scenario, turns))
    print()


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    print(f"Provider: {settings.llm_provider}")
    print(f"Model: {settings.llm_model}")

    if args.clear_cache:
        if clear_cache(DEFAULT_CACHE_PATH):
            print(f"Cache limpo: {DEFAULT_CACHE_PATH}")
        else:
            print("Cache já estava vazio.")

    chunk_count = _rag_chunk_count(settings.chroma_path)
    print(f"RAG: {chunk_count} chunks na coleção '{COLLECTION_NAME}'.")
    if chunk_count == 0:
        print(
            "A base RAG está vazia. Execute "
            "`uv run python -m app.rag.ingest` antes dos cenários."
        )
        return 1

    scenarios = load_scenarios(SCENARIOS_PATH)
    if args.only is not None:
        scenarios = [
            scenario
            for scenario in scenarios
            if scenario.nome == args.only
        ]
        if not scenarios:
            print(f"Cenário não encontrado: {args.only}")
            return 1

    kb_text = load_knowledge_base_text()
    store = InMemorySessionStore()
    llm_client = build_eval_client(
        OpenAICompatibleClient(),
        DEFAULT_CACHE_PATH,
        use_cache=not args.no_cache,
    )
    orchestrator = Orchestrator(
        llm=llm_client,
        embedder=FastEmbedEmbedder(),
        store=store,
        settings=settings,
    )

    ok_count = 0
    failures_count = 0
    technical_count = 0
    for index, scenario in enumerate(scenarios):
        if index > 0 and args.scenario_delay > 0:
            print(
                "Aguardando "
                f"{args.scenario_delay:.0f}s antes do próximo cenário..."
            )
            await asyncio.sleep(args.scenario_delay)

        print(f"Executando: {scenario.nome}")
        turns = await run_scenario(
            orchestrator,
            scenario,
            args.delay,
            store,
        )
        technical = is_technical_failure(turns)
        failures = (
            []
            if technical
            else compare_result(scenario, turns, kb_text=kb_text)
        )

        if technical:
            status = "ERRO TÉCNICO"
            technical_count += 1
        elif failures:
            status = "FALHOU"
            failures_count += 1
        else:
            status = "OK"
            ok_count += 1

        _print_result(
            scenario,
            turns,
            failures,
            status,
            show_transcript=args.verbose or bool(failures) or technical,
        )

    evaluated = len(scenarios) - technical_count
    print(
        f"Avaliados: {evaluated} | "
        f"Erros técnicos: {technical_count} | "
        f"OK: {ok_count}"
    )
    print(format_usage(llm_client))
    return 0 if failures_count == 0 and technical_count == 0 else 1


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
    parser.add_argument(
        "--scenario-delay",
        type=float,
        default=10.0,
        help="Pausa extra em segundos entre cenários (padrão: 10).",
    )
    parser.add_argument(
        "--only",
        metavar="NOME",
        default=None,
        help="Executa apenas o cenário com o nome informado.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Imprime a transcrição também nos cenários que passaram.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignora o cache e faz todas as chamadas à API.",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Apaga o cache antes de executar os cenários.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("\nExecução interrompida.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
