"""Testes do orquestrador do agente, sem rede e sem LLM real."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import app.rag.ingest as ingest_module
import app.rag.retriever as retriever_module
from app.agent.intent import Intent
from app.agent.orchestrator import (
    ALREADY_ESCALATED_REPLY,
    LOOP_SIMILARITY_THRESHOLD,
    OUT_OF_SCOPE_REPLY,
    Orchestrator,
    word_similarity,
)
from app.agent.prompts import INTENT_SYSTEM_PROMPT, RESPONSE_SYSTEM_PROMPT
from app.agent.responder import ResponseAction
from app.llm.base import LLMError
from app.memory.session import InMemorySessionStore, SessionState


class FakeEmbedder:
    """Mapeia palavras-chave para vetores controlados."""

    def __init__(self) -> None:
        self._vectors = {
            "lenta": [0.0, 1.0, 0.0],
            "wifi": [0.0, 1.0, 0.0],
            "luz": [0.0, 1.0, 0.0],
        }
        self._default = [0.0, 0.0, 1.0]

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        for keyword, vector in self._vectors.items():
            if keyword in lowered:
                return list(vector)
        return list(self._default)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    """Cliente LLM roteirizado que registra as chamadas recebidas."""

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


def _intent_json(
    intent: str = "internet_lenta",
    confidence: float = 0.95,
    sentiment: str = "negativo",
    asked_for_human: bool = False,
) -> str:
    return json.dumps(
        {
            "intent": intent,
            "confidence": confidence,
            "sentiment": sentiment,
            "asked_for_human": asked_for_human,
        }
    )


def _decision_json(
    action: str = "ask_diagnostic",
    reply: str = "Sua conexão está com sinal fraco?",
    summary: str = "Cliente relata lentidão.",
) -> str:
    return json.dumps(
        {
            "action": action,
            "reply": reply,
            "summary": summary,
        }
    )


def _write_document(
    path: Path,
    intent: str,
    title: str,
    body: str,
) -> None:
    path.write_text(
        "---\n"
        f"intent: {intent}\n"
        f"titulo: {title}\n"
        "---\n"
        "<!-- CONTEÚDO FICTÍCIO: substituir pelos procedimentos reais -->\n\n"
        f"{body}",
        encoding="utf-8",
    )


_DEFAULT_DOCS = [
    (
        "internet_lenta.md",
        "internet_lenta",
        "Internet lenta",
        "## Velocidade\nA conexão está lenta no cabo.",
    )
]


def _build_agent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    responses: list[str | Exception],
    *,
    docs: list[tuple[str, str, str, str]] | None = None,
    max_turns: int = 6,
    intent_threshold: float = 0.70,
) -> tuple[Orchestrator, FakeLLM, InMemorySessionStore]:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    for filename, intent, title, body in docs or _DEFAULT_DOCS:
        _write_document(kb_dir / filename, intent, title, body)

    settings = SimpleNamespace(
        chroma_path=str(tmp_path / "chroma"),
        rag_min_score=0.30,
        rag_min_score_outros=0.50,
        max_turns=max_turns,
        intent_confidence_threshold=intent_threshold,
    )
    monkeypatch.setattr(ingest_module, "get_settings", lambda: settings)
    monkeypatch.setattr(retriever_module, "get_settings", lambda: settings)

    embedder = FakeEmbedder()
    ingest_module.ingest(kb_dir, embedder)

    llm = FakeLLM(responses)
    store = InMemorySessionStore()
    orchestrator = Orchestrator(
        llm=llm,
        embedder=embedder,
        store=store,
        settings=settings,
    )
    return orchestrator, llm, store


async def test_internet_lenta_asks_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, store = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(), _decision_json()],
    )

    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.intent == Intent.INTERNET_LENTA
    assert result.action == ResponseAction.ASK_DIAGNOSTIC
    assert result.escalated is False
    assert len(llm.calls) == 2
    assert llm.calls[0][0] == INTENT_SYSTEM_PROMPT
    assert llm.calls[1][0] == RESPONSE_SYSTEM_PROMPT

    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.DIAGNOSING
    assert session.intent == Intent.INTERNET_LENTA


async def test_diagnostic_reply_is_not_reclassified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [
            _intent_json(),
            _decision_json(),
            _decision_json(action="give_steps", reply="Reinicie o roteador."),
        ],
    )

    await orchestrator.handle_message("s1", "minha internet está lenta")
    await orchestrator.handle_message("s1", "o wifi está ruim")

    assert len(llm.calls) == 3
    assert llm.calls[2][0] == RESPONSE_SYSTEM_PROMPT


async def test_full_flow_reaches_resolved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, store = _build_agent(
        tmp_path,
        monkeypatch,
        [
            _intent_json(),
            _decision_json(),
            _decision_json(action="give_steps", reply="Reinicie o roteador."),
            _decision_json(action="close_resolved", reply="Que bom!"),
        ],
    )

    await orchestrator.handle_message("s1", "minha internet está lenta")
    await orchestrator.handle_message("s1", "o wifi está ruim")
    result = await orchestrator.handle_message(
        "s1",
        "resolvido, o wifi voltou ao normal",
    )

    assert result.action == ResponseAction.CLOSE_RESOLVED
    assert result.escalated is False
    assert len(llm.calls) == 4

    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.RESOLVED
    assert session.turns == 3


async def test_repeated_steps_escalate_problem_persistente(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, store = _build_agent(
        tmp_path,
        monkeypatch,
        [
            _intent_json(),
            _decision_json(),
            _decision_json(action="give_steps", reply="Reinicie o roteador."),
            _decision_json(action="give_steps", reply="Tente de novo."),
        ],
    )

    await orchestrator.handle_message("s1", "minha internet está lenta")
    await orchestrator.handle_message("s1", "o wifi está ruim")
    result = await orchestrator.handle_message("s1", "continua lenta")

    assert result.escalated is True
    assert result.escalation_reason == "problema_persistente"
    assert len(llm.calls) == 4

    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.ESCALATED


def test_word_similarity_ignores_case_accents_and_punctuation() -> None:
    assert (
        word_similarity(
            "Você está no Wi-Fi?",
            "voce esta no wifi",
        )
        == 1.0
    )
    assert (
        word_similarity(
            "Qual a luz do roteador?",
            "O boleto já venceu?",
        )
        < LOOP_SIMILARITY_THRESHOLD
    )


async def test_repeated_diagnostic_question_escalates_without_new_llm_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question = "Qual a luz do roteador está acesa?"
    orchestrator, llm, store = _build_agent(
        tmp_path,
        monkeypatch,
        [
            _intent_json(),
            _decision_json(reply=question),
            _decision_json(reply=question),
        ],
    )

    await orchestrator.handle_message("s1", "minha internet está lenta")
    await orchestrator.handle_message("s1", "o wifi está ruim")
    result = await orchestrator.handle_message("s1", "continua lenta")

    assert result.escalated is True
    assert result.escalation_reason == "loop_de_diagnostico"
    assert len(llm.calls) == 3

    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.ESCALATED


async def test_sensitive_keyword_escalates_without_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, store = _build_agent(tmp_path, monkeypatch, [])

    result = await orchestrator.handle_message("s1", "quero reembolso agora")

    assert result.escalated is True
    assert result.escalation_reason is not None
    assert llm.calls == []

    session = store.get("s1")
    assert session is not None
    assert session.state == SessionState.ESCALATED
    assert session.turns == 1


async def test_low_confidence_escalates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(confidence=0.2)],
    )

    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.escalated is True
    assert result.escalation_reason == "baixa_confianca"
    assert len(llm.calls) == 1


async def test_asked_for_human_escalates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(asked_for_human=True)],
    )

    result = await orchestrator.handle_message(
        "s1",
        "me passa para o suporte humano",
    )

    assert result.escalated is True
    assert result.escalation_reason == "pediu_humano"
    assert len(llm.calls) == 1


async def test_reclamacao_escalates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(intent="reclamacao")],
    )

    result = await orchestrator.handle_message(
        "s1",
        "o serviço de vocês é péssimo",
    )

    assert result.escalated is True
    assert result.escalation_reason == "reclamacao"
    assert len(llm.calls) == 1


async def test_outros_without_faq_does_not_escalate_or_call_response_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, store = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(intent="outros")],
    )

    result = await orchestrator.handle_message(
        "s1",
        "qual a receita de bolo de cenoura",
    )

    assert result.escalated is False
    assert result.action == ResponseAction.OUT_OF_SCOPE
    assert result.reply == OUT_OF_SCOPE_REPLY
    assert len(llm.calls) == 1
    assert llm.calls[0][0] == INTENT_SYSTEM_PROMPT

    session = store.get("s1")
    assert session is not None
    assert session.turns == 1
    assert session.state == SessionState.NEW


async def test_empty_rag_escalates_sem_contexto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json()],
    )

    result = await orchestrator.handle_message("s1", "assunto desconhecido")

    assert result.escalated is True
    assert result.escalation_reason == "sem_contexto"
    assert len(llm.calls) == 1


async def test_top1_escalar_escalates_without_response_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = [
        (
            "internet_lenta.md",
            "internet_lenta",
            "Internet lenta",
            "## Cancelamento\n<!-- escalar -->\nA conexão está lenta.",
        )
    ]
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json()],
        docs=docs,
    )

    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.escalated is True
    assert result.escalation_reason == "tema_de_escalonamento"
    assert len(llm.calls) == 1
    assert llm.calls[0][0] == INTENT_SYSTEM_PROMPT


async def test_llm_error_on_classification_escalates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [LLMError("falha")],
    )

    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.escalated is True
    assert result.escalation_reason == "llm_failed"
    assert len(llm.calls) == 1


async def test_llm_error_on_response_escalates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(), LLMError("falha")],
    )

    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.escalated is True
    assert result.escalation_reason == "llm_falhou"
    assert len(llm.calls) == 2


async def test_turn_limit_escalates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(), _decision_json()],
        max_turns=1,
    )

    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.escalated is True
    assert result.escalation_reason == "limite_de_turnos"
    assert len(llm.calls) == 2


async def test_escalated_session_does_not_call_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, _ = _build_agent(tmp_path, monkeypatch, [])

    await orchestrator.handle_message("s1", "quero reembolso")
    result = await orchestrator.handle_message("s1", "minha internet está lenta")

    assert result.escalated is True
    assert result.escalation_reason == "ja_escalado"
    assert result.reply == ALREADY_ESCALATED_REPLY
    assert llm.calls == []


async def test_prompt_sent_to_llm_has_masked_pii(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orchestrator, llm, store = _build_agent(
        tmp_path,
        monkeypatch,
        [_intent_json(), _decision_json()],
    )
    message = "meu cpf é 529.982.247-25 e a internet está lenta"

    await orchestrator.handle_message("s1", message)

    response_prompt = llm.calls[1][1]
    assert "[CPF_1]" in response_prompt
    assert "529.982.247-25" not in response_prompt

    session = store.get("s1")
    assert session is not None
    assert session.history[0].texto == message
