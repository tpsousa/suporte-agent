"""Testes da recuperação de chunks no Chroma."""

from pathlib import Path
from types import SimpleNamespace

import pytest

import app.rag.ingest as ingest_module
import app.rag.retriever as retriever_module
from app.agent.intent import Intent
from app.rag.retriever import retrieve


class FakeEmbedder:
    """Mapeia palavras-chave para vetores controlados."""

    def __init__(self) -> None:
        self.last_query: str | None = None
        self._vectors = {
            "roteador": [1.0, 0.0, 0.0],
            "lenta": [0.0, 1.0, 0.0],
            "horário": [1.0, 0.0, 0.0],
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
        self.last_query = text
        return self._embed(text)


def _write_document(path: Path, intent: str, title: str, body: str) -> None:
    path.write_text(
        "---\n"
        f"intent: {intent}\n"
        f"titulo: {title}\n"
        "---\n"
        "<!-- CONTEÚDO FICTÍCIO: substituir pelos procedimentos reais -->\n\n"
        f"{body}",
        encoding="utf-8",
    )


@pytest.fixture
def rag_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> FakeEmbedder:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    _write_document(
        kb_dir / "sem_internet.md",
        "sem_internet",
        "Sem internet",
        "## Queda\nO roteador está com luz vermelha.",
    )
    _write_document(
        kb_dir / "internet_lenta.md",
        "internet_lenta",
        "Internet lenta",
        "## Velocidade\nA conexão está lenta no cabo.",
    )
    _write_document(
        kb_dir / "faq_geral.md",
        "faq_geral",
        "Perguntas frequentes",
        "## Atendimento\n<!-- escalar -->\nO horário de atendimento é comercial.",
    )

    settings = SimpleNamespace(chroma_path=str(tmp_path / "chroma"))
    monkeypatch.setattr(ingest_module, "get_settings", lambda: settings)
    monkeypatch.setattr(retriever_module, "get_settings", lambda: settings)

    embedder = FakeEmbedder()
    ingest_module.ingest(kb_dir, embedder)
    return embedder


def test_retrieve_exposes_escalar_flag(
    rag_environment: FakeEmbedder,
) -> None:
    chunks = retrieve(
        "horário",
        None,
        rag_environment,
        k=5,
        min_score=0.0,
    )

    by_section = {chunk.secao: chunk for chunk in chunks}
    assert by_section["Atendimento"].escalar is True
    assert by_section["Queda"].escalar is False


def test_retrieve_filters_by_intent_and_includes_faq(
    rag_environment: FakeEmbedder,
) -> None:
    chunks = retrieve(
        "roteador",
        Intent.SEM_INTERNET,
        rag_environment,
        k=5,
        min_score=0.5,
    )

    assert chunks
    assert {chunk.intent for chunk in chunks} == {
        "sem_internet",
        "faq_geral",
    }
    assert all(chunk.score >= 0.5 for chunk in chunks)


def test_retrieve_falls_back_when_filtered_results_are_below_threshold(
    rag_environment: FakeEmbedder,
) -> None:
    chunks = retrieve(
        "lenta",
        Intent.SEM_INTERNET,
        rag_environment,
        k=5,
        min_score=0.5,
    )

    assert chunks
    assert chunks[0].intent == "internet_lenta"
    assert all(chunk.score >= 0.5 for chunk in chunks)


def test_retrieve_returns_empty_when_all_scores_are_below_threshold(
    rag_environment: FakeEmbedder,
) -> None:
    chunks = retrieve(
        "assunto desconhecido",
        Intent.SEM_INTERNET,
        rag_environment,
        k=5,
        min_score=0.5,
    )

    assert chunks == []


def test_query_is_masked_before_embedding(
    rag_environment: FakeEmbedder,
) -> None:
    retrieve(
        "Meu CPF é 529.982.247-25 e o roteador está vermelho",
        None,
        rag_environment,
        k=1,
        min_score=0.0,
    )

    assert rag_environment.last_query == (
        "Meu CPF é [CPF_1] e o roteador está vermelho"
    )
