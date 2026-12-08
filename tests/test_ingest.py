"""Testes da ingestão de documentos no Chroma."""

import re
from pathlib import Path
from types import SimpleNamespace

import chromadb
import pytest

import app.rag.ingest as ingest_module
from app.rag.ingest import COLLECTION_NAME


class FakeEmbedder:
    """Gera vetores determinísticos a partir do hash estável das palavras."""

    def __init__(self, dimension: int = 8) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[\wÀ-ÿ]+", text.lower()):
            index = sum(ord(char) for char in word) % self.dimension
            vector[index] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _configure_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> SimpleNamespace:
    settings = SimpleNamespace(chroma_path=str(tmp_path / "chroma"))
    monkeypatch.setattr(ingest_module, "get_settings", lambda: settings)
    return settings


def _write_document(path: Path, body: str) -> None:
    path.write_text(
        "---\n"
        "intent: sem_internet\n"
        "titulo: Sem internet\n"
        "---\n"
        "<!-- CONTEÚDO FICTÍCIO: substituir pelos procedimentos reais -->\n\n"
        f"{body}",
        encoding="utf-8",
    )


def test_chunking_by_section_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    _write_document(
        kb_dir / "sem_internet.md",
        "# Sem internet\n\n"
        "## Luz vermelha\n"
        "Verifique a luz vermelha do roteador.\n\n"
        "## Reinício\n"
        "Reinicie o equipamento uma vez.",
    )
    settings = _configure_settings(monkeypatch, tmp_path)
    embedder = FakeEmbedder()

    total = ingest_module.ingest(kb_dir, embedder)

    assert total == 2
    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_collection(COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])

    assert collection.metadata is not None
    assert collection.metadata["hnsw:space"] == "cosine"
    assert set(data["ids"]) == {"sem_internet.md:0", "sem_internet.md:1"}
    assert data["metadatas"] is not None
    assert {metadata["secao"] for metadata in data["metadatas"]} == {
        "Luz vermelha",
        "Reinício",
    }
    for metadata in data["metadatas"]:
        assert metadata["intent"] == "sem_internet"
        assert metadata["titulo"] == "Sem internet"
        assert metadata["arquivo"] == "sem_internet.md"

    assert data["documents"] is not None
    assert any("## Luz vermelha" in text for text in data["documents"])
    assert any("## Reinício" in text for text in data["documents"])


def test_escalation_marker_sets_metadata_and_is_removed_from_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    _write_document(
        kb_dir / "faq_geral.md",
        "# FAQ\n\n"
        "## Atendimento\n"
        "O horário de atendimento é comercial.\n\n"
        "## Cancelamento\n"
        "<!-- escalar -->\n"
        "Encaminhe o pedido para um atendente humano.",
    )
    settings = _configure_settings(monkeypatch, tmp_path)

    total = ingest_module.ingest(kb_dir, FakeEmbedder())

    assert total == 2
    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_collection(COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])

    assert data["metadatas"] is not None
    by_section = {metadata["secao"]: metadata for metadata in data["metadatas"]}
    assert by_section["Atendimento"]["escalar"] is False
    assert by_section["Cancelamento"]["escalar"] is True

    assert data["documents"] is not None
    assert all("<!-- escalar -->" not in text for text in data["documents"])
    assert any(
        text.startswith("## Cancelamento") and "Encaminhe" in text
        for text in data["documents"]
    )


def test_long_section_is_split_by_paragraph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    paragraphs = "\n\n".join(
        f"Parágrafo {index} " + ("conteúdo " * 45)
        for index in range(3)
    )
    _write_document(
        kb_dir / "sem_internet.md",
        f"# Sem internet\n\n## Seção longa\n{paragraphs}",
    )
    settings = _configure_settings(monkeypatch, tmp_path)

    total = ingest_module.ingest(kb_dir, FakeEmbedder())

    assert total >= 2
    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_collection(COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])

    assert data["documents"] is not None
    assert data["metadatas"] is not None
    assert all(len(text) <= 800 for text in data["documents"])
    assert {metadata["secao"] for metadata in data["metadatas"]} == {
        "Seção longa"
    }


def test_reingestion_does_not_duplicate_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    _write_document(
        kb_dir / "sem_internet.md",
        "# Sem internet\n\n## Conexão\nVerifique os cabos e a energia.",
    )
    settings = _configure_settings(monkeypatch, tmp_path)
    embedder = FakeEmbedder()

    first_total = ingest_module.ingest(kb_dir, embedder)
    second_total = ingest_module.ingest(kb_dir, embedder)

    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_collection(COLLECTION_NAME)

    assert first_total == second_total == 1
    assert collection.count() == 1
    assert collection.get()["ids"] == ["sem_internet.md:0"]
