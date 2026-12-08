"""Ingestão de documentos da base de conhecimento no Chroma."""

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.config import get_settings
from app.rag.embeddings import Embedder, FastEmbedEmbedder

# O Chroma atual exige nomes de coleção com pelo menos 3 caracteres. Por isso,
# a coleção lógica "kb" usa o nome físico "kb0" nesta versão.
COLLECTION_NAME = "kb0"
MAX_CHUNK_CHARS = 800

_FRONTMATTER_RE = re.compile(
    r"\A(?:\s*<!--.*?-->\s*)?---\s*\n(.*?)\n---\s*\n",
    re.DOTALL,
)
_SECTION_RE = re.compile(r"(?m)^##\s+(.+?)\s*$")
_ESCALATION_MARKER = "<!-- escalar -->"


@dataclass(frozen=True)
class _IngestedChunk:
    text: str
    intent: str
    titulo: str
    arquivo: str
    secao: str
    escalar: bool
    chunk_index: int


def _parse_frontmatter(text: str, source: Path) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        raise ValueError(f"Frontmatter ausente em {source.name}.")

    metadata: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        metadata[key.strip()] = value.strip().strip('"').strip("'")

    if "intent" not in metadata or "titulo" not in metadata:
        raise ValueError(
            f"Frontmatter inválido em {source.name}: intent e titulo são obrigatórios."
        )

    return metadata, text[match.end() :]


def _extract_sections(body: str) -> list[tuple[str, str, bool]]:
    matches = list(_SECTION_RE.finditer(body))
    if not matches:
        content = body.strip()
        return [("Geral", content, False)] if content else []

    sections: list[tuple[str, str, bool]] = []
    for index, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        escalar = content.startswith(_ESCALATION_MARKER)
        if escalar:
            content = content[len(_ESCALATION_MARKER) :].lstrip()
        if content:
            sections.append((title, content, escalar))
    return sections


def _split_paragraphs(text: str, max_chars: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        while len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:].lstrip()

        if not paragraph:
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)
    return chunks


def _chunk_section(title: str, content: str) -> list[str]:
    header = f"## {title}"
    full_text = f"{header}\n\n{content}".strip()
    if len(full_text) <= MAX_CHUNK_CHARS:
        return [full_text]

    prefix = f"{header}\n\n"
    available = max(MAX_CHUNK_CHARS - len(prefix), 1)
    parts = _split_paragraphs(content, available)
    return [f"{prefix}{part}".strip() for part in parts] or [header]


def _iter_chunks(kb_dir: Path) -> list[_IngestedChunk]:
    chunks: list[_IngestedChunk] = []

    for path in sorted(kb_dir.glob("*.md")):
        metadata, body = _parse_frontmatter(
            path.read_text(encoding="utf-8"),
            path,
        )
        chunk_index = 0
        for section_title, section_content, escalar in _extract_sections(body):
            for text in _chunk_section(section_title, section_content):
                chunks.append(
                    _IngestedChunk(
                        text=text,
                        intent=metadata["intent"],
                        titulo=metadata["titulo"],
                        arquivo=path.name,
                        secao=section_title,
                        escalar=escalar,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1

    return chunks


def ingest(kb_dir: str | Path, embedder: Embedder) -> int:
    """Recria a coleção e insere os chunks dos documentos Markdown."""
    chunks = _iter_chunks(Path(kb_dir))
    settings = get_settings()
    client = chromadb.PersistentClient(path=settings.chroma_path)

    existing_names = {collection.name for collection in client.list_collections()}
    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if not chunks:
        return 0

    collection.add(
        ids=[f"{chunk.arquivo}:{chunk.chunk_index}" for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {
                "intent": chunk.intent,
                "titulo": chunk.titulo,
                "arquivo": chunk.arquivo,
                "secao": chunk.secao,
                "escalar": chunk.escalar,
            }
            for chunk in chunks
        ],
        embeddings=embedder.embed_documents([chunk.text for chunk in chunks]),
    )
    return len(chunks)


def main() -> None:
    kb_dir = Path(__file__).resolve().parents[2] / "knowledge_base"
    embedder = FastEmbedEmbedder()
    total = ingest(kb_dir, embedder)
    print(f"Ingeridos {total} chunks em {get_settings().chroma_path}.")


if __name__ == "__main__":
    main()
