"""Recuperação de documentos relevantes da base de conhecimento."""

from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection

from app.agent.intent import Intent
from app.config import get_settings
from app.privacy import mask_pii
from app.rag.embeddings import Embedder
from app.rag.ingest import COLLECTION_NAME

FAQ_INTENT = "faq_geral"


@dataclass(frozen=True)
class Chunk:
    """Trecho recuperado da base de conhecimento."""

    texto: str
    intent: str
    titulo: str
    secao: str
    score: float
    escalar: bool


def _query_collection(
    collection: Collection,
    query_embedding: list[float],
    k: int,
    where: dict[str, Any] | None,
) -> list[Chunk]:
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    chunks: list[Chunk] = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        if text is None or metadata is None or distance is None:
            continue
        chunks.append(
            Chunk(
                texto=text,
                intent=str(metadata.get("intent", "")),
                titulo=str(metadata.get("titulo", "")),
                secao=str(metadata.get("secao", "")),
                # A coleção usa distância cosine: distance = 1 - similarity.
                # Logo, a similaridade é score = 1 - distance.
                score=1.0 - float(distance),
                escalar=bool(metadata.get("escalar", False)),
            )
        )
    return chunks


def _query_above_threshold(
    collection: Collection,
    query_embedding: list[float],
    k: int,
    where: dict[str, Any] | None,
    min_score: float,
) -> list[Chunk]:
    return [
        chunk
        for chunk in _query_collection(collection, query_embedding, k, where)
        if chunk.score >= min_score
    ]


def retrieve(
    query: str,
    intent: Intent | None,
    embedder: Embedder,
    k: int = 3,
    min_score: float | None = None,
) -> list[Chunk]:
    """Recupera chunks relevantes; lista vazia indica falta de contexto confiável.

    Quando ``min_score`` não é informado, usa ``settings.rag_min_score``.
    """
    if k <= 0:
        return []

    masked_query = mask_pii(query).text
    query_embedding = embedder.embed_query(masked_query)

    settings = get_settings()
    if min_score is None:
        min_score = settings.rag_min_score
    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_collection(COLLECTION_NAME)

    if intent is None:
        return _query_above_threshold(
            collection,
            query_embedding,
            k,
            None,
            min_score,
        )

    where = {
        "$or": [
            {"intent": intent.value},
            {"intent": FAQ_INTENT},
        ]
    }
    chunks = _query_above_threshold(
        collection,
        query_embedding,
        k,
        where,
        min_score,
    )
    if chunks:
        return chunks

    return _query_above_threshold(
        collection,
        query_embedding,
        k,
        None,
        min_score,
    )
