"""Embeddings locais via fastembed, sem dependência de torch."""

from typing import Protocol

from fastembed import TextEmbedding

from app.config import get_settings


class Embedder(Protocol):
    """Contrato de geração de embeddings para documentos e consultas."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Gera um vetor para cada documento informado."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Gera o vetor de uma consulta."""
        ...


class FastEmbedEmbedder:
    """Embedder multilíngue carregado de forma preguiçosa pelo fastembed."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().embedding_model
        self._model: TextEmbedding | None = None
        self._uses_e5_prefixes = "e5" in self.model_name.lower()

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        documents = [
            f"passage: {text}" if self._uses_e5_prefixes else text
            for text in texts
        ]
        vectors = self._get_model().embed(documents)
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        query = f"query: {text}" if self._uses_e5_prefixes else text
        vector = next(iter(self._get_model().query_embed(query)))
        return [float(value) for value in vector]
