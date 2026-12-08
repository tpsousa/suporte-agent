"""Consulta manual da base de conhecimento com o embedder real."""

import argparse

from app.agent.intent import Intent
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.retriever import retrieve


def main() -> None:
    parser = argparse.ArgumentParser(description="Consulta manual do RAG.")
    parser.add_argument("query", nargs="+", help="Pergunta a ser consultada.")
    parser.add_argument(
        "--intent",
        choices=[intent.value for intent in Intent],
        default=None,
        help="Filtra a busca por uma intenção.",
    )
    args = parser.parse_args()

    query = " ".join(args.query)
    intent = Intent(args.intent) if args.intent else None
    embedder = FastEmbedEmbedder()
    chunks = retrieve(query, intent, embedder)

    if not chunks:
        print("Sem contexto confiável para esta consulta.")
        return

    for index, chunk in enumerate(chunks, start=1):
        print(
            f"[{index}] score={chunk.score:.3f} "
            f"intent={chunk.intent} titulo={chunk.titulo} secao={chunk.secao}"
        )
        print(chunk.texto)
        print()


if __name__ == "__main__":
    main()
