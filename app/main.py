"""Aplicação FastAPI do Suporte Agent."""

from fastapi import FastAPI

app = FastAPI(title="Suporte Agent")


@app.get("/health")
def health() -> dict[str, str]:
    """Verifica a saúde da aplicação."""
    return {"status": "ok"}
