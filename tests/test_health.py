"""Testes do endpoint de saúde da aplicação."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    """Verifica que GET /health retorna status 200 e o payload esperado."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
