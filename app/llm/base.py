"""Interface base para provedores LLM."""

from typing import Protocol


class LLMError(Exception):
    """Erro ao chamar o provedor LLM ou ao obter uma resposta válida."""


class LLMClient(Protocol):
    """Contrato mínimo de um cliente LLM que devolve JSON bruto."""

    async def complete_json(self, system: str, user: str) -> str:
        """Retorna o texto JSON bruto gerado pelo LLM."""
        ...
