"""Cache em disco de respostas do LLM para scripts de avaliação.

O cache guarda apenas respostas de sucesso. Erros (``LLMError``) são propagados
e nunca gravados. A chave é um SHA-256 do modelo, do prompt de sistema, do
prompt de usuário e dos parâmetros relevantes da chamada.

O orquestrador de produção e o simulador ``scripts/chat_cli.py`` não usam este
módulo: ele existe apenas para tornar as avaliações repetíveis e baratas.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.llm.base import LLMClient

logger = logging.getLogger(__name__)

DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "llm_cache"
    / "responses.jsonl"
)
CACHE_FILE_NAME = "responses.jsonl"


@dataclass
class CacheStats:
    """Contadores de uso do cache em uma execução."""

    hits: int = 0
    misses: int = 0

    @property
    def api_calls(self) -> int:
        """Chamadas que chegaram ao cliente interno (API real)."""
        return self.misses

    @property
    def total(self) -> int:
        """Total de chamadas atendidas pelo cliente com cache."""
        return self.hits + self.misses


def resolve_cache_path(path: Path) -> Path:
    """Aceita um arquivo ``.jsonl`` ou um diretório e devolve o arquivo."""
    if path.suffix.lower() == ".jsonl":
        return path
    return path / CACHE_FILE_NAME


def make_cache_key(
    model: str,
    system: str,
    user: str,
    params: Mapping[str, Any] | None = None,
) -> str:
    """Gera a chave SHA-256 estável de uma chamada ao LLM."""
    payload = {
        "model": model,
        "system": system,
        "user": user,
        "params": dict(params or {}),
    }
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _model_name(inner: LLMClient) -> str:
    model = getattr(inner, "model", None)
    if model:
        return str(model)
    return type(inner).__name__


class CachedLLMClient(LLMClient):
    """Envolve um cliente LLM e serve respostas já gravadas em JSONL."""

    def __init__(
        self,
        inner: LLMClient,
        path: Path = DEFAULT_CACHE_PATH,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        self.inner = inner
        self.path = resolve_cache_path(path)
        self.params = dict(params or {})
        self.model = _model_name(inner)
        self.stats = CacheStats()
        self._entries = self._load()

    def _key(self, system: str, user: str) -> str:
        return make_cache_key(self.model, system, user, self.params)

    def _load(self) -> dict[str, str]:
        entries: dict[str, str] = {}
        if not self.path.exists():
            return entries

        with self.path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                    key = raw["key"]
                    response = raw["response"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    logger.warning(
                        "Linha inválida no cache do LLM (%s:%d); ignorando.",
                        self.path,
                        line_number,
                    )
                    continue
                if isinstance(key, str) and isinstance(response, str):
                    entries[key] = response
        return entries

    def _append(self, key: str, response: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = json.dumps(
            {"key": key, "response": response},
            ensure_ascii=False,
        )
        with self.path.open("a", encoding="utf-8") as file:
            file.write(record + "\n")

    async def complete_json(self, system: str, user: str) -> str:
        """Devolve do cache ou chama o cliente interno e grava o sucesso."""
        key = self._key(system, user)
        cached = self._entries.get(key)
        if cached is not None:
            self.stats.hits += 1
            return cached

        self.stats.misses += 1
        response = await self.inner.complete_json(system, user)
        self._entries[key] = response
        self._append(key, response)
        return response


class CountingLLMClient(LLMClient):
    """Encapsula um cliente apenas para contar chamadas reais à API."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner
        self.calls = 0

    async def complete_json(self, system: str, user: str) -> str:
        self.calls += 1
        return await self.inner.complete_json(system, user)


def build_eval_client(
    inner: LLMClient,
    path: Path = DEFAULT_CACHE_PATH,
    *,
    use_cache: bool = True,
) -> CachedLLMClient | CountingLLMClient:
    """Cria o cliente de avaliação, com cache ou apenas contando chamadas."""
    if use_cache:
        return CachedLLMClient(inner, path)
    return CountingLLMClient(inner)


def clear_cache(path: Path = DEFAULT_CACHE_PATH) -> bool:
    """Apaga o arquivo de cache. Retorna se algo foi removido."""
    cache_file = resolve_cache_path(path)
    if not cache_file.exists():
        return False
    cache_file.unlink()
    return True


def _count_label(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def format_usage(client: LLMClient) -> str:
    """Resume, para o usuário, quantas respostas vieram do cache e da API."""
    stats = getattr(client, "stats", None)
    if isinstance(stats, CacheStats):
        from_cache = _count_label(
            stats.hits,
            "resposta do cache",
            "respostas do cache",
        )
        api_calls = _count_label(
            stats.api_calls,
            "chamada à API",
            "chamadas à API",
        )
        return f"Cache: {from_cache} | {api_calls}"

    calls = getattr(client, "calls", None)
    if isinstance(calls, int):
        api_calls = _count_label(
            calls,
            "chamada à API",
            "chamadas à API",
        )
        return f"Cache: desativado | {api_calls}"

    return "Cache: indisponível"
