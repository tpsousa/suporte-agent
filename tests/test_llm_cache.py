"""Testes do cache em disco de respostas do LLM."""

import importlib.util
import json
from pathlib import Path

import pytest

from app.llm.base import LLMError
from app.llm.cache import (
    CachedLLMClient,
    CacheStats,
    CountingLLMClient,
    build_eval_client,
    clear_cache,
    format_usage,
    make_cache_key,
    resolve_cache_path,
)


class FakeLLM:
    """Cliente controlado que registra chamadas e devolve respostas em fila."""

    def __init__(
        self,
        responses: list[str | Exception] | None = None,
        *,
        model: str = "fake-model",
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self.calls: list[tuple[str, str]] = []
        self.default_response = '{"ok": true}'

    async def complete_json(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return self.default_response


async def test_second_equal_call_does_not_call_inner(
    tmp_path: Path,
) -> None:
    inner = FakeLLM(['{"intent": "internet_lenta"}'])
    client = CachedLLMClient(inner, tmp_path)

    first = await client.complete_json("sistema", "minha internet está lenta")
    second = await client.complete_json("sistema", "minha internet está lenta")

    assert first == second == '{"intent": "internet_lenta"}'
    assert len(inner.calls) == 1
    assert client.stats == CacheStats(hits=1, misses=1)
    assert client.path == tmp_path / "responses.jsonl"
    assert len(client.path.read_text(encoding="utf-8").splitlines()) == 1


async def test_different_prompt_calls_inner(tmp_path: Path) -> None:
    inner = FakeLLM(["primeira", "segunda"])
    client = CachedLLMClient(inner, tmp_path / "cache.jsonl")

    first = await client.complete_json("sistema", "mensagem 1")
    second = await client.complete_json("sistema", "mensagem 2")

    assert (first, second) == ("primeira", "segunda")
    assert len(inner.calls) == 2
    assert client.stats == CacheStats(hits=0, misses=2)


async def test_llm_error_is_not_cached(tmp_path: Path) -> None:
    error = LLMError("falha no provedor")
    inner = FakeLLM([error, '{"ok": true}'])
    client = CachedLLMClient(inner, tmp_path / "cache.jsonl")

    with pytest.raises(LLMError):
        await client.complete_json("sistema", "mensagem")

    assert not client.path.exists()
    assert client.stats == CacheStats(hits=0, misses=1)

    response = await client.complete_json("sistema", "mensagem")

    assert response == '{"ok": true}'
    assert len(inner.calls) == 2
    lines = client.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["response"] == '{"ok": true}'


async def test_no_cache_ignores_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    cached_inner = FakeLLM(["resposta cacheada"])
    cached = CachedLLMClient(cached_inner, path)
    await cached.complete_json("sistema", "mensagem")

    fresh_inner = FakeLLM(["resposta nova"])
    client = build_eval_client(fresh_inner, path, use_cache=False)

    assert isinstance(client, CountingLLMClient)
    response = await client.complete_json("sistema", "mensagem")

    assert response == "resposta nova"
    assert len(fresh_inner.calls) == 1
    assert client.calls == 1
    stored = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert stored["response"] == "resposta cacheada"


async def test_cache_is_reused_by_a_new_instance(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    first_inner = FakeLLM(["resposta persistida"])
    first_client = CachedLLMClient(first_inner, path)
    await first_client.complete_json("sistema", "mensagem")

    second_inner = FakeLLM(["não deveria ser chamado"])
    second_client = CachedLLMClient(second_inner, path)

    response = await second_client.complete_json("sistema", "mensagem")

    assert response == "resposta persistida"
    assert second_inner.calls == []
    assert second_client.stats == CacheStats(hits=1, misses=0)


def test_key_changes_with_model_prompts_and_params() -> None:
    base = make_cache_key("modelo-a", "sistema", "mensagem")

    assert base == make_cache_key("modelo-a", "sistema", "mensagem")
    assert base != make_cache_key("modelo-b", "sistema", "mensagem")
    assert base != make_cache_key("modelo-a", "outro sistema", "mensagem")
    assert base != make_cache_key("modelo-a", "sistema", "outra mensagem")
    assert base != make_cache_key(
        "modelo-a",
        "sistema",
        "mensagem",
        {"temperature": 1},
    )


async def test_cache_isolates_models_with_the_same_prompt(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache.jsonl"
    inner_a = FakeLLM(["resposta do modelo A"], model="modelo-a")
    inner_b = FakeLLM(["resposta do modelo B"], model="modelo-b")

    response_a = await CachedLLMClient(inner_a, path).complete_json(
        "sistema",
        "mensagem",
    )
    response_b = await CachedLLMClient(inner_b, path).complete_json(
        "sistema",
        "mensagem",
    )

    assert response_a == "resposta do modelo A"
    assert response_b == "resposta do modelo B"
    assert len(inner_a.calls) == 1
    assert len(inner_b.calls) == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


async def test_clear_cache_removes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    client = CachedLLMClient(FakeLLM(["resposta"]), path)
    await client.complete_json("sistema", "mensagem")

    assert clear_cache(path) is True
    assert not path.exists()
    assert clear_cache(path) is False


def test_resolve_cache_path_accepts_file_or_directory(tmp_path: Path) -> None:
    assert resolve_cache_path(tmp_path) == tmp_path / "responses.jsonl"
    assert (
        resolve_cache_path(tmp_path / "custom.jsonl")
        == tmp_path / "custom.jsonl"
    )


async def test_format_usage_reports_cache_hits_and_api_calls(
    tmp_path: Path,
) -> None:
    cached = CachedLLMClient(FakeLLM(["a", "b"]), tmp_path / "cache.jsonl")
    await cached.complete_json("sistema", "um")
    await cached.complete_json("sistema", "um")
    await cached.complete_json("sistema", "dois")

    assert format_usage(cached) == (
        "Cache: 1 resposta do cache | 2 chamadas à API"
    )

    counter = CountingLLMClient(FakeLLM(["a"]))
    await counter.complete_json("sistema", "um")
    assert format_usage(counter) == "Cache: desativado | 1 chamada à API"


def _load_script(name: str) -> object:
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / f"{name}.py"
    )
    spec = importlib.util.spec_from_file_location(
        f"{name}_under_test",
        path,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("script_name", ["eval_intent", "run_scenarios"])
def test_eval_scripts_default_to_cache_and_accept_flags(
    script_name: str,
) -> None:
    module = _load_script(script_name)

    default_args = module.build_parser().parse_args([])
    assert default_args.no_cache is False
    assert default_args.clear_cache is False

    flags_args = module.build_parser().parse_args(
        ["--no-cache", "--clear-cache"]
    )
    assert flags_args.no_cache is True
    assert flags_args.clear_cache is True
