"""Testes do script manual que mostra os prompts enviados ao LLM."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "show_prompt.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "show_prompt_under_test",
    _SCRIPT_PATH,
)
assert _SPEC is not None and _SPEC.loader is not None
show_prompt = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(show_prompt)


def test_show_prompt_prints_three_prompts_with_clear_roles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    asyncio.run(show_prompt.run())

    output = capsys.readouterr().out

    assert output.count("SYSTEM:") == 3
    assert output.count("USER:") == 3
    assert "Cliente: minha internet está lenta" in output
    assert "Agente: Você está usando Wi-Fi ou cabo?" in output
    assert "Mensagem atual do cliente: já reiniciei" in output
    assert "Cliente: já reiniciei" not in output
