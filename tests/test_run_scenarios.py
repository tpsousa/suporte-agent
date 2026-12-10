"""Testes das funções puras do runner de cenários."""

import importlib.util
import json
from pathlib import Path

from app.agent.intent import Intent
from app.agent.orchestrator import AgentResult
from app.agent.responder import ResponseAction

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_scenarios.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "run_scenarios_under_test",
    _SCRIPT_PATH,
)
assert _SPEC is not None and _SPEC.loader is not None
run_scenarios = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_scenarios)


def _scenario(motivo: str | list[str] | None) -> object:
    return run_scenarios.Scenario(
        nome="cenario",
        turnos=["mensagem do cliente"],
        esperado=run_scenarios.Expected(
            escalou=True,
            motivo=motivo,
            acao_final="escalate",
        ),
    )


def _turn(
    *,
    reply: str = "Vou encaminhar.",
    reason: str | None = "reembolso",
) -> object:
    return run_scenarios.ScenarioTurn(
        indice=1,
        mensagem="mensagem do cliente",
        result=AgentResult(
            reply=reply,
            action=ResponseAction.ESCALATE,
            escalated=True,
            escalation_reason=reason,
            summary=None,
            intent=Intent.OUTROS,
        ),
        state="escalated",
    )


def test_load_scenarios_keeps_list_of_accepted_reasons(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scenarios.jsonl"
    path.write_text(
        json.dumps(
            {
                "nome": "escala_por_tema",
                "turnos": ["quanto custa?"],
                "esperado": {
                    "escalou": True,
                    "motivo": ["tema_de_escalonamento", "sem_contexto"],
                    "acao_final": "escalate",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    scenarios = run_scenarios.load_scenarios(path)

    assert len(scenarios) == 1
    assert scenarios[0].esperado.motivo == [
        "tema_de_escalonamento",
        "sem_contexto",
    ]


def test_compare_result_accepts_any_reason_in_the_list() -> None:
    scenario = _scenario(["tema_de_escalonamento", "sem_contexto"])

    failures = run_scenarios.compare_result(
        scenario,
        [_turn(reason="sem_contexto")],
    )

    assert failures == []


def test_compare_result_reports_reason_outside_the_list() -> None:
    scenario = _scenario(["tema_de_escalonamento", "sem_contexto"])

    failures = run_scenarios.compare_result(
        scenario,
        [_turn(reason="reembolso")],
    )

    assert any("motivo" in failure for failure in failures)


def test_technical_failure_detection_is_separate_from_model_escalation() -> None:
    assert run_scenarios.is_technical_failure(
        [_turn(reason="llm_falhou")]
    )
    assert run_scenarios.is_technical_failure(
        [_turn(reason="llm_failed")]
    )
    assert not run_scenarios.is_technical_failure(
        [_turn(reason="llm_escalate")]
    )


def test_format_transcript_includes_every_turn_field() -> None:
    scenario = _scenario("reembolso")
    turns = [
        _turn(),
        run_scenarios.ScenarioTurn(
            indice=2,
            mensagem="segunda mensagem",
            result=AgentResult(
                reply="Resposta final.",
                action=ResponseAction.GIVE_STEPS,
                escalated=False,
                escalation_reason=None,
                summary=None,
                intent=Intent.INTERNET_LENTA,
            ),
            state="awaiting_confirmation",
        ),
    ]

    transcript = run_scenarios.format_transcript(scenario, turns)

    assert "mensagem do cliente" in transcript
    assert "Vou encaminhar." in transcript
    assert "action=escalate" in transcript
    assert "state=escalated" in transcript
    assert "motivo=reembolso" in transcript
    assert "segunda mensagem" in transcript
    assert "action=give_steps" in transcript
    assert "state=awaiting_confirmation" in transcript
    assert "motivo=none" in transcript
