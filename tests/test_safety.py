"""Testes dos gatilhos de escalonamento por palavras-chave."""

import pytest

from app.agent.safety import keyword_escalation_reason


@pytest.mark.parametrize(
    ("text", "expected_reason"),
    [
        (
            "Quero reembolso do valor pago",
            "reembolso",
        ),
        (
            "Quero estorno da cobrança",
            "reembolso",
        ),
        (
            "Preciso de ressarcimento pelo prejuízo",
            "reembolso",
        ),
        ("Quero cancelar meu contrato", "cancelamento"),
        ("Solicito o cancelamento do serviço", "cancelamento"),
        (
            "Vou reclamar no Procon",
            "acao_externa",
        ),
        (
            "Vou abrir reclamação na Anatel",
            "acao_externa",
        ),
        (
            "Vou registrar no Reclame Aqui",
            "acao_externa",
        ),
        (
            "Vou procurar meus direitos na justiça",
            "acao_externa",
        ),
        (
            "Meu advogado vai entrar em contato",
            "acao_externa",
        ),
        (
            "Vou abrir um processo contra vocês",
            "acao_externa",
        ),
        (
            "Quero pedir indenização",
            "acao_externa",
        ),
        ("Me dá um desconto", "desconto"),
        ("Quero abatimento na fatura", "desconto"),
        (
            "Quero falar com atendente",
            "pediu_humano",
        ),
        (
            "Quero falar com um humano",
            "pediu_humano",
        ),
        (
            "Quero falar com uma pessoa",
            "pediu_humano",
        ),
        (
            "Quero falar com o gerente",
            "pediu_humano",
        ),
    ],
)
def test_keyword_escalation_reason_for_each_group(
    text: str,
    expected_reason: str,
) -> None:
    assert keyword_escalation_reason(text) == expected_reason


@pytest.mark.parametrize(
    "text",
    [
        "QUERO REEMBOLSO AGORA",
        "Quero Estorno",
        "PRECISO DE RESSARCIMENTO",
        "QUERO CANCELAR",
        "Vou no PROCON",
        "Vou na ANATEL",
        "Quero INDENIZAÇÃO",
        "Me dá um DESCONTO",
        "Quero falar com um ATENDENTE",
        "Quero falar com uma PESSOA",
    ],
)
def test_keyword_escalation_reason_ignores_case_and_accents(text: str) -> None:
    assert keyword_escalation_reason(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "meu wifi ta lento",
        "segunda via da fatura",
        "minha internet caiu",
        "quero mudar de plano",
        "o boleto venceu ontem",
        "meu roteador está com luz vermelha",
        "",
    ],
)
def test_common_text_does_not_trigger_escalation(text: str) -> None:
    assert keyword_escalation_reason(text) is None
