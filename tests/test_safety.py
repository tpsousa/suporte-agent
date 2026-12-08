"""Testes dos gatilhos de escalonamento por palavras-chave."""

import pytest

from app.agent.safety import keyword_escalation_reason


@pytest.mark.parametrize(
    ("text", "expected_reason"),
    [
        (
            "Quero reembolso do valor pago",
            "pedido de reembolso, estorno ou ressarcimento",
        ),
        (
            "Quero estorno da cobrança",
            "pedido de reembolso, estorno ou ressarcimento",
        ),
        (
            "Preciso de ressarcimento pelo prejuízo",
            "pedido de reembolso, estorno ou ressarcimento",
        ),
        ("Quero cancelar meu contrato", "pedido de cancelamento"),
        ("Solicito o cancelamento do serviço", "pedido de cancelamento"),
        (
            "Vou reclamar no Procon",
            "risco de reclamação externa ou ação judicial",
        ),
        (
            "Vou abrir reclamação na Anatel",
            "risco de reclamação externa ou ação judicial",
        ),
        (
            "Vou registrar no Reclame Aqui",
            "risco de reclamação externa ou ação judicial",
        ),
        (
            "Vou procurar meus direitos na justiça",
            "risco de reclamação externa ou ação judicial",
        ),
        (
            "Meu advogado vai entrar em contato",
            "risco de reclamação externa ou ação judicial",
        ),
        (
            "Vou abrir um processo contra vocês",
            "risco de reclamação externa ou ação judicial",
        ),
        (
            "Quero pedir indenização",
            "risco de reclamação externa ou ação judicial",
        ),
        ("Me dá um desconto", "pedido de desconto ou abatimento"),
        ("Quero abatimento na fatura", "pedido de desconto ou abatimento"),
        (
            "Quero falar com atendente",
            "pedido de atendimento humano",
        ),
        (
            "Quero falar com um humano",
            "pedido de atendimento humano",
        ),
        (
            "Quero falar com uma pessoa",
            "pedido de atendimento humano",
        ),
        (
            "Quero falar com o gerente",
            "pedido de atendimento humano",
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
