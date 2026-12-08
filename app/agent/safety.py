"""Gatilhos de escalonamento por palavras-chave nas mensagens do cliente."""

import unicodedata

# Lista fácil de editar: cada grupo tem um motivo e os termos que o disparam.
ESCALATION_TRIGGERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "pedido de reembolso, estorno ou ressarcimento",
        ("reembolso", "estorno", "ressarcimento"),
    ),
    (
        "pedido de cancelamento",
        ("cancelar", "cancelamento"),
    ),
    (
        "risco de reclamação externa ou ação judicial",
        (
            "procon",
            "anatel",
            "reclame aqui",
            "justica",
            "advogado",
            "processo",
            "indenizacao",
        ),
    ),
    (
        "pedido de desconto ou abatimento",
        ("desconto", "abatimento"),
    ),
    (
        "pedido de atendimento humano",
        (
            "falar com atendente",
            "falar com um atendente",
            "falar com humano",
            "falar com um humano",
            "falar com pessoa",
            "falar com uma pessoa",
            "falar com gerente",
            "falar com o gerente",
            "atendente humano",
            "atendimento humano",
        ),
    ),
)


def _normalize(text: str) -> str:
    """Converte para minúsculas e remove acentos para comparação estável."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def keyword_escalation_reason(text: str) -> str | None:
    """Retorna o motivo do escalonamento se houver termo sensível."""
    normalized = _normalize(text)
    for reason, terms in ESCALATION_TRIGGERS:
        for term in terms:
            if _normalize(term) in normalized:
                return reason
    return None
