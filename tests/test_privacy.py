"""Testes do mascaramento de dados pessoais (PII)."""

import pytest

from app.privacy import MaskResult, mask_pii, unmask_pii


def test_mask_formatted_cpf() -> None:
    result = mask_pii("Meu CPF é 529.982.247-25.")

    assert result.text == "Meu CPF é [CPF_1]."
    assert result.mapping == {"[CPF_1]": "529.982.247-25"}


def test_mask_unformatted_cpf() -> None:
    result = mask_pii("CPF 52998224725")

    assert result.text == "CPF [CPF_1]"
    assert result.mapping == {"[CPF_1]": "52998224725"}


def test_invalid_cpf_is_not_masked() -> None:
    text = "CPF inválido 111.111.111-11"

    result = mask_pii(text)

    assert result == MaskResult(text=text, mapping={})


def test_random_eleven_digits_are_not_masked() -> None:
    text = "Protocolo 12345678901"

    result = mask_pii(text)

    assert result == MaskResult(text=text, mapping={})


@pytest.mark.parametrize(
    "value",
    ["11.222.333/0001-81", "11222333000181"],
)
def test_mask_cnpj(value: str) -> None:
    result = mask_pii(f"CNPJ {value}")

    assert result.text == "CNPJ [CNPJ_1]"
    assert result.mapping == {"[CNPJ_1]": value}


def test_invalid_cnpj_is_not_masked() -> None:
    text = "CNPJ inválido 11.111.111/1111-11"

    result = mask_pii(text)

    assert result == MaskResult(text=text, mapping={})


@pytest.mark.parametrize(
    "value",
    [
        "joao@email.com",
        "maria.silva+tag@sub.dominio.com.br",
    ],
)
def test_mask_email(value: str) -> None:
    result = mask_pii(f"Contato: {value}")

    assert result.text == "Contato: [EMAIL_1]"
    assert result.mapping == {"[EMAIL_1]": value}


def test_email_followed_by_punctuation() -> None:
    result = mask_pii("Escreva para joao@email.com.")

    assert result.text == "Escreva para [EMAIL_1]."
    assert result.mapping == {"[EMAIL_1]": "joao@email.com"}


@pytest.mark.parametrize(
    "value",
    [
        "(98) 98765-4321",
        "98 987654321",
        "+55 98 98765-4321",
        "98987654321",
        "55 98 98765-4321",
        "98 3222-1234",
        "3222-1234",
        "32221234",
    ],
)
def test_mask_phone(value: str) -> None:
    result = mask_pii(f"Telefone: {value}")

    assert result.text == "Telefone: [TELEFONE_1]"
    assert result.mapping == {"[TELEFONE_1]": value}


def test_mask_cep_with_hyphen() -> None:
    result = mask_pii("CEP 65110-000")

    assert result.text == "CEP [CEP_1]"
    assert result.mapping == {"[CEP_1]": "65110-000"}


def test_mask_unformatted_cep_after_keyword() -> None:
    result = mask_pii("CEP 65110000")

    assert result.text == "CEP [CEP_1]"
    assert result.mapping == {"[CEP_1]": "65110000"}


def test_unformatted_cep_after_keyword_is_not_taken_as_phone() -> None:
    result = mask_pii("CEP 20000000")

    assert result.text == "CEP [CEP_1]"
    assert result.mapping == {"[CEP_1]": "20000000"}


def test_unformatted_cep_with_words_before_the_number() -> None:
    result = mask_pii("CEP do cliente: 20000000")

    assert result.text == "CEP do cliente: [CEP_1]"
    assert result.mapping == {"[CEP_1]": "20000000"}


def test_unformatted_cep_without_keyword_is_not_masked() -> None:
    text = "Número 65110000"

    result = mask_pii(text)

    assert result == MaskResult(text=text, mapping={})


@pytest.mark.parametrize(
    "value",
    [
        "4111 1111 1111 1111",
        "4111111111111111",
        "3782 822463 10005",
    ],
)
def test_mask_credit_card(value: str) -> None:
    result = mask_pii(f"Cartão: {value}")

    assert result.text == "Cartão: [CARTAO_1]"
    assert result.mapping == {"[CARTAO_1]": value}


@pytest.mark.parametrize(
    "value",
    [
        "4111111111112",
        "4111 1111 1111 1112",
        "4111-1111-1111-1112",
    ],
)
def test_invalid_credit_card_is_not_masked(value: str) -> None:
    text = f"Número {value}"

    result = mask_pii(text)

    assert result == MaskResult(text=text, mapping={})


def test_repeated_value_reuses_same_placeholder() -> None:
    text = "joao@email.com e novamente joao@email.com"

    result = mask_pii(text)

    assert result.text == "[EMAIL_1] e novamente [EMAIL_1]"
    assert result.mapping == {"[EMAIL_1]": "joao@email.com"}


def test_text_without_pii_is_unchanged() -> None:
    text = "Olá, preciso de ajuda com minha internet."

    result = mask_pii(text)

    assert result == MaskResult(text=text, mapping={})


def test_round_trip_with_realistic_message() -> None:
    text = (
        "Meu CPF é 529.982.247-25, ligue para (98) 98765-4321 "
        "ou escreva para joao@email.com, moro no CEP 65110-000"
    )
    expected_masked = (
        "Meu CPF é [CPF_1], ligue para [TELEFONE_1] "
        "ou escreva para [EMAIL_1], moro no CEP [CEP_1]"
    )

    result = mask_pii(text)

    assert result.text == expected_masked
    assert unmask_pii(result.text, result.mapping) == text


def test_unmask_restores_multiple_placeholders() -> None:
    mapping = {
        "[CPF_1]": "529.982.247-25",
        "[CPF_10]": "111.444.777-35",
    }

    restored = unmask_pii("[CPF_10] e [CPF_1]", mapping)

    assert restored == "111.444.777-35 e 529.982.247-25"
