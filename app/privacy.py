"""Mascaramento de dados pessoais (PII) em textos enviados ao LLM."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class MaskResult:
    """Resultado do mascaramento, com o texto e o mapa de placeholders."""

    text: str
    mapping: dict[str, str]


_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_CNPJ_RE = re.compile(r"(?<!\d)(?:\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}|\d{14})(?!\d)")
_CPF_RE = re.compile(r"(?<!\d)(?:\d{3}\.\d{3}\.\d{3}-\d{2}|\d{11})(?!\d)")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9-])"
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"\+?55[\s.-]?\(?\d{2}\)?[\s.-]?(?:9\d{4}|\d{4})[\s.-]?\d{4}"
    r"|\(?\d{2}\)?[\s.-]?(?:9\d{4}|\d{4})[\s.-]?\d{4}"
    r"|[2-5]\d{3}[\s.-]?\d{4}"
    r")(?!\d)"
)
_CEP_RE = re.compile(
    r"(?P<ceped>(?<!\d)\d{5}-\d{3}(?!\d))"
    r"|(?P<prefix>(?i:\bCEP\b[^\d\n]{0,20}))(?P<plain>\d{8})(?!\d)"
)

_VALID_DDDS = frozenset(
    list(range(11, 20))
    + [21, 22, 24, 27, 28]
    + list(range(31, 39))
    + list(range(41, 50))
    + [51, 53, 54, 55]
    + list(range(61, 70))
    + [71, 73, 74, 75, 77, 79]
    + list(range(81, 90))
    + list(range(91, 100))
)


def mask_pii(text: str) -> MaskResult:
    """Mascara PII no texto e retorna o resultado com o mapa de restauração."""
    mapping: dict[str, str] = {}
    counters: dict[str, int] = {}

    masked = _mask_cards(text, mapping, counters)
    masked = _mask_cnpjs(masked, mapping, counters)
    masked = _mask_cpfs(masked, mapping, counters)
    masked = _mask_emails(masked, mapping, counters)
    masked = _mask_phones(masked, mapping, counters)
    masked = _mask_ceps(masked, mapping, counters)

    return MaskResult(text=masked, mapping=mapping)


def unmask_pii(text: str, mapping: dict[str, str]) -> str:
    """Restaura os valores originais a partir dos placeholders informados."""
    for placeholder in sorted(mapping, key=len, reverse=True):
        text = text.replace(placeholder, mapping[placeholder])
    return text


def _mask_value(
    label: str,
    original: str,
    mapping: dict[str, str],
    counters: dict[str, int],
) -> str:
    for placeholder, stored in mapping.items():
        if stored == original and placeholder.startswith(f"[{label}_"):
            return placeholder

    index = counters.get(label, 0) + 1
    counters[label] = index
    placeholder = f"[{label}_{index}]"
    mapping[placeholder] = original
    return placeholder


def _only_digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _luhn_valid(digits: str) -> bool:
    if len(set(digits)) == 1:
        return False

    total = 0
    for index, char in enumerate(reversed(digits)):
        number = int(char)
        if index % 2 == 1:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def _valid_cpf(digits: str) -> bool:
    if len(digits) != 11 or len(set(digits)) == 1:
        return False

    for position in (9, 10):
        total = sum(
            int(digits[index]) * (position + 1 - index) for index in range(position)
        )
        remainder = (total * 10) % 11
        expected = 0 if remainder == 10 else remainder
        if expected != int(digits[position]):
            return False
    return True


def _valid_cnpj(digits: str) -> bool:
    if len(digits) != 14 or len(set(digits)) == 1:
        return False

    first_weights = (5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)
    second_weights = (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2)

    first_total = sum(
        int(digits[index]) * first_weights[index] for index in range(12)
    )
    first_remainder = first_total % 11
    first_digit = 0 if first_remainder < 2 else 11 - first_remainder

    second_total = sum(
        int(digits[index]) * second_weights[index] for index in range(13)
    )
    second_remainder = second_total % 11
    second_digit = 0 if second_remainder < 2 else 11 - second_remainder

    return int(digits[12]) == first_digit and int(digits[13]) == second_digit


def _valid_phone_digits(digits: str) -> bool:
    if len(digits) == 8:
        return digits[0] in "2345"

    if len(digits) not in (10, 11):
        return False

    ddd = digits[:2]
    subscriber = digits[2:]
    if int(ddd) not in _VALID_DDDS:
        return False
    if len(subscriber) == 9:
        return subscriber[0] == "9"
    return subscriber[0] in "2345"


def _has_cep_prefix(text: str, position: int) -> bool:
    prefix = text[max(0, position - 26) : position]
    return re.search(r"(?i:\bCEP\b[^\d\n]{0,20})$", prefix) is not None


def _inside_card_candidate(text: str, match: re.Match[str]) -> bool:
    for candidate in _CARD_RE.finditer(text):
        if candidate.start() <= match.start() and match.end() <= candidate.end():
            digits = _only_digits(candidate.group(0))
            if (
                len(digits) in (12, 13)
                and digits.startswith("55")
                and _valid_phone_digits(digits[2:])
            ):
                continue
            return True
    return False


def _mask_cards(
    text: str, mapping: dict[str, str], counters: dict[str, int]
) -> str:
    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        digits = _only_digits(original)
        if not (13 <= len(digits) <= 19):
            return original
        if not _luhn_valid(digits) or _valid_cnpj(digits):
            return original
        return _mask_value("CARTAO", original, mapping, counters)

    return _CARD_RE.sub(replace, text)


def _mask_cnpjs(
    text: str, mapping: dict[str, str], counters: dict[str, int]
) -> str:
    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        if not _valid_cnpj(_only_digits(original)):
            return original
        return _mask_value("CNPJ", original, mapping, counters)

    return _CNPJ_RE.sub(replace, text)


def _mask_cpfs(
    text: str, mapping: dict[str, str], counters: dict[str, int]
) -> str:
    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        if not _valid_cpf(_only_digits(original)):
            return original
        return _mask_value("CPF", original, mapping, counters)

    return _CPF_RE.sub(replace, text)


def _mask_emails(
    text: str, mapping: dict[str, str], counters: dict[str, int]
) -> str:
    def replace(match: re.Match[str]) -> str:
        return _mask_value("EMAIL", match.group(0), mapping, counters)

    return _EMAIL_RE.sub(replace, text)


def _mask_phones(
    text: str, mapping: dict[str, str], counters: dict[str, int]
) -> str:
    def replace(match: re.Match[str]) -> str:
        original = match.group(0)
        if _has_cep_prefix(text, match.start()):
            return original
        if _inside_card_candidate(text, match):
            return original

        digits = _only_digits(original)
        if original.startswith("+55") or (
            len(digits) in (12, 13) and digits.startswith("55")
        ):
            digits = digits[2:]

        if not _valid_phone_digits(digits):
            return original
        return _mask_value("TELEFONE", original, mapping, counters)

    return _PHONE_RE.sub(replace, text)


def _mask_ceps(
    text: str, mapping: dict[str, str], counters: dict[str, int]
) -> str:
    def replace(match: re.Match[str]) -> str:
        if match.group("ceped") is not None:
            original = match.group("ceped")
            return _mask_value("CEP", original, mapping, counters)

        prefix = match.group("prefix")
        original = match.group("plain")
        return prefix + _mask_value("CEP", original, mapping, counters)

    return _CEP_RE.sub(replace, text)
