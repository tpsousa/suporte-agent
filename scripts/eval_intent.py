"""Avalia o classificador de intenções contra uma base rotulada."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from app.agent.intent import Intent, classify_intent
from app.llm.base import LLMClient, LLMError
from app.llm.cache import (
    DEFAULT_CACHE_PATH,
    build_eval_client,
    clear_cache,
    format_usage,
)
from app.llm.openai_compat import OpenAICompatibleClient

EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "intents.jsonl"


class _ErrorTrackingLLM:
    """Encapsula o cliente real e guarda o último LLMError para diagnóstico."""

    def __init__(self, client: LLMClient) -> None:
        self._client = client
        self.last_error: LLMError | None = None

    async def complete_json(self, system: str, user: str) -> str:
        try:
            return await self._client.complete_json(system, user)
        except LLMError as error:
            self.last_error = error
            raise


def _load_examples(path: Path) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            raw = json.loads(line)
            examples.append(
                {
                    "message": str(raw["message"]),
                    "expected": str(raw["expected"]),
                }
            )
    return examples


def _print_confusion_matrix(matrix: Counter[tuple[str, str]]) -> None:
    intents = [intent.value for intent in Intent]
    width = max(len(intent) for intent in intents)
    header = f"{'esperado':<{width}} | " + " | ".join(
        f"{intent:>{width}}" for intent in intents
    )
    print("Matriz (esperado x previsto):")
    print(header)
    print("-" * len(header))
    for expected in intents:
        counts = " | ".join(
            f"{matrix[(expected, predicted)]:>{width}}" for predicted in intents
        )
        print(f"{expected:<{width}} | {counts}")


async def _run(args: argparse.Namespace) -> int:
    examples = _load_examples(EVAL_PATH)
    real_client = OpenAICompatibleClient()

    print(f"Provider: {real_client.provider}")
    print(f"Base URL: {real_client.base_url}")
    print(f"Model: {real_client.model}")
    if args.clear_cache:
        if clear_cache(DEFAULT_CACHE_PATH):
            print(f"Cache limpo: {DEFAULT_CACHE_PATH}")
        else:
            print("Cache já estava vazio.")
    print()

    client = build_eval_client(
        real_client,
        DEFAULT_CACHE_PATH,
        use_cache=not args.no_cache,
    )
    tracked_client = _ErrorTrackingLLM(client)
    total = len(examples)
    correct = 0
    matrix: Counter[tuple[str, str]] = Counter()
    wrong: list[tuple[str, str, str, float, bool]] = []
    startup_errors: list[LLMError] = []

    for index, example in enumerate(examples):
        message = example["message"]
        expected = example["expected"]
        tracked_client.last_error = None
        result = await classify_intent(message, tracked_client)

        if index < 3 and tracked_client.last_error is not None:
            startup_errors.append(tracked_client.last_error)
            if len(startup_errors) == 3:
                print("Abortando: as 3 primeiras chamadas falharam com LLMError.")
                print("Motivos reais:")
                for error in startup_errors:
                    print(f"  - {error}")
                print(format_usage(client))
                raise SystemExit(1)

        predicted = result.intent.value
        matrix[(expected, predicted)] += 1

        if predicted == expected:
            correct += 1
        else:
            wrong.append(
                (
                    message,
                    expected,
                    predicted,
                    result.confidence,
                    result.failed,
                )
            )

    accuracy = correct / total if total else 0.0
    print(f"Acurácia: {correct}/{total} ({accuracy:.1%})")
    print()
    _print_confusion_matrix(matrix)
    print()

    print("Mensagens classificadas incorretamente:")
    if not wrong:
        print("  Nenhuma.")
    else:
        for message, expected, predicted, confidence, failed in wrong:
            failure_note = " (falha do LLM)" if failed else ""
            print(f"  - {message}")
            print(
                f"    esperado={expected} previsto={predicted} "
                f"confiança={confidence:.2f}{failure_note}"
            )

    print()
    print(format_usage(client))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Avalia o classificador de intenções contra um dataset."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignora o cache e faz todas as chamadas à API.",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Apaga o cache antes de executar a avaliação.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        print("\nExecução interrompida.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
