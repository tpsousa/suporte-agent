"""Avalia o classificador de intenções contra uma base rotulada."""

import asyncio
import json
from collections import Counter
from pathlib import Path

from app.agent.intent import Intent, classify_intent
from app.llm.deepseek import DeepSeekClient

EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "intents.jsonl"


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
    print("Matriz (esperado x previsto):")
    print("esperado\\previsto\t" + "\t".join(intents))
    for expected in intents:
        counts = [str(matrix[(expected, predicted)]) for predicted in intents]
        print(f"{expected}\t" + "\t".join(counts))


async def main() -> None:
    examples = _load_examples(EVAL_PATH)
    client = DeepSeekClient()

    total = len(examples)
    correct = 0
    matrix: Counter[tuple[str, str]] = Counter()
    wrong: list[tuple[str, str, str, float, bool]] = []

    for example in examples:
        message = example["message"]
        expected = example["expected"]
        result = await classify_intent(message, client)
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
        return

    for message, expected, predicted, confidence, failed in wrong:
        failure_note = " (falha do LLM)" if failed else ""
        print(f"  - {message}")
        print(
            f"    esperado={expected} previsto={predicted} "
            f"confiança={confidence:.2f}{failure_note}"
        )


if __name__ == "__main__":
    asyncio.run(main())
