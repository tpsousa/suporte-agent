"""Avaliação do RAG contra o golden dataset em data/eval/rag.jsonl."""

import json
from dataclasses import dataclass
from pathlib import Path

from app.rag.embeddings import Embedder, FastEmbedEmbedder
from app.rag.retriever import Chunk, retrieve

EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "eval" / "rag.jsonl"
K = 3
THRESHOLDS = [round(0.10 + 0.05 * index, 2) for index in range(11)]


@dataclass(frozen=True)
class EvalItem:
    """Uma pergunta do golden dataset."""

    query: str
    tipo: str
    secao_esperada: str | None


@dataclass(frozen=True)
class EvalResult:
    """Resultado da recuperação para uma pergunta."""

    item: EvalItem
    chunks: list[Chunk]

    @property
    def top1_score(self) -> float:
        return self.chunks[0].score if self.chunks else 0.0

    @property
    def top1_secao(self) -> str | None:
        return self.chunks[0].secao if self.chunks else None

    def rank(self, secao: str) -> int | None:
        for index, chunk in enumerate(self.chunks, start=1):
            if chunk.secao == secao:
                return index
        return None


def load_items(path: Path) -> list[EvalItem]:
    """Lê as linhas JSONL do golden dataset."""
    items: list[EvalItem] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            raw = json.loads(line)
            secao = raw.get("secao_esperada")
            items.append(
                EvalItem(
                    query=str(raw["query"]),
                    tipo=str(raw["tipo"]),
                    secao_esperada=str(secao) if secao is not None else None,
                )
            )
    return items


def evaluate(items: list[EvalItem], embedder: Embedder) -> list[EvalResult]:
    """Executa retrieve sem filtro de intent e com min_score zero."""
    results: list[EvalResult] = []
    for item in items:
        chunks = retrieve(item.query, None, embedder, k=K, min_score=0.0)
        results.append(EvalResult(item=item, chunks=chunks))
    return results


def _rank_of(result: EvalResult) -> int | None:
    if result.item.secao_esperada is None:
        return None
    return result.rank(result.item.secao_esperada)


def _print_dentro_report(
    dentro: list[EvalResult],
) -> tuple[list[float], list[EvalResult]]:
    total = len(dentro)
    hit1 = 0
    hit3 = 0
    reciprocal = 0.0
    hit_scores: list[float] = []
    errors: list[EvalResult] = []

    for result in dentro:
        rank = _rank_of(result)
        if rank == 1:
            hit1 += 1
            hit_scores.append(result.top1_score)
        if rank is not None:
            hit3 += 1
            reciprocal += 1.0 / rank
        else:
            errors.append(result)

    print(f'Linhas "dentro": {total}')
    if total:
        print(f"Hit@1: {hit1}/{total} ({hit1 / total:.1%})")
        print(f"Hit@3: {hit3}/{total} ({hit3 / total:.1%})")
        print(f"MRR: {reciprocal / total:.3f}")
    return hit_scores, errors


def _print_fora_report(fora: list[EvalResult]) -> list[float]:
    scores = [result.top1_score for result in fora]
    print(f'Linhas "fora": {len(fora)}')
    if scores:
        print(f'Maior score entre as linhas "fora": {max(scores):.3f}')
    return scores


def _print_escalar_report(escalar: list[EvalResult]) -> list[EvalResult]:
    total = len(escalar)
    hit1 = 0
    hit3 = 0
    errors: list[EvalResult] = []
    for result in escalar:
        rank = _rank_of(result)
        if rank == 1:
            hit1 += 1
        if rank is not None:
            hit3 += 1
        else:
            errors.append(result)

    print(f'Linhas "escalar": {total}')
    if total:
        print(f"Hit@1 na seção de escalonamento: {hit1}/{total}")
        print(f"Hit@3 na seção de escalonamento: {hit3}/{total}")
    return errors


def _print_threshold_scan(
    dentro: list[EvalResult],
    fora: list[EvalResult],
) -> None:
    print("Varredura de threshold:")
    print(f"{'threshold':>9} | {'dentro aceitas':>14} | {'fora aceitas':>12}")
    print("-" * 43)
    for threshold in THRESHOLDS:
        dentro_aceitas = (
            sum(1 for result in dentro if result.top1_score >= threshold)
            / len(dentro)
            if dentro
            else 0.0
        )
        fora_aceitas = (
            sum(1 for result in fora if result.top1_score >= threshold)
            / len(fora)
            if fora
            else 0.0
        )
        print(
            f"{threshold:>9.2f} | {dentro_aceitas:>13.1%} "
            f"| {fora_aceitas:>11.1%}"
        )


def _print_suggested_threshold(
    hit_scores: list[float],
    fora_scores: list[float],
) -> None:
    if not hit_scores or not fora_scores:
        print("Sem dados suficientes para sugerir um threshold.")
        return

    menor_dentro = min(hit_scores)
    maior_fora = max(fora_scores)
    print(
        f'Menor score entre as linhas "dentro" que acertaram: '
        f"{menor_dentro:.3f}"
    )
    if menor_dentro > maior_fora:
        sugerido = (menor_dentro + maior_fora) / 2
        print(
            f"Threshold sugerido (ponto médio da folga): {sugerido:.3f}"
        )
    else:
        print(
            "Não há separação clara entre as linhas \"dentro\" e \"fora\": "
            f"maior score de fora ({maior_fora:.3f}) >= menor score de "
            f"dentro ({menor_dentro:.3f})."
        )


def _print_errors(errors: list[EvalResult]) -> None:
    if not errors:
        print("Nenhuma linha com erro.")
        return

    print("Linhas com erro:")
    for result in errors:
        print(f"  - [{result.item.tipo}] {result.item.query}")
        print(f"    esperado: {result.item.secao_esperada}")
        print(f"    top-1: {result.top1_secao} ({result.top1_score:.3f})")


def main() -> None:
    items = load_items(EVAL_PATH)
    embedder = FastEmbedEmbedder()
    results = evaluate(items, embedder)

    dentro = [result for result in results if result.item.tipo == "dentro"]
    fora = [result for result in results if result.item.tipo == "fora"]
    escalar = [result for result in results if result.item.tipo == "escalar"]

    hit_scores, dentro_errors = _print_dentro_report(dentro)
    print()
    fora_scores = _print_fora_report(fora)
    print()
    escalar_errors = _print_escalar_report(escalar)
    print()
    _print_threshold_scan(dentro, fora)
    print()
    _print_suggested_threshold(hit_scores, fora_scores)
    print()
    _print_errors(dentro_errors + escalar_errors)


if __name__ == "__main__":
    main()
