"""The numbers of the report. Plain functions: no database and no models."""

from collections.abc import Iterable, Sequence


def _normalized(text: str) -> str:
    return " ".join(text.split())


def evidence_ranks(evidence: Sequence[str], chunks: Sequence[str]) -> list[int | None]:
    """For every quote, the place (from 1) of the first chunk that has it, or None."""
    texts = [_normalized(chunk) for chunk in chunks]
    return [
        next((place for place, text in enumerate(texts, start=1) if _normalized(quote) in text), None)
        for quote in evidence
    ]


def recall(ranks: Sequence[int | None]) -> float:
    """The share of the needed quotes that are among the chunks."""
    return sum(rank is not None for rank in ranks) / len(ranks)


def reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """1 / the place of the first useful chunk: 1 for the first place, 0.5 for the second, 0 if there is none."""
    found = [rank for rank in ranks if rank is not None]
    return 1 / min(found) if found else 0.0


def citation_precision(evidence: Sequence[str], cited: Sequence[str]) -> float | None:
    """The share of the cited chunks that hold a needed quote. None: nothing was cited."""
    if not cited:
        return None
    return sum(any(rank for rank in evidence_ranks(evidence, [chunk])) for chunk in cited) / len(cited)


def mean(values: Iterable[float | None]) -> float | None:
    """Without the missing values. None, not 0, when there is nothing to measure."""
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def percentile(values: Sequence[float], share: float) -> float | None:
    """Nearest rank: percentile(values, 0.95) is a value that 95 % of the values do not exceed."""
    if not values:
        return None
    ordered = sorted(values)
    rank = -(-len(ordered) * share // 1)  # rounded up
    return ordered[max(int(rank), 1) - 1]
