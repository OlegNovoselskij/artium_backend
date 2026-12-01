"""Shows with the real model what "close vectors" means. Needs OPENAI_API_KEY, costs a tiny fraction of a cent.

    python -m app.scripts.check_embeddings
    python -m app.scripts.check_embeddings "your question"

No database is used and nothing is saved.
"""

import math
import sys

from app import config
from app.embeddings import EmbeddingError, OpenAIEmbedder

QUESTION = "Як пришвидшити пошук у базі даних?"
TEXTS = (
    "Індекс дозволяє знаходити потрібні рядки без перегляду всієї таблиці.",
    "B-tree зберігає значення у відсортованому порядку.",
    "Резервна копія допомагає відновити дані після збою.",
    "To cook borscht, start with the broth.",
    "An index speeds up data lookups in a table.",
)


def cosine_distance(a: list[float], b: list[float]) -> float:
    """What the <=> operator of pgvector calculates."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return 1 - dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def main() -> None:
    if not config.OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY is not set")
    question = " ".join(sys.argv[1:]) or QUESTION
    try:
        embedded = OpenAIEmbedder(config.OPENAI_API_KEY).embed([question, *TEXTS])
    except EmbeddingError as error:
        raise SystemExit(str(error)) from None

    first, *others = embedded.vectors
    print(f"model: {config.EMBEDDING_MODEL}, tokens: {embedded.tokens}")
    print(f"a vector: {len(first)} numbers, the first five: {[round(value, 4) for value in first[:5]]}")
    print(f"\nquestion: {question}\nthe nearest first (a smaller distance is closer):")
    for distance, text in sorted(
        (cosine_distance(first, vector), text) for vector, text in zip(others, TEXTS, strict=True)
    ):
        print(f"  {distance:.3f}  {text}")


if __name__ == "__main__":
    main()
