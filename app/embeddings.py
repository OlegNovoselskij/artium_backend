"""Turns texts into vectors. The only module that knows about OpenAI."""

from dataclasses import dataclass
from typing import Protocol

import openai

from app import config
from app.models.chunk import EMBEDDING_DIMENSIONS

TIMEOUT_SECONDS = 20
# the SDK itself repeats network errors, 429 and 5xx with a growing pause
SDK_RETRIES = 1


class EmbeddingError(Exception):
    """The texts were not embedded. A later attempt may work (also after a person fixes the key or the billing)."""


class EmbeddingInputError(EmbeddingError):
    """The model rejected the request itself (HTTP 400): one of the texts may be the reason."""


@dataclass(frozen=True)
class Embedded:
    vectors: list[list[float]]  # in the order of the texts
    tokens: int  # what is paid for


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> Embedded: ...


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = config.EMBEDDING_MODEL, *, sdk: openai.OpenAI | None = None) -> None:
        self.model = model
        self._sdk = sdk or openai.OpenAI(api_key=api_key, timeout=TIMEOUT_SECONDS, max_retries=SDK_RETRIES)

    def embed(self, texts: list[str]) -> Embedded:
        """One request for all the texts."""
        try:
            response = self._sdk.embeddings.create(model=self.model, input=texts, encoding_format="float")
        # only the status and the code go on: the message may quote a part of a lecture or of the key
        except openai.APIConnectionError as error:  # includes timeouts
            raise EmbeddingError(f"OpenAI: {type(error).__name__}") from None
        except openai.APIStatusError as error:
            kind = EmbeddingInputError if error.status_code == 400 else EmbeddingError
            # 429 means two things: "slow down" and "there is no money left" (insufficient_quota)
            raise kind(f"OpenAI: HTTP {error.status_code} ({error.code})") from None

        items = sorted(response.data, key=lambda item: item.index)
        vectors = [item.embedding for item in items]
        if [item.index for item in items] != list(range(len(texts))):
            raise EmbeddingError(f"OpenAI: {len(items)} vector(s) for {len(texts)} text(s)")
        if any(len(vector) != EMBEDDING_DIMENSIONS for vector in vectors):
            raise EmbeddingError(f"OpenAI: the vectors of {self.model} are not {EMBEDDING_DIMENSIONS} numbers long")
        return Embedded(vectors, response.usage.total_tokens)
