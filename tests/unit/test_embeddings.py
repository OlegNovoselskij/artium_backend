"""The OpenAI client against a fake HTTP server: the real SDK builds the request and reads the answer."""

import json

import httpx2
import openai
import pytest

from app.embeddings import EmbeddingError, EmbeddingInputError, OpenAIEmbedder
from app.models.chunk import EMBEDDING_DIMENSIONS


def embedder(handler) -> OpenAIEmbedder:
    sdk = openai.OpenAI(
        api_key="test-key",
        base_url="https://openai.test/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIEmbedder("test-key", sdk=sdk)


def answer(*items: tuple[int, float], length: int = EMBEDDING_DIMENSIONS):
    return {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": index, "embedding": [value] * length} for index, value in items],
        "usage": {"prompt_tokens": 7, "total_tokens": 7},
    }


def test_one_request_for_all_texts_and_the_vectors_in_their_order():
    sent = []

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        return httpx2.Response(200, json=answer((1, 2.0), (0, 1.0)))

    result = embedder(handler).embed(["перший", "другий"])

    assert sent == [
        (
            "/v1/embeddings",
            {"model": "text-embedding-3-small", "input": ["перший", "другий"], "encoding_format": "float"},
        )
    ]
    assert [vector[0] for vector in result.vectors] == [1.0, 2.0]
    assert result.tokens == 7


@pytest.mark.parametrize("body", [answer((0, 1.0)), answer((0, 1.0), (0, 2.0)), answer((0, 1.0), (1, 2.0), length=3)])
def test_an_answer_that_does_not_fit_is_not_accepted(body):
    with pytest.raises(EmbeddingError):
        embedder(lambda request: httpx2.Response(200, json=body)).embed(["a", "b"])


@pytest.mark.parametrize(
    ("status", "kind"),
    [(400, EmbeddingInputError), (401, EmbeddingError), (429, EmbeddingError), (500, EmbeddingError)],
)
def test_errors_keep_the_status_but_not_the_message(status, kind):
    error = {"error": {"message": "secret text of the lecture", "type": "x", "code": "some_code"}}

    with pytest.raises(EmbeddingError) as caught:
        embedder(lambda request: httpx2.Response(status, json=error)).embed(["a"])

    assert type(caught.value) is kind
    assert str(caught.value) == f"OpenAI: HTTP {status} (some_code)"


def test_a_network_failure_is_an_embedding_error():
    def handler(request):
        raise httpx2.ConnectError("no network", request=request)

    with pytest.raises(EmbeddingError, match="APIConnectionError"):
        embedder(handler).embed(["a"])
