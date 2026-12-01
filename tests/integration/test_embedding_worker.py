import pytest

from app import chunking_worker, document_worker, embedding_worker
from app.embeddings import Embedded, EmbeddingError, EmbeddingInputError
from app.models.catalog import LessonMaterial
from app.models.chunk import EMBEDDING_DIMENSIONS, MaterialChunk
from tests.helpers import build_course


class FakeEmbedder:
    model = "fake-model"

    def __init__(self):
        self.requests: list[list[str]] = []
        self.bad: set[str] = set()  # a request with such a text is rejected
        self.down = False
        self.during_request = lambda: None

    def embed(self, texts):
        self.requests.append(texts)
        if self.down:
            raise EmbeddingError("OpenAI: HTTP 503 (None)")
        if self.bad & set(texts):
            raise EmbeddingInputError("OpenAI: HTTP 400 (bad_text)")
        self.during_request()
        return Embedded([[float(len(text))] + [0.0] * (EMBEDDING_DIMENSIONS - 1) for text in texts], len(texts))


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def material(client, db, teacher, category) -> LessonMaterial:
    course = build_course(client, teacher, category.id)
    material = LessonMaterial(lesson_id=course["lesson_ids"][0], title="m", file_key="k", original_filename="m.pdf")
    db.add(material)
    db.commit()
    return material


def add_chunks(db, material, *contents, headings=()):
    start = db.query(MaterialChunk).count()
    chunks = [
        MaterialChunk(
            material_id=material.id,
            chunk_index=start + number,
            content=content,
            token_count=1,
            headings=list(headings),
            source_key="s",
        )
        for number, content in enumerate(contents)
    ]
    db.add_all(chunks)
    db.commit()


def saved(db) -> dict[str, tuple]:
    """content -> (first number of the vector, model, error)"""
    db.expire_all()
    return {
        c.content: (None if c.embedding is None else c.embedding[0], c.embedding_model, c.embedding_error)
        for c in db.query(MaterialChunk)
    }


def test_every_chunk_gets_a_vector_once_and_the_headings_go_with_the_text(db, material, embedder):
    add_chunks(db, material, "abc", headings=["Лекція", "Індекси"])

    assert embedding_worker.embed_pending(embedder) == 1
    assert embedding_worker.embed_pending(embedder) == 0

    text = "Лекція > Індекси\n\nabc"
    assert embedder.requests == [[text]]
    assert saved(db) == {"abc": (float(len(text)), "fake-model", None)}


def test_requests_are_batched_and_one_pass_is_limited(db, material, embedder, monkeypatch):
    monkeypatch.setattr(embedding_worker, "BATCH", 2)
    monkeypatch.setattr(embedding_worker, "BATCHES_PER_PASS", 2)
    add_chunks(db, material, "a", "b", "c", "d", "e")

    assert embedding_worker.embed_pending(embedder) == 4
    assert embedding_worker.embed_pending(embedder) == 1
    assert embedder.requests == [["a", "b"], ["c", "d"], ["e"]]


def test_a_failure_leaves_the_chunks_waiting_and_they_are_retried_later(db, material, embedder, monkeypatch):
    add_chunks(db, material, "a", "b")
    embedder.down = True

    with pytest.raises(EmbeddingError):
        embedding_worker.embed_pending(embedder)
    embedder.down = False
    assert embedding_worker.embed_pending(embedder) == 0  # not at once
    assert saved(db) == {"a": (None, None, None), "b": (None, None, None)}

    monkeypatch.setattr(embedding_worker.config, "EMBEDDING_RETRY_SECONDS", 0)
    assert embedding_worker.embed_pending(embedder) == 2
    assert {model for _, model, _ in saved(db).values()} == {"fake-model"}


def test_one_rejected_text_does_not_block_the_others(db, material, embedder, monkeypatch):
    add_chunks(db, material, "a", "bad", "c")
    embedder.bad = {"bad"}

    assert embedding_worker.embed_pending(embedder) == 3
    assert saved(db) == {
        "a": (1.0, "fake-model", None),
        "bad": (None, None, "OpenAI: HTTP 400 (bad_text)"),
        "c": (1.0, "fake-model", None),
    }

    # it is tried again later, and the error is cleared when it works
    monkeypatch.setattr(embedding_worker.config, "EMBEDDING_RETRY_SECONDS", 0)
    embedder.bad = set()
    assert embedding_worker.embed_pending(embedder) == 1
    assert saved(db)["bad"] == (3.0, "fake-model", None)


def test_when_every_text_is_rejected_the_worker_stops(db, material, embedder, monkeypatch):
    monkeypatch.setattr(embedding_worker, "BATCH", 2)
    add_chunks(db, material, "a", "b", "c")
    embedder.bad = {"a", "b", "c"}

    with pytest.raises(EmbeddingError, match="every chunk"):
        embedding_worker.embed_pending(embedder)
    assert ["c"] not in embedder.requests


def test_another_model_makes_the_vectors_again(db, material, embedder):
    add_chunks(db, material, "a")
    embedding_worker.embed_pending(embedder)
    db.query(MaterialChunk).update({"embedding_attempted_at": None})
    db.commit()
    embedder.model = "new-model"

    assert embedding_worker.embed_pending(embedder) == 1
    assert saved(db)["a"][1] == "new-model"


def test_a_chunk_deleted_during_the_request_does_not_break_the_rest(db, material, embedder):
    add_chunks(db, material, "gone", "stays")

    def delete():
        db.query(MaterialChunk).filter_by(content="gone").delete()
        db.commit()

    embedder.during_request = delete
    embedding_worker.embed_pending(embedder)

    assert list(saved(db)) == ["stays"]
    assert saved(db)["stays"][1] == "fake-model"


def test_the_loop_chunks_then_embeds_and_survives_a_failing_model(db, material, storage, embedder):
    class Queue:
        def receive_results(self, *args, **kwargs):
            return []

    material.processing_status = "done"
    material.text_key = "ocr-results/k.extracted.txt"
    db.commit()
    storage.put("ocr-results/k.extracted.json", 1, "application/json")
    storage.objects["ocr-results/k.extracted.json"]["body"] = (
        b'{"version": 1, "format": "txt", "sections": [{"page": null, "headings": [], "text": "text"}]}'
    )
    embedder.down = True

    assert not document_worker.run_once(Queue(), storage=storage, embedder=embedder)
    assert saved(db) == {"text": (None, None, None)}
    assert chunking_worker.chunk_pending(storage) == 0
