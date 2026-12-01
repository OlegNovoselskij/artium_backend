"""Makes the vectors of the chunks. Runs inside the loop of app/document_worker.py.

As in app/chunking_worker.py the database is the queue: a chunk whose embedding_model is empty or is not the current
model still has to be embedded. So a chunk waits while OpenAI is down or the key does not work, and changing
config.EMBEDDING_MODEL makes all vectors again.
"""

import logging
from datetime import UTC, datetime, timedelta

from app import config
from app.chunking import embedding_text
from app.database import SessionLocal
from app.embeddings import Embedder, EmbeddingError, EmbeddingInputError
from app.repository import chunk_repository

logger = logging.getLogger("document_worker")

# one request to the model; far below its limits of 2048 texts and 300 000 tokens
BATCH = 64
# a few requests at a time: the loop also has to receive results
BATCHES_PER_PASS = 5


def _claim(model: str) -> list[tuple[int, str]]:
    """(id, text) of the next chunks. Writes down the attempt before the request, no row stays locked during it."""
    with SessionLocal() as db:
        chunks = chunk_repository.claim_for_embedding(
            db, model, datetime.now(UTC) - timedelta(seconds=config.EMBEDDING_RETRY_SECONDS), BATCH
        )
        claimed = [(chunk.id, embedding_text(chunk.content, chunk.headings)) for chunk in chunks]
        db.commit()
        return claimed


def _embed(embedder: Embedder, chunks: list[tuple[int, str]]) -> None:
    embedded = embedder.embed([text for _, text in chunks])
    with SessionLocal() as db:
        # a chunk that was deleted during the request is simply not updated
        chunk_repository.save_embeddings(
            db,
            embedder.model,
            {chunk_id: vector for (chunk_id, _), vector in zip(chunks, embedded.vectors, strict=True)},
        )
        db.commit()
    logger.info("Embedded %s chunk(s), %s tokens", len(chunks), embedded.tokens)


def _embed_one_by_one(embedder: Embedder, chunks: list[tuple[int, str]]) -> None:
    """One bad text fails the whole request: the others must not wait for it forever."""
    failed = 0
    for chunk in chunks:
        try:
            _embed(embedder, [chunk])
        except EmbeddingInputError as problem:
            failed += 1
            with SessionLocal() as db:
                chunk_repository.save_embedding_error(db, chunk[0], str(problem))
                db.commit()
            logger.error("Chunk %s was not embedded: %s", chunk[0], problem)
    if failed == len(chunks):  # probably not the texts: don't try the next ones now
        raise EmbeddingError("the model rejected every chunk")


def embed_batch(embedder: Embedder) -> int:
    """Returns how many chunks were taken. Raises EmbeddingError when it makes no sense to go on now."""
    chunks = _claim(embedder.model)
    if not chunks:
        return 0
    try:
        _embed(embedder, chunks)
    except EmbeddingInputError:
        _embed_one_by_one(embedder, chunks)
    return len(chunks)


def embed_pending(embedder: Embedder) -> int:
    handled = 0
    for _ in range(BATCHES_PER_PASS):
        taken = embed_batch(embedder)
        handled += taken
        if taken < BATCH:
            break
    return handled
