"""Splits the extracted texts into chunks and saves them. Runs inside the loop of app/document_worker.py.

The database is the queue: a "done" material whose chunks_version is empty or old still has to be split.
So nothing is lost when S3 is down or the worker stops, texts extracted earlier are picked up too,
and raising CHUNKER_VERSION builds all chunks again.
"""

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.sql import func

from app import config
from app.chunking import CHUNKER_VERSION, Chunk, chunk_document
from app.database import SessionLocal
from app.exceptions import ObjectNotFound
from app.repository import chunk_repository, media_repository
from app.schemas.extracted_document import ExtractedDocument
from app.storage import S3Storage

logger = logging.getLogger("document_worker")

# a few at a time: the loop also has to receive results
BATCH = 5


@dataclass(frozen=True)
class _Task:
    material_id: int
    file_key: str
    text_key: str


def _claim() -> _Task | None:
    """Writes down the attempt before the work: a failed material waits before the next one."""
    with SessionLocal() as db:
        material = chunk_repository.claim_for_chunking(
            db, CHUNKER_VERSION, datetime.now(UTC) - timedelta(seconds=config.CHUNK_RETRY_SECONDS)
        )
        if material is None:
            return None
        task = _Task(material.id, material.file_key, material.text_key or "")
        material.chunks_attempted_at = func.now()
        db.commit()
        return task


def _split(task: _Task, storage: S3Storage) -> tuple[str, list[Chunk]]:
    """Raises ObjectNotFound or ValueError when repeating will not help, anything else is worth a retry."""
    # the key comes from a message: only the text of this very file may be read
    if task.text_key != f"ocr-results/{task.file_key}.extracted.txt":
        raise ValueError("unexpected text key")
    key = task.text_key.removesuffix(".txt") + ".json"
    data = storage.read_object(key, config.CHUNK_SOURCE_MAX_BYTES)
    return key, chunk_document(ExtractedDocument.model_validate_json(data))


def _save(task: _Task, source_key: str, chunks: list[Chunk], error: str | None) -> None:
    """Old chunks are replaced in one transaction: search never sees a half of a material."""
    with SessionLocal() as db:
        material = media_repository.lock_material(db, task.material_id)
        if material is None or material.text_key != task.text_key:
            logger.warning("Chunks of material %s dropped: it changed or does not exist anymore", task.material_id)
            return
        chunk_repository.replace_chunks(db, material.id, source_key, chunks)
        chunk_repository.mark_handled(material, CHUNKER_VERSION, error)
        db.commit()
    if error:
        logger.error("Material %s cannot be split into chunks: %s", task.material_id, error)
    else:
        logger.info("Material %s split into %s chunk(s)", task.material_id, len(chunks))


def chunk_one(storage: S3Storage) -> bool:
    task = _claim()
    if task is None:
        return False
    source_key, chunks, error = "", [], None
    try:
        source_key, chunks = _split(task, storage)  # S3 is read while no row is locked
    except ObjectNotFound:
        error = "there is no .extracted.json: the text was extracted by an old version"
    except ValueError as problem:  # also a pydantic ValidationError and a too large file
        error = f"{type(problem).__name__}: {problem}"
    _save(task, source_key, chunks, error)
    return True


def chunk_pending(storage: S3Storage) -> int:
    handled = 0
    while handled < BATCH and chunk_one(storage):
        handled += 1
    return handled
