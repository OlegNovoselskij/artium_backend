"""Connects lesson materials with the text extraction Lambda.

One loop, three steps:
1. send a job for every "pending" material and mark it "queued";
2. read results from SQS and save them to the database;
3. mark materials that stayed "queued" for too long as "failed".
The same loop splits the extracted texts into chunks (app/chunking_worker.py) and, with an OpenAI
key, makes their vectors (app/embedding_worker.py).
When generation is on, the same loop does the same three steps for study material drafts
(app/generation_worker.py): a separate ECS task would cost money and has almost nothing to do.

SQS delivers a message at least once, so every step is safe to repeat.
"""

import logging
import signal
import time
from datetime import UTC, datetime, timedelta

from sqlalchemy.sql import func

from app import chunking_worker, config, embedding_worker, generation_worker
from app.database import SessionLocal
from app.dependency import get_embedder, get_storage
from app.document_queue import SqsDocumentQueue, get_document_queue, get_generation_queue
from app.embeddings import Embedder
from app.logging_config import configure_logging
from app.repository import chunk_repository, media_repository
from app.schemas.document_messages import ProcessingJob, ProcessingResult
from app.storage import S3Storage

logger = logging.getLogger("document_worker")

SEND_BATCH = 10
ERROR_PAUSE_SECONDS = 5
_stop = False


def _request_stop(signum, frame) -> None:
    global _stop
    _stop = True  # finish the current step, then exit


def dispatch_one(queue: SqsDocumentQueue) -> bool:
    """Sends one pending material. The row is "queued" only if SQS accepted the job.

    If the commit fails after the send, the material stays "pending" and is sent again:
    a duplicate job is harmless, a lost one is not.
    """
    with SessionLocal() as db:
        material = media_repository.claim_pending_material(db)
        if material is None:
            return False
        job = ProcessingJob(material_id=material.id, bucket=config.S3_BUCKET, key=material.file_key)
        queue.send_job(job.model_dump_json())  # an error rolls the transaction back
        material.processing_status = "queued"
        material.processing_updated_at = func.now()
        db.commit()
        logger.info("Material %s sent for processing", job.material_id)
        return True


def dispatch_pending(queue: SqsDocumentQueue) -> int:
    sent = 0
    while sent < SEND_BATCH and not _stop and dispatch_one(queue):
        sent += 1
    return sent


def apply_result(result: ProcessingResult) -> None:
    """Writing the same result twice gives the same row."""
    with SessionLocal() as db:
        material = media_repository.lock_material(db, result.material_id)
        if material is None or material.file_key != result.key:
            logger.warning("Result for material %s ignored: it does not exist anymore", result.material_id)
            return
        text_key = result.text_key if result.status == "done" else None
        if text_key != material.text_key:  # a repeated delivery must not throw the chunks away
            chunk_repository.reset(db, material)
        material.processing_status = result.status
        material.processing_error = result.reason[:500] if result.reason else None
        material.text_key = text_key
        material.processing_updated_at = func.now()
        db.commit()
        logger.info("Material %s processed: %s", result.material_id, result.status)


def receive_results(queue: SqsDocumentQueue, wait_seconds: int) -> int:
    messages = queue.receive_results(wait_seconds)
    for message in messages:
        try:
            apply_result(ProcessingResult.model_validate_json(message.body))
        except Exception:
            # not deleted: SQS delivers it again and after several attempts moves it to the dead-letter queue
            logger.exception("Could not apply a processing result")
            continue
        queue.delete_result(message.receipt_handle)  # only after the commit: a crash before this loses nothing
    return len(messages)


def expire_stale() -> int:
    """So that nothing stays "queued" forever. A real result that arrives later still replaces "failed"."""
    with SessionLocal() as db:
        expired = media_repository.fail_stale_materials(
            db, datetime.now(UTC) - timedelta(minutes=config.DOCUMENT_TIMEOUT_MINUTES)
        )
        db.commit()
    if expired:
        logger.error("%s material(s) timed out in document processing", expired)
    return expired


def run_generation_steps(queue: SqsDocumentQueue, storage: S3Storage) -> bool:
    ok = True
    for name, step in (
        ("send generation jobs", lambda: generation_worker.dispatch_pending(queue)),
        ("receive generation results", lambda: generation_worker.receive_results(queue, storage)),
        ("expire stale generations", generation_worker.expire_stale),
    ):
        if _stop:
            break
        try:
            step()
        except Exception:
            logger.exception("Could not %s", name)
            ok = False
    return ok


def run_once(
    queue: SqsDocumentQueue,
    generation_queue: SqsDocumentQueue | None = None,
    storage: S3Storage | None = None,
    embedder: Embedder | None = None,
) -> bool:
    """One pass of the loop. A broken step does not block the others. Returns False if any step failed."""
    ok = True
    if generation_queue is not None:
        ok = run_generation_steps(generation_queue, storage)
    if storage is not None and not _stop:
        try:
            chunking_worker.chunk_pending(storage)
        except Exception:
            logger.exception("Could not split texts into chunks")
            ok = False
    if embedder is not None and not _stop:
        try:
            embedding_worker.embed_pending(embedder)
        except Exception:
            logger.exception("Could not embed chunks")
            ok = False
    backlog = False
    try:
        backlog = dispatch_pending(queue) == SEND_BATCH
    except Exception:
        logger.exception("Could not send processing jobs")
        ok = False
    try:
        # long polling waits for results; with more jobs to send, don't wait
        receive_results(queue, 0 if backlog else config.DOCUMENT_POLL_SECONDS)
    except Exception:
        logger.exception("Could not receive processing results")
        ok = False
    try:
        expire_stale()
    except Exception:
        logger.exception("Could not expire stale materials")
        ok = False
    return ok


def main() -> None:
    configure_logging()
    if not config.DOCUMENT_PROCESSING_ENABLED:
        raise SystemExit("Set DOCUMENT_JOBS_QUEUE_URL and DOCUMENT_RESULTS_QUEUE_URL to run the document worker")
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    queue = get_document_queue()
    generation_queue = get_generation_queue() if config.LLM_GENERATION_ENABLED else None
    storage = get_storage()
    embedder = get_embedder() if config.OPENAI_API_KEY else None
    logger.info(
        "Document worker started, generation is %s, embeddings are %s",
        "on" if generation_queue else "off",
        "on" if embedder else "off",
    )
    while not _stop:
        if not run_once(queue, generation_queue, storage, embedder) and not _stop:
            time.sleep(ERROR_PAUSE_SECONDS)
    logger.info("Document worker stopped")


if __name__ == "__main__":
    main()
