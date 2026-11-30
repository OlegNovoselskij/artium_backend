"""Connects study material drafts with the LLM Lambda. Runs inside the loop of app/document_worker.py.

The same three steps as for text extraction: send "pending", save results, time out "queued".
The result message only says where the result is: the draft itself is read from S3 and checked.
"""

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy.sql import func

from app import config
from app.database import SessionLocal
from app.document_queue import SqsDocumentQueue
from app.models.generation import MaterialGeneration
from app.repository import generation_repository
from app.schemas.generation import StudyPackDraft
from app.schemas.generation_messages import GenerationJob, GenerationOutcome, GenerationResult
from app.storage import S3Storage

logger = logging.getLogger("document_worker")

SEND_BATCH = 10
# short long polling: an empty answer is reliable, and document results don't have to wait
POLL_SECONDS = 1


def dispatch_one(queue: SqsDocumentQueue) -> bool:
    with SessionLocal() as db:
        generation = generation_repository.claim_pending(db)
        if generation is None:
            return False
        job = GenerationJob(
            request_id=generation.request_id,
            material_id=generation.material_id,
            bucket=config.S3_BUCKET,
            text_key=generation.text_key,
        )
        queue.send_job(job.model_dump_json())  # an error rolls the transaction back
        generation.status = "queued"
        generation.status_updated_at = func.now()
        db.commit()
        logger.info("Generation for material %s sent", job.material_id)
        return True


def dispatch_pending(queue: SqsDocumentQueue) -> int:
    sent = 0
    while sent < SEND_BATCH and dispatch_one(queue):
        sent += 1
    return sent


def _expected_by(generation: MaterialGeneration | None, result: GenerationResult) -> bool:
    return (
        generation is not None
        and generation.material_id == result.material_id
        and generation.text_key == result.text_key
        # "failed": a real result may arrive after the timeout
        and generation.status in ("pending", "queued", "failed")
    )


def _check_result_key(result: GenerationResult) -> None:
    """A message must not make the backend read an arbitrary object of the private bucket."""
    prefix = f"llm-results/{result.text_key.removeprefix('ocr-results/')}/"
    key = result.result_key
    if not (key.startswith(prefix) and key.endswith(f"-{result.request_id}.json") and "/" not in key[len(prefix) :]):
        raise ValueError("unexpected result key")


def _load(result: GenerationResult, storage: S3Storage) -> tuple[GenerationOutcome, StudyPackDraft | None]:
    _check_result_key(result)
    outcome = GenerationOutcome.model_validate_json(storage.read_object(result.result_key, config.LLM_RESULT_MAX_BYTES))
    if outcome.status != result.status or outcome.text_key != result.text_key:
        raise ValueError("the result object does not match the message")
    if outcome.status != "done":
        return outcome, None
    if outcome.usage is None:
        raise ValueError("a done result must have usage")
    return outcome, StudyPackDraft.model_validate(outcome.pack)


def apply_result(result: GenerationResult, storage: S3Storage) -> None:
    """Safe to repeat. An unknown or an already handled request is ignored."""
    with SessionLocal() as db:
        if not _expected_by(generation_repository.get_by_request_id(db, result.request_id), result):
            logger.warning("Generation result for material %s ignored: nothing waits for it", result.material_id)
            return
    outcome, draft = _load(result, storage)  # S3 is read while no row is locked
    with SessionLocal() as db:
        found = generation_repository.get_by_request_id(db, result.request_id)
        generation = generation_repository.lock(db, found.id) if found else None
        if not _expected_by(generation, result):  # it changed while S3 was being read
            return
        if generation.status == "failed" and generation_repository.has_other_open(db, generation):
            logger.warning("Late result for material %s ignored: a newer request exists", result.material_id)
            return
        if draft is None:
            generation.status = "failed"
            generation.error = (outcome.reason or "unknown error")[:500]
        else:
            generation.status = "ready"
            generation.error = None
            generation.content = draft.model_dump(mode="json")
            generation.input_tokens = outcome.usage.input_tokens
            generation.output_tokens = outcome.usage.output_tokens
        generation.model = result.model
        generation.prompt_version = result.prompt_version
        generation.status_updated_at = func.now()
        db.commit()
        logger.info("Generation for material %s: %s", result.material_id, result.status)


def receive_results(queue: SqsDocumentQueue, storage: S3Storage, wait_seconds: int = POLL_SECONDS) -> int:
    messages = queue.receive_results(wait_seconds)
    for message in messages:
        try:
            apply_result(GenerationResult.model_validate_json(message.body), storage)
        except Exception:
            # not deleted: SQS delivers it again and after several attempts moves it to the dead-letter queue
            logger.exception("Could not apply a generation result")
            continue
        queue.delete_result(message.receipt_handle)  # only after the commit
    return len(messages)


def expire_stale() -> int:
    with SessionLocal() as db:
        expired = generation_repository.fail_stale(
            db, datetime.now(UTC) - timedelta(minutes=config.LLM_TIMEOUT_MINUTES)
        )
        db.commit()
    if expired:
        logger.error("%s generation(s) timed out", expired)
    return expired
