import json
from datetime import UTC, datetime, timedelta

import pytest

from app import config, document_worker, security
from app.document_queue import ReceivedMessage
from app.models.catalog import LessonMaterial
from tests.helpers import API, auth, build_course


class FakeQueue:
    def __init__(self) -> None:
        self.jobs: list[dict] = []
        self.results: list[ReceivedMessage] = []
        self.deleted: list[str] = []
        self.send_error: Exception | None = None

    def send_job(self, body: str) -> None:
        if self.send_error:
            raise self.send_error
        self.jobs.append(json.loads(body))

    def receive_results(self, wait_seconds: int) -> list[ReceivedMessage]:
        results, self.results = self.results, []
        return results

    def delete_result(self, receipt_handle: str) -> None:
        self.deleted.append(receipt_handle)

    def add_result(self, material: LessonMaterial, status: str = "done", **fields) -> str:
        body = {
            "type": "material.processed",
            "version": 1,
            "material_id": material.id,
            "key": material.file_key,
            "status": status,
            "text_key": f"ocr-results/{material.file_key}.extracted.txt" if status == "done" else None,
            "reason": None,
            **fields,
        }
        receipt = f"receipt-{len(self.results)}-{status}"
        self.results.append(ReceivedMessage(json.dumps(body), receipt))
        return receipt


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(config, "DOCUMENT_PROCESSING_ENABLED", True)


@pytest.fixture
def queue() -> FakeQueue:
    return FakeQueue()


@pytest.fixture
def upload(client, db, storage, teacher, category):
    """Uploads a material through the API and returns (response body, database row)."""
    lesson_id = build_course(client, teacher, category.id)["lesson_ids"][0]

    def do_upload():
        ticket = client.post(
            f"{API}/lessons/{lesson_id}/materials/upload-url",
            headers=auth(teacher),
            json={"filename": "notes.pdf", "content_type": "application/pdf", "size": 1000},
        ).json()["upload_ticket"]
        storage.put(security.decode_upload_ticket(ticket)["key"], 1000, "application/pdf")
        response = client.post(
            f"{API}/lessons/{lesson_id}/materials/confirm",
            headers=auth(teacher),
            json={"upload_ticket": ticket, "title": "Notes"},
        )
        assert response.status_code == 201, response.text
        return response.json(), db.get(LessonMaterial, response.json()["id"])

    return do_upload


def reload(db, material) -> LessonMaterial:
    db.expire_all()
    return db.get(LessonMaterial, material.id)


def test_without_queues_a_material_is_not_marked_for_processing(upload):
    body, material = upload()
    assert body["processing_status"] is None and material.processing_status is None


def test_a_new_material_is_sent_once_and_marked_queued(enabled, db, queue, upload):
    body, material = upload()
    assert body["processing_status"] == "pending"

    assert document_worker.dispatch_pending(queue) == 1
    assert queue.jobs == [
        {
            "type": "material.process",
            "version": 1,
            "material_id": material.id,
            "bucket": config.S3_BUCKET,
            "key": material.file_key,
        }
    ]
    assert reload(db, material).processing_status == "queued"
    assert document_worker.dispatch_pending(queue) == 0


def test_a_failed_send_leaves_the_material_pending(enabled, db, queue, upload):
    _, material = upload()
    queue.send_error = ConnectionError("SQS is unavailable")
    assert document_worker.run_once(queue) is False
    assert reload(db, material).processing_status == "pending"

    queue.send_error = None
    assert document_worker.run_once(queue) is True
    assert reload(db, material).processing_status == "queued"


def test_a_result_is_saved_and_a_duplicate_changes_nothing(enabled, db, queue, upload):
    _, material = upload()
    document_worker.dispatch_pending(queue)
    first = queue.add_result(material)
    second = queue.add_result(material)

    assert document_worker.receive_results(queue, 0) == 2
    row = reload(db, material)
    assert row.processing_status == "done" and row.text_key.startswith("ocr-results/courses/")
    assert queue.deleted == [first, second]


def test_a_failure_keeps_the_reason_but_the_api_shows_only_the_status(enabled, client, db, queue, teacher, upload):
    _, material = upload()
    queue.add_result(material, "failed", reason="PdfReadError: broken file")
    document_worker.receive_results(queue, 0)
    assert reload(db, material).processing_error == "PdfReadError: broken file"

    lesson = client.get(f"{API}/lessons/{material.lesson_id}", headers=auth(teacher)).json()
    assert lesson["materials"][0]["processing_status"] == "failed"
    assert "processing_error" not in lesson["materials"][0] and "text_key" not in lesson["materials"][0]


@pytest.mark.parametrize("change", [{"material_id": 999_999}, {"key": "courses/1/lessons/1/material/other.pdf"}])
def test_a_result_for_a_missing_material_is_dropped(enabled, db, queue, upload, change):
    _, material = upload()
    receipt = queue.add_result(material, **change)
    document_worker.receive_results(queue, 0)
    assert queue.deleted == [receipt]
    assert reload(db, material).processing_status == "pending"


@pytest.mark.parametrize("change", [{"version": 2}, {"status": "unknown"}, {"text_key": None}])
def test_an_invalid_result_stays_in_the_queue_and_does_not_block_others(enabled, db, queue, upload, change):
    _, material = upload()
    queue.add_result(material, **change)
    queue.results.append(ReceivedMessage("not json", "receipt-garbage"))
    good = queue.add_result(material, "needs_ocr")

    document_worker.receive_results(queue, 0)
    assert queue.deleted == [good]  # SQS will redeliver the others and then move them to the dead-letter queue
    assert reload(db, material).processing_status == "needs_ocr"


def test_a_database_error_does_not_delete_the_result(enabled, queue, upload, monkeypatch):
    _, material = upload()
    queue.add_result(material)

    def broken(db, material_id):
        raise ConnectionError("database is unavailable")

    monkeypatch.setattr(document_worker.media_repository, "lock_material", broken)
    document_worker.receive_results(queue, 0)
    assert queue.deleted == []


def test_old_queued_materials_time_out_and_a_late_result_wins(enabled, db, queue, upload):
    _, fresh = upload()
    _, old = upload()
    document_worker.dispatch_pending(queue)
    row = reload(db, old)
    row.processing_updated_at = datetime.now(UTC) - timedelta(minutes=config.DOCUMENT_TIMEOUT_MINUTES + 1)
    db.commit()

    assert document_worker.expire_stale() == 1
    assert reload(db, old).processing_status == "failed" and "timeout" in reload(db, old).processing_error
    assert reload(db, fresh).processing_status == "queued"

    queue.add_result(old)
    document_worker.receive_results(queue, 0)
    row = reload(db, old)
    assert row.processing_status == "done" and row.processing_error is None


def test_a_locked_material_is_skipped_by_a_second_worker(enabled, db, queue, upload):
    upload()
    first = document_worker.media_repository.claim_pending_material(db)  # holds the row lock
    assert first is not None
    assert document_worker.dispatch_one(queue) is False and queue.jobs == []
    db.rollback()
    assert document_worker.dispatch_one(queue) is True


def test_the_worker_refuses_to_start_without_queues():
    with pytest.raises(SystemExit):
        document_worker.main()
