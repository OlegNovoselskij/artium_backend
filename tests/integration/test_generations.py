"""Study material drafts: the API of the teacher and the worker, with a fake queue and fake storage."""

import copy
import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.exc import IntegrityError

from app import config, document_worker, generation_worker
from app.document_queue import ReceivedMessage
from app.models.catalog import LessonMaterial
from app.models.generation import MaterialGeneration
from app.models.quiz import Question
from tests.helpers import API, add_quiz, auth, build_course, create_user

PACK = {
    "summary": "Indexes make reads faster and writes slower.",
    "topics": ["Indexes"],
    "terms": [{"term": "Index", "definition": "A structure for fast search."}],
    "questions": [
        {
            "text": f"Question {number}",
            "question_type": "single_choice",
            "options": [
                {"text": "Right", "is_correct": True},
                {"text": "Wrong", "is_correct": False},
                {"text": "Also wrong", "is_correct": False},
            ],
            "explanation": f"Explanation {number}",
        }
        for number in range(3)
    ]
    + [{"text": "<img src=x onerror=alert(1)>", "question_type": "open_text", "options": [], "explanation": "Text."}],
}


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


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(config, "LLM_GENERATION_ENABLED", True)


@pytest.fixture
def queue() -> FakeQueue:
    return FakeQueue()


@pytest.fixture
def course(client, teacher, category):
    return build_course(client, teacher, category.id)


def add_material(db, lesson_id: int, name: str = "a", status: str | None = "done") -> LessonMaterial:
    key = f"courses/1/lessons/{lesson_id}/material/{name}.pdf"
    material = LessonMaterial(
        lesson_id=lesson_id,
        title="Notes",
        file_key=key,
        original_filename="notes.pdf",
        content_type="application/pdf",
        size_bytes=1000,
        processing_status=status,
        text_key=f"ocr-results/{key}.extracted.txt" if status == "done" else None,
    )
    db.add(material)
    db.commit()
    return material


@pytest.fixture
def material(db, course) -> LessonMaterial:
    return add_material(db, course["lesson_ids"][0])


@pytest.fixture
def start(client, teacher, enabled, material):
    def do_start(user=None, material_id=None):
        return client.post(f"{API}/materials/{material_id or material.id}/generations", headers=auth(user or teacher))

    return do_start


def row(db, generation_id: int) -> MaterialGeneration:
    db.expire_all()
    return db.get(MaterialGeneration, generation_id)


def lambda_answers(queue, storage, job: dict, status: str = "done", message=None, outcome=None) -> str:
    """Does what the Lambda does: saves the outcome to S3 and sends the result message."""
    path = job["text_key"].removeprefix("ocr-results/")
    result_key = f"llm-results/{path}/etag-p2-model-low-{job['request_id']}.json"
    body = {
        "status": status,
        "text_key": job["text_key"],
        **(
            {"pack": PACK, "usage": {"input_tokens": 100, "output_tokens": 200, "attempts": 1}}
            if status == "done"
            else {"reason": "unusable answer: refused"}
        ),
        **(outcome or {}),
    }
    storage.objects[result_key] = {"body": json.dumps(body).encode()}
    notice = {
        "type": "material.generated",
        "version": 2,
        "request_id": job["request_id"],
        "material_id": job["material_id"],
        "text_key": job["text_key"],
        "text_etag": "etag",
        "status": status,
        "result_key": result_key,
        "reason": body.get("reason"),
        "prompt_version": 2,
        "model": "model",
        **(message or {}),
    }
    receipt = f"receipt-{len(queue.results)}-{job['request_id']}"
    queue.results.append(ReceivedMessage(json.dumps(notice), receipt))
    return receipt


@pytest.fixture
def ready(db, storage, queue, start):
    """A draft that waits for the review of the teacher."""
    generation_id = start().json()["id"]
    generation_worker.dispatch_pending(queue)
    lambda_answers(queue, storage, queue.jobs[-1])
    generation_worker.receive_results(queue, storage)
    assert row(db, generation_id).status == "ready"
    return generation_id


# ---------- asking for a draft ----------


def test_a_request_is_saved_sent_once_and_matches_the_contract_of_the_lambda(db, queue, start, material):
    response = start()
    assert response.status_code == 202, response.text
    body = response.json()
    assert (body["status"], body["content"]) == ("pending", None)
    assert queue.jobs == []  # the API does not talk to SQS: the worker does

    assert generation_worker.dispatch_pending(queue) == 1
    assert generation_worker.dispatch_pending(queue) == 0
    generation = row(db, body["id"])
    assert generation.status == "queued"
    assert queue.jobs == [
        {
            "type": "material.generate",
            "version": 2,
            "request_id": generation.request_id,
            "material_id": material.id,
            "bucket": config.S3_BUCKET,
            "text_key": material.text_key,
        }
    ]


def test_only_the_teacher_of_the_course_and_an_admin_may_work_with_drafts(client, db, ready, material, student, admin):
    stranger = create_user(db, "teacher", email="other@example.com")
    for user in (stranger, student):
        for method, path in (
            ("post", f"/materials/{material.id}/generations"),
            ("get", f"/materials/{material.id}/generations"),
            ("get", f"/generations/{ready}"),
            ("post", f"/generations/{ready}/reject"),
        ):
            assert client.request(method, API + path, headers=auth(user)).status_code == 403, path
        approve = client.post(f"{API}/generations/{ready}/approve", headers=auth(user), json={"question_indexes": [0]})
        assert approve.status_code == 403
    assert client.get(f"{API}/generations/{ready}").status_code == 401
    assert client.get(f"{API}/generations/{ready}", headers=auth(admin)).status_code == 200
    assert row(db, ready).status == "ready"


def test_missing_things_are_404(client, teacher, enabled):
    assert client.post(f"{API}/materials/999/generations", headers=auth(teacher)).status_code == 404
    assert client.get(f"{API}/generations/999", headers=auth(teacher)).status_code == 404


def test_without_the_llm_queues_generation_is_unavailable(client, teacher, material):
    response = client.post(f"{API}/materials/{material.id}/generations", headers=auth(teacher))
    assert response.status_code == 503


@pytest.mark.parametrize("processing", [None, "pending", "queued", "needs_ocr", "failed"])
def test_a_material_without_text_is_refused(db, course, start, processing):
    other = add_material(db, course["lesson_ids"][0], "b", processing)
    assert start(material_id=other.id).status_code == 409
    assert db.query(MaterialGeneration).count() == 0


def test_a_second_open_generation_is_refused_by_the_database(db, start, material):
    assert start().status_code == 202
    assert start().status_code == 409
    db.add(MaterialGeneration(material_id=material.id, request_id="f" * 32, text_key="t", status="queued"))
    with pytest.raises(IntegrityError):  # not only a check in the code
        db.commit()
    db.rollback()


def test_the_number_of_requests_is_limited(start, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMITS_ENABLED", True)
    codes = [start().status_code for _ in range(21)]
    assert codes[0] == 202 and codes[-1] == 429


def test_a_failed_send_leaves_the_request_pending(db, storage, queue, start):
    generation_id = start().json()["id"]
    queue.send_error = ConnectionError("SQS is unavailable")
    assert document_worker.run_generation_steps(queue, storage) is False
    assert row(db, generation_id).status == "pending"
    queue.send_error = None
    assert document_worker.run_generation_steps(queue, storage) is True
    assert row(db, generation_id).status == "queued"


def test_a_locked_request_is_skipped_by_a_second_worker(db, queue, start):
    start()
    assert generation_worker.generation_repository.claim_pending(db) is not None
    assert generation_worker.dispatch_one(queue) is False and queue.jobs == []
    db.rollback()
    assert generation_worker.dispatch_one(queue) is True


# ---------- results ----------


@pytest.fixture
def sent(queue, start):
    generation_id = start().json()["id"]
    generation_worker.dispatch_pending(queue)
    return generation_id, queue.jobs[-1]


def test_a_result_is_saved_and_a_duplicate_changes_nothing(client, db, storage, queue, teacher, sent):
    generation_id, job = sent
    first = lambda_answers(queue, storage, job)
    second = lambda_answers(queue, storage, job)
    assert generation_worker.receive_results(queue, storage) == 2
    assert queue.deleted == [first, second]

    body = client.get(f"{API}/generations/{generation_id}", headers=auth(teacher)).json()
    assert body["status"] == "ready" and body["content"] == PACK  # text is stored as it is, never as HTML
    assert (body["input_tokens"], body["output_tokens"], body["model"], body["prompt_version"]) == (
        100,
        200,
        "model",
        2,
    )
    [summary] = client.get(f"{API}/materials/{body['material_id']}/generations", headers=auth(teacher)).json()
    assert summary["id"] == generation_id and "content" not in summary


def test_a_failure_is_saved_with_the_reason(db, storage, queue, sent, start):
    generation_id, job = sent
    lambda_answers(queue, storage, job, "failed")
    generation_worker.receive_results(queue, storage)
    generation = row(db, generation_id)
    assert (generation.status, generation.error, generation.content) == ("failed", "unusable answer: refused", None)
    assert start().status_code == 202  # a failed one does not block a new request


@pytest.mark.parametrize(
    "change",
    [{"request_id": "e" * 32}, {"material_id": 999_999}, {"text_key": "ocr-results/other.txt"}],
)
def test_a_result_nothing_waits_for_is_dropped_without_reading_s3(db, storage, queue, sent, change):
    generation_id, job = sent
    receipt = lambda_answers(queue, storage, job, message=change)
    storage.objects.clear()
    generation_worker.receive_results(queue, storage)
    assert queue.deleted == [receipt]
    assert row(db, generation_id).status == "queued"


def broken_pack(change) -> dict:
    pack = copy.deepcopy(PACK)
    change(pack)
    return {"pack": pack}


@pytest.mark.parametrize(
    ("message", "outcome"),
    [
        ({"version": 1}, None),
        ({"status": "unknown"}, None),
        ({"result_key": "courses/1/lessons/1/material/secret.pdf"}, None),
        ({"result_key": "llm-results/someone-else.json"}, None),
        (None, {"status": "failed"}),
        (None, {"text_key": "ocr-results/other.txt"}),
        (None, {"usage": None}),
        (None, {"pack": None}),
        (None, broken_pack(lambda p: p["questions"][0]["options"][1].update(is_correct=True))),
        (None, broken_pack(lambda p: p["questions"][0].update(options=[]))),
        (None, broken_pack(lambda p: p.update(summary="x" * 3001))),
        (None, broken_pack(lambda p: p.update(questions=[]))),
    ],
)
def test_an_invalid_result_is_not_applied_and_stays_in_the_queue(db, storage, queue, sent, message, outcome):
    generation_id, job = sent
    lambda_answers(queue, storage, job, message=message, outcome=outcome)
    generation_worker.receive_results(queue, storage)
    assert queue.deleted == []  # SQS will redeliver it and then move it to the dead-letter queue
    assert row(db, generation_id).status == "queued"


def test_a_missing_or_too_large_object_keeps_the_message(db, storage, queue, sent, monkeypatch):
    generation_id, job = sent
    lambda_answers(queue, storage, job)
    message = queue.results[0]
    saved, storage.objects = storage.objects, {}
    generation_worker.receive_results(queue, storage)
    storage.objects = saved
    monkeypatch.setattr(config, "LLM_RESULT_MAX_BYTES", 10)
    queue.results = [message]
    generation_worker.receive_results(queue, storage)
    assert queue.deleted == [] and row(db, generation_id).status == "queued"


def age(db, generation_id: int) -> None:
    generation = row(db, generation_id)
    generation.status_updated_at = datetime.now(UTC) - timedelta(minutes=config.LLM_TIMEOUT_MINUTES + 1)
    db.commit()


def test_an_old_request_times_out_and_a_late_result_wins(db, storage, queue, sent):
    generation_id, job = sent
    assert generation_worker.expire_stale() == 0
    age(db, generation_id)
    assert generation_worker.expire_stale() == 1
    assert row(db, generation_id).status == "failed" and "timeout" in row(db, generation_id).error

    lambda_answers(queue, storage, job)
    generation_worker.receive_results(queue, storage)
    generation = row(db, generation_id)
    assert (generation.status, generation.error) == ("ready", None)


def test_a_late_result_does_not_displace_a_newer_request(db, storage, queue, sent, start):
    old_id, old_job = sent
    age(db, old_id)
    generation_worker.expire_stale()
    new_id = start().json()["id"]
    receipt = lambda_answers(queue, storage, old_job)
    generation_worker.receive_results(queue, storage)
    assert queue.deleted == [receipt]
    assert (row(db, old_id).status, row(db, new_id).status) == ("failed", "pending")


def test_deleting_the_material_removes_its_drafts_and_drops_the_result(
    client, db, storage, queue, teacher, sent, material
):
    _, job = sent
    assert client.delete(f"{API}/materials/{material.id}", headers=auth(teacher)).status_code == 204
    db.expire_all()
    assert db.query(MaterialGeneration).count() == 0
    receipt = lambda_answers(queue, storage, job)
    generation_worker.receive_results(queue, storage)
    assert queue.deleted == [receipt]


# ---------- review ----------


def approve(client, user, generation_id: int, indexes: list[int]):
    return client.post(
        f"{API}/generations/{generation_id}/approve", headers=auth(user), json={"question_indexes": indexes}
    )


def quiz_questions(db) -> list[str]:
    db.expire_all()
    return [question.text for question in db.query(Question).order_by(Question.position, Question.id)]


def test_only_the_chosen_questions_reach_the_quiz_once(client, db, teacher, course, ready):
    quiz = add_quiz(client, teacher, course["module_id"])
    before = quiz_questions(db)

    response = approve(client, teacher, ready, [2, 0])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "approved" and body["reviewed_at"] and len(body["approved_question_ids"]) == 2
    assert quiz_questions(db) == before + ["Question 0", "Question 2"]

    manage = client.get(f"{API}/quizzes/{quiz['quiz_id']}/manage", headers=auth(teacher)).json()
    added = [q for q in manage["questions"] if q["id"] in body["approved_question_ids"]]
    assert [q["position"] for q in added] == [3, 4]
    assert added[0]["explanation"] == "Explanation 0" and added[0]["points"] == 1
    assert [o["is_correct"] for o in added[0]["options"]] == [True, False, False]

    assert approve(client, teacher, ready, [1]).status_code == 409  # a second click adds nothing
    assert client.post(f"{API}/generations/{ready}/reject", headers=auth(teacher)).status_code == 409
    assert len(quiz_questions(db)) == len(before) + 2


@pytest.mark.parametrize("indexes", [[], [4], [0, 0], [-1]])
def test_a_wrong_selection_changes_nothing(client, db, teacher, course, ready, indexes):
    add_quiz(client, teacher, course["module_id"])
    before = quiz_questions(db)
    assert approve(client, teacher, ready, indexes).status_code == 422
    assert quiz_questions(db) == before and row(db, ready).status == "ready"


def test_without_a_quiz_the_draft_waits(client, db, teacher, ready):
    response = approve(client, teacher, ready, [0])
    assert response.status_code == 409 and response.json()["detail"] == "Create a quiz for this module first"
    assert row(db, ready).status == "ready" and quiz_questions(db) == []


def test_an_error_in_the_middle_of_an_approval_adds_nothing(client, db, teacher, course, ready, monkeypatch):
    add_quiz(client, teacher, course["module_id"])
    before = quiz_questions(db)
    from app.services import generation_service

    real, calls = generation_service.build_question, []

    def failing(*args):
        calls.append(1)
        if len(calls) == 2:
            raise ConnectionError("database is unavailable")
        return real(*args)

    monkeypatch.setattr(generation_service, "build_question", failing)
    with pytest.raises(ConnectionError):
        generation_service.approve(db, ready, teacher, [0, 1])
    db.rollback()
    assert quiz_questions(db) == before and row(db, ready).status == "ready"


def test_a_rejected_draft_allows_a_new_request_with_a_new_id(client, db, queue, teacher, ready, start):
    assert start().status_code == 409  # the draft must be reviewed first
    response = client.post(f"{API}/generations/{ready}/reject", headers=auth(teacher))
    assert response.json()["status"] == "rejected" and quiz_questions(db) == []
    assert approve(client, teacher, ready, [0]).status_code == 409

    assert start().status_code == 202
    generation_worker.dispatch_pending(queue)
    assert queue.jobs[0]["request_id"] != queue.jobs[1]["request_id"]
