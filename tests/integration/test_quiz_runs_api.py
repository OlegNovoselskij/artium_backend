"""The API of the quiz runs: the teacher starts a run, reads the draft and answers. The worker does the rest."""

import pytest

from app import config
from app.models.quiz import Question
from app.models.quiz_run import QuizRun
from tests.helpers import API, add_quiz, auth, create_user
from tests.integration import test_quiz_graph, test_quiz_worker
from tests.integration.test_quiz_graph import OK, PLAN, Script
from tests.integration.test_quiz_worker import WRITES, work

# the fixtures of the worker tests, under their own names here
course = test_quiz_worker.course
material = test_quiz_worker.material
saver = test_quiz_worker.saver
llm = test_quiz_graph.llm


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(config, "QUIZ_AGENTS_ENABLED", True)


@pytest.fixture
def quiz(client, teacher, course):
    return add_quiz(client, teacher, course["module_id"])


def start(client, user, material_id):
    return client.post(f"{API}/materials/{material_id}/quiz-runs", headers=auth(user))


def decide(client, user, run_id, body):
    return client.post(f"{API}/quiz-runs/{run_id}/decision", headers=auth(user), json=body)


def get(client, user, run_id):
    return client.get(f"{API}/quiz-runs/{run_id}", headers=auth(user))


def to_review(client, teacher, material, saver, llm) -> int:
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run_id = start(client, teacher, material.id).json()["id"]
    assert work(saver, llm) is True
    return run_id


def test_a_run_goes_from_the_teacher_through_the_worker_to_the_quiz(client, db, teacher, quiz, material, saver, llm):
    before = db.query(Question).count()
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)

    started = start(client, teacher, material.id)
    assert started.status_code == 202
    assert started.json()["status"] == "queued" and started.json()["draft"] is None
    run_id = started.json()["id"]

    assert work(saver, llm) is True
    draft = get(client, teacher, run_id).json()
    assert draft["status"] == "awaiting_review" and draft["draft"]["round"] == 1
    assert [q["index"] for q in draft["draft"]["questions"]] == [0, 1, 2]
    assert draft["draft"]["questions"][0]["quote"] and draft["input_tokens"] == 70

    answered = decide(client, teacher, run_id, {"round": 1, "approved": [0, 2]})
    assert answered.status_code == 202 and answered.json()["status"] == "resuming"
    assert answered.json()["draft"] is None  # a decision was made: the old draft is not shown any more
    assert work(saver, llm) is True

    done = get(client, teacher, run_id).json()
    assert done["status"] == "approved" and len(done["approved_question_ids"]) == 2 and done["draft"] is None
    db.expire_all()
    assert db.query(Question).count() == before + 2
    assert [r["id"] for r in client.get(f"{API}/materials/{material.id}/quiz-runs", headers=auth(teacher)).json()] == [
        run_id
    ]


def test_a_start_needs_everything_in_place(client, db, teacher, course, material, quiz, monkeypatch):
    monkeypatch.setattr(config, "QUIZ_AGENTS_ENABLED", False)
    assert start(client, teacher, material.id).status_code == 503
    monkeypatch.setattr(config, "QUIZ_AGENTS_ENABLED", True)

    assert start(client, teacher, 999_999).status_code == 404
    assert start(client, teacher, material.id).status_code == 202
    assert start(client, teacher, material.id).status_code == 409  # one open run per material


def test_a_material_without_chunks_or_a_module_without_a_quiz_is_refused_before_any_work(
    client, db, teacher, course, material
):
    assert start(client, teacher, material.id).status_code == 409  # no quiz yet
    assert db.query(QuizRun).count() == 0

    add_quiz(client, teacher, course["module_id"])
    from app.models.chunk import MaterialChunk

    db.query(MaterialChunk).delete()
    db.commit()
    assert start(client, teacher, material.id).status_code == 409
    assert db.query(QuizRun).count() == 0


def test_only_the_teacher_of_the_course_and_an_admin_may_work_with_runs(
    client, db, teacher, student, admin, quiz, material, saver, llm
):
    run_id = to_review(client, teacher, material, saver, llm)
    stranger = create_user(db, "teacher", email="other@example.com")

    for user in (student, stranger):
        assert start(client, user, material.id).status_code == 403
        assert get(client, user, run_id).status_code == 403
        assert decide(client, user, run_id, {"round": 1, "approved": [0]}).status_code == 403
        assert client.get(f"{API}/materials/{material.id}/quiz-runs", headers=auth(user)).status_code == 403
        assert client.post(f"{API}/quiz-runs/{run_id}/retry", headers=auth(user)).status_code == 403
    assert get(client, admin, run_id).status_code == 200
    assert get(client, teacher, 999_999).status_code == 404
    assert client.post(f"{API}/materials/{material.id}/quiz-runs").status_code == 401


def test_a_wrong_decision_changes_nothing(client, db, teacher, quiz, material, saver, llm):
    run_id = to_review(client, teacher, material, saver, llm)

    assert decide(client, teacher, run_id, {"round": 2, "approved": [0]}).status_code == 409  # not this draft
    assert decide(client, teacher, run_id, {"round": 1, "approved": [5]}).status_code == 422  # not shown
    assert decide(client, teacher, run_id, {"round": 1, "comments": {"9": "x"}}).status_code == 422
    assert decide(client, teacher, run_id, {"round": 1, "approved": [0], "comments": {"0": "x"}}).status_code == 422
    assert decide(client, teacher, run_id, {"round": 1, "approved": [0, 0]}).status_code == 422
    assert decide(client, teacher, run_id, {"approved": [0]}).status_code == 422  # no round

    saved = get(client, teacher, run_id).json()
    assert saved["status"] == "awaiting_review" and saved["reviewed_at"] is None


def test_a_second_decision_is_refused(client, teacher, quiz, material, saver, llm):
    run_id = to_review(client, teacher, material, saver, llm)

    assert decide(client, teacher, run_id, {"round": 1, "approved": [0]}).status_code == 202
    assert decide(client, teacher, run_id, {"round": 1, "approved": [1]}).status_code == 409  # a double click


def test_a_run_that_is_not_waiting_takes_no_decision(client, teacher, quiz, material):
    run_id = start(client, teacher, material.id).json()["id"]  # queued: the worker has not started it

    assert decide(client, teacher, run_id, {"round": 1, "approved": [0]}).status_code == 409


def test_a_remark_brings_a_second_draft(client, teacher, quiz, material, saver, llm):
    Script(llm, plan=PLAN, write=[*WRITES, test_quiz_graph.written(2, "Harder?")], critic=OK)
    run_id = start(client, teacher, material.id).json()["id"]
    work(saver, llm)

    decide(client, teacher, run_id, {"round": 1, "approved": [0, 2], "comments": {"1": "too easy"}})
    work(saver, llm)

    again = get(client, teacher, run_id).json()
    assert again["status"] == "awaiting_review" and again["draft"]["round"] == 2
    assert [q["text"] for q in again["draft"]["questions"]] == ["Harder?"]
    assert decide(client, teacher, run_id, {"round": 1, "approved": [1]}).status_code == 409  # the old round


def test_a_failed_run_can_be_retried_only_once_and_only_when_failed(client, db, teacher, quiz, material, saver, llm):
    run_id = to_review(client, teacher, material, saver, llm)
    assert client.post(f"{API}/quiz-runs/{run_id}/retry", headers=auth(teacher)).status_code == 409

    run = db.get(QuizRun, run_id)
    run.status, run.error = "failed", "the model did not answer"
    db.commit()

    retried = client.post(f"{API}/quiz-runs/{run_id}/retry", headers=auth(teacher))
    assert retried.status_code == 202
    assert retried.json()["status"] == "queued" and retried.json()["error"] is None
    assert client.post(f"{API}/quiz-runs/{run_id}/retry", headers=auth(teacher)).status_code == 409


def test_a_failed_run_waits_while_another_run_of_the_material_is_open(client, db, teacher, quiz, material):
    failed = QuizRun(material_id=material.id, thread_id="f" * 32, status="failed", error="x")
    db.add(failed)
    db.commit()
    assert start(client, teacher, material.id).status_code == 202  # a failed run does not block a new one

    assert client.post(f"{API}/quiz-runs/{failed.id}/retry", headers=auth(teacher)).status_code == 409
    assert db.get(QuizRun, failed.id).status == "failed"
