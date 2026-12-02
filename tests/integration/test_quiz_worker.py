"""The worker of the quiz agents: runs in the database, with a scripted model and the real checkpointer."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app import config, quiz_worker
from app.database import SessionLocal
from app.models.catalog import LessonMaterial
from app.models.chunk import MaterialChunk
from app.models.quiz import Question
from app.models.quiz_run import QuizRun
from app.quiz.checkpoint import open_checkpointer
from app.repository import quiz_run_repository
from tests.helpers import add_quiz, build_course
from tests.integration import test_quiz_graph
from tests.integration.test_quiz_checkpoint import rows
from tests.integration.test_quiz_graph import CHUNKS, OK, PLAN, Script, written

llm = test_quiz_graph.llm  # the fixture of the graph tests, under its own name here

WRITES = [written(1), written(2), written(3)]


@pytest.fixture
def course(client, teacher, category):
    return build_course(client, teacher, category.id)


@pytest.fixture
def material(db, course) -> LessonMaterial:
    item = LessonMaterial(
        lesson_id=course["lesson_ids"][0],
        title="Notes",
        file_key="courses/1/lessons/1/material/notes.pdf",
        original_filename="notes.pdf",
        processing_status="done",
    )
    db.add(item)
    db.flush()
    for index, chunk in enumerate(CHUNKS):
        db.add(
            MaterialChunk(
                material_id=item.id,
                chunk_index=index,
                content=chunk.text,
                token_count=10,
                headings=[chunk.section],
                source_key="k",
            )
        )
    db.commit()
    return item


@pytest.fixture
def saver():
    with open_checkpointer(setup=True) as opened:
        yield opened


@pytest.fixture
def make_run(db, material, saver):
    created = []

    def make(status: str = "queued", decision: dict | None = None) -> QuizRun:
        run = QuizRun(material_id=material.id, thread_id=uuid.uuid4().hex, status=status, decision=decision)
        quiz_run_repository.add(db, run)
        db.commit()
        created.append(run.thread_id)
        return run

    yield make
    for thread_id in created:
        saver.delete_thread(thread_id)


def row(db, run: QuizRun) -> QuizRun:
    db.expire_all()
    return db.get(QuizRun, run.id)


def work(saver, llm) -> bool:
    return quiz_worker.process_next(saver, llm.model())


def answer(db, run: QuizRun, decision: dict, status: str = "resuming") -> None:
    row(db, run).decision = decision
    db.get(QuizRun, run.id).status = status
    db.commit()


def questions_of(db, course) -> list[str]:
    db.expire_all()
    return [q.text for q in db.query(Question).order_by(Question.id).all()]


def test_a_new_run_goes_as_far_as_the_teacher(db, saver, llm, make_run):
    script = Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()

    assert work(saver, llm) is True

    saved = row(db, run)
    assert saved.status == "awaiting_review" and saved.error is None
    assert saved.rounds == 1 and saved.decision is None
    assert [q["index"] for q in saved.draft["questions"]] == [0, 1, 2]
    assert saved.draft["round"] == 1
    assert (saved.input_tokens, saved.output_tokens) == (70, 35)  # 7 calls, 10 and 5 tokens each
    assert saved.model == config.ANSWER_MODEL
    assert len(script.called) == 7
    assert work(saver, llm) is False  # nothing is waiting for the worker: the teacher has to answer first


def test_the_answer_of_the_teacher_puts_the_questions_into_the_quiz(db, client, teacher, course, saver, llm, make_run):
    add_quiz(client, teacher, course["module_id"])
    before = questions_of(db, course)
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    work(saver, llm)

    answer(db, run, {"round": 1, "approved": [0, 2]})
    assert work(saver, llm) is True

    saved = row(db, run)
    assert saved.status == "approved" and len(saved.approved_question_ids) == 2
    assert questions_of(db, course)[len(before) :] == ["Question 1?", "Question 3?"]
    assert rows(run.thread_id) == 0  # the saved state of the graph is not needed anymore


def test_the_teacher_can_reject_the_run(db, client, teacher, course, saver, llm, make_run):
    add_quiz(client, teacher, course["module_id"])
    before = questions_of(db, course)
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    work(saver, llm)

    answer(db, run, {"round": 1, "reject": True})
    work(saver, llm)

    assert row(db, run).status == "rejected" and questions_of(db, course) == before
    assert rows(run.thread_id) == 0


def test_a_remark_asks_the_teacher_again_in_the_next_round(db, saver, llm, make_run):
    Script(llm, plan=PLAN, write=[*WRITES, written(2, "Harder?")], critic=OK)
    run = make_run()
    work(saver, llm)

    answer(db, run, {"round": 1, "approved": [0, 2], "comments": {"1": "too easy"}})
    work(saver, llm)

    saved = row(db, run)
    assert saved.status == "awaiting_review" and saved.rounds == 2 and saved.decision is None
    assert [(q["index"], q["text"]) for q in saved.draft["questions"]] == [(1, "Harder?")]
    assert saved.input_tokens == 90  # two more calls: the new version and its check


def test_a_decision_for_another_round_is_not_applied(db, saver, llm, make_run):
    script = Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    work(saver, llm)
    calls = len(script.called)

    answer(db, run, {"round": 7, "approved": [0]})  # a leftover: the graph is asking about round 1
    work(saver, llm)

    saved = row(db, run)
    assert saved.status == "awaiting_review" and saved.decision is None and saved.draft["round"] == 1
    assert len(script.called) == calls and saved.approved_question_ids is None


def test_a_failing_model_fails_the_run_and_a_retry_goes_on_from_the_saved_steps(db, saver, llm, make_run):
    script = Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    working = llm.on_request
    llm.on_request = lambda: (working(), setattr(llm, "status", 500 if script.called[-1] == "write" else 200))
    run = make_run()

    work(saver, llm)

    saved = row(db, run)
    assert saved.status == "failed" and saved.error.startswith("AnswerError")
    assert "SECRET" not in saved.error
    assert saved.input_tokens == 10  # the plan was paid for and is counted
    assert rows(run.thread_id) > 0  # and saved

    llm.on_request, llm.status = working, 200
    saved.status = "queued"  # the retry that the API will offer
    db.commit()
    work(saver, llm)

    assert row(db, run).status == "awaiting_review"
    assert script.called.count("plan") == 1  # not planned again


def test_the_run_of_a_dead_worker_is_put_back_and_goes_on(db, saver, llm, make_run):
    script = Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    working = llm.on_request

    def dies_on_the_first_write():
        working()
        if script.called[-1] == "write":
            raise KeyboardInterrupt  # not an Exception: nothing in the worker catches it, as with a killed process

    llm.on_request = dies_on_the_first_write
    run = make_run()
    with pytest.raises(KeyboardInterrupt):
        work(saver, llm)
    assert row(db, run).status == "running"
    llm.on_request = working

    assert quiz_worker.recover_stale() == 0 and work(saver, llm) is False  # it may still be alive: leave it
    row(db, run).status_updated_at = datetime.now(UTC) - timedelta(minutes=config.QUIZ_RUN_TIMEOUT_MINUTES + 1)
    db.commit()
    assert quiz_worker.recover_stale() == 1
    assert work(saver, llm) is True

    assert row(db, run).status == "awaiting_review"
    assert script.called.count("plan") == 1


def test_without_a_quiz_the_publication_fails_and_a_retry_publishes_without_the_model(
    db, client, teacher, course, saver, llm, make_run
):
    script = Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    work(saver, llm)
    answer(db, run, {"round": 1, "approved": [0, 1, 2]})
    calls = len(script.called)

    work(saver, llm)

    saved = row(db, run)
    assert saved.status == "failed" and "no quiz" in saved.error
    assert saved.approved_question_ids is None and rows(run.thread_id) > 0

    add_quiz(client, teacher, course["module_id"])
    before = len(questions_of(db, course))
    saved.status = "queued"
    db.commit()
    work(saver, llm)

    assert row(db, run).status == "approved" and len(row(db, run).approved_question_ids) == 3
    assert len(questions_of(db, course)) == before + 3
    assert len(script.called) == calls  # the questions were kept by the graph: no call


def test_an_error_while_saving_fails_the_run_and_still_counts_the_tokens(db, saver, llm, make_run, monkeypatch):
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    work(saver, llm)
    answer(db, run, {"round": 1, "approved": [0]})

    def broken(*args):
        raise RuntimeError("disk is full")

    monkeypatch.setattr(quiz_worker.quiz_run_service, "publish", broken)
    work(saver, llm)

    saved = row(db, run)
    assert saved.status == "failed" and saved.error == "could not save the result, see the log"
    assert saved.approved_question_ids is None and rows(run.thread_id) > 0


def test_the_result_of_a_run_that_was_put_back_meanwhile_is_dropped(db, saver, llm, make_run, monkeypatch):
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    real = quiz_worker.drive

    def slow(*args):
        with SessionLocal() as other:  # another worker decided this one was dead
            other.get(QuizRun, run.id).status = "queued"
            other.commit()
        return real(*args)

    monkeypatch.setattr(quiz_worker, "drive", slow)
    work(saver, llm)

    assert row(db, run).status == "queued" and row(db, run).draft is None


def test_the_worker_refuses_to_start_without_the_agents_switched_on(monkeypatch):
    monkeypatch.setattr(config, "QUIZ_AGENTS_ENABLED", False)

    with pytest.raises(SystemExit):
        quiz_worker.main()
