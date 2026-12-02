"""The graph with the real checkpointer: its state is in Postgres, not in the memory of the process."""

import uuid

import pytest
from sqlalchemy import text

from app.database import SessionLocal
from app.quiz.checkpoint import libpq_url, open_checkpointer
from app.quiz.graph import QuizError, build_quiz_graph, continue_quiz, run_quiz
from app.rag.answer import AnswerError
from tests.integration.test_answer import FakeOpenAI
from tests.integration.test_quiz_graph import CHUNKS, OK, PLAN, Script, llm, written  # noqa: F401  (llm: fixture)

TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


def graph_of(model, saver):
    return build_quiz_graph(model, lambda: CHUNKS, saver)


def rows(thread_id: str) -> int:
    with SessionLocal() as db:
        return sum(
            db.execute(text(f"SELECT count(*) FROM {table} WHERE thread_id = :id"), {"id": thread_id}).scalar()
            for table in TABLES
        )


@pytest.fixture
def thread():
    thread_id = uuid.uuid4().hex
    with open_checkpointer(setup=True):
        pass
    yield thread_id
    with open_checkpointer() as saver:
        saver.delete_thread(thread_id)


def test_the_address_for_psycopg_3_is_made_from_the_one_of_sqlalchemy():
    url = "postgresql+psycopg2://user:p%40ss%2Fword@db.example.com:5433/app"

    assert libpq_url(url) == "postgresql://user:p%40ss%2Fword@db.example.com:5433/app"


def test_the_pause_survives_a_restart_of_the_process(llm, thread):  # noqa: F811
    Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    with open_checkpointer() as saver:
        first = run_quiz(graph_of(llm.model(), saver), thread)
    assert first.status == "awaiting_review" and rows(thread) > 0

    # the process is gone: the connections are closed and nothing is left in memory
    later = FakeOpenAI()
    after = Script(later, plan=PLAN)
    with open_checkpointer() as saver:
        done = run_quiz(graph_of(later.model(), saver), thread, {"approved": [0, 1, 2]})

    assert done.status == "published" and len(done.final) == 3
    assert after.called == []  # nothing was planned, written or checked again


def test_a_run_that_was_cut_short_goes_on_without_repeating_the_saved_steps(llm, thread):  # noqa: F811
    script = Script(llm, plan=PLAN, write=[written(1), written(1), written(2), written(3)], critic=OK)
    working = llm.on_request

    def flaky():
        working()
        llm.status = 500 if script.called[-1] == "write" else 200  # the model fails on the first write

    llm.on_request = flaky
    with open_checkpointer() as saver:
        with pytest.raises(AnswerError):
            run_quiz(graph_of(llm.model(), saver), thread)
    assert script.called == ["plan", "write"]

    llm.on_request, llm.status = working, 200
    with open_checkpointer() as saver:
        progress = continue_quiz(graph_of(llm.model(), saver), thread)

    assert progress.status == "awaiting_review"
    assert script.called == ["plan", "write", "write", "write", "write", "critic", "critic", "critic"]  # one plan


def test_a_started_run_cannot_be_started_again(llm, thread):  # noqa: F811
    script = Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    with open_checkpointer() as saver:
        quiz = graph_of(llm.model(), saver)
        run_quiz(quiz, thread)
        calls = len(script.called)

        with pytest.raises(QuizError):
            run_quiz(quiz, thread)

    assert len(script.called) == calls  # not a single paid call


def test_continuing_a_paused_run_asks_the_same_again_and_a_finished_one_gives_its_result(llm, thread):  # noqa: F811
    script = Script(llm, plan=PLAN, write=[written(1), written(2), written(3)], critic=OK)
    with open_checkpointer() as saver:
        quiz = graph_of(llm.model(), saver)
        first = run_quiz(quiz, thread)
        calls = len(script.called)

        again = continue_quiz(quiz, thread)
        assert (again.status, again.review) == ("awaiting_review", first.review)

        run_quiz(quiz, thread, {"approved": [0]})
        finished = continue_quiz(quiz, thread)

    assert finished.status == "published" and len(finished.final) == 1
    assert len(script.called) == calls


def test_there_is_nothing_to_continue_for_an_unknown_run(llm, thread):  # noqa: F811
    with open_checkpointer() as saver:
        with pytest.raises(QuizError):
            continue_quiz(graph_of(llm.model(), saver), thread)


def test_the_state_is_in_the_tables_and_forgetting_a_run_leaves_the_others(llm, thread):  # noqa: F811
    other = uuid.uuid4().hex
    Script(llm, plan={"topics": PLAN["topics"][:1]}, write=written(1), critic=OK)
    with open_checkpointer() as saver:
        quiz = graph_of(llm.model(), saver)
        run_quiz(quiz, thread)
        run_quiz(quiz, other)
        assert rows(thread) > 0 and rows(other) > 0

        saver.delete_thread(thread)

        assert rows(thread) == 0 and rows(other) > 0
        assert run_quiz(quiz, other, {"approved": [0]}).status == "published"
        saver.delete_thread(other)
