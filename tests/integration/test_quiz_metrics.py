"""What the quiz worker says about itself (heartbeat, finished passes) and the daily limit of tokens.

The event names and the fields are an agreement with terraform/stand/quiz_alerts.tf: CloudWatch builds its metrics
from these log lines."""

import json
import logging
import signal
import threading
from datetime import UTC, datetime, timedelta

import pytest

from app import config, quiz_worker
from app.logging_config import JsonFormatter
from app.models.quiz_run import QuizRun
from app.quiz import health
from app.repository import quiz_run_repository
from tests.helpers import API, add_quiz, auth
from tests.integration import test_quiz_graph, test_quiz_worker
from tests.integration.test_quiz_graph import OK, PLAN, Script
from tests.integration.test_quiz_worker import WRITES, work

course = test_quiz_worker.course
material = test_quiz_worker.material
saver = test_quiz_worker.saver
make_run = test_quiz_worker.make_run
llm = test_quiz_graph.llm


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(config, "QUIZ_AGENTS_ENABLED", True)


def events(caplog, name: str) -> list[logging.LogRecord]:
    return [record for record in caplog.records if getattr(record, "event", None) == name]


def aged(db, run: QuizRun, minutes: int, status: str | None = None) -> None:
    db.get(QuizRun, run.id).status_updated_at = datetime.now(UTC) - timedelta(minutes=minutes)
    if status:
        db.get(QuizRun, run.id).status = status
    db.commit()


def test_the_queue_is_counted_by_status_and_the_oldest_wait_is_in_seconds(db, material, make_run):
    waiting = make_run("queued")
    aged(db, waiting, 12)

    stats = quiz_run_repository.queue_stats(db)

    assert stats["runs_queued"] == 1 and stats["runs_running"] == 0
    assert stats["runs_resuming"] == 0 and stats["runs_awaiting_review"] == 0
    assert 11 * 60 < stats["oldest_waiting_seconds"] < 13 * 60


def test_a_run_that_waits_for_the_teacher_is_not_late(db, material, make_run):
    run = make_run("awaiting_review")
    aged(db, run, 3 * 24 * 60)

    stats = quiz_run_repository.queue_stats(db)

    assert stats["runs_awaiting_review"] == 1
    assert stats["oldest_waiting_seconds"] == 0


def test_an_empty_queue_says_zero_not_nothing(db):
    assert quiz_run_repository.queue_stats(db) == {
        "runs_queued": 0,
        "runs_running": 0,
        "runs_resuming": 0,
        "runs_awaiting_review": 0,
        "oldest_waiting_seconds": 0,
    }


def test_the_heartbeat_is_one_json_line_with_the_fields_of_the_alarms(db, caplog, material, make_run):
    run = make_run("resuming")
    aged(db, run, 5)
    caplog.set_level(logging.INFO, logger="quiz_worker")

    fields = health.heartbeat()

    line = json.loads(JsonFormatter().format(events(caplog, "quiz_worker_heartbeat")[0]))
    assert line["event"] == "quiz_worker_heartbeat"
    assert line["runs_resuming"] == 1 and line["runs_queued"] == 0
    assert isinstance(line["oldest_waiting_seconds"], int) and line["oldest_waiting_seconds"] >= 5 * 60
    assert fields["event"] == "quiz_worker_heartbeat"


def test_the_heartbeat_is_sent_even_when_the_database_does_not_answer(caplog, monkeypatch):
    def broken(db):
        raise RuntimeError("the database is down")

    monkeypatch.setattr(quiz_run_repository, "queue_stats", broken)
    caplog.set_level(logging.INFO, logger="quiz_worker")

    health.heartbeat()

    (record,) = events(caplog, "quiz_worker_heartbeat")
    line = json.loads(JsonFormatter().format(record))
    assert "oldest_waiting_seconds" not in line  # the metric of the queue is missing, the heartbeat is not


def test_the_heartbeat_thread_beats_at_once_and_stops_on_request(caplog, monkeypatch):
    monkeypatch.setattr(config, "QUIZ_HEARTBEAT_SECONDS", 3600)
    caplog.set_level(logging.INFO, logger="quiz_worker")
    stop = threading.Event()

    thread = health.start_heartbeat(stop)
    for _ in range(100):
        if events(caplog, "quiz_worker_heartbeat"):
            break
        thread.join(0.05)
    stop.set()
    thread.join(5)

    assert len(events(caplog, "quiz_worker_heartbeat")) == 1
    assert not thread.is_alive()


def test_the_worker_starts_the_heartbeat_and_stops_it_when_it_stops(monkeypatch):
    monkeypatch.setattr(config, "QUIZ_AGENTS_ENABLED", True)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(quiz_worker, "configure_logging", lambda: None)
    monkeypatch.setattr(quiz_worker, "configure_tracing", lambda: None)
    monkeypatch.setattr(quiz_worker, "_stop", False)
    beating: list[threading.Event] = []

    def start(stop: threading.Event) -> None:
        beating.append(stop)

    def one_pass(saver, chat_model) -> bool:
        assert beating and not beating[0].is_set()  # the heartbeat is on while the worker works
        monkeypatch.setattr(quiz_worker, "_stop", True)
        return True

    monkeypatch.setattr(health, "start_heartbeat", start)
    monkeypatch.setattr(quiz_worker, "run_once", one_pass)
    handlers = {name: signal.getsignal(name) for name in (signal.SIGTERM, signal.SIGINT)}
    try:
        quiz_worker.main()
    finally:
        for name, handler in handlers.items():
            signal.signal(name, handler)

    assert len(beating) == 1 and beating[0].is_set()  # and it is told to stop at the end


def test_every_pass_of_the_worker_reports_its_status_and_tokens(db, caplog, saver, llm, make_run):
    Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    run = make_run()
    caplog.set_level(logging.INFO, logger="quiz_worker")

    work(saver, llm)

    (record,) = events(caplog, "quiz_pass_finished")
    line = json.loads(JsonFormatter().format(record))
    assert (line["run_id"], line["status"]) == (run.id, "awaiting_review")
    assert (line["input_tokens"], line["output_tokens"], line["total_tokens"]) == (70, 35, 105)
    assert line["seconds"] >= 0


def test_a_failed_pass_reports_failed_with_the_tokens_that_were_spent(db, caplog, saver, llm, make_run):
    script = Script(llm, plan=PLAN, write=list(WRITES), critic=OK)
    working = llm.on_request
    llm.on_request = lambda: (working(), setattr(llm, "status", 500 if script.called[-1] == "write" else 200))
    make_run()
    caplog.set_level(logging.INFO, logger="quiz_worker")

    work(saver, llm)

    line = json.loads(JsonFormatter().format(events(caplog, "quiz_pass_finished")[0]))
    assert line["status"] == "failed" and line["total_tokens"] == 15  # the plan was paid for


# ---------- the daily limit ----------


@pytest.fixture
def quiz(client, teacher, course):
    return add_quiz(client, teacher, course["module_id"])


def start(client, user, material_id):
    return client.post(f"{API}/materials/{material_id}/quiz-runs", headers=auth(user))


def spend(db, material, tokens: int, minutes_ago: int = 5, status: str = "approved") -> QuizRun:
    run = QuizRun(
        material_id=material.id,
        thread_id=f"limit{tokens}{minutes_ago}{status}".ljust(32, "x")[:32],
        status=status,
        input_tokens=tokens,
        output_tokens=0,
    )
    db.add(run)
    db.flush()
    run.status_updated_at = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    db.commit()
    return run


def test_a_run_is_refused_when_the_last_day_used_up_the_limit(client, db, teacher, quiz, material, monkeypatch):
    monkeypatch.setattr(config, "QUIZ_DAILY_TOKEN_LIMIT", 1000)
    spend(db, material, 600)
    assert start(client, teacher, material.id).status_code == 202  # 600 used of 1000: still allowed

    run = db.query(QuizRun).filter(QuizRun.status == "queued").one()
    run.status = "approved"
    run.input_tokens = 400
    db.commit()

    refused = start(client, teacher, material.id)  # 600 + 400 = the limit
    assert refused.status_code == 429
    assert "daily limit" in refused.json()["detail"]
    assert db.query(QuizRun).filter(QuizRun.status == "queued").count() == 0


def test_tokens_older_than_a_day_are_not_counted(client, db, teacher, quiz, material, monkeypatch):
    monkeypatch.setattr(config, "QUIZ_DAILY_TOKEN_LIMIT", 1000)
    spend(db, material, 5000, minutes_ago=25 * 60)

    assert start(client, teacher, material.id).status_code == 202


def test_the_limit_can_be_switched_off(client, db, teacher, quiz, material, monkeypatch):
    monkeypatch.setattr(config, "QUIZ_DAILY_TOKEN_LIMIT", 0)
    spend(db, material, 10_000_000)

    assert start(client, teacher, material.id).status_code == 202


def test_a_retry_is_refused_by_the_limit_too(client, db, teacher, quiz, material, monkeypatch):
    monkeypatch.setattr(config, "QUIZ_DAILY_TOKEN_LIMIT", 1000)
    failed = spend(db, material, 1500, status="failed")

    refused = client.post(f"{API}/quiz-runs/{failed.id}/retry", headers=auth(teacher))

    assert refused.status_code == 429
    assert db.get(QuizRun, failed.id).status == "failed"
