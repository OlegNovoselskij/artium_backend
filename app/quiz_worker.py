"""Runs the quiz agents: takes a run from the queue, drives its graph and writes down where it got to.

    python -m app.quiz_worker

One pass: put the runs of dead workers back in the queue, take the oldest run that waits for the worker, run the
graph until it ends or asks the teacher, save the result. The graph is the only slow part (minutes of calls to the
model): no transaction and no connection of the application is held meanwhile, the state of the graph itself is in
the checkpointer (app/quiz/checkpoint.py).

Every step is safe to repeat: after a crash the next pass finds the run in "running", puts it back and goes on from
the last saved step of the graph.
"""

import logging
import signal
import threading
import time
from datetime import UTC, datetime, timedelta

from sqlalchemy.sql import func

from app import config
from app.database import SessionLocal
from app.exceptions import ModuleHasNoQuiz
from app.logging_config import configure_logging
from app.models.quiz_run import QuizRun
from app.quiz import health
from app.quiz.checkpoint import open_checkpointer
from app.quiz.chunks import database_chunks
from app.quiz.graph import QuizError, QuizProgress, build_quiz_graph, continue_quiz, run_quiz
from app.quiz.usage import UsageCounter
from app.rag.answer import AnswerError
from app.rag.model import create_chat_model
from app.repository import quiz_run_repository
from app.services import quiz_run_service
from app.tracing import configure_tracing

logger = logging.getLogger("quiz_worker")

POLL_SECONDS = 5
_stop = False


def _request_stop(signum, frame) -> None:
    global _stop
    _stop = True  # finish the run in hand, then exit


def recover_stale() -> int:
    with SessionLocal() as db:
        count = quiz_run_repository.requeue_stale(
            db, datetime.now(UTC) - timedelta(minutes=config.QUIZ_RUN_TIMEOUT_MINUTES)
        )
        db.commit()
    if count:
        logger.error("%s quiz run(s) were left running by a worker that died: put back in the queue", count)
    return count


def _paused_round(graph, run_config: dict) -> int | None:
    """The round the graph is waiting for the teacher in, or None if it is not waiting."""
    for task in graph.get_state(run_config).tasks:
        for interrupt in task.interrupts:
            return interrupt.value["round"]
    return None


def drive(graph, thread_id: str, decision: dict | None, config_for_calls: dict) -> QuizProgress:
    """Whatever state the run is in, does the one right thing. A decision is given to the graph only when it is the
    answer to the question the graph asks now: a decision left from an earlier round must not be taken for it."""
    run_config = {"configurable": {"thread_id": thread_id}}
    state = graph.get_state(run_config)
    if not state.values:
        return run_quiz(graph, thread_id, config=config_for_calls)
    asked = _paused_round(graph, run_config)
    if asked is not None and decision is not None and decision.get("round") == asked:
        return run_quiz(graph, thread_id, decision, config=config_for_calls)
    return continue_quiz(graph, thread_id, config=config_for_calls)


def _claim() -> tuple[int, str, int, dict | None] | None:
    with SessionLocal() as db:
        run = quiz_run_repository.claim_next(db)
        if run is None:
            return None
        run.status = "running"
        run.status_updated_at = func.now()
        claimed = (run.id, run.thread_id, run.material_id, run.decision)
        db.commit()
    return claimed


def _finish(db, run: QuizRun, progress: QuizProgress) -> bool:
    """Writes the end of the graph into the run. True: the saved state of the graph is no longer needed."""
    run.status_updated_at = func.now()
    run.error = None
    if progress.status == "awaiting_review":
        run.status, run.draft, run.decision = "awaiting_review", progress.review, None
        run.rounds = progress.review["round"]
        return False
    if progress.status == "published":
        try:
            run.approved_question_ids = quiz_run_service.publish(db, run, progress.final)
        except ModuleHasNoQuiz:
            # nothing was written yet. The graph is at its end and keeps the approved questions: after the teacher
            # creates the quiz a retry gets them back without a single call to the model.
            run.status, run.error = "failed", "the module has no quiz: create it and try again"
            return False
        run.status = "approved"
        return True
    run.status = "rejected" if progress.status == "rejected" else "failed"
    run.error = progress.reason or None
    return True


def _save(
    run_id: int, usage: UsageCounter, progress: QuizProgress | None, failure: str | None
) -> tuple[str, bool] | None:
    """Writes the outcome of the pass. Returns the new status and whether to forget the saved state of the graph, or
    None if the run is not this worker's anymore."""
    with SessionLocal() as db:
        run = quiz_run_repository.lock(db, run_id)
        if run is None or run.status != "running":
            # it was put back in the queue while this worker was still busy: the newer attempt owns it now
            logger.warning("Quiz run %s changed while it was running: the result is dropped", run_id)
            return None
        try:
            run.input_tokens += usage.input_tokens
            run.output_tokens += usage.output_tokens
            run.model = config.ANSWER_MODEL
            if progress is None:
                run.status, run.error, run.status_updated_at = "failed", failure, func.now()
                forget = False  # the steps already paid for stay saved: a retry goes on from them
            else:
                forget = _finish(db, run, progress)
            db.commit()
        except Exception:
            logger.exception("Could not save the result of quiz run %s", run_id)
            db.rollback()
            run = quiz_run_repository.lock(db, run_id)
            run.input_tokens += usage.input_tokens
            run.output_tokens += usage.output_tokens
            run.status, run.error = "failed", "could not save the result, see the log"
            run.status_updated_at = func.now()
            db.commit()
            forget = False
        return run.status, forget


def process_next(saver, chat_model) -> bool:
    """One run, if there is one. Returns whether there was."""
    claimed = _claim()
    if claimed is None:
        return False
    run_id, thread_id, material_id, decision = claimed
    graph = build_quiz_graph(chat_model, database_chunks(material_id), saver)
    usage = UsageCounter()
    progress, failure = None, None
    started = time.monotonic()
    try:
        progress = drive(
            graph,
            thread_id,
            decision,
            {"callbacks": [usage], "metadata": {"run_id": run_id, "material_id": material_id}},
        )
    except (AnswerError, QuizError) as error:
        failure = f"{type(error).__name__}: {error}"[:500]  # a model error says only its kind, never the lecture
        logger.error("Quiz run %s stopped: %s", run_id, failure)
    except Exception:
        failure = "unexpected error, see the log"
        logger.exception("Quiz run %s failed", run_id)

    saved = _save(run_id, usage, progress, failure)
    if saved is not None:
        status, forget = saved
        if forget:
            saver.delete_thread(thread_id)
        health.pass_finished(run_id, status, usage.input_tokens, usage.output_tokens, time.monotonic() - started)
    return True


def run_once(saver, chat_model) -> bool:
    """One pass of the loop. A broken step does not stop the loop. Returns whether any run was handled."""
    try:
        recover_stale()
    except Exception:
        logger.exception("Could not put stale quiz runs back in the queue")
    try:
        return process_next(saver, chat_model)
    except Exception:
        logger.exception("Could not take a quiz run")
        return False


def main() -> None:
    configure_logging()
    configure_tracing()
    if not config.QUIZ_AGENTS_ENABLED:
        raise SystemExit("Set OPENAI_API_KEY and QUIZ_AGENTS_ENABLED=true to run the quiz worker")
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    # nobody waits for a background run: a longer timeout and repeats, so a passing network error does not fail it
    chat_model = create_chat_model(config.OPENAI_API_KEY, timeout=60, max_retries=2)
    stopped = threading.Event()
    health.start_heartbeat(stopped)
    with open_checkpointer(setup=True) as saver:
        logger.info("Quiz worker started")
        while not _stop:
            if not run_once(saver, chat_model) and not _stop:
                time.sleep(POLL_SECONDS)
    stopped.set()
    logger.info("Quiz worker stopped")


if __name__ == "__main__":
    main()
