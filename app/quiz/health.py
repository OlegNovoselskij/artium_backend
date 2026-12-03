"""What the quiz worker says about itself: JSON lines in the log.

CloudWatch turns them into metrics with metric filters and alarms on the metrics (terraform/stand/quiz_alerts.tf), so
the names of the events and of their fields are an agreement with that file: do not rename them alone.

  quiz_worker_heartbeat   every QUIZ_HEARTBEAT_SECONDS from a thread of its own: the process is alive, how many runs
                          are in each status, how long the oldest run that waits for the worker has waited
  quiz_pass_finished      every time the worker has taken a run as far as it could: the new status and the tokens
"""

import logging
import threading

from app import config
from app.database import SessionLocal
from app.repository import quiz_run_repository

logger = logging.getLogger("quiz_worker")


def heartbeat() -> dict:
    """One heartbeat. It is sent even when the database does not answer: the worker is alive, and the metric of the
    queue is then simply missing."""
    fields: dict = {"event": "quiz_worker_heartbeat"}
    try:
        with SessionLocal() as db:
            fields.update(quiz_run_repository.queue_stats(db))
    except Exception:
        logger.exception("Could not count the quiz runs for the heartbeat")
    logger.info("quiz worker is alive", extra=fields)
    return fields


def start_heartbeat(stop: threading.Event) -> threading.Thread:
    """A thread of its own: a run takes minutes, and the worker must not look dead meanwhile."""

    def beat() -> None:
        while not stop.is_set():
            heartbeat()
            stop.wait(config.QUIZ_HEARTBEAT_SECONDS)

    thread = threading.Thread(target=beat, name="quiz-heartbeat", daemon=True)
    thread.start()
    return thread


def pass_finished(run_id: int, status: str, input_tokens: int, output_tokens: int, seconds: float) -> None:
    logger.info(
        "Quiz run %s: %s",
        run_id,
        status,
        extra={
            "event": "quiz_pass_finished",
            "run_id": run_id,
            "status": status,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "seconds": round(seconds, 1),
        },
    )
