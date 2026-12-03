from datetime import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.quiz_run import OPEN_STATUSES, WORKER_STATUSES, QuizRun


def add(db: Session, run: QuizRun) -> None:
    db.add(run)
    db.flush()


def get(db: Session, run_id: int) -> QuizRun | None:
    return db.get(QuizRun, run_id)


def lock(db: Session, run_id: int) -> QuizRun | None:
    return (
        db.query(QuizRun)
        .filter(QuizRun.id == run_id)
        .with_for_update()
        .populate_existing()  # the row may be in the session already, with an older status
        .first()
    )


def list_for_material(db: Session, material_id: int) -> list[QuizRun]:
    return db.query(QuizRun).filter(QuizRun.material_id == material_id).order_by(QuizRun.id.desc()).all()


def claim_next(db: Session) -> QuizRun | None:
    """The oldest run the worker has to do something with, locked until commit. Other workers skip it."""
    return (
        db.query(QuizRun)
        .filter(QuizRun.status.in_(WORKER_STATUSES))
        .order_by(QuizRun.id)
        .with_for_update(skip_locked=True)
        .first()
    )


def requeue_stale(db: Session, running_before: datetime) -> int:
    """A run that was "running" and has not been touched since is the run of a worker that died: it goes back to the
    queue, and the next worker goes on from the saved state of the graph."""
    return (
        db.query(QuizRun)
        .filter(QuizRun.status == "running", QuizRun.status_updated_at < running_before)
        .update({"status": "queued", "status_updated_at": func.now()}, synchronize_session=False)
    )


def tokens_used_since(db: Session, since: datetime) -> int:
    """Tokens of the runs touched since then. A run counts as a whole: only the total of a run is kept."""
    total = (
        db.query(func.coalesce(func.sum(QuizRun.input_tokens + QuizRun.output_tokens), 0))
        .filter(QuizRun.status_updated_at >= since)
        .scalar()
    )
    return int(total)


def queue_stats(db: Session) -> dict[str, int]:
    """How many runs are in each open status, and how long the oldest run that waits for the worker has waited
    (queued, resuming and running; a run that waits for a teacher is not late). Time comes from the database."""
    rows = (
        db.query(
            QuizRun.status,
            func.count(),
            func.extract("epoch", func.now() - func.min(QuizRun.status_updated_at)),
        )
        .filter(QuizRun.status.in_(OPEN_STATUSES))
        .group_by(QuizRun.status)
        .all()
    )
    stats = {f"runs_{status}": 0 for status in OPEN_STATUSES}
    oldest = 0
    for status, count, age in rows:
        stats[f"runs_{status}"] = count
        if status != "awaiting_review":
            oldest = max(oldest, int(age))
    return {**stats, "oldest_waiting_seconds": oldest}
