from sqlalchemy.orm import Session

from app.models.quiz_run import WORKER_STATUSES, QuizRun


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
