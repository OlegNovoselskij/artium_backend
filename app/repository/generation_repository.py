from datetime import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.models.generation import OPEN_STATUSES, MaterialGeneration
from app.models.quiz import Quiz


def get(db: Session, generation_id: int) -> MaterialGeneration | None:
    return db.get(MaterialGeneration, generation_id)


def get_by_request_id(db: Session, request_id: str) -> MaterialGeneration | None:
    return db.query(MaterialGeneration).filter(MaterialGeneration.request_id == request_id).first()


def lock(db: Session, generation_id: int) -> MaterialGeneration | None:
    return (
        db.query(MaterialGeneration)
        .filter(MaterialGeneration.id == generation_id)
        .with_for_update()
        .populate_existing()  # the row may be in the session already, with an older status
        .first()
    )


def list_for_material(db: Session, material_id: int) -> list[MaterialGeneration]:
    return (
        db.query(MaterialGeneration)
        .filter(MaterialGeneration.material_id == material_id)
        .order_by(MaterialGeneration.id.desc())
        .all()
    )


def has_other_open(db: Session, generation: MaterialGeneration) -> bool:
    return (
        db.query(MaterialGeneration.id)
        .filter(
            MaterialGeneration.material_id == generation.material_id,
            MaterialGeneration.id != generation.id,
            MaterialGeneration.status.in_(OPEN_STATUSES),
        )
        .first()
        is not None
    )


def claim_pending(db: Session) -> MaterialGeneration | None:
    """The oldest generation waiting to be sent, locked until commit. Other workers skip it."""
    return (
        db.query(MaterialGeneration)
        .filter(MaterialGeneration.status == "pending")
        .order_by(MaterialGeneration.id)
        .with_for_update(skip_locked=True)
        .first()
    )


def fail_stale(db: Session, queued_before: datetime) -> int:
    return (
        db.query(MaterialGeneration)
        .filter(MaterialGeneration.status == "queued", MaterialGeneration.status_updated_at < queued_before)
        .update(
            {"status": "failed", "error": "timeout: no result from the generation", "status_updated_at": func.now()},
            synchronize_session=False,
        )
    )


def add(db: Session, generation: MaterialGeneration) -> None:
    db.add(generation)
    db.flush()


def lock_quiz_of_module(db: Session, module_id: int) -> Quiz | None:
    """Locked so that two approvals into one quiz don't give their questions the same positions."""
    return db.query(Quiz).filter(Quiz.module_id == module_id).with_for_update().first()
