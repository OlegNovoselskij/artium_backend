"""Study material drafts: a teacher asks for one, reviews it and chooses what goes into the quiz."""

import uuid

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from app import config
from app.exceptions import (
    GenerationAlreadyOpen,
    GenerationNotFound,
    GenerationNotReady,
    GenerationUnavailable,
    InvalidQuestionSelection,
    MaterialTextNotReady,
    ModuleHasNoQuiz,
)
from app.models.generation import MaterialGeneration
from app.models.user import User
from app.repository import generation_repository
from app.schemas.generation import StudyPackDraft
from app.services.access import get_material_for_edit
from app.services.quiz_service import build_question


def start(db: Session, material_id: int, user: User) -> MaterialGeneration:
    material = get_material_for_edit(db, material_id, user)
    if not config.LLM_GENERATION_ENABLED:
        raise GenerationUnavailable()
    if material.processing_status != "done" or not material.text_key:
        raise MaterialTextNotReady()
    # saved as "pending", the document worker sends it (outbox): the request can't get lost
    generation = MaterialGeneration(
        material_id=material.id,
        request_id=uuid.uuid4().hex,
        text_key=material.text_key,
        status="pending",
        requested_by=user.id,
    )
    try:
        generation_repository.add(db, generation)
        db.commit()
    except IntegrityError:  # the unique index: there is an open one already
        db.rollback()
        raise GenerationAlreadyOpen()
    db.refresh(generation)
    return generation


def list_for_material(db: Session, material_id: int, user: User) -> list[MaterialGeneration]:
    get_material_for_edit(db, material_id, user)
    return generation_repository.list_for_material(db, material_id)


def get_for_edit(db: Session, generation_id: int, user: User) -> MaterialGeneration:
    generation = generation_repository.get(db, generation_id)
    if generation is None:
        raise GenerationNotFound()
    get_material_for_edit(db, generation.material_id, user)
    return generation


def _lock_ready(db: Session, generation_id: int, user: User) -> MaterialGeneration:
    get_for_edit(db, generation_id, user)  # the rights first, then the lock
    generation = generation_repository.lock(db, generation_id)
    if generation is None:
        raise GenerationNotFound()
    if generation.status != "ready":  # a double click: the second request waits for the lock and stops here
        raise GenerationNotReady()
    return generation


def _mark_reviewed(generation: MaterialGeneration, status: str, user: User) -> None:
    generation.status = status
    generation.status_updated_at = func.now()
    generation.reviewed_at = func.now()
    generation.reviewed_by = user.id


def approve(db: Session, generation_id: int, user: User, indexes: list[int]) -> MaterialGeneration:
    """Copies the chosen questions into the quiz of the module. All of it in one transaction."""
    generation = _lock_ready(db, generation_id, user)
    draft = StudyPackDraft.model_validate(generation.content)
    if any(index >= len(draft.questions) for index in indexes):
        raise InvalidQuestionSelection()
    quiz = generation_repository.lock_quiz_of_module(db, generation.material.lesson.module_id)
    if quiz is None:  # the teacher creates it: its title and passing score are not ours to guess
        raise ModuleHasNoQuiz()

    added = [build_question(db, quiz.id, draft.questions[index].to_question()) for index in sorted(indexes)]
    generation.approved_question_ids = [question.id for question in added]
    _mark_reviewed(generation, "approved", user)
    db.commit()
    db.refresh(generation)
    return generation


def reject(db: Session, generation_id: int, user: User) -> MaterialGeneration:
    generation = _lock_ready(db, generation_id, user)
    _mark_reviewed(generation, "rejected", user)
    db.commit()
    db.refresh(generation)
    return generation
