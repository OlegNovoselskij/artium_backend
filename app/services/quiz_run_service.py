"""Quiz runs: what the worker does with the database when a run reaches its end."""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from app import config
from app.exceptions import (
    InvalidQuestionSelection,
    MaterialHasNoChunks,
    ModuleHasNoQuiz,
    QuizAgentsUnavailable,
    QuizDailyLimitReached,
    QuizRunAlreadyOpen,
    QuizRunNotAwaitingReview,
    QuizRunNotFailed,
    QuizRunNotFound,
    StaleReviewRound,
)
from app.models.quiz_run import QuizRun
from app.models.user import User
from app.repository import chunk_repository, generation_repository, quiz_run_repository
from app.schemas.generation import DraftQuestion
from app.schemas.quiz_run import DecisionIn
from app.services.access import get_material_for_edit
from app.services.quiz_service import build_question


def publish(db: Session, run: QuizRun, final: list[dict]) -> list[int]:
    """Copies the approved questions into the quiz of the module. The caller commits: it is one transaction with the
    status of the run. The teacher creates the quiz: its title and passing score are not ours to guess."""
    quiz = generation_repository.lock_quiz_of_module(db, run.material.lesson.module_id)
    if quiz is None:
        raise ModuleHasNoQuiz()
    # the draft holds more (the topic, the quote, the chunk): the quiz takes what a question of a teacher has
    added = [build_question(db, quiz.id, DraftQuestion.model_validate(item).to_question()) for item in final]
    return [question.id for question in added]


def _check_budget(db: Session) -> None:
    """A run costs many calls of the paid model: while the last day has used up the limit, no new run starts."""
    limit = config.QUIZ_DAILY_TOKEN_LIMIT
    if limit > 0 and quiz_run_repository.tokens_used_since(db, datetime.now(UTC) - timedelta(days=1)) >= limit:
        raise QuizDailyLimitReached()


def start(db: Session, material_id: int, user: User) -> QuizRun:
    material = get_material_for_edit(db, material_id, user)
    if not config.QUIZ_AGENTS_ENABLED:
        raise QuizAgentsUnavailable()
    _check_budget(db)
    if not chunk_repository.has_chunks(db, material.id):
        raise MaterialHasNoChunks()
    if generation_repository.lock_quiz_of_module(db, material.lesson.module_id) is None:
        raise ModuleHasNoQuiz()  # better now than after the models have been paid for
    run = QuizRun(material_id=material.id, thread_id=uuid.uuid4().hex, status="queued", requested_by=user.id)
    try:
        quiz_run_repository.add(db, run)
        db.commit()
    except IntegrityError:  # the unique index: there is an open run already
        db.rollback()
        raise QuizRunAlreadyOpen()
    db.refresh(run)
    return run


def list_for_material(db: Session, material_id: int, user: User) -> list[QuizRun]:
    get_material_for_edit(db, material_id, user)
    return quiz_run_repository.list_for_material(db, material_id)


def get_for_edit(db: Session, run_id: int, user: User) -> QuizRun:
    run = quiz_run_repository.get(db, run_id)
    if run is None:
        raise QuizRunNotFound()
    get_material_for_edit(db, run.material_id, user)
    return run


def _lock(db: Session, run_id: int, user: User) -> QuizRun:
    get_for_edit(db, run_id, user)  # the rights first, then the lock
    run = quiz_run_repository.lock(db, run_id)
    if run is None:
        raise QuizRunNotFound()
    return run


def decide(db: Session, run_id: int, user: User, decision: DecisionIn) -> QuizRun:
    """Saves the answer of the teacher. The worker hands it to the graph: this request does not wait for the models."""
    run = _lock(db, run_id, user)
    if run.status != "awaiting_review":  # a double click: the second request waits for the lock and stops here
        raise QuizRunNotAwaitingReview()
    if decision.round != run.draft["round"]:
        raise StaleReviewRound()
    shown = {question["index"] for question in run.draft["questions"]}
    if not (set(decision.approved) | set(decision.comments)) <= shown:
        raise InvalidQuestionSelection()
    run.decision = decision.model_dump()
    run.status, run.status_updated_at = "resuming", func.now()
    run.reviewed_by, run.reviewed_at = user.id, func.now()
    db.commit()
    db.refresh(run)
    return run


def retry(db: Session, run_id: int, user: User) -> QuizRun:
    """The graph goes on from where it stopped: what was paid for is not paid for again."""
    run = _lock(db, run_id, user)
    if run.status != "failed":
        raise QuizRunNotFailed()
    if not config.QUIZ_AGENTS_ENABLED:
        raise QuizAgentsUnavailable()
    _check_budget(db)
    run.status, run.error, run.status_updated_at = "queued", None, func.now()
    try:
        db.commit()
    except IntegrityError:  # another run of this material is open: a failed one waits
        db.rollback()
        raise QuizRunAlreadyOpen()
    db.refresh(run)
    return run
