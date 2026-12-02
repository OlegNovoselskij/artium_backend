"""Quiz runs: what the worker does with the database when a run reaches its end."""

from sqlalchemy.orm import Session

from app.exceptions import ModuleHasNoQuiz
from app.models.quiz_run import QuizRun
from app.repository import generation_repository
from app.schemas.generation import DraftQuestion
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
