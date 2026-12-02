from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base

# A material has at most one run that still waits for something: the worker, a model or the teacher
OPEN_STATUSES = ("queued", "running", "awaiting_review", "resuming")
# The worker has something to do with these. "running" belongs to a worker already, "awaiting_review" to a person.
WORKER_STATUSES = ("queued", "resuming")


class QuizRun(Base):
    """One run of the quiz agents (app/quiz/graph.py): they write the questions for a lesson material, a teacher
    reviews them, and only the approved questions reach the quiz.

    queued -> running -> awaiting_review -> resuming -> running -> ... -> approved | rejected
                      -> failed
    The graph stops at "awaiting_review" and goes on after the decision of the teacher: it can be a day later and
    in another process. Where the graph stopped is kept by the LangGraph checkpointer under thread_id, the tables
    of the checkpointer are not ours. Here is only what the application itself needs: the status, what to show to
    the teacher and what the teacher said.
    """

    __tablename__ = "quiz_runs"
    __table_args__ = (
        # the database, not only the code, stops two parallel requests from paying twice
        Index(
            "uq_quiz_runs_open",
            "material_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running', 'awaiting_review', 'resuming')"),
        ),
    )

    id = Column(Integer, primary_key=True)
    material_id = Column(Integer, ForeignKey("lesson_materials.id", ondelete="CASCADE"), nullable=False, index=True)
    # the key of the saved state of the graph; random, so it is not repeated even if the database is created anew
    thread_id = Column(String(32), nullable=False, unique=True)
    status = Column(String, nullable=False, default="queued", index=True)
    error = Column(String)

    draft = Column(JSONB)  # what the teacher sees now: the questions and what the critic said about each
    decision = Column(JSONB)  # the last answer of the teacher, the worker hands it to the graph
    rounds = Column(Integer, nullable=False, default=0)  # how many times the teacher has been asked

    model = Column(String)
    input_tokens = Column(Integer, nullable=False, default=0)  # of all the calls of the run
    output_tokens = Column(Integer, nullable=False, default=0)

    requested_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"))
    reviewed_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"))
    reviewed_at = Column(DateTime(timezone=True))
    approved_question_ids = Column(JSONB)  # which quiz questions came from this run

    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    status_updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    material = relationship("LessonMaterial")
