from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from app.database import Base

# A material has at most one generation that still waits for something: the model or the teacher
OPEN_STATUSES = ("pending", "queued", "ready")


class MaterialGeneration(Base):
    """One request of a teacher to make a study material draft from the text of a lesson material.

    pending -> queued -> ready -> approved | rejected
                      -> failed
    Students never see a draft: only the questions a teacher approves are copied into the quiz.
    """

    __tablename__ = "material_generations"
    __table_args__ = (
        # the database, not only the code, stops two parallel requests from paying twice
        Index(
            "uq_material_generations_open",
            "material_id",
            unique=True,
            postgresql_where=text("status IN ('pending', 'queued', 'ready')"),
        ),
    )

    id = Column(Integer, primary_key=True)
    material_id = Column(Integer, ForeignKey("lesson_materials.id", ondelete="CASCADE"), nullable=False, index=True)
    # goes to the Lambda and back; a random value is not repeated even if the database is created anew
    request_id = Column(String(32), nullable=False, unique=True)
    text_key = Column(String, nullable=False)  # the text the draft is made from
    status = Column(String, nullable=False, default="pending", index=True)
    error = Column(String)

    content = Column(JSONB)  # the draft: summary, topics, terms, questions
    model = Column(String)
    prompt_version = Column(Integer)
    input_tokens = Column(Integer)
    output_tokens = Column(Integer)

    requested_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"))
    reviewed_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"))
    reviewed_at = Column(DateTime(timezone=True))
    approved_question_ids = Column(JSONB)  # which quiz questions came from this draft

    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    status_updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    material = relationship("LessonMaterial")
