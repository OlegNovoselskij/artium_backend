from sqlalchemy import BigInteger, Boolean, Column, DateTime, ForeignKey, Index, Integer, Numeric, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database import Base


class Category(Base):
    __tablename__ = "categories"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, unique=True)

    courses = relationship("Course", back_populates="category")

    def __str__(self) -> str:
        return self.name


class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True, index=True)
    teacher_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    category_id = Column(Integer, ForeignKey("categories.id"), nullable=False, index=True)
    title = Column(String, nullable=False)
    description = Column(Text)
    level = Column(String, nullable=False, default="beginner", index=True)  # beginner, intermediate, advanced
    price = Column(Numeric(10, 2), nullable=False, default=0)
    status = Column(String, nullable=False, default="draft", index=True)  # draft, published, archived
    cover_url = Column(String)
    cover_key = Column(String)
    rating_avg = Column(Numeric(3, 2))  # kept in sync by review_service
    reviews_count = Column(Integer, nullable=False, default=0, server_default="0")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    teacher = relationship("User")
    category = relationship("Category", back_populates="courses")
    modules = relationship("Module", back_populates="course", cascade="all, delete-orphan", order_by="Module.position")
    reviews = relationship("Review", back_populates="course", cascade="all, delete-orphan")
    enrollments = relationship("Enrollment", back_populates="course")

    @property
    def modules_count(self) -> int:
        return len(self.modules)

    def __str__(self) -> str:
        return self.title


class Module(Base):
    __tablename__ = "modules"

    id = Column(Integer, primary_key=True, index=True)
    course_id = Column(Integer, ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String, nullable=False)
    position = Column(Integer, nullable=False, default=0)

    course = relationship("Course", back_populates="modules")
    lessons = relationship("Lesson", back_populates="module", cascade="all, delete-orphan", order_by="Lesson.position")
    quiz = relationship("Quiz", back_populates="module", uselist=False, cascade="all, delete-orphan")

    @property
    def has_quiz(self) -> bool:
        return self.quiz is not None

    @property
    def quiz_id(self) -> int | None:
        return self.quiz.id if self.quiz is not None else None

    @property
    def quiz_questions_count(self) -> int:
        return len(self.quiz.questions) if self.quiz is not None else 0


class Lesson(Base):
    __tablename__ = "lessons"

    id = Column(Integer, primary_key=True, index=True)
    module_id = Column(Integer, ForeignKey("modules.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String, nullable=False)
    lesson_type = Column(String, nullable=False, default="video")  # video, article
    video_key = Column(String)
    video_size = Column(BigInteger)
    content = Column(Text)
    duration_minutes = Column(Integer)
    position = Column(Integer, nullable=False, default=0)
    is_preview = Column(Boolean, nullable=False, default=False)

    module = relationship("Module", back_populates="lessons")
    materials = relationship("LessonMaterial", back_populates="lesson", cascade="all, delete-orphan")

    @property
    def has_video(self) -> bool:
        return self.video_key is not None


class LessonMaterial(Base):
    __tablename__ = "lesson_materials"
    __table_args__ = (Index("ix_lesson_materials_processing_status", "processing_status"),)

    id = Column(Integer, primary_key=True, index=True)
    lesson_id = Column(Integer, ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String, nullable=False)
    file_key = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    content_type = Column(String)
    size_bytes = Column(BigInteger)
    # Text extraction (app/document_worker.py). NULL: the file was never sent for processing.
    # pending, queued, done, needs_ocr, no_text, skipped, failed
    processing_status = Column(String)
    processing_error = Column(String)
    text_key = Column(String)  # storage key of the extracted text, only for "done"
    processing_updated_at = Column(DateTime(timezone=True))
    # Splitting the text into chunks (app/chunking_worker.py), for "done" materials
    chunks_version = Column(Integer)  # the chunker version that handled the text; NULL: not handled yet
    chunks_error = Column(String)  # why the text can never be split
    chunks_attempted_at = Column(DateTime(timezone=True))

    lesson = relationship("Lesson", back_populates="materials")
