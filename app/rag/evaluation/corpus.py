"""Puts the lectures of the test set into the local database as a course of their own."""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.chunking import CHUNKER_VERSION, chunk_document
from app.models.catalog import Category, Course, Lesson, LessonMaterial, Module
from app.models.user import User
from app.rag.evaluation.dataset import LessonSpec
from app.repository import chunk_repository, user_repository
from app.schemas.extracted_document import ExtractedDocument

COURSE_TITLE = "[eval] RAG test course"
TEACHER_EMAIL = "eval-teacher@example.com"
VISITOR_EMAIL = "eval-visitor@example.com"  # not enrolled: sees only the preview lessons


@dataclass(frozen=True)
class EvalCourse:
    course_id: int
    users: dict[str, int]  # "teacher" and "visitor" -> user id


def _user(db: Session, email: str, role: str) -> User:
    user = user_repository.get_by_email(db, email)
    if user is None:
        # no password: nobody can sign in as this user
        user = User(name="Eval", surname=role.title(), email=email, role=role, email_verified=True)
        db.add(user)
        db.flush()
    return user


def rebuild_course(db: Session, lessons: list[LessonSpec]) -> EvalCourse:
    """A fresh copy on every run, so changes of the set and of the chunking are measured. Vectors are made later."""
    teacher = _user(db, TEACHER_EMAIL, "teacher")
    visitor = _user(db, VISITOR_EMAIL, "student")
    for old in db.query(Course).filter(Course.title == COURSE_TITLE, Course.teacher_id == teacher.id).all():
        db.delete(old)  # modules, lessons, materials and chunks go with it
    db.flush()

    category = db.query(Category).filter(Category.name == "Eval").first() or Category(name="Eval")
    course = Course(
        teacher_id=teacher.id, category=category, title=COURSE_TITLE, description="eval", status="published"
    )
    module = Module(course=course, title="Lectures", position=1)
    db.add(module)
    db.flush()
    for position, spec in enumerate(lessons, start=1):
        lesson = Lesson(
            module_id=module.id, title=spec.title, lesson_type="article", position=position, is_preview=spec.preview
        )
        db.add(lesson)
        db.flush()
        # no processing_status: the workers must not look for the file, it does not exist
        material = LessonMaterial(lesson_id=lesson.id, title=spec.title, file_key="eval/none", original_filename="-")
        db.add(material)
        db.flush()
        document = ExtractedDocument(
            version=1,
            format="docx",
            sections=[{"page": None, "headings": [spec.title, s.heading], "text": s.text} for s in spec.sections],
        )
        # the same chunking as for real files; reading a file (the OCR Lambda) is not measured here
        chunk_repository.replace_chunks(db, material.id, "eval", chunk_document(document))
        chunk_repository.mark_handled(material, CHUNKER_VERSION)
    db.commit()
    return EvalCourse(course.id, {"teacher": teacher.id, "visitor": visitor.id})
