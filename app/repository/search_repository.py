"""The search for the nearest chunks, limited to what the user may read."""

from sqlalchemy import and_, exists, or_, select, text, true
from sqlalchemy.orm import Session

from app.models.catalog import Course, Lesson, LessonMaterial, Module
from app.models.chunk import MaterialChunk
from app.models.enrollment import Enrollment
from app.models.user import User
from app.repository.enrollment_repository import ACCESS_STATUSES


def readable_by(viewer: User):
    """The rule of patterns/proxy/lesson_access.py as an SQL condition on courses and lessons.

    The two must say the same: tests/integration/test_search.py compares them case by case.
    """
    if viewer.role == "admin":
        return true()
    enrolled = exists().where(
        Enrollment.course_id == Course.id,
        Enrollment.student_id == viewer.id,
        Enrollment.status.in_(ACCESS_STATUSES),
    )
    return or_(
        Course.teacher_id == viewer.id,
        and_(Course.status == "published", or_(Lesson.is_preview.is_(True), enrolled)),
        and_(Course.status == "archived", enrolled),
    )


def allow_filtered_index_search(db: Session) -> None:
    """The HNSW index returns a limited number of candidates (hnsw.ef_search, 40) and the filter comes after it:
    a user who may read few of the chunks could get less than asked, or nothing. With an iterative scan pgvector
    (0.8+) keeps reading the index until there are enough rows or hnsw.max_scan_tuples (20 000) is reached.
    SET LOCAL lasts until the end of the transaction."""
    db.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))


def nearest_chunks_query(viewer: User, vector: list[float], model: str, limit: int, course_id: int | None = None):
    distance = MaterialChunk.embedding.cosine_distance(vector).label("distance")
    query = (
        select(
            MaterialChunk.id.label("chunk_id"),
            MaterialChunk.content,
            distance,
            Course.id.label("course_id"),
            Course.title.label("course_title"),
            Lesson.id.label("lesson_id"),
            Lesson.title.label("lesson_title"),
            LessonMaterial.id.label("material_id"),
            LessonMaterial.title.label("material_title"),
            MaterialChunk.page,
            MaterialChunk.headings,
        )
        .join(LessonMaterial, LessonMaterial.id == MaterialChunk.material_id)
        .join(Lesson, Lesson.id == LessonMaterial.lesson_id)
        .join(Module, Module.id == Lesson.module_id)
        .join(Course, Course.id == Module.course_id)
        .where(
            # a vector of another model cannot be compared with this question
            MaterialChunk.embedding_model == model,
            MaterialChunk.embedding.is_not(None),
            readable_by(viewer),
        )
        # ORDER BY the distance itself, ascending, with LIMIT: the only form the HNSW index serves
        .order_by(distance)
        .limit(limit)
    )
    if course_id is not None:
        query = query.where(Course.id == course_id)  # narrows, never widens: the access rule stays
    return query


def nearest_chunks(
    db: Session, viewer: User, vector: list[float], model: str, limit: int, course_id: int | None = None
) -> list:
    allow_filtered_index_search(db)
    rows = db.execute(nearest_chunks_query(viewer, vector, model, limit, course_id)).all()
    # "relaxed" order of the iterative scan: neighbours may come slightly out of order
    return sorted(rows, key=lambda row: (row.distance, row.chunk_id))
