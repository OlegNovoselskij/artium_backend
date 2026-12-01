import itertools

import pytest
from sqlalchemy import text

from app.dependency import get_search_embedder
from app.embeddings import Embedded, EmbeddingError
from app.exceptions import LessonLocked, LessonNotFound
from app.main import app
from app.models.catalog import Course, Lesson, LessonMaterial, Module
from app.models.chunk import EMBEDDING_DIMENSIONS, MaterialChunk
from app.models.enrollment import Enrollment
from app.patterns.proxy.lesson_access import DatabaseLessonContent, LessonAccessProxy
from app.repository import search_repository
from tests.helpers import API, auth, create_user

MODEL = "fake-model"


def vector(*first: float) -> list[float]:
    return [*first, *[0.0] * (EMBEDDING_DIMENSIONS - len(first))]


class QueryEmbedder:
    """Every query becomes the vector (1, 0, 0...)."""

    model = MODEL

    def __init__(self):
        self.requests = []
        self.down = False

    def embed(self, texts):
        self.requests.append(texts)
        if self.down:
            raise EmbeddingError("OpenAI: HTTP 503 (None)")
        return Embedded([vector(1.0) for _ in texts], 5)


@pytest.fixture
def embedder(client) -> QueryEmbedder:
    fake = QueryEmbedder()
    app.dependency_overrides[get_search_embedder] = lambda: fake  # tests never call the real model
    return fake


@pytest.fixture
def make_lesson(db, teacher, category):
    """A course with one lesson, one material and its chunks: (content, vector)."""

    def make(*chunks, status="published", preview=False, owner=None, model=MODEL, title="Course"):
        course = Course(
            teacher_id=(owner or teacher).id, category_id=category.id, title=title, description="d", status=status
        )
        db.add(course)
        db.flush()
        module = Module(course_id=course.id, title="Module", position=1)
        db.add(module)
        db.flush()
        lesson = Lesson(module_id=module.id, title=f"{title} lesson", position=1, is_preview=preview)
        db.add(lesson)
        db.flush()
        material = LessonMaterial(lesson_id=lesson.id, title=f"{title} file", file_key="k", original_filename="f.pdf")
        db.add(material)
        db.flush()
        db.add_all(
            MaterialChunk(
                material_id=material.id,
                chunk_index=number,
                content=content,
                token_count=1,
                page=number + 1,
                headings=["Heading"],
                source_key="s",
                embedding=embedding,
                embedding_model=model,
            )
            for number, (content, embedding) in enumerate(chunks)
        )
        db.commit()
        return lesson

    return make


def enroll(db, user, lesson, status="active"):
    db.add(Enrollment(student_id=user.id, course_id=lesson.module.course_id, status=status))
    db.commit()


def search(client, user, **body):
    return client.post(f"{API}/search", headers=auth(user), json={"query": "що таке індекс", **body})


def contents(response) -> list[str]:
    assert response.status_code == 200, response.text
    return [item["content"] for item in response.json()]


def test_the_nearest_chunks_come_first_with_their_source(client, db, embedder, make_lesson, student):
    lesson = make_lesson(("far", vector(0.0, 1.0)), ("near", vector(1.0)), ("middle", vector(1.0, 1.0)), preview=True)

    response = search(client, student, query="  навіщо індекс  ", limit=2)

    assert contents(response) == ["near", "middle"]
    best = response.json()[0]
    assert best == {
        "chunk_id": best["chunk_id"],
        "content": "near",
        "distance": pytest.approx(0.0, abs=1e-6),
        "course_id": lesson.module.course_id,
        "course_title": "Course",
        "lesson_id": lesson.id,
        "lesson_title": "Course lesson",
        "material_id": lesson.materials[0].id,
        "material_title": "Course file",
        "page": 2,
        "headings": ["Heading"],
    }
    assert embedder.requests == [["навіщо індекс"]]


def test_the_search_finds_exactly_what_the_user_may_open(client, db, embedder, make_lesson, teacher, admin, student):
    """Every combination of course status, preview and enrollment, for every kind of user, against the access
    rule of the lessons: the SQL condition of the search must not say anything else."""
    other_teacher = create_user(db, "teacher", email="other-teacher@example.com")
    lessons = {}
    for status, preview, enrollment in itertools.product(
        ["draft", "published", "archived"], [False, True], [None, "pending_payment", "active", "completed", "cancelled"]
    ):
        name = f"{status}-{preview}-{enrollment}"
        lessons[name] = make_lesson((name, vector(1.0)), status=status, preview=preview, title=name)
        if enrollment:
            enroll(db, student, lessons[name], enrollment)

    outsider = create_user(db, "student", email="outsider@example.com")
    for user in (student, outsider, teacher, other_teacher, admin):
        allowed = set()
        for name, lesson in lessons.items():
            try:
                LessonAccessProxy(DatabaseLessonContent(db, lesson.id), db, user).load()
                allowed.add(name)
            except (LessonLocked, LessonNotFound):
                pass
        found = search_repository.nearest_chunks(db, user, vector(1.0), MODEL, limit=100)
        assert {row.content for row in found} == allowed, user.email
    # the comparison means something only if the rule both allows and forbids
    assert {row.content for row in search_repository.nearest_chunks(db, outsider, vector(1.0), MODEL, 100)} == {
        f"published-True-{enrollment}" for enrollment in [None, "pending_payment", "active", "completed", "cancelled"]
    }


def test_a_course_id_narrows_the_search_and_never_widens_it(client, db, embedder, make_lesson, student):
    mine = make_lesson(("mine", vector(1.0, 1.0)))
    other = make_lesson(("other", vector(1.0)))
    secret = make_lesson(("secret", vector(1.0)), status="draft")
    enroll(db, student, mine)
    enroll(db, student, other)

    assert contents(search(client, student)) == ["other", "mine"]
    assert contents(search(client, student, course_id=mine.module.course_id)) == ["mine"]
    assert contents(search(client, student, course_id=secret.module.course_id)) == []
    assert contents(search(client, student, course_id=999999)) == []


def test_only_vectors_of_the_current_model_are_compared(client, embedder, make_lesson, teacher):
    make_lesson(("current", vector(0.0, 1.0)))
    make_lesson(("old model", vector(1.0)), model="old-model")
    make_lesson(("no vector", None), model=None)

    assert contents(search(client, teacher)) == ["current"]


def test_an_access_filter_does_not_leave_the_index_search_short(db, make_lesson, student):
    """Hundreds of forbidden chunks are nearer than the few allowed ones. The HNSW index first gives
    40 candidates, all forbidden: only an iterative scan gets further."""
    make_lesson(*((f"secret {n}", vector(1.0, n / 10_000)) for n in range(300)), status="draft")
    make_lesson(*((f"allowed {n}", vector(0.1 * n, 1.0)) for n in range(3)), preview=True)

    def force_the_index():
        # on a table this small the planner would rather read everything
        for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
            db.execute(text(f"SET LOCAL {setting} = off"))

    force_the_index()
    query = search_repository.nearest_chunks_query(student, vector(1.0), MODEL, 3)
    sql = query.compile(db.get_bind(), compile_kwargs={"literal_binds": True})
    plan = "\n".join(row[0] for row in db.connection().exec_driver_sql(f"EXPLAIN {sql}"))
    assert "ix_material_chunks_embedding" in plan
    without = db.execute(query).all()
    assert len(without) < 3  # the problem is real

    found = search_repository.nearest_chunks(db, student, vector(1.0), MODEL, 3)

    assert [row.content for row in found] == ["allowed 2", "allowed 1", "allowed 0"]


def test_only_a_signed_in_user_can_search(client, embedder):
    assert client.post(f"{API}/search", json={"query": "індекс"}).status_code == 401
    assert embedder.requests == []


@pytest.mark.parametrize("body", [{"query": "  а "}, {"query": "x" * 1001}, {"limit": 0}, {"limit": 21}])
def test_a_bad_request_costs_nothing(client, embedder, student, body):
    assert search(client, student, **body).status_code == 422
    assert embedder.requests == []


def test_a_failing_model_gives_503(client, embedder, student):
    embedder.down = True
    assert search(client, student).status_code == 503


def test_without_a_key_the_search_is_off(client, student, monkeypatch):
    monkeypatch.setattr("app.config.OPENAI_API_KEY", "")
    assert search(client, student).status_code == 503
