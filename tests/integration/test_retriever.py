import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from app.exceptions import SearchUnavailable
from app.rag.retriever import MaterialRetriever
from tests.integration.test_search import QueryEmbedder, make_lesson, vector  # noqa: F401  (make_lesson: fixture)


def test_the_found_chunks_become_documents_with_their_source(db, make_lesson, teacher):  # noqa: F811
    lesson = make_lesson(("far", vector(0.0, 1.0)), ("near", vector(1.0)))
    retriever = MaterialRetriever(db=db, viewer=teacher, embedder=QueryEmbedder(), limit=1)

    [document] = retriever.invoke("навіщо індекс")

    assert document.page_content == "near"
    chunk_id = document.metadata["chunk_id"]
    assert document.id == str(chunk_id)
    assert document.metadata == {
        "chunk_id": chunk_id,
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


def test_the_retriever_gives_only_what_its_viewer_may_read(db, make_lesson, teacher, student):  # noqa: F811
    make_lesson(("open", vector(0.0, 1.0)), preview=True, title="Open")
    make_lesson(("locked", vector(1.0)), title="Locked")  # closer to the question, but not enrolled

    for viewer, expected in ((student, ["open"]), (teacher, ["locked", "open"])):
        retriever = MaterialRetriever(db=db, viewer=viewer, embedder=QueryEmbedder())
        assert [document.page_content for document in retriever.invoke("навіщо індекс")] == expected


def test_a_course_id_narrows_the_retriever(db, make_lesson, teacher):  # noqa: F811
    first = make_lesson(("first", vector(1.0)), title="First")
    make_lesson(("second", vector(1.0)), title="Second")
    retriever = MaterialRetriever(
        db=db, viewer=teacher, embedder=QueryEmbedder(), course_id=first.module.course_id
    )

    assert [document.page_content for document in retriever.invoke("навіщо індекс")] == ["first"]


def test_the_retriever_can_be_a_step_of_a_chain(db, make_lesson, teacher):  # noqa: F811
    make_lesson(("one", vector(1.0)), ("two", vector(1.0, 1.0)))
    retriever = MaterialRetriever(db=db, viewer=teacher, embedder=QueryEmbedder())
    chain = retriever | RunnableLambda(lambda documents: " / ".join(item.page_content for item in documents))

    assert chain.invoke("навіщо індекс") == "one / two"


def test_failures_of_the_search_are_not_hidden(db, teacher):
    down = QueryEmbedder()
    down.down = True
    for embedder in (down, None):
        with pytest.raises(SearchUnavailable):
            MaterialRetriever(db=db, viewer=teacher, embedder=embedder).invoke("навіщо індекс")


def test_a_too_short_question_does_not_reach_the_model(db, teacher):
    embedder = QueryEmbedder()

    with pytest.raises(ValidationError):
        MaterialRetriever(db=db, viewer=teacher, embedder=embedder).invoke("  a ")

    assert embedder.requests == []
