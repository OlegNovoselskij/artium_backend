import pytest

from app.dependency import get_answer_model, get_search_embedder
from app.main import app
from tests.helpers import API, auth
from tests.integration.test_answer import FakeOpenAI
from tests.integration.test_search import QueryEmbedder, make_lesson, vector  # noqa: F401  (make_lesson: fixture)


@pytest.fixture
def embedder(client) -> QueryEmbedder:
    fake = QueryEmbedder()
    app.dependency_overrides[get_search_embedder] = lambda: fake  # tests never call the real models
    return fake


@pytest.fixture
def llm(client) -> FakeOpenAI:
    fake = FakeOpenAI()
    app.dependency_overrides[get_answer_model] = fake.model
    return fake


def ask(client, user, **body):
    return client.post(f"{API}/ask", headers=auth(user), json={"question": "навіщо індекс", **body})


def test_an_answer_comes_with_its_sources(client, embedder, llm, make_lesson, student):  # noqa: F811
    lesson = make_lesson(("near", vector(1.0)), ("other", vector(1.0, 1.0)), preview=True)

    response = ask(client, student, question="  навіщо індекс  ")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body == {
        "found": True,
        "answer": "Щоб шукати швидше.",
        "sources": [
            {
                "chunk_id": body["sources"][0]["chunk_id"],
                "content": "near",
                "course_id": lesson.module.course_id,
                "course_title": "Course",
                "lesson_id": lesson.id,
                "lesson_title": "Course lesson",
                "material_id": lesson.materials[0].id,
                "material_title": "Course file",
                "page": 1,
                "headings": ["Heading"],
            }
        ],
    }
    assert embedder.requests == [["навіщо індекс"]]


def test_no_answer_in_the_materials_is_not_an_error(client, embedder, llm, make_lesson, student):  # noqa: F811
    make_lesson(("near", vector(1.0)), preview=True)
    llm.reply = {"found": False, "answer": "", "sources": []}

    response = ask(client, student)

    assert (response.status_code, response.json()) == (200, {"found": False, "answer": "", "sources": []})


def test_the_answer_uses_only_what_the_user_may_open(client, embedder, llm, make_lesson, student):  # noqa: F811
    make_lesson(("paid secret", vector(1.0)), title="Locked")

    response = ask(client, student)

    assert response.json() == {"found": False, "answer": "", "sources": []}
    assert llm.requests == []


def test_a_course_id_narrows_the_question(client, embedder, llm, make_lesson, teacher):  # noqa: F811
    make_lesson(("first", vector(1.0)), title="First")
    second = make_lesson(("second", vector(0.0, 1.0)), title="Second")

    response = ask(client, teacher, course_id=second.module.course_id)

    assert [source["content"] for source in response.json()["sources"]] == ["second"]
    assert [source["text"] for source in llm.sent_sources()] == ["second"]


def test_only_a_signed_in_user_can_ask(client, embedder, llm):
    assert client.post(f"{API}/ask", json={"question": "навіщо індекс"}).status_code == 401
    assert (embedder.requests, llm.requests) == ([], [])


@pytest.mark.parametrize("body", [{"question": "  a "}, {"question": "x" * 1001}, {"question": None}])
def test_a_bad_question_costs_nothing(client, embedder, llm, student, body):
    assert ask(client, student, **body).status_code == 422
    assert (embedder.requests, llm.requests) == ([], [])


def test_a_failing_chat_model_gives_503_without_its_message(
    client, embedder, llm, make_lesson, student  # noqa: F811
):
    make_lesson(("near", vector(1.0)), preview=True)
    llm.status = 429

    response = ask(client, student)

    assert response.status_code == 503
    assert "SECRET" not in response.text
    assert len(llm.requests) == 1  # no hidden repeat of a paid call


def test_a_failing_embedding_model_gives_503(client, embedder, llm, student):
    embedder.down = True

    assert ask(client, student).status_code == 503
    assert llm.requests == []


def test_without_a_key_asking_is_off(client, student, monkeypatch):
    monkeypatch.setattr("app.config.OPENAI_API_KEY", "")

    assert ask(client, student).status_code == 503


def test_the_number_of_questions_per_hour_is_limited(client, embedder, llm, student):
    statuses = [ask(client, student).status_code for _ in range(21)]

    assert statuses == [200] * 20 + [429]
    assert len(embedder.requests) == 20
