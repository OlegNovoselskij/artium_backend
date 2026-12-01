"""Tries the search end to end on a local database with the real embedding model.

    python -m app.scripts.try_search "Навіщо потрібен індекс?"

The AWS part (upload, text extraction) does not run locally, so the first run adds a short sample lecture to the
first published course (run app.scripts.seed_demo before), splits and embeds it. Needs OPENAI_API_KEY and costs
a tiny fraction of a cent. Not for production.
"""

import sys

from app import config, embedding_worker
from app.chunking import CHUNKER_VERSION, chunk_document
from app.database import SessionLocal
from app.embeddings import EmbeddingError, OpenAIEmbedder
from app.exceptions import SearchUnavailable
from app.models.catalog import Course, Lesson, LessonMaterial, Module
from app.rag.retriever import MaterialRetriever
from app.repository import chunk_repository
from app.schemas.extracted_document import ExtractedDocument

TITLE = "Пробна лекція для пошуку"
SECTIONS = (
    (
        "Індекси",
        "Без індексу база даних переглядає кожен рядок таблиці. Індекс допомагає знайти потрібні рядки "
        "без такого перегляду, тому читання великих таблиць стає швидшим.",
    ),
    (
        "Ціна індексів",
        "Кожна вставка та зміна рядка оновлює й індекси. Зайві індекси сповільнюють запис і займають місце на диску.",
    ),
    ("Транзакції", "Транзакція об'єднує кілька змін в одну операцію: застосовуються або всі зміни, або жодна."),
    (
        "Резервні копії",
        "Резервна копія потрібна, щоб відновити дані після збою чи помилкового видалення. "
        "Відновлення з копії треба регулярно перевіряти.",
    ),
    ("Підключення", "Пул з'єднань повторно використовує відкриті з'єднання, щоб не створювати нове на кожен запит."),
)


def _sample_material(db) -> LessonMaterial:
    material = db.query(LessonMaterial).filter(LessonMaterial.title == TITLE).first()
    if material is not None:
        return material
    lesson = (
        db.query(Lesson)
        .join(Module)
        .join(Course)
        .filter(Course.status == "published")
        .order_by(Course.id, Module.position, Lesson.position)
        .first()
    )
    if lesson is None:
        raise SystemExit("There is no published course: run `python -m app.scripts.seed_demo` first")
    # no processing_status: the workers must not look for the file, it does not exist
    material = LessonMaterial(lesson_id=lesson.id, title=TITLE, file_key="demo/search-sample", original_filename="-")
    db.add(material)
    db.flush()
    document = ExtractedDocument(
        version=1,
        format="docx",
        sections=[{"page": None, "headings": ["Бази даних", name], "text": body} for name, body in SECTIONS],
    )
    chunk_repository.replace_chunks(db, material.id, "demo", chunk_document(document))
    chunk_repository.mark_handled(material, CHUNKER_VERSION)
    db.commit()
    print(f"added a sample lecture to the lesson {lesson.id}")
    return material


def main() -> None:
    if config.APP_ENV == "production":
        raise SystemExit("Refusing to create demo data in production")
    if not config.OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY is not set")
    question = " ".join(sys.argv[1:]) or "Навіщо потрібен індекс?"
    embedder = OpenAIEmbedder(config.OPENAI_API_KEY)
    try:
        with SessionLocal() as db:
            course = _sample_material(db).lesson.module.course
            course_id = course.id
        while embedding_worker.embed_pending(embedder):
            pass
    except EmbeddingError as error:
        raise SystemExit(str(error)) from None
    with SessionLocal() as db:
        teacher = db.get(Course, course_id).teacher  # may read every lesson of the course
        retriever = MaterialRetriever(db=db, viewer=teacher, embedder=embedder, course_id=course_id, limit=3)
        try:
            found = retriever.invoke(question)  # the standard call of every LangChain retriever
        except SearchUnavailable:
            raise SystemExit("The question was not embedded, see the log above") from None
    print(f"\nquestion: {question}\nthe 3 nearest chunks (a smaller distance is closer):")
    for document in found:
        source = document.metadata
        headings = " > ".join(source["headings"])
        print(f"\n  {source['distance']:.3f}  {source['course_title']} / {source['lesson_title']} / {headings}")
        print(f"         {document.page_content}")


if __name__ == "__main__":
    main()
