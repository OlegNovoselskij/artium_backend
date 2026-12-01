"""Tries the whole RAG on a local database with the real models.

    python -m app.scripts.try_answer "Навіщо потрібен індекс?"

Uses the sample lecture of app.scripts.try_search and shows every step: what the search found, the exact messages
sent to the chat model and the answer. Needs OPENAI_API_KEY, costs a little. Not for production.
"""

import sys

from langchain_core.callbacks import BaseCallbackHandler

from app import config, embedding_worker
from app.database import SessionLocal
from app.embeddings import EmbeddingError, OpenAIEmbedder
from app.exceptions import SearchUnavailable
from app.models.catalog import Course
from app.rag.answer import AnswerError, answer_question
from app.rag.model import create_chat_model
from app.rag.retriever import MaterialRetriever
from app.scripts.try_search import sample_material


class ShowSteps(BaseCallbackHandler):
    """LangChain calls these methods itself before and after the steps."""

    def on_retriever_end(self, documents, **kwargs) -> None:
        print("\n=== 1. The retriever found ===")
        for number, document in enumerate(documents, start=1):
            print(f"  {number}. {document.metadata['distance']:.3f}  {' > '.join(document.metadata['headings'])}")

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        print("\n=== 2. Sent to the chat model ===")
        for message in messages[0]:
            print(f"\n[{message.type}]\n{message.content}")


def main() -> None:
    if config.APP_ENV == "production":
        raise SystemExit("Refusing to create demo data in production")
    if not config.OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY is not set")
    question = " ".join(sys.argv[1:]) or "Навіщо потрібен індекс?"
    embedder = OpenAIEmbedder(config.OPENAI_API_KEY)
    try:
        with SessionLocal() as db:
            course_id = sample_material(db).lesson.module.course_id
        while embedding_worker.embed_pending(embedder):
            pass
    except EmbeddingError as error:
        raise SystemExit(str(error)) from None
    with SessionLocal() as db:
        teacher = db.get(Course, course_id).teacher  # may read every lesson of the course
        retriever = MaterialRetriever(db=db, viewer=teacher, embedder=embedder, course_id=course_id)
        try:
            answer = answer_question(
                retriever, create_chat_model(config.OPENAI_API_KEY), question, config={"callbacks": [ShowSteps()]}
            )
        except SearchUnavailable:
            raise SystemExit("The question was not embedded, see the log above") from None
        except AnswerError as error:
            raise SystemExit(f"No answer from the model: {error}") from None

    print("\n=== 3. Result ===")
    if not answer.found:
        print("The materials do not answer this question.")
        return
    print(answer.text)
    print("\nSources:")
    for source in answer.sources:
        print(f"  {source.metadata['lesson_title']} / {' > '.join(source.metadata['headings'])}")


if __name__ == "__main__":
    main()
