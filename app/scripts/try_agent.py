"""Tries the agent on a local database with the real models.

    python -m app.scripts.try_agent "Чим можна нашкодити швидкості запису?"

Uses the lectures of the evaluation set (app/rag/evaluation), asks as a visitor who is not enrolled, and shows
the way through the graph: the steps taken, what was searched and the result. Needs OPENAI_API_KEY, costs a little.
Not for production.
"""

import sys

from app import config, embedding_worker
from app.database import SessionLocal
from app.embeddings import EmbeddingError, OpenAIEmbedder
from app.exceptions import SearchUnavailable
from app.models.user import User
from app.rag.agent.graph import run_agent
from app.rag.answer import AnswerError
from app.rag.evaluation.corpus import rebuild_course
from app.rag.evaluation.dataset import load_dataset
from app.rag.model import create_chat_model
from app.rag.retriever import MaterialRetriever


def main() -> None:
    if config.APP_ENV == "production":
        raise SystemExit("Refusing to create demo data in production")
    if not config.OPENAI_API_KEY:
        raise SystemExit("OPENAI_API_KEY is not set")
    question = " ".join(sys.argv[1:]) or "Чим можна нашкодити швидкості запису?"
    embedder = OpenAIEmbedder(config.OPENAI_API_KEY)
    try:
        with SessionLocal() as db:
            course = rebuild_course(db, load_dataset()[0].corpus)
        while embedding_worker.embed_pending(embedder):
            pass
    except EmbeddingError as error:
        raise SystemExit(str(error)) from None
    with SessionLocal() as db:
        retriever = MaterialRetriever(
            db=db, viewer=db.get(User, course.users["visitor"]), embedder=embedder, course_id=course.course_id
        )
        try:
            result = run_agent(retriever, create_chat_model(config.OPENAI_API_KEY), question)
        except SearchUnavailable:
            raise SystemExit("The question was not embedded, see the log above") from None
        except AnswerError as error:
            raise SystemExit(f"No answer from the model: {error}") from None

    print(f"\nSteps: {' > '.join(result.trace)}")
    for number, query in enumerate(result.queries, start=1):
        print(f"\nSearch {number}: {query}")
        for place, section in enumerate(result.found[number - 1], start=1):
            print(f"  {place}. {section}")
        print(f"  grade: {result.verdicts[number - 1]}")
    print("\n=== Result ===")
    if result.answer is None:
        print(f"The agent asks: {result.clarification}")
    elif not result.answer.found:
        print("The materials do not answer this question.")
    else:
        print(result.answer.text)
        print("\nSources:")
        for source in result.answer.sources:
            print(f"  {source.metadata['lesson_title']} / {' > '.join(source.metadata['headings'])}")


if __name__ == "__main__":
    main()
