import logging

from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.embeddings import Embedder
from app.exceptions import AnswerUnavailable
from app.models.user import User
from app.rag.answer import AnswerError, answer_question
from app.rag.retriever import MaterialRetriever
from app.schemas.ask import AnswerSource, AskRequest, AskResponse

logger = logging.getLogger(__name__)


def ask(
    db: Session, user: User, request: AskRequest, embedder: Embedder | None, chat_model: BaseChatModel | None
) -> AskResponse:
    if embedder is None or chat_model is None:
        raise AnswerUnavailable()
    # who asks comes from the token of the request, never from the question
    retriever = MaterialRetriever(db=db, viewer=user, embedder=embedder, course_id=request.course_id)
    try:
        answer = answer_question(retriever, chat_model, request.question)
    except AnswerError as error:
        logger.error("A question was not answered: %s", error)
        raise AnswerUnavailable() from error
    sources = [
        AnswerSource.model_validate(source.metadata | {"content": source.page_content}) for source in answer.sources
    ]
    return AskResponse(found=answer.found, answer=answer.text, sources=sources)
