import logging
import uuid

from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.embeddings import Embedder
from app.exceptions import AnswerUnavailable, ThreadFull, ThreadNotFound
from app.models.user import User
from app.rag.agent import steps
from app.rag.agent.graph import run_agent
from app.rag.answer import AnswerError
from app.rag.retriever import MaterialRetriever
from app.repository import chat_repository
from app.schemas.ask import AnswerSource
from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

MAX_MESSAGES_PER_THREAD = 40  # 20 questions: a conversation cannot grow without a limit
# what the history holds when the materials did not answer: the model must not see an empty reply
NO_ANSWER_TEXT = "The materials do not answer this question."


def chat(
    db: Session, user: User, request: ChatRequest, embedder: Embedder | None, chat_model: BaseChatModel | None
) -> ChatResponse:
    if embedder is None or chat_model is None:
        raise AnswerUnavailable()
    user_id = user.id  # the agent ends transactions: read what is needed before
    history: list[dict[str, str]] = []
    if request.thread_id is None:
        thread_id, course_id, is_new = uuid.uuid4(), request.course_id, True
    else:
        thread = chat_repository.get_thread(db, request.thread_id, user_id)
        if thread is None:
            raise ThreadNotFound()  # also for the thread of someone else: nothing tells them apart
        thread_id, course_id, is_new = thread.id, thread.course_id, False
        if chat_repository.count_messages(db, thread_id) >= MAX_MESSAGES_PER_THREAD:
            raise ThreadFull()
        history = [
            {"role": message.role, "text": message.content}
            for message in chat_repository.recent_messages(db, thread_id, steps.MAX_HISTORY_MESSAGES)
        ]

    # who asks comes from the token of the request, never from the question or the history
    retriever = MaterialRetriever(db=db, viewer=user, embedder=embedder, course_id=course_id)
    try:
        result = run_agent(retriever, chat_model, request.question, history=history)
    except AnswerError as error:
        logger.error("A question was not answered: %s", error)
        raise AnswerUnavailable() from error  # nothing is saved: a failed question is not part of the conversation

    if result.answer is None:
        reply = result.clarification
    else:
        reply = result.answer.text if result.answer.found else NO_ANSWER_TEXT
    if is_new:
        chat_repository.create_thread(db, thread_id, user_id, course_id)
    chat_repository.add_messages(db, thread_id, [("student", request.question), ("assistant", reply)])
    db.commit()

    sources = []
    if result.answer is not None:
        sources = [
            AnswerSource.model_validate(source.metadata | {"content": source.page_content})
            for source in result.answer.sources
        ]
    return ChatResponse(
        thread_id=thread_id,
        clarification=result.clarification,
        found=result.answer is not None and result.answer.found,
        answer=result.answer.text if result.answer is not None else "",
        sources=sources,
    )


def delete_thread(db: Session, user: User, thread_id: uuid.UUID) -> None:
    if not chat_repository.delete_thread(db, thread_id, user.id):
        raise ThreadNotFound()
    db.commit()
