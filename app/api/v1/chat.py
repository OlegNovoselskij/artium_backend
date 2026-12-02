import uuid

from fastapi import APIRouter, Depends, Response, status
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependency import get_answer_model, get_current_user, get_search_embedder, limit_by_user
from app.embeddings import Embedder
from app.models.user import User
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import chat_service

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    # one message takes 3 to 5 calls of the model, a question of /ask takes one
    dependencies=[Depends(limit_by_user("chat", limit=20, window_seconds=3600))],
)
def chat_about_materials(
    data: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    embedder: Embedder | None = Depends(get_search_embedder),
    chat_model: BaseChatModel | None = Depends(get_answer_model),
):
    """A conversation with an agent that searches the lessons the user may open, tries another wording when the
    first search finds nothing, and asks back when the question is too vague. Send `thread_id` of the previous
    reply to continue. The answer can be wrong: check it with the sources."""
    return chat_service.chat(db, user, data, embedder, chat_model)


@router.delete("/chat/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    thread_id: uuid.UUID, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> Response:
    """Deletes the conversation with all its messages."""
    chat_service.delete_thread(db, user, thread_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
