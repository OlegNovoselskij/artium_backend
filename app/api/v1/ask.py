from fastapi import APIRouter, Depends
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependency import get_answer_model, get_current_user, get_search_embedder, limit_by_user
from app.embeddings import Embedder
from app.models.user import User
from app.schemas.ask import AskRequest, AskResponse
from app.services import answer_service

router = APIRouter(tags=["ask"])


# POST: the question of a user must not end up in URLs and access logs
@router.post(
    "/ask",
    response_model=AskResponse,
    # an answer costs much more than a search, so the limit is lower
    dependencies=[Depends(limit_by_user("ask", limit=20, window_seconds=3600))],
)
def ask_about_materials(
    data: AskRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    embedder: Embedder | None = Depends(get_search_embedder),
    chat_model: BaseChatModel | None = Depends(get_answer_model),
):
    """An answer written by a model only from the lessons the user may open, with the pieces it is based on.
    `found` is false when they do not answer the question. The answer can be wrong: check it with the sources."""
    return answer_service.ask(db, user, data, embedder, chat_model)
