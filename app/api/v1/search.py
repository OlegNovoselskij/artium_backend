from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependency import get_current_user, get_search_embedder, limit_by_user
from app.embeddings import Embedder
from app.models.user import User
from app.schemas.search import FoundChunk, SearchRequest
from app.services import search_service

router = APIRouter(tags=["search"])


# POST: the question of a user must not end up in URLs and access logs
@router.post(
    "/search",
    response_model=list[FoundChunk],
    # every search is a paid call to the provider
    dependencies=[Depends(limit_by_user("search", limit=60, window_seconds=3600))],
)
def search_materials(
    data: SearchRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    embedder: Embedder | None = Depends(get_search_embedder),
):
    """The pieces of lesson materials closest in meaning to the query, only from lessons the user may open.
    The nearest ones are returned even when nothing is really about the query."""
    return search_service.search(db, user, data, embedder)
