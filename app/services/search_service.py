import logging

from sqlalchemy.orm import Session

from app.embeddings import Embedder, EmbeddingError
from app.exceptions import SearchUnavailable
from app.models.user import User
from app.repository import search_repository, user_repository
from app.schemas.search import FoundChunk, SearchRequest

logger = logging.getLogger(__name__)


def search(db: Session, viewer: User, request: SearchRequest, embedder: Embedder | None) -> list[FoundChunk]:
    if embedder is None:
        raise SearchUnavailable()
    viewer_id = viewer.id
    db.rollback()  # the request to the model takes time: don't hold a transaction and a connection during it
    try:
        embedded = embedder.embed([request.query])
    except EmbeddingError as error:
        logger.error("Search query was not embedded: %s", error)
        raise SearchUnavailable() from error
    # read again: the role or the account may have changed meanwhile
    viewer = user_repository.get_by_id(db, viewer_id)
    if viewer is None:
        return []
    rows = search_repository.nearest_chunks(
        db, viewer, embedded.vectors[0], embedder.model, request.limit, request.course_id
    )
    # the text of the query is not logged: it is the user's
    logger.info("Search: %s result(s), %s tokens", len(rows), embedded.tokens)
    return [FoundChunk.model_validate(row) for row in rows]
