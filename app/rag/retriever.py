"""Our search in the form LangChain understands: a question goes in, documents come out."""

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from sqlalchemy.orm import Session

from app.models.user import User
from app.schemas.search import SearchRequest
from app.services import search_service


class MaterialRetriever(BaseRetriever):
    """The chunks closest to a question among those the viewer may read.

    One retriever is made for one user in one request: who asks is set here by the code and cannot be changed by
    the text of the question. The search itself, with the access rule, stays in search_service. The session must
    not hold unsaved changes: the search rolls it back before the call to the embedding model.
    """

    db: Session
    viewer: User
    embedder: Any  # an Embedder or None (no key); a Protocol cannot be checked by pydantic
    course_id: int | None = None
    limit: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        request = SearchRequest(query=query, course_id=self.course_id, limit=self.limit)
        found = search_service.search(self.db, self.viewer, request, self.embedder)
        # page_content is the text itself; metadata says where it is from, to show the sources of an answer
        return [
            Document(id=str(chunk.chunk_id), page_content=chunk.content, metadata=chunk.model_dump(exclude={"content"}))
            for chunk in found
        ]
