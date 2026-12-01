from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SearchQuery = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]


class SearchRequest(BaseModel):
    query: SearchQuery
    course_id: int | None = None  # none: all the materials the user may read
    limit: int = Field(default=5, ge=1, le=20)


class FoundChunk(BaseModel):
    """A piece of a lesson material that is close to the query, with what is needed to show the source."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: int
    content: str
    distance: float  # cosine distance: 0 is the same direction, smaller is closer
    course_id: int
    course_title: str
    lesson_id: int
    lesson_title: str
    material_id: int
    material_title: str
    page: int | None  # PDF only
    headings: list[str]  # DOCX only
