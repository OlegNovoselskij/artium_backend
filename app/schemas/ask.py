from pydantic import BaseModel, ConfigDict

from app.schemas.search import SearchQuery


class AskRequest(BaseModel):
    question: SearchQuery  # the same limits as a search query: it is searched as it is
    course_id: int | None = None  # none: all the materials the user may read


class AnswerSource(BaseModel):
    """A piece of a lesson material the answer is based on, with its text, so the reader can check the answer."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: int
    content: str
    course_id: int
    course_title: str
    lesson_id: int
    lesson_title: str
    material_id: int
    material_title: str
    page: int | None  # PDF only
    headings: list[str]  # DOCX only


class AskResponse(BaseModel):
    found: bool  # false: the materials the user may read do not answer the question
    answer: str
    sources: list[AnswerSource]
