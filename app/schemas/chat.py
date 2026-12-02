import uuid

from pydantic import BaseModel, model_validator

from app.schemas.ask import AnswerSource, SearchQuery


class ChatRequest(BaseModel):
    question: SearchQuery
    thread_id: uuid.UUID | None = None  # none: start a new conversation
    course_id: int | None = None  # only for a new conversation; a continued one keeps its course

    @model_validator(mode="after")
    def course_only_for_new_conversation(self):
        if self.thread_id is not None and self.course_id is not None:
            raise ValueError("course_id can be set only when a conversation starts")
        return self


class ChatResponse(BaseModel):
    thread_id: uuid.UUID  # send it back with the next message
    clarification: str  # not empty: the agent asks this instead of answering, reply to it in the next message
    found: bool  # false: the materials the user may read do not answer the question
    answer: str
    sources: list[AnswerSource]
