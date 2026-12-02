from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.quiz.graph import QUESTIONS

Index = Annotated[int, Field(ge=0)]


class DecisionIn(BaseModel):
    """The answer of the teacher. Indexes are the ones of the questions in the draft."""

    round: int = Field(ge=1)  # the round of the draft the teacher has seen: a decision for an old draft is refused
    reject: bool = False
    approved: list[Index] = Field(default_factory=list, max_length=QUESTIONS)
    comments: dict[Index, Annotated[str, Field(max_length=1000)]] = Field(default_factory=dict, max_length=QUESTIONS)

    @model_validator(mode="after")
    def consistent(self):
        if len(set(self.approved)) != len(self.approved):
            raise ValueError("approved must not repeat")
        if set(self.approved) & set(self.comments):
            raise ValueError("a question is either approved or has a comment")
        return self


class DraftOptionOut(BaseModel):
    text: str
    is_correct: bool


class DraftQuestionOut(BaseModel):
    index: int
    topic: str
    section: str
    text: str
    options: list[DraftOptionOut]
    explanation: str
    quote: str


class DraftOut(BaseModel):
    round: int
    last_round: bool  # the comments of this round are not carried out: nobody will be asked again
    approved_count: int
    questions: list[DraftQuestionOut]


class QuizRunSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    material_id: int
    status: str
    error: str | None
    rounds: int
    created_at: datetime
    status_updated_at: datetime
    reviewed_at: datetime | None


class QuizRunOut(QuizRunSummaryOut):
    draft: DraftOut | None  # only while the run waits for the teacher
    model: str | None
    input_tokens: int
    output_tokens: int
    approved_question_ids: list[int] | None

    @classmethod
    def from_run(cls, run) -> "QuizRunOut":
        out = cls.model_validate(run)
        if run.status != "awaiting_review":  # an old draft is not shown: it is not what anybody decides on now
            out.draft = None
        return out
