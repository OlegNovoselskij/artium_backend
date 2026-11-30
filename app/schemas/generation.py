from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.quiz import QuestionIn, QuestionType

Topic = Annotated[str, Field(min_length=1, max_length=200)]


class DraftTerm(BaseModel):
    term: str = Field(min_length=1, max_length=200)
    definition: str = Field(min_length=1, max_length=1000)


class DraftOption(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    is_correct: bool


class DraftQuestion(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    question_type: QuestionType
    options: list[DraftOption] = Field(max_length=10)
    explanation: str = Field(min_length=1, max_length=2000)

    def to_question(self) -> QuestionIn:
        return QuestionIn.model_validate(self.model_dump())

    @model_validator(mode="after")
    def fits_the_quiz_rules(self):
        # the same rules as for a question a teacher writes by hand, so an approval can't fail on them
        self.to_question()
        return self


class StudyPackDraft(BaseModel):
    """What the backend accepts from the Lambda. It does not trust that the Lambda has checked it."""

    summary: str = Field(min_length=1, max_length=3000)
    topics: list[Topic] = Field(min_length=1, max_length=10)
    terms: list[DraftTerm] = Field(max_length=20)
    questions: list[DraftQuestion] = Field(min_length=1, max_length=10)


class ApproveRequest(BaseModel):
    # positions in content.questions, starting from 0: only the chosen questions reach the quiz
    question_indexes: list[Annotated[int, Field(ge=0)]] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def no_repeats(self):
        if len(set(self.question_indexes)) != len(self.question_indexes):
            raise ValueError("question_indexes must not repeat")
        return self


class GenerationSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    material_id: int
    status: str
    error: str | None
    created_at: datetime
    status_updated_at: datetime
    reviewed_at: datetime | None


class GenerationOut(GenerationSummaryOut):
    content: StudyPackDraft | None
    model: str | None
    prompt_version: int | None
    input_tokens: int | None
    output_tokens: int | None
    approved_question_ids: list[int] | None
