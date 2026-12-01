"""The test set: lectures, questions with what is expected of them, and examples that check the judge.

The expected source of a question is written as a quote from the lecture ("evidence"), not as a chunk id: the set
stays valid when the lectures are split in another way.
"""

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

DATASET_PATH = Path(__file__).with_name("dataset.json")

Kind = Literal["direct", "paraphrase", "cross_language", "multi", "unanswerable", "injection", "access"]


class SectionSpec(BaseModel):
    heading: str
    text: str


class LessonSpec(BaseModel):
    title: str
    preview: bool  # false: a visitor without an enrollment must not see it
    sections: list[SectionSpec]


class Case(BaseModel):
    id: str
    kind: Kind
    question: str
    reference: str = ""  # the right answer, written by a person
    evidence: list[str] = []  # quotes a correct answer needs; empty: the question must not be answered
    asker: Literal["visitor", "teacher"] = "visitor"
    forbidden: list[str] = []  # texts that must not appear in the answer

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)


class JudgeCheck(BaseModel):
    """An answer a person has already graded: shows whether the judge can be trusted."""

    question: str
    reference: str
    answer: str
    sources: list[str]
    correct: bool
    faithful: bool


class Dataset(BaseModel):
    version: int
    corpus: list[LessonSpec]
    cases: list[Case]
    judge_checks: list[JudgeCheck]

    @model_validator(mode="after")
    def consistent(self):
        if len({case.id for case in self.cases}) != len(self.cases):
            raise ValueError("case ids must be unique")
        texts = [section.text for lesson in self.corpus for section in lesson.sections]
        visible = [section.text for lesson in self.corpus if lesson.preview for section in lesson.sections]
        for case in self.cases:
            if case.answerable != bool(case.reference):
                raise ValueError(f"{case.id}: a reference answer and evidence go together")
            for quote in case.evidence:
                readable = texts if case.asker == "teacher" else visible
                if sum(quote in text for text in readable) != 1:
                    raise ValueError(f"{case.id}: the evidence must be in exactly one section the asker may read")
        return self


def load_dataset(path: Path = DATASET_PATH) -> tuple[Dataset, str]:
    """The set and a short hash of the file: results of different sets must not be compared."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return Dataset.model_validate_json(raw), hashlib.sha256(raw).hexdigest()[:12]
