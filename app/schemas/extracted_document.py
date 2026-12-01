"""The .extracted.json file written by the text extraction Lambda (lambdas/ocr_worker in the infra repository)."""

from typing import Literal

from pydantic import BaseModel, Field


class ExtractedSection(BaseModel):
    page: int | None = Field(default=None, ge=1)
    headings: list[str]
    text: str


class ExtractedDocument(BaseModel):
    # A new version of the file must fail loudly, not be read the old way
    version: Literal[1]
    format: Literal["pdf", "docx", "txt"]
    sections: list[ExtractedSection]
