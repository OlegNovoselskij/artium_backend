"""Messages between the document worker and the OCR Lambda (repository artium-infra, lambdas/ocr_worker).

The two are deployed separately, so this is a contract: a breaking change needs a new version number.
"""

from typing import Literal

from pydantic import BaseModel, model_validator


class ProcessingJob(BaseModel):
    type: Literal["material.process"] = "material.process"
    version: Literal[1] = 1
    material_id: int
    bucket: str
    key: str


class ProcessingResult(BaseModel):
    type: Literal["material.processed"]
    version: Literal[1]
    material_id: int
    key: str
    status: Literal["done", "needs_ocr", "no_text", "skipped", "failed"]
    text_key: str | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def done_has_text(self):
        if self.status == "done" and not self.text_key:
            raise ValueError("a done result must have text_key")
        return self
