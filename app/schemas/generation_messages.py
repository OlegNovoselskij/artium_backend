"""Contract between the backend and the LLM Lambda (repository artium-infra, lambdas/llm_worker).

Two messages go through SQS, and the result itself is a JSON object in S3. The two sides are
deployed separately, so a breaking change needs a new version number.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GenerationJob(BaseModel):
    type: Literal["material.generate"] = "material.generate"
    version: Literal[2] = 2
    request_id: str
    material_id: int
    bucket: str
    text_key: str


class GenerationResult(BaseModel):
    type: Literal["material.generated"]
    version: Literal[2]
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    material_id: int
    text_key: str
    status: Literal["done", "failed"]
    result_key: str
    reason: str | None = None
    prompt_version: int
    model: str


class Usage(BaseModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class GenerationOutcome(BaseModel):
    """The object in S3. The pack is checked separately, by app/schemas/generation.py."""

    model_config = ConfigDict(extra="ignore")

    status: Literal["done", "failed"]
    text_key: str
    reason: str | None = None
    pack: dict | None = None
    usage: Usage | None = None
