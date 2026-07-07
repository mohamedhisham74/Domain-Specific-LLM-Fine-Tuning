from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)


class GenerationParams(BaseModel):
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)


class GenerateRequest(GenerationParams):
    prompt: str = Field(..., min_length=1, description="A single user question.")


class ChatRequest(GenerationParams):
    messages: list[Message] = Field(..., min_length=1)


class GenerateResponse(BaseModel):
    response: str
    model: str
    adapter: str | None
    usage: dict[str, int]


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    model: str
    adapter: str | None
    device: str
