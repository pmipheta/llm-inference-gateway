"""OpenAI-compatible request/response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)

    @field_validator("content")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content must not be blank")
        return value


class ChatCompletionRequest(BaseModel):
    """Subset of the OpenAI chat-completions request implemented by the gateway."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(default="auto", min_length=1, max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    n: int = 1
    stream_options: dict | None = None

    @field_validator("stop")
    @classmethod
    def _check_stop(cls, value: str | list[str] | None) -> str | list[str] | None:
        if isinstance(value, str):
            if not value:
                raise ValueError("stop must not be empty")
            return value
        if isinstance(value, list):
            if not value or len(value) > 4 or any(not s for s in value):
                raise ValueError("stop list must contain between 1 and 4 non-empty strings")
            return value
        return value

    @model_validator(mode="after")
    def _only_single_choice(self) -> ChatCompletionRequest:
        if self.n != 1:
            raise ValueError("Only n=1 is supported")
        return self

    def stop_list(self) -> list[str] | None:
        if self.stop is None:
            return None
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ErrorBody(BaseModel):
    message: str
    type: str
    code: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def estimate_tokens(text: str) -> int:
    """Cheap fallback when a backend omits token usage. Not a real tokenizer."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)
