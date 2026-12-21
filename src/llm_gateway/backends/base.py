"""Backend interface and normalized completion/stream types."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field


@dataclass(slots=True)
class UsageData:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    @classmethod
    def make(cls, prompt_tokens: int, completion_tokens: int, *, estimated: bool = False) -> UsageData:
        prompt_tokens = max(0, int(prompt_tokens))
        completion_tokens = max(0, int(completion_tokens))
        return cls(prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, estimated)

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class BackendRequest:
    model: str
    messages: list[dict[str, str]]
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 256
    stop: list[str] | None = None
    seed: int | None = None
    stream_options: dict | None = None


@dataclass(slots=True)
class CompletionResult:
    content: str
    finish_reason: str = "stop"
    usage: UsageData = field(default_factory=UsageData)


@dataclass(slots=True)
class StreamEvent:
    content: str | None = None
    finish_reason: str | None = None
    usage: UsageData | None = None


class Backend(ABC):
    """Common interface for HTTP engines, local engines, and test doubles."""

    name: str
    max_inflight: int

    @abstractmethod
    async def complete(self, request: BackendRequest) -> CompletionResult:
        raise NotImplementedError

    @abstractmethod
    def stream(self, request: BackendRequest) -> AsyncIterator[StreamEvent]:
        raise NotImplementedError

    async def start(self) -> None:  # pragma: no cover - lifecycle hook
        return None

    async def aclose(self) -> None:  # pragma: no cover - lifecycle hook
        return None


class Timer:
    """Small monotonic stopwatch used for backend timing."""

    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started
