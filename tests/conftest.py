"""Shared fixtures and controllable fake backends for deterministic tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from llm_gateway.backends.base import Backend, BackendRequest, CompletionResult, StreamEvent, UsageData
from llm_gateway.config import GatewayConfig
from llm_gateway.errors import BackendError, BackendUnavailable


def make_config(**overrides: Any) -> GatewayConfig:
    data: dict[str, Any] = {
        "server": {"api_keys": []},
        "gateway": {
            "default_policy": "rules",
            "default_max_tokens": 32,
            "max_tokens_limit": 64,
            "max_retries": 1,
            "retry_backoff_s": 0.0,
            "queue_timeout_s": 1.0,
            "log_requests": False,
        },
        "cache": {"enabled": True, "ttl_s": 300.0, "max_entries": 64, "cache_temperatures": [0.0]},
        "rate_limit": {"enabled": True, "requests_per_minute": 600, "burst": 60},
        "backends": {
            "small_backend": {"type": "mock", "max_inflight": 4},
            "strong_backend": {"type": "mock", "max_inflight": 4},
        },
        "tiers": {
            "small": {"primary": {"backend": "small_backend", "model": "fake-small"}, "fallback": None},
            "strong": {"primary": {"backend": "strong_backend", "model": "fake-strong"}, "fallback": None},
        },
        "routing": {
            "default_policy": "rules",
            "policies": {
                "rules": {
                    "type": "rules",
                    "default_tier": "small",
                    "rules": [
                        {"name": "math", "tier": "strong", "patterns": [r"\b(calculate|how many|prove)\b"]}
                    ],
                },
                "always_small": {"type": "constant", "tier": "small"},
                "always_strong": {"type": "constant", "tier": "strong"},
            },
        },
        "pricing": {
            "currency": "USD",
            "models": {
                "fake-small": {"input_per_million": 1.0, "output_per_million": 2.0},
                "fake-strong": {"input_per_million": 4.0, "output_per_million": 8.0},
            },
        },
    }
    data.update(overrides)
    return GatewayConfig.model_validate(data)


class FakeBackend(Backend):
    """Deterministic async backend with programmable failures and content."""

    def __init__(
        self,
        name: str = "fake",
        *,
        max_inflight: int = 8,
        delay: float = 0.0,
        fail_complete_times: int = 0,
        fail_stream_open_times: int = 0,
        fail_stream_after_chunks: int | None = None,
        error_factory: Callable[[], BackendError] | None = None,
        content_by_model: dict[str, str] | None = None,
        prompt_tokens: int = 7,
        completion_tokens: int = 3,
    ) -> None:
        super().__init__()
        self.name = name
        self.max_inflight = max_inflight
        self.delay = delay
        self.fail_complete_times = fail_complete_times
        self.fail_stream_open_times = fail_stream_open_times
        self.fail_stream_after_chunks = fail_stream_after_chunks
        self.error_factory = error_factory or (lambda: BackendUnavailable("simulated backend failure"))
        self.content_by_model = content_by_model or {
            "fake-small": "answer from fake-small",
            "fake-strong": "answer from fake-strong",
            "backup-small": "answer from backup-small",
            "backup-strong": "answer from backup-strong",
        }
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.requests: list[BackendRequest] = []
        self.stream_requests: list[BackendRequest] = []
        self.closed = False
        self.concurrent = 0
        self.max_concurrent = 0

    def content(self, model: str) -> str:
        return self.content_by_model.get(model, f"answer from {model}")

    def _usage(self, content: str) -> UsageData:
        return UsageData.make(self.prompt_tokens, len(content.split()), estimated=False)

    async def complete(self, request: BackendRequest) -> CompletionResult:
        self.requests.append(request)
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if len(self.requests) <= self.fail_complete_times:
                raise self.error_factory()
            content = self.content(request.model)
            return CompletionResult(content=content, finish_reason="stop", usage=self._usage(content))
        finally:
            self.concurrent -= 1

    async def stream(self, request: BackendRequest) -> Any:
        self.stream_requests.append(request)
        if len(self.stream_requests) <= self.fail_stream_open_times:
            raise self.error_factory()
        content = self.content(request.model)
        pieces = [content[: len(content) // 2], content[len(content) // 2 :]]
        emitted = 0
        for piece in pieces:
            if self.fail_stream_after_chunks is not None and emitted >= self.fail_stream_after_chunks:
                raise BackendUnavailable("simulated mid-stream failure")
            if piece:
                emitted += 1
                yield StreamEvent(content=piece)
            if self.delay:
                await asyncio.sleep(self.delay)
        yield StreamEvent(usage=self._usage(content))
        yield StreamEvent(finish_reason="stop")

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def fake_backends() -> dict[str, FakeBackend]:
    return {"small_backend": FakeBackend("small_backend"), "strong_backend": FakeBackend("strong_backend")}
