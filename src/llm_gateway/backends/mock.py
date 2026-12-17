"""Deterministic simulated backend for tests, demos, and load-test development.

These outputs are intentionally fake. Never present mock quality or latency as real-model
results; the gateway marks every response from this backend with backend_type="mock".
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator

from ..errors import BackendUnavailable
from ..schemas import estimate_tokens
from .base import Backend, BackendRequest, CompletionResult, StreamEvent, UsageData


class MockBackend(Backend):
    def __init__(
        self,
        name: str,
        *,
        max_inflight: int = 8,
        latency_ms: float = 80.0,
        jitter_ms: float = 20.0,
        token_latency_ms: float = 2.0,
        output_words: int = 24,
        failure_rate: float = 0.0,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.name = name
        self.max_inflight = max_inflight
        self.latency_s = latency_ms / 1000.0
        self.jitter_s = jitter_ms / 1000.0
        self.token_latency_s = token_latency_ms / 1000.0
        self.output_words = output_words
        self.failure_rate = failure_rate
        self._rng = random.Random(seed)
        self.simulated = True

    def _plan(self, request: BackendRequest) -> tuple[str, list[str], UsageData]:
        words = max(1, min(self.output_words, request.max_tokens))
        if self.failure_rate >= 1.0 or (self.failure_rate > 0 and self._rng.random() < self.failure_rate):
            raise BackendUnavailable(f"Simulated transient failure from backend {self.name!r}")
        last_user = next((m["content"] for m in reversed(request.messages) if m["role"] == "user"), "")
        seed_words = [w for w in last_user.split()[:4] if w.strip()] or ["request"]
        content_words = [f"[simulated:{request.model}]", *seed_words]
        filler = ["simulated", "gateway", "response", "for", "local", "load", "testing"]
        while len(content_words) < words:
            content_words.append(filler[(len(content_words) - 2) % len(filler)])
        content_words = content_words[:words]
        content = " ".join(content_words)
        prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in request.messages)
        usage = UsageData.make(prompt_tokens, len(content_words), estimated=True)
        return content, content_words, usage

    def _delay(self) -> float:
        return max(0.0, self.latency_s + (self._rng.random() * 2 - 1) * self.jitter_s)

    async def complete(self, request: BackendRequest) -> CompletionResult:
        content, words, usage = self._plan(request)
        await asyncio.sleep(self._delay() + len(words) * self.token_latency_s)
        return CompletionResult(content=content, finish_reason="stop", usage=usage)

    async def stream(self, request: BackendRequest) -> AsyncIterator[StreamEvent]:
        content, words, usage = self._plan(request)
        await asyncio.sleep(self._delay())
        for index, word in enumerate(words):
            if index:
                await asyncio.sleep(self.token_latency_s)
            yield StreamEvent(content=(" " if index else "") + word)
        yield StreamEvent(usage=usage)
        yield StreamEvent(finish_reason="stop")
