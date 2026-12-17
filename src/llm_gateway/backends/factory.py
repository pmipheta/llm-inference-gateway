"""Construct concrete backends from configuration."""

from __future__ import annotations

from ..config import BackendSettings
from .base import Backend
from .mock import MockBackend
from .openai_http import OpenAIHTTPBackend


def build_backend(name: str, settings: BackendSettings) -> Backend:
    if settings.type == "mock":
        mock = settings.mock
        return MockBackend(
            name,
            max_inflight=settings.max_inflight,
            latency_ms=mock.latency_ms,
            jitter_ms=mock.jitter_ms,
            token_latency_ms=mock.token_latency_ms,
            output_words=mock.output_words,
            failure_rate=mock.failure_rate,
            seed=mock.seed,
        )
    if settings.openai is None:  # Defensive: validated by config, kept for direct callers.
        raise ValueError(f"Backend {name!r} is missing openai settings")
    return OpenAIHTTPBackend(
        name,
        base_url=settings.openai.base_url,
        api_key_env=settings.openai.api_key_env,
        timeout_s=settings.openai.timeout_s,
        max_inflight=settings.max_inflight,
    )
