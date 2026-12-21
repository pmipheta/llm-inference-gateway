import json

import httpx
import pytest

from llm_gateway.backends.base import BackendRequest
from llm_gateway.backends.mock import MockBackend
from llm_gateway.backends.openai_http import OpenAIHTTPBackend
from llm_gateway.errors import BackendError, BackendProtocolError, BackendTimeout, BackendUnavailable


def request(model="test-model", **overrides):
    values = dict(model=model, messages=[{"role": "user", "content": "hello"}], max_tokens=16)
    values.update(overrides)
    return BackendRequest(**values)


@pytest.mark.asyncio
async def test_http_complete_success_and_payload():
    captured = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["json"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "id": "x", "model": "test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello back"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1/", timeout_s=5, transport=httpx.MockTransport(handler))
    result = await backend.complete(request(temperature=0.2, stop=["END"], seed=3))
    assert captured["url"] == "http://engine.test/v1/chat/completions"
    assert captured["json"]["stream"] is False
    assert captured["json"]["model"] == "test-model"
    assert captured["json"]["stop"] == ["END"]
    assert captured["json"]["seed"] == 3
    assert result.content == "hello back"
    assert result.finish_reason == "stop"
    assert result.usage.prompt_tokens == 10 and result.usage.completion_tokens == 5 and result.usage.total_tokens == 15
    assert result.usage.estimated is False
    await backend.aclose()


@pytest.mark.asyncio
async def test_http_complete_estimates_usage_when_omitted():
    def handler(req):
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "12345678"}, "finish_reason": "stop"}]})

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(handler))
    result = await backend.complete(request(messages=[{"role": "user", "content": "abcdefgh"}]))
    assert result.usage.estimated is True
    assert result.usage.prompt_tokens == 2
    assert result.usage.completion_tokens == 2
    await backend.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "error_type", "retryable", "mapped_status"),
    [
        (500, BackendUnavailable, True, 503),
        (429, BackendUnavailable, True, 503),
        (504, BackendTimeout, True, 504),
        (400, BackendError, False, 400),
        (404, BackendError, False, 502),
    ],
)
async def test_http_error_mapping(status, error_type, retryable, mapped_status):
    def handler(req):
        return httpx.Response(status, text="upstream failure details")

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(handler))
    with pytest.raises(error_type) as info:
        await backend.complete(request())
    assert info.value.retryable is retryable
    assert info.value.status_code == mapped_status
    assert info.value.upstream_status == status
    await backend.aclose()


@pytest.mark.asyncio
async def test_http_complete_timeout_and_connection_errors():
    def timeout_handler(req):
        raise httpx.ReadTimeout("too slow", request=req)

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(BackendTimeout):
        await backend.complete(request())
    await backend.aclose()

    def connect_handler(req):
        raise httpx.ConnectError("refused", request=req)

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(connect_handler))
    with pytest.raises(BackendUnavailable):
        await backend.complete(request())
    await backend.aclose()


@pytest.mark.asyncio
async def test_http_complete_rejects_malformed_response():
    def handler(req):
        return httpx.Response(200, json={"choices": []})

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(handler))
    with pytest.raises(BackendProtocolError):
        await backend.complete(request())
    await backend.aclose()


@pytest.mark.asyncio
async def test_http_stream_parses_sse_usage_and_finish():
    seen_payload = {}

    def handler(req):
        seen_payload.update(json.loads(req.content))
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}},
        ]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(handler))
    events = [event async for event in backend.stream(request(temperature=0.0, stream_options={"include_usage": True}))]
    assert seen_payload["stream"] is True
    assert seen_payload["stream_options"] == {"include_usage": True}
    assert "".join(event.content or "" for event in events) == "Hello world"
    usage_events = [event.usage for event in events if event.usage is not None]
    assert len(usage_events) == 1 and usage_events[0].completion_tokens == 2
    assert [event.finish_reason for event in events if event.finish_reason is not None] == ["stop"]
    await backend.aclose()


@pytest.mark.asyncio
async def test_http_stream_maps_http_error_and_error_chunk():
    def http_error(req):
        return httpx.Response(503, text="overloaded")

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(http_error))
    with pytest.raises(BackendUnavailable):
        _ = [event async for event in backend.stream(request())]
    await backend.aclose()

    def error_chunk(req):
        body = 'data: {"error": {"message": "generation exploded"}}\n\n'
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    backend = OpenAIHTTPBackend("engine", base_url="http://engine.test/v1", transport=httpx.MockTransport(error_chunk))
    with pytest.raises(BackendError, match="generation exploded"):
        _ = [event async for event in backend.stream(request())]
    await backend.aclose()


@pytest.mark.asyncio
async def test_mock_backend_is_deterministic_and_simulated():
    backend = MockBackend("demo", latency_ms=0, jitter_ms=0, token_latency_ms=0, output_words=6, seed=1)
    result = await backend.complete(request(model="sim-small"))
    assert result.content.startswith("[simulated:sim-small]")
    assert result.usage.estimated is True
    chunks = [event.content or "" async for event in backend.stream(request(model="sim-small"))]
    assert "".join(chunks) == result.content
    assert backend.simulated is True


@pytest.mark.asyncio
async def test_mock_backend_failure_injection():
    backend = MockBackend("demo", latency_ms=0, jitter_ms=0, token_latency_ms=0, failure_rate=1.0)
    with pytest.raises(BackendUnavailable, match="Simulated transient failure"):
        await backend.complete(request())
