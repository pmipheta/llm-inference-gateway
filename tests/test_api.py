"""HTTP contract tests for the FastAPI application."""

from __future__ import annotations

import json

from conftest import FakeBackend, make_config
from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.service import GatewayService


def build_client(*, api_keys=None, rpm=None, burst=None):
    config = make_config()
    if api_keys is not None:
        config.server.api_keys = api_keys
    if rpm is not None:
        config.rate_limit.requests_per_minute = rpm
    if burst is not None:
        config.rate_limit.burst = burst
    backends = {"small_backend": FakeBackend("small_backend"), "strong_backend": FakeBackend("strong_backend")}
    service = GatewayService(config, backends=backends)
    app = create_app(service=service)
    return TestClient(app), service, backends


def body(content="Extract the order id.", **extra):
    return {"model": "auto", "messages": [{"role": "user", "content": content}], **extra}


def test_metadata_endpoints_and_chat_cache_flow():
    client, service, backends = build_client()
    with client:
        root = client.get("/").json()
        assert root["name"] == "llm-inference-gateway"
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["tiers"] == ["small", "strong"]
        models = client.get("/v1/models").json()
        ids = {entry["id"] for entry in models["data"]}
        assert {"auto", "small", "strong", "route:rules", "route:always_small", "route:always_strong"} <= ids

        first = client.post("/v1/chat/completions", json=body())
        assert first.status_code == 200
        data = first.json()
        assert data["object"] == "chat.completion"
        assert data["model"] == "fake-small"
        assert data["choices"][0]["message"]["content"] == "answer from fake-small"
        assert data["gateway"]["cache"] == "miss"
        assert first.headers["x-gateway-model"] == "fake-small"
        assert first.headers["x-gateway-cache"] == "miss"
        assert first.headers["x-request-id"].startswith("gw-")

        second = client.post("/v1/chat/completions", json=body())
        assert second.status_code == 200
        assert second.json()["gateway"]["cache"] == "hit"
        assert second.headers["x-gateway-cache"] == "hit"
        assert len(backends["small_backend"].requests) == 1

        bypass = client.post("/v1/chat/completions", json=body(), headers={"x-gateway-no-cache": "true"})
        assert bypass.status_code == 200
        assert bypass.json()["gateway"]["cache"] == "bypass"
        assert len(backends["small_backend"].requests) == 2

        stats = client.get("/admin/stats").json()
        assert stats["metrics"]["requests_by_status"]["ok"] == 3
        assert stats["cache"]["hits"] == 1
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "llm_gateway_requests_total" in metrics.text
        assert 'status="ok"' in metrics.text
        assert service.metrics.inflight == 0
    assert backends["small_backend"].closed is True


def test_streaming_http_response_is_valid_sse_and_reused_from_cache():
    client, _, backends = build_client()
    payload = body("Extract the label.", stream=True)
    with client:
        with client.stream("POST", "/v1/chat/completions", json=payload) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert response.headers["x-gateway-model"] == "fake-small"
            assert response.headers["cache-control"] == "no-cache"
            raw_lines = [line for line in response.iter_lines() if line]
        assert raw_lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[6:]) for line in raw_lines if line.startswith("data: ") and line != "data: [DONE]"]
        text = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk.get("choices"))
        assert text == "answer from fake-small"
        assert chunks[-1]["gateway"]["cache"] == "miss"
        assert chunks[-1]["usage"]["completion_tokens"] == 3

        with client.stream("POST", "/v1/chat/completions", json=payload) as cached:
            assert cached.headers["x-gateway-cache"] == "hit"
            cached_chunks = [json.loads(line[6:]) for line in cached.iter_lines() if line.startswith("data: ") and line != "data: [DONE]"]
        assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in cached_chunks if chunk.get("choices")) == text
        assert cached_chunks[-1]["gateway"]["cache"] == "hit"
        assert len(backends["small_backend"].stream_requests) == 1
        assert client.get("/admin/stats").json()["metrics"]["inflight"] == 0


def test_authentication_when_api_keys_configured():
    client, _, backends = build_client(api_keys=["secret-test-key"])
    with client:
        unauthorized = client.post("/v1/chat/completions", json=body())
        assert unauthorized.status_code == 401
        assert unauthorized.json()["error"]["code"] == "invalid_api_key"
        wrong = client.post("/v1/chat/completions", json=body(), headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401
        assert len(backends["small_backend"].requests) == 0
        assert client.get("/v1/models").status_code == 401
        assert client.get("/health").status_code == 200
        authorized = client.post(
            "/v1/chat/completions", json=body(), headers={"Authorization": "Bearer secret-test-key"}
        )
        assert authorized.status_code == 200
        assert authorized.json()["choices"][0]["message"]["content"] == "answer from fake-small"


def test_validation_and_error_contracts():
    client, _, backends = build_client()
    with client:
        missing = client.post("/v1/chat/completions", json={"model": "auto"})
        assert missing.status_code == 422
        assert missing.json()["error"]["code"] == "validation_error"
        blank = client.post("/v1/chat/completions", json={"model": "auto", "messages": [{"role": "user", "content": "   "}]})
        assert blank.status_code == 422
        multiple = client.post("/v1/chat/completions", json=body(n=2))
        assert multiple.status_code == 422
        unknown = client.post("/v1/chat/completions", json=body(model="not-a-model"))
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "model_not_found"
        too_many = client.post("/v1/chat/completions", json=body(max_tokens=65))
        assert too_many.status_code == 400
        assert too_many.json()["error"]["code"] == "max_tokens_exceeded"
        assert len(backends["small_backend"].requests) == 0
        invalid_json = client.post("/v1/chat/completions", content="{not valid", headers={"content-type": "application/json"})
        assert invalid_json.status_code == 422
        metrics = client.get("/metrics").text
        assert 'llm_gateway_errors_total{code="model_not_found"} 1' in metrics
        assert 'llm_gateway_errors_total{code="max_tokens_exceeded"} 1' in metrics


def test_request_id_echo_and_generation():
    client, _, _ = build_client()
    with client:
        accepted = client.post("/v1/chat/completions", json=body("Extract trace."), headers={"x-request-id": "trace-abc_123"})
        assert accepted.headers["x-request-id"] == "trace-abc_123"
        rejected = client.post("/v1/chat/completions", json=body("Extract trace.", model="missing"), headers={"x-request-id": "bad id!"})
        assert rejected.status_code == 404
        assert rejected.headers["x-request-id"].startswith("gw-")
        assert rejected.headers["x-request-id"] != "bad id!"


def test_rate_limit_http_contract():
    client, service, backends = build_client(rpm=60, burst=1)
    with client:
        first = client.post("/v1/chat/completions", json=body("Extract first."))
        assert first.status_code == 200
        second = client.post("/v1/chat/completions", json=body("Extract second."))
        assert second.status_code == 429
        assert second.json()["error"]["type"] == "rate_limit_error"
        assert second.json()["error"]["code"] == "rate_limit_exceeded"
        assert int(second.headers["retry-after"]) >= 1
        assert second.headers["x-request-id"].startswith("gw-")
        assert len(backends["small_backend"].requests) == 1
        assert service.metrics.rate_limited == 1
        assert "llm_gateway_rate_limited_total 1" in client.get("/metrics").text
        assert client.get("/admin/stats").json()["metrics"]["inflight"] == 0
