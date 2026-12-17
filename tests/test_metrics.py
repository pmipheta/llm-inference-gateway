import json

from llm_gateway.backends.base import UsageData
from llm_gateway.metrics import MetricsRegistry


def test_metrics_record_success_and_render_prometheus():
    metrics = MetricsRegistry()
    metrics.inflight_started()
    metrics.record_cache_lookup("miss")
    metrics.record_success(
        tier="small",
        model="qwen-small",
        latency_s=0.25,
        usage=UsageData.make(10, 20),
        cost_usd=0.0001,
        fallback_used=False,
        cache_hit=False,
        ttft_s=0.1,
    )
    metrics.record_success(
        tier="small", model="qwen-small", latency_s=0.001, usage=UsageData.make(10, 20),
        cost_usd=0.0, fallback_used=False, cache_hit=True, account_usage=False,
    )
    metrics.record_failure(code="backend_timeout", route="strong", model="qwen-strong", latency_s=1.0)
    metrics.record_rate_limited()
    metrics.inflight_finished()
    text = metrics.prometheus_text()
    assert 'llm_gateway_requests_total{fallback="false",model="qwen-small",route="small",status="ok"} 2' in text
    assert 'llm_gateway_requests_total{fallback="false",model="qwen-strong",route="strong",status="error"} 1' in text
    assert 'llm_gateway_tokens_total{direction="input",model="qwen-small"} 10' in text
    assert 'llm_gateway_tokens_total{direction="output",model="qwen-small"} 20' in text
    assert "llm_gateway_rate_limited_total 1" in text
    assert "llm_gateway_request_duration_seconds_count 3" in text
    assert "llm_gateway_ttft_seconds_count 1" in text
    assert 'llm_gateway_errors_total{code="backend_timeout"} 1' in text
    assert "llm_gateway_inflight_requests 0" in text
    snapshot = metrics.snapshot()
    assert snapshot["requests_by_status"] == {"ok": 2, "error": 1}
    assert snapshot["tokens_total"] == {"input": 10, "output": 20}
    json.dumps(snapshot)  # snapshot remains JSON-serializable


def test_prometheus_label_escaping():
    metrics = MetricsRegistry()
    metrics.record_failure(code='bad"code\\x', route="r")
    text = metrics.prometheus_text()
    assert 'llm_gateway_errors_total{code="bad\\"code\\\\x"} 1' in text


def test_histogram_quantiles_and_empty_summary():
    metrics = MetricsRegistry()
    assert metrics.request_duration.summary()["mean_s"] is None
    for value in [0.01, 0.02, 0.4, 2.0, 7.0]:
        metrics.record_duration(value)
    summary = metrics.request_duration.summary()
    assert summary["count"] == 5
    assert summary["sum_s"] == 9.43
    assert summary["approx_p50_s"] == 0.5
    assert summary["approx_p95_s"] == 10.0
    assert summary["max_s"] == 7.0
