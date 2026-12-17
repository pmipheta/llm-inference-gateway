"""Tests for graders, dataset integrity, routing training, and the evaluation harness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from llm_gateway.evaluation.dataset import load_jsonl
from llm_gateway.evaluation.graders import (
    extract_last_number,
    grade_response,
    normalize_code_output,
    parse_json_object,
)
from llm_gateway.evaluation.harness import evaluate_item, run_evaluation
from llm_gateway.evaluation.metrics import bootstrap_accuracy_ci, summarize_records
from llm_gateway.router_train import train_router
from llm_gateway.routing import LearnedRouter

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts" / "_unit_tmp"


def fresh_dir(name: str) -> Path:
    path = WORK / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def grade(grader, expected, content, **extra):
    item = {"grader": grader, "expected": expected, **extra}
    return grade_response(item, content)


def test_json_fields_grader_accepts_fences_and_python_literal_fallback_and_rejects_mismatch():
    expected = {"order_id": "ORD-1", "refund_amount": 23.4, "recommend": True}
    exact = '{"order_id": "ORD-1", "refund_amount": 23.40, "recommend": true}'
    assert grade("json_fields", expected, exact).correct is True
    fenced = "\n```json\n" + exact + "\n```\n"
    assert grade("json_fields", expected, fenced).correct is True
    prefixed = "Here is the result: " + exact + " Thanks!"
    assert grade("json_fields", expected, prefixed).correct is True
    python_literal = "{'order_id': 'ORD-1', 'refund_amount': 23.4, 'recommend': True}"
    result = grade("json_fields", expected, python_literal)
    assert result.correct is True and result.detail.startswith("python_literal")
    mismatch = grade("json_fields", expected, '{"order_id": "ORD-1", "refund_amount": 99, "recommend": true}')
    assert mismatch.correct is False and "mismatched" in mismatch.detail
    missing = grade("json_fields", expected, '{"order_id": "ORD-1"}')
    assert missing.correct is False and "missing" in missing.detail
    extra = grade("json_fields", expected, exact[:-1] + ', "extra": 1}')
    assert extra.correct is False and "extra" in extra.detail
    assert grade("json_fields", expected, "not json at all").correct is False
    assert parse_json_object("prefix {broken")[0] is None


def test_json_fields_type_strictness_for_booleans_and_strings():
    expected = {"flag": True, "name": "Ada"}
    assert grade("json_fields", expected, '{"flag": 1, "name": "Ada"}').correct is False
    assert grade("json_fields", expected, '{"flag": true, "name": "ada"}').correct is True
    assert grade("json_fields", expected, '{"flag": false, "name": "Ada"}').correct is False


def test_label_grader_exact_last_mention_and_missing():
    allowed = ["billing", "technical", "account", "shipping"]
    assert grade("label", "billing", "Billing", allowed=allowed).correct is True
    assert grade("label", "technical", "The issue is technical, not billing.", allowed=allowed).correct is True
    assert grade("label", "billing", "The issue is technical, not billing.", allowed=allowed).correct is False
    assert grade("label", "shipping", "I have no idea.", allowed=allowed).correct is False


def test_number_grader_handles_currency_commas_negatives_and_last_number():
    assert extract_last_number("The answer is $1,234.50.") == 1234.5
    assert extract_last_number("temperature -7 degrees") == -7.0
    assert extract_last_number("first 3 then 17") == 17.0
    assert extract_last_number("no digits here") is None
    assert grade("number", 23.4, "23.40").correct is True
    assert grade("number", 54, "The total is $54.").correct is True
    assert grade("number", 54, "I think 55").correct is False
    assert grade("number", 54, "fifty four").correct is False


def test_short_text_grader_is_normalized_and_allows_yes_no_prefix():
    assert grade("short_text", {"acceptable": ["10:15 a.m.", "10:15 am"]}, "10:15 AM").correct is True
    assert grade("short_text", {"acceptable": ["Room 204", "204"]}, "The answer is Room 204.").correct is True
    assert grade("short_text", {"acceptable": ["No"]}, "No, because the item is final sale.").correct is True
    assert grade("short_text", {"acceptable": ["Yes"]}, "No").correct is False
    assert grade("short_text", {"acceptable": ["Mateo"]}, "Priya").correct is False


def test_exact_grader_and_code_output_normalization():
    assert normalize_code_output("```\n42\n```") == "42"
    assert normalize_code_output('"yawetag"') == "yawetag"
    assert normalize_code_output("42.") == "42"
    assert grade("exact", "yawetag", "yawetag").correct is True
    assert grade("exact", "yawetag", "Yawetag").correct is False
    assert grade("exact", "42", "The answer is 42").correct is False
    with pytest.raises(ValueError):
        grade("unknown_grader", "x", "x")


def test_dataset_files_manifest_counts_and_uniqueness():
    manifest = json.loads((ROOT / "eval" / "datasets" / "manifest.json").read_text(encoding="utf-8"))
    all_items = []
    for split in ["dev", "test"]:
        path = ROOT / "eval" / "datasets" / f"{split}.jsonl"
        items = load_jsonl(path)
        all_items.extend(items)
        assert len(items) == manifest["splits"][split]["count"] == 100
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["splits"][split]["sha256"]
        counts = {}
        for item in items:
            assert item["split"] == split
            counts[item["category"]] = counts.get(item["category"], 0) + 1
            assert item["difficulty"] in {"easy", "hard"}
            assert 1 <= item["max_tokens"] <= 128
            assert len(item["messages"]) == 1 and item["messages"][0]["role"] == "user"
        assert counts == {"extraction": 20, "classification": 20, "grounded_qa": 20, "math": 20, "code": 20}
    ids = [item["id"] for item in all_items]
    prompts = [item["messages"][0]["content"] for item in all_items]
    assert len(ids) == len(set(ids)) == 200
    assert len(prompts) == len(set(prompts)) == 200
    assert {item["category"] for item in all_items} == {"extraction", "classification", "grounded_qa", "math", "code"}


def test_every_dataset_item_accepts_its_ground_truth_and_rejects_an_obvious_wrong_answer():
    for path in [ROOT / "eval" / "datasets" / "dev.jsonl", ROOT / "eval" / "datasets" / "test.jsonl"]:
        for item in load_jsonl(path):
            grader, expected = item["grader"], item["expected"]
            if grader == "json_fields":
                gold = json.dumps(expected)
                wrong = json.dumps({key: ("wrong" if isinstance(value, str) else (not value if isinstance(value, bool) else value + 1)) for key, value in expected.items()})
            elif grader == "label":
                gold = expected
                wrong = next(label for label in item["allowed"] if label != expected)
            elif grader == "number":
                gold = str(expected)
                wrong = str(float(expected) + 999)
            elif grader == "short_text":
                gold = expected["acceptable"][0]
                wrong = "zzz-invalid-zzz"
            else:
                gold = str(expected)
                wrong = str(expected) + "-invalid"
            assert grade_response(item, gold).correct is True, (item["id"], gold)
            assert grade_response(item, wrong).correct is False, (item["id"], wrong)


def test_bootstrap_ci_and_summary_metrics():
    assert bootstrap_accuracy_ci([]) is None
    ci = bootstrap_accuracy_ci([True] * 80 + [False] * 20)
    assert ci is not None and ci[0] <= 0.8 <= ci[1]
    records = [
        {
            "id": "a", "category": "math", "difficulty": "easy", "correct": True, "error": None, "latency_ms": 100.0,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "served_model": "small",
            "gateway": {"tier": "small", "backend_latency_ms": 90.0, "estimated_cost_usd": 0.001, "cost_basis": "compute_time", "cache": "bypass"},
        },
        {
            "id": "b", "category": "math", "difficulty": "hard", "correct": False, "error": None, "latency_ms": 300.0,
            "usage": {"prompt_tokens": 12, "completion_tokens": 7}, "served_model": "strong",
            "gateway": {"tier": "strong", "backend_latency_ms": 280.0, "estimated_cost_usd": 0.003, "cost_basis": "compute_time", "cache": "bypass"},
        },
        {
            "id": "c", "category": "code", "difficulty": "hard", "correct": False, "error": "http_503:all_backends_failed",
            "latency_ms": 50.0, "usage": {}, "served_model": None, "gateway": {},
        },
    ]
    summary = summarize_records(records, bootstrap_samples=200)
    assert summary["n_items"] == 3 and summary["correct"] == 1
    assert summary["accuracy"] == pytest.approx(1 / 3)
    assert summary["errors"] == 1 and summary["error_rate"] == pytest.approx(1 / 3)
    assert summary["per_category"]["math"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert summary["per_category"]["code"]["accuracy"] == 0.0
    assert summary["tokens"] == {"prompt_tokens": 22, "completion_tokens": 12, "total_tokens": 34, "avg_prompt_tokens": 22 / 3, "avg_completion_tokens": 4.0}
    assert summary["estimated_cost"]["total_usd"] == pytest.approx(0.004)
    assert summary["estimated_cost"]["per_1k_requests_usd"] == pytest.approx(0.004 / 3 * 1000)
    assert summary["latency_ms"]["median"] == pytest.approx(100.0)
    assert summary["measured_gpu_seconds_per_request"] == pytest.approx((0.09 + 0.28) / 2)


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def test_harness_grades_retries_and_writes_resumable_results():
    workdir = fresh_dir("harness")
    item = {
        "id": "t1", "split": "dev", "category": "math", "difficulty": "easy", "template": "unit",
        "grader": "number", "expected": 42, "messages": [{"role": "user", "content": "What is 40+2?"}], "max_tokens": 16,
    }
    second = {**item, "id": "t2", "expected": 7, "messages": [{"role": "user", "content": "What is 3+4?"}]}
    dataset = _jsonl(workdir / "mini.jsonl", [item, second])
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        payload = json.loads(request.content)
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "busy", "type": "server_error", "code": "all_backends_failed"}})
        content = "42" if "40+2" in payload["messages"][0]["content"] else "7"
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": "fake-small",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
            "gateway": {"tier": "small", "backend_latency_ms": 5.0, "estimated_cost_usd": 0.000001, "cost_basis": "compute_time", "cache": "bypass"},
        })

    client = httpx.Client(transport=httpx.MockTransport(handler))
    output = workdir / "results.jsonl"
    summary = run_evaluation(
        gateway_url="http://gateway.test", dataset_path=dataset, model="small", label="unit",
        output_path=output, summary_path=workdir / "summary.json", retry_backoff_s=0.0, max_attempts=3, client=client,
    )
    assert calls["n"] == 3
    assert summary["accuracy"] == 1.0 and summary["n_items"] == 2
    assert summary["estimated_cost"]["total_usd"] == pytest.approx(0.000002)
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert records[0]["correct"] is True and records[1]["correct"] is True
    assert records[0]["attempts"] == 2 and records[0]["requested_model"] == "small"
    assert json.loads((workdir / "summary.json").read_text(encoding="utf-8"))["accuracy"] == 1.0
    # Resume: nothing should be re-sent.
    before = calls["n"]
    resumed = run_evaluation(
        gateway_url="http://gateway.test", dataset_path=dataset, model="small", label="unit",
        output_path=output, summary_path=workdir / "summary.json", retry_backoff_s=0.0, client=client, resume=True,
    )
    assert calls["n"] == before
    assert resumed["accuracy"] == 1.0
    client.close()


def test_harness_records_permanent_failures_and_malformed_responses():
    item = {
        "id": "bad1", "split": "dev", "category": "math", "difficulty": "easy", "template": "unit",
        "grader": "number", "expected": 42, "messages": [{"role": "user", "content": "What is 40+2?"}], "max_tokens": 16,
    }
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "bad", "type": "invalid_request_error", "code": "bad_request"}})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    record = evaluate_item(item, base_url="http://gateway.test", model="small", run_label="unit", client=client, retry_backoff_s=0.0)
    assert record["correct"] is False and record["error"] == "http_400:bad_request" and record["attempts"] == 1
    client.close()

    def malformed(request):
        return httpx.Response(200, json={"choices": []})
    client = httpx.Client(transport=httpx.MockTransport(malformed))
    record = evaluate_item(item, base_url="http://gateway.test", model="small", run_label="unit", client=client)
    assert record["correct"] is False and record["error"] == "invalid_response:IndexError"
    client.close()


def test_router_training_uses_only_dev_patterns_and_exports_usable_artifact():
    workdir = fresh_dir("router_train")
    items = []
    for index in range(40):
        easy = index < 20
        prompt = f"Extract the field json {index}" if easy else f"Calculate and prove the multi-step math result {index}"
        items.append({
            "id": f"train-{index}", "split": "dev", "category": "extraction" if easy else "math", "difficulty": "easy" if easy else "hard",
            "grader": "number", "expected": 1, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16,
        })
    dataset = _jsonl(workdir / "dev.jsonl", items)
    small_records = []
    strong_records = []
    for index, item in enumerate(items):
        correct_small = index < 20
        small_records.append({
            "id": item["id"], "correct": correct_small, "latency_ms": 12.0,
            "gateway": {"backend_latency_ms": 10.0},
        })
        strong_records.append({"id": item["id"], "correct": True, "latency_ms": 102.0, "gateway": {"backend_latency_ms": 100.0}})
    small_path = _jsonl(workdir / "small.jsonl", small_records)
    strong_path = _jsonl(workdir / "strong.jsonl", strong_records)
    output = workdir / "router.json"
    report_path = workdir / "report.json"
    result = train_router(
        dev_small_path=small_path, dev_strong_path=strong_path, dataset_path=dataset,
        output_path=output, report_path=report_path,
    )
    report, artifact = result["report"], result["artifact"]
    assert artifact["format_version"] == 1
    assert artifact["metadata"]["n_examples"] == 40
    assert artifact["metadata"]["trained_on"] == "dev split only"
    assert report["baselines"]["always_small_accuracy"] == 0.5
    assert report["baselines"]["always_strong_accuracy"] == 1.0
    assert report["selected"]["oof_accuracy"] >= 0.99
    assert report["selected"]["oof_n_small"] == 20
    assert report["selected"]["cost_proxy_reduction_vs_strong"] > 0.4  # 20 cheap + 20 expensive requests
    assert report_path.exists()
    router = LearnedRouter("learned", str(output))
    assert router.route("Extract the field json 99").tier == "small"
    assert router.route("Calculate and prove the multi-step math result 99").tier == "strong"
    # Train only needs dev files; a missing baseline is a clear error rather than silent partial data.
    with pytest.raises(ValueError, match="Missing dev baseline results"):
        train_router(
            dev_small_path=_jsonl(workdir / "small_short.jsonl", small_records[:5]), dev_strong_path=strong_path,
            dataset_path=dataset, output_path=workdir / "never.json",
        )


def test_label_grader_is_case_insensitive_for_uppercase_choices():
    allowed = ["A", "B", "C", "D"]
    assert grade("label", "C", "C", allowed=allowed).correct is True
    assert grade("label", "C", "c", allowed=allowed).correct is True
    assert grade("label", "C", "The answer is C.", allowed=allowed).correct is True
    assert grade("label", "C", "A", allowed=allowed).correct is False


def test_humaneval_execution_grader_accepts_canonical_solution_and_rejects_wrong():
    from llm_gateway.evaluation.code_grader import grade_code_tests

    items = [json.loads(line) for line in (ROOT / "eval" / "datasets" / "real_bench_200.jsonl").read_text(encoding="utf-8").splitlines()]
    item = next(x for x in items if x["grader"] == "code_tests")
    prompt_code = item["messages"][0]["content"].split("with no explanation.\n\n", 1)[1]
    good = grade_code_tests(item["canonical_solution"], prompt_code, item["test_code"], item["entry_point"])
    assert good.correct is True
    bad = grade_code_tests("def " + item["entry_point"] + "(*args, **kwargs):\n    return None", prompt_code, item["test_code"], item["entry_point"])
    assert bad.correct is False
