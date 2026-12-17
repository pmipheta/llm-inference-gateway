"""Unit tests for the planner -> workers -> reviewer agent layer (no network)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from llm_gateway.agents.client import ModelReply
from llm_gateway.agents.feedback import export_feedback
from llm_gateway.agents.orchestrator import AgentOrchestrator, parse_json_object
from llm_gateway.agents.store import AgentStore
from llm_gateway.agents.tools import ToolError, default_tools, safe_calculate, safe_python_snippet


def plan_json(steps):
    return json.dumps({"summary": "test plan", "steps": steps})


def worker_json(contract_id, result="answer", used_tools=None, tool_requests=None):
    return json.dumps(
        {
            "contract_id": contract_id,
            "status": "done",
            "summary": "worker finished",
            "result": result,
            "evidence": ["test evidence"],
            "confidence": 0.9,
            "open_questions": [],
            "tool_requests": tool_requests or [],
            "used_tools": used_tools or [],
        }
    )


def review_json(approved=True, score=1.0, final="42", feedback=""):
    return json.dumps(
        {"approved": approved, "score": score, "failed_criteria": [] if approved else ["needs work"], "feedback": feedback, "final_answer": final}
    )


class ScriptedClient:
    """Replies by role; worker templates receive the real contract_id."""

    def __init__(self, planner, workers, reviewers):
        self.planner = list(planner)
        self.workers = list(workers)
        self.reviewers = list(reviewers)
        self.calls = []

    def complete(self, messages, tier, *, max_tokens=512, temperature=0.0):
        system = messages[0]["content"]
        self.calls.append((tier, system[:30]))
        if "You are the planner" in system:
            text = self.planner.pop(0)
        elif "You are a worker agent" in system:
            user = messages[1]["content"]
            start = user.index("CONTRACT:\n") + len("CONTRACT:\n")
            end = user.index("\n\nOriginal task:")
            contract = json.loads(user[start:end])
            template = self.workers.pop(0)
            text = template.replace('"contract_id": "{}"', '"contract_id": "' + contract["contract_id"] + '"')
        elif "You are a strict independent reviewer" in system:
            text = self.reviewers.pop(0)
        else:
            raise AssertionError("unknown prompt role")
        return ModelReply(text=text, model="fake-" + tier, tier=tier, latency_ms=5.0, usage={"prompt_tokens": 20, "completion_tokens": 10})


def make_orchestrator(client, directory):
    store = AgentStore(Path(directory) / "runs.sqlite3")
    return AgentOrchestrator(client=client, store=store), store


def test_tools_are_safe_and_policy_lookup_works():
    assert safe_calculate("17 * 3 + 2") == 53.0
    assert safe_calculate("sqrt(81)") == 9.0
    for bad in ["__import__('os').system('echo hi')", "open('secret.txt')", "2 ** 10000", "1/0", "x + 1"]:
        try:
            safe_calculate(bad)
        except (ToolError, ZeroDivisionError):
            pass
        else:
            raise AssertionError(f"unsafe expression accepted: {bad}")
    tools = default_tools()
    output = tools.execute("policy_lookup", {"query": "duplicate billing charge refund"})
    assert output["matches"]
    assert output["matches"][0]["topic"] in {"billing", "privacy", "tone"}
    try:
        tools.execute("shell", {"cmd": "dir"})
    except ToolError:
        pass
    else:
        raise AssertionError("unknown tool was allowed")


def test_parse_json_handles_code_fences_and_preamble():
    assert parse_json_object("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert parse_json_object("Here is the result: {\"a\": 2} thanks") == {"a": 2}


def test_orchestrator_happy_path_logs_steps_and_memory():
    client = ScriptedClient(
        [plan_json([{"id": "s1", "objective": "solve arithmetic", "tier": "strong", "expected_output": "number"}])],
        [worker_json("{}", result="42")],
        [review_json(final="42")],
    )
    with tempfile.TemporaryDirectory() as directory:
        orchestrator, store = make_orchestrator(client, directory)
        run = orchestrator.run("What is 6 times 7? Return only the number.", task_type="math")
        assert run.status == "approved" and run.approved and run.final_answer == "42"
        assert run.attempts == 1
        assert run.plan is not None and run.plan.steps[0].tier == "strong"
        assert run.prompt_tokens > 0 and run.completion_tokens > 0
        record = store.get_run(run.run_id)
        assert record is not None and record["status"] == "approved"
        assert [step["kind"] for step in record["steps"]] == ["plan", "worker", "review"]
        summary = store.summary()
        assert summary["runs"] == 1 and summary["approved"] == 1 and summary["memories"] == 1
        memories = store.search_memories("What is 6 times 7? Return only the number.", "math")
        assert memories and memories[0]["run_id"] == run.run_id


def test_orchestrator_retries_after_reviewer_rejection_with_bound():
    client = ScriptedClient(
        [plan_json([{"id": "s1", "objective": "answer", "tier": "medium", "expected_output": "answer"}])],
        [worker_json("{}", result="wrong"), worker_json("{}", result="42")],
        [review_json(False, 0.4, "wrong", "Correct the arithmetic."), review_json(True, 1.0, "42")],
    )
    with tempfile.TemporaryDirectory() as directory:
        orchestrator, store = make_orchestrator(client, directory)
        run = orchestrator.run("Compute 6 times 7. Return only the number.", memory_enabled=False)
        assert run.status == "approved" and run.final_answer == "42"
        assert run.attempts == 2
        assert len(run.worker_results) == 1
        assert store.summary()["runs"] == 1


def test_orchestrator_executes_allowed_tool_once_and_records_usage():
    client = ScriptedClient(
        [plan_json([{"id": "s1", "objective": "calculate 17 times 3", "tier": "medium", "expected_output": "number", "allowed_tools": ["calculator"]}])],
        [
            worker_json("{}", result=None, tool_requests=[{"name": "calculator", "arguments": {"expression": "17 * 3"}}]),
            worker_json("{}", result="51", used_tools=["calculator"]),
        ],
        [review_json(final="51")],
    )
    with tempfile.TemporaryDirectory() as directory:
        orchestrator, store = make_orchestrator(client, directory)
        run = orchestrator.run("What is 17 times 3? Return only the number.", memory_enabled=False)
        assert run.status == "approved" and run.final_answer == "51"
        assert run.worker_results[0].used_tools == ["calculator"]
        worker_calls = [tier for tier, system in client.calls if system.startswith("You are a worker agent")]
        assert worker_calls and set(worker_calls) == {"strong"}
        assert run.worker_results[0].result == "51"


def test_orchestrator_records_failure_when_worker_never_returns_valid_json():
    client = ScriptedClient(
        [plan_json([{"id": "s1", "objective": "answer", "tier": "strong", "expected_output": "answer"}])],
        ["not json at all", "still not json"],
        [review_json(False, 0.0, "", "Worker failed.")],
    )
    with tempfile.TemporaryDirectory() as directory:
        store = AgentStore(Path(directory) / "runs.sqlite3")
        orchestrator = AgentOrchestrator(client=client, store=store, max_review_rounds=0)
        run = orchestrator.run("Return the number 42.", memory_enabled=False)
        assert run.status == "rejected" and not run.approved
        assert run.worker_results[0].status == "failed"
        record = store.get_run(run.run_id)
        assert any(step["status"] == "failed" for step in record["steps"])


def test_store_feedback_rows_include_completed_runs():
    client = ScriptedClient(
        [plan_json([{"id": "s1", "objective": "answer", "tier": "strong", "expected_output": "answer"}])],
        [worker_json("{}", result="42")],
        [review_json(final="42")],
    )
    with tempfile.TemporaryDirectory() as directory:
        orchestrator, store = make_orchestrator(client, directory)
        run = orchestrator.run("What is 42? Return only the number.", memory_enabled=False)
        rows = store.feedback_rows()
        assert len(rows) == 1 and rows[0]["run_id"] == run.run_id and rows[0]["approved"] == 1
        assert json.loads(rows[0]["tiers_used_json"]) == ["strong"]


def test_feedback_export_is_gated_until_enough_verified_runs():
    client = ScriptedClient(
        [plan_json([{"id": "s1", "objective": "answer", "tier": "strong", "expected_output": "answer"}])],
        [worker_json("{}", result="42")],
        [review_json(final="42")],
    )
    with tempfile.TemporaryDirectory() as directory:
        orchestrator, store = make_orchestrator(client, directory)
        orchestrator.run("What is 42? Return only the number.", memory_enabled=False)
        output = Path(directory) / "feedback.jsonl"
        report = export_feedback(store, output)
        assert report["total_exported"] == 1
        assert report["single_worker_tier"] == 1
        assert report["approved_single_tier"] == 1
        assert report["readiness"]["ready_to_retrain"] is False
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["tier"] == "strong" and rows[0]["approved"] is True


def test_restricted_python_snippet_supports_code_tasks_and_blocks_unsafe_constructs():
    assert safe_python_snippet("s = 'gateway'\nprint(s[::-1])")["stdout"] == "yawetag"
    assert safe_python_snippet("print(sum(x*x for x in range(1, 6)))")["stdout"] == "55"
    assert safe_python_snippet("def f(x):\n    return x*3 if x%2==0 else x+5\nprint(f(8))")["stdout"] == "24"
    assert safe_python_snippet("s = \\u0027gateway\\u0027\\nprint(s[::-1])")["stdout"] == "yawetag"
    for bad in ["import os\nprint(os.listdir())", "print(open('x').read())", "while True: pass", "print(().__class__)"]:
        try:
            safe_python_snippet(bad)
        except ToolError:
            pass
        else:
            raise AssertionError(f"unsafe snippet accepted: {bad}")
