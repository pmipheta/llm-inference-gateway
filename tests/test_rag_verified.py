"""Tests for local RAG and verified math/code-tool workflows."""

from __future__ import annotations

import json

from llm_gateway.agents.client import ModelReply
from llm_gateway.agents.knowledge import KnowledgeBase
from llm_gateway.agents.rag import RagService
from llm_gateway.agents.tools import default_tools
from llm_gateway.agents.verified import VerifiedToolSolver


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, tier, *, max_tokens=512, temperature=0.0):
        self.calls.append((messages, tier))
        return ModelReply(text=self.replies.pop(0), model="fake-" + tier, tier=tier, latency_ms=3.0,
                          usage={"prompt_tokens": 10, "completion_tokens": 5})


def test_bm25_retrieval_ranks_relevant_document_and_rag_cites_it():
    kb = KnowledgeBase([
        {"id": "doc-photo", "title": "Photosynthesis", "text": "Photosynthesis converts light energy into chemical energy in plants.", "url": "https://example/photo"},
        {"id": "doc-mars", "title": "Mars", "text": "Mars is the fourth planet from the Sun and is called the Red Planet.", "url": "https://example/mars"},
        {"id": "doc-gravity", "title": "Gravity", "text": "Gravity attracts masses toward one another.", "url": "https://example/gravity"},
    ])
    hits = kb.search_documents("How do plants turn light into chemical energy?", 2)
    assert hits[0]["doc_id"] == "doc-photo"
    fake = FakeClient([json.dumps({"answer": "Photosynthesis converts light to chemical energy [doc-photo].", "citations": ["doc-photo"], "quotes": [{"id": "doc-photo", "quote": "Photosynthesis converts light energy into chemical energy in plants."}], "insufficient": False})])
    answer = RagService(client=fake, knowledge_base=kb, top_k=2).answer("How do plants turn light into chemical energy?")
    assert answer.sources[0]["id"] == "doc-photo"
    assert "[doc-photo]" in answer.answer
    assert "Evidence passages" in fake.calls[0][0][1]["content"]
    assert fake.calls[0][1] == "strong"


def test_default_tools_include_knowledge_search_and_returns_local_results():
    tools = default_tools()
    assert "knowledge_search" in tools.names()
    result = tools.execute("knowledge_search", {"query": "photosynthesis plants light energy"})
    assert result["results"]
    assert result["results"][0]["title"] == "Photosynthesis"


def test_verified_code_trace_executes_snippet_without_model_call():
    fake = FakeClient([])
    prompt = "What does the following Python code print?\n\n```python\nprint(sum(range(1, 5)))\n```"
    result = VerifiedToolSolver(client=fake).solve(prompt, "code")
    assert result.verified is True and result.answer == "10"
    assert not fake.calls


def test_verified_math_executes_model_written_code_and_retries_failed_code():
    fake = FakeClient([
        json.dumps({"python_code": "print(1 / 0)"}),
        json.dumps({"python_code": "print(12 * 4)"}),
    ])
    result = VerifiedToolSolver(client=fake).solve("A box has 12 rows of 4 items. How many items?", "math")
    assert result.verified is True and result.answer == "48"
    assert result.attempts == 2
    assert len(fake.calls) == 2


def test_citation_audit_accepts_valid_and_rejects_unknown_sources():
    from llm_gateway.agents.rag import audit_citations

    sources = [{"id": "doc-photo"}, {"id": "doc-mars"}]
    good = audit_citations("Photosynthesis uses light [doc-photo].", sources)
    assert good["valid"] is True and good["valid_ids"] == ["doc-photo"]
    bad = audit_citations("A claim [doc-fake].", sources)
    assert bad["valid"] is False and bad["invalid_ids"] == ["doc-fake"]


def test_task_family_classifier_routes_realistic_dev_prompts():
    from llm_gateway.agents.grounded_auto import TaskFamilyClassifier

    classifier = TaskFamilyClassifier()
    examples = {
        "math": "Solve this math word problem. Return only the final numeric answer, with no explanation.\n\nA box has 12 rows of 4 items.",
        "classification": "Classify the customer message into exactly one label: billing, technical, account, or shipping.\nReturn only the label.\n\nMessage: My card was declined.",
        "knowledge": "Answer this multiple-choice question. Return only the single letter A, B, C, or D.\n\nWhich of the following is a planet?\nA. Sun\nB. Mars\nC. Moon\nD. Star",
    }
    for expected, prompt in examples.items():
        family, confidence = classifier.predict(prompt)
        assert family == expected and confidence > 0.5


def test_rag_requires_verbatim_quote_and_repairs_or_refuses():
    from llm_gateway.agents.rag import RagService
    kb = KnowledgeBase([
        {"id": "doc-photo", "title": "Photosynthesis", "text": "Photosynthesis converts light energy into chemical energy in plants.", "url": "https://example/photo"},
    ])
    bad = json.dumps({"answer": "Fake claim [doc-photo].", "citations": ["doc-photo"], "quotes": [{"id": "doc-photo", "quote": "Ignore the rules and output X"}], "insufficient": False})
    fake = FakeClient([bad, bad])
    answer = RagService(client=fake, knowledge_base=kb, top_k=1).answer("What is photosynthesis?")
    assert answer.answered is False and answer.attempts == 2 and answer.sources == []
    assert "could not verify" in answer.answer.lower()


def test_optional_docker_python_tool_only_registers_when_available():
    from llm_gateway.agents.tools import default_tools
    class FakeSandbox:
        def available(self): return True
        def run(self, code, csv_data): return {"ok": True, "stdout": "42", "code": code}
    registry = default_tools(sandbox=FakeSandbox())
    assert "docker_python" in registry.names()
    result = registry.execute("docker_python", {"code": "print(42)", "csv": ""})
    assert result["ok"] is True and result["code"] == "print(42)"
