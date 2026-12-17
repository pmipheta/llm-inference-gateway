"""Routing, citation-audit and fallback tests for Grounded Auto."""
from __future__ import annotations

from pathlib import Path

from llm_gateway.agents.client import ModelReply
from llm_gateway.agents.grounded_auto import GroundedAutoService
from llm_gateway.agents.knowledge import KnowledgeBase
from llm_gateway.agents.rag import RagAnswer
from llm_gateway.agents.tools import default_tools
from llm_gateway.agents.verified import VerifiedAnswer


class FakeClassifier:
    def __init__(self, family: str, confidence: float = 0.99):
        self.family = family
        self.confidence = confidence

    def predict(self, text: str):
        return self.family, self.confidence


class FakeClient:
    def __init__(self, reply: str = "strong fallback answer"):
        self.reply = reply
        self.calls = []

    def complete(self, messages, tier, *, max_tokens=512, temperature=0.0):
        self.calls.append((tier, messages, max_tokens))
        return ModelReply(text=self.reply, model="fake-strong", tier=tier, latency_ms=2.0,
                          usage={"prompt_tokens": 11, "completion_tokens": 4})


class FakeSolver:
    def __init__(self, math=None, code=None):
        self.math = math
        self.code = code
        self.math_calls = 0
        self.code_calls = 0

    def solve_math(self, problem: str, *, max_tokens: int = 512):
        self.math_calls += 1
        return self.math

    def solve_code_trace(self, prompt: str):
        self.code_calls += 1
        return self.code


class FakeRag:
    def __init__(self, answer: RagAnswer):
        self.answer_obj = answer
        self.calls = []

    def answer(self, question: str, *, max_tokens: int = 384):
        self.calls.append((question, max_tokens))
        return self.answer_obj


def rag_answer(text: str, sources=None) -> RagAnswer:
    return RagAnswer(question="q", answer=text, sources=sources or [{"id": "wiki-photo", "title": "Photosynthesis", "url": "https://example", "score": 1.0}], prompt_tokens=30, completion_tokens=8, latency_ms=5.0)


def test_math_verified_route_uses_tool_answer_without_strong_call():
    solver = FakeSolver(math=VerifiedAnswer("4", True, "math", code="print(4)", attempts=1, latency_ms=5.0))
    client = FakeClient()
    service = GroundedAutoService(client=client, classifier=FakeClassifier("math"), solver=solver)
    result = service.answer("math problem", max_tokens=128)
    assert result.route == "verified_math" and result.verified is True and result.answer == "4"
    assert result.code == "print(4)" and result.task_family == "math"
    assert solver.math_calls == 1 and not client.calls


def test_math_unverified_falls_back_to_always_strong():
    solver = FakeSolver(math=VerifiedAnswer("", False, "math", error="bad code"))
    client = FakeClient("fallback 4")
    service = GroundedAutoService(client=client, classifier=FakeClassifier("math"), solver=solver)
    result = service.answer("math problem", max_tokens=128)
    assert result.route == "strong_fallback" and result.answer == "fallback 4" and result.verified is False
    assert len(client.calls) == 1 and client.calls[0][0] == "strong"


def test_code_with_fence_uses_verified_interpreter():
    solver = FakeSolver(code=VerifiedAnswer("20", True, "code", code="print(20)", attempts=1))
    client = FakeClient()
    service = GroundedAutoService(client=client, classifier=FakeClassifier("code"), solver=solver)
    result = service.answer("What does this print?\n\n```python\nprint(20)\n```", max_tokens=64)
    assert result.route == "verified_code" and result.answer == "20" and result.verified is True
    assert solver.code_calls == 1 and not client.calls


def test_code_without_fence_falls_back_to_strong():
    solver = FakeSolver(code=VerifiedAnswer("20", True, "code"))
    client = FakeClient("generated code answer")
    service = GroundedAutoService(client=client, classifier=FakeClassifier("code"), solver=solver)
    result = service.answer("Write a function to add two numbers.", max_tokens=128)
    assert result.route == "strong_fallback" and result.answer == "generated code answer"
    assert solver.code_calls == 0 and len(client.calls) == 1


def test_knowledge_with_valid_citation_uses_rag():
    rag = FakeRag(rag_answer("Photosynthesis converts light [wiki-photo]."))
    client = FakeClient()
    service = GroundedAutoService(client=client, classifier=FakeClassifier("knowledge"), rag=rag)
    result = service.answer("What is photosynthesis?", max_tokens=512)
    assert result.route == "rag" and result.verified is True
    assert result.citations and result.citations[0]["id"] == "wiki-photo"
    assert rag.calls and not client.calls


def test_knowledge_with_invalid_citation_falls_back_to_strong():
    rag = FakeRag(rag_answer("Photosynthesis is this [wiki-fake]."))
    client = FakeClient("strong answer")
    service = GroundedAutoService(client=client, classifier=FakeClassifier("knowledge"), rag=rag)
    result = service.answer("What is photosynthesis?", max_tokens=512)
    assert result.route == "strong_fallback" and result.answer == "strong answer"
    assert len(client.calls) == 1


def test_knowledge_with_short_token_budget_skips_rag():
    rag = FakeRag(rag_answer("Photosynthesis [wiki-photo]."))
    client = FakeClient("A")
    service = GroundedAutoService(client=client, classifier=FakeClassifier("knowledge"), rag=rag)
    result = service.answer("Multiple choice question", max_tokens=8)
    assert result.route == "strong_fallback" and not rag.calls and len(client.calls) == 1


def test_grounded_qa_with_passage_always_falls_back_to_strong():
    rag = FakeRag(rag_answer("Answer [wiki-photo]."))
    client = FakeClient("passage answer")
    service = GroundedAutoService(client=client, classifier=FakeClassifier("grounded_qa"), rag=rag)
    result = service.answer("Use the passage to answer the question. Passage: some context", max_tokens=512)
    assert result.route == "strong_fallback" and not rag.calls and result.answer == "passage answer"


def test_generic_question_misclassified_as_grounded_qa_can_use_rag():
    rag = FakeRag(rag_answer("Photosynthesis [wiki-photo]."))
    client = FakeClient()
    service = GroundedAutoService(client=client, classifier=FakeClassifier("grounded_qa"), rag=rag)
    result = service.answer("What is photosynthesis?", max_tokens=512)
    assert result.route == "rag" and result.verified is True and rag.calls


def test_insufficient_evidence_answer_falls_back_to_strong():
    rag = FakeRag(rag_answer("The knowledge base does not contain enough information [wiki-photo]."))
    client = FakeClient("strong fallback")
    service = GroundedAutoService(client=client, classifier=FakeClassifier("knowledge"), rag=rag)
    result = service.answer("What is a very obscure fact?", max_tokens=512)
    assert result.route == "strong_fallback" and result.answer == "strong fallback"


def test_knowledge_base_chunking_deduplicates_documents_and_keeps_source_url():
    kb = KnowledgeBase([
        {"id": "doc-a", "title": "Alpha", "url": "https://a", "text": "Alpha bananas are yellow fruit. " * 30},
        {"id": "doc-b", "title": "Beta", "url": "https://b", "text": "Beta rocks are hard."},
    ], chunk_chars=120, overlap_chars=20)
    hits = kb.search_documents("yellow bananas fruit", 3)
    assert hits and hits[0]["doc_id"] == "doc-a" and hits[0]["url"] == "https://a"
    assert len({hit["doc_id"] for hit in hits}) == len(hits)


def test_default_tools_works_without_optional_knowledge_base():
    tools = default_tools(knowledge_path=Path("does-not-exist-kb.jsonl"))
    assert "knowledge_search" not in tools.names()
    assert {"calculator", "python_snippet", "policy_lookup"} <= set(tools.names())
