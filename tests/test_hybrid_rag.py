"""Hybrid BM25+dense retrieval and gate tests for Gateway RAG."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from llm_gateway.agents.client import ModelReply
from llm_gateway.agents.hybrid_rag import HybridRetriever, reciprocal_rank_fusion, resolve_hybrid_mode
from llm_gateway.agents.knowledge import KnowledgeBase
from llm_gateway.agents.rag import RagService

DOCS = [
    {"id": "rev", "title": "Revenue", "url": "https://x/rev", "text": "Revenue is total sales before tax."},
    {"id": "refund", "title": "Returns", "url": "https://x/refund", "text": "Customers may request their money back within 30 days."},
    {"id": "ship", "title": "Shipping", "url": "https://x/ship", "text": "Parcels arrive in three days."},
]


class FixedEmbedder:
    def __init__(self, mapping):
        self.mapping = mapping
    def embed_documents(self, texts):
        return np.asarray([self.mapping.get(text, [0.0, 0.0]) for text in texts], dtype=np.float32)
    def embed_query(self, text):
        return np.asarray(self.mapping.get(text, [0.0, 0.0]), dtype=np.float32)


def test_rrf_rewards_consensus():
    out = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])
    assert out[0][0] == "b"
    assert dict(out)["b"] > dict(out)["a"]


def test_hybrid_uses_dense_synonym_when_bm25_has_no_hit():
    kb = KnowledgeBase(DOCS)
    emb = FixedEmbedder({
        "Revenue is total sales before tax.": [1.0, 0.0],
        "Customers may request their money back within 30 days.": [0.0, 1.0],
        "Parcels arrive in three days.": [0.5, 0.5],
        "reimbursement": [0.0, 1.0],
    })
    retriever = HybridRetriever(kb, embedder=emb)
    assert retriever.search("reimbursement", 2, mode="bm25") == []
    dense = retriever.search("reimbursement", 2, mode="dense")
    assert dense[0]["doc_id"] == "refund"
    hybrid = retriever.search("reimbursement", 2, mode="hybrid")
    assert hybrid[0]["doc_id"] == "refund" and "score" in hybrid[0]


def test_resolve_mode_requires_promotion_gate():
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        good = tmp_path / "good.json"
        good.write_text(json.dumps({"promotion_gate_passed": True, "default_retriever": "hybrid"}))
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"promotion_gate_passed": False, "default_retriever": "hybrid"}))
        assert resolve_hybrid_mode(good) == "hybrid"
        assert resolve_hybrid_mode(bad) == "bm25"
        assert resolve_hybrid_mode(tmp_path / "missing.json") == "bm25"


class FakeHybrid:
    def __init__(self):
        self.calls = []
    def search(self, query, k=5, *, mode="hybrid"):
        self.calls.append((query, k, mode))
        return [{"id": "rev#0", "doc_id": "rev", "title": "Revenue", "url": "https://x/rev", "text": "Revenue is total sales before tax.", "score": 0.03}]


class FakeClient:
    def __init__(self):
        self.calls = []
    def complete(self, messages, tier, *, max_tokens=512, temperature=0.0):
        self.calls.append((messages, tier))
        return ModelReply(text=json.dumps({"answer": "Revenue is total sales before tax [rev].", "citations": ["rev"], "quotes": [{"id": "rev", "quote": "Revenue is total sales before tax."}], "insufficient": False}), model="fake", tier=tier, latency_ms=1.0,
                          usage={"prompt_tokens": 10, "completion_tokens": 5})


def test_rag_service_uses_hybrid_when_gate_mode_hybrid():
    kb = KnowledgeBase(DOCS)
    hybrid = FakeHybrid()
    service = RagService(client=FakeClient(), knowledge_base=kb, top_k=2, retrieval_mode="hybrid", hybrid_retriever=hybrid)
    answer = service.answer("What is revenue?")
    assert hybrid.calls == [("What is revenue?", 2, "hybrid")]
    assert answer.sources[0]["id"] == "rev" and answer.retrieval_mode == "hybrid"
    assert "Evidence passages" in service.client.calls[0][0][1]["content"]


def test_rag_service_bm25_never_calls_hybrid():
    kb = KnowledgeBase(DOCS)
    hybrid = FakeHybrid()
    service = RagService(client=FakeClient(), knowledge_base=kb, top_k=2, retrieval_mode="bm25", hybrid_retriever=hybrid)
    answer = service.answer("What is revenue?")
    assert hybrid.calls == [] and answer.retrieval_mode == "bm25"
