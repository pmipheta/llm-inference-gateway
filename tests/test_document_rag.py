"""Uploaded-document RAG: persistence, PDF extraction, API and evidence checks."""
from __future__ import annotations

import io
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest
from conftest import FakeBackend, make_config
from fastapi.testclient import TestClient

from llm_gateway.agents.client import ModelReply
from llm_gateway.app import create_app
from llm_gateway.documents import DocumentError, DocumentRagService, DocumentStore, extract_pages
from llm_gateway.service import GatewayService

WORDS = ["refund", "days", "shipping", "policy", "revenue"]


class BagEmbedder:
    def _vector(self, text):
        low = (text or "").lower()
        return np.asarray([float(low.count(word)) for word in WORDS] + [1.0], dtype=np.float32)

    def embed_documents(self, texts):
        return np.asarray([self._vector(t) for t in texts], dtype=np.float32)

    def embed_query(self, text):
        return self._vector(text)


class EvidenceClient:
    def complete(self, messages, tier, *, max_tokens=512, temperature=0.0):
        content = next(m["content"] for m in messages if m["role"] == "user")
        match = re.search(r"\[([^\]]+)\] [^\n]+\n(.+?)(?:\n\n|\nQuestion:|$)", content, re.S)
        assert match, "RAG evidence prompt did not contain a chunk id"
        cid, quote = match.group(1), match.group(2).strip()[:300]
        return ModelReply(text=json.dumps({"answer": f"Policy evidence: {quote[:80]} [{cid}].", "citations": [cid],
                                           "quotes": [{"id": cid, "quote": quote}], "insufficient": False}),
                          model="fake", tier=tier, latency_ms=1.0, usage={"prompt_tokens": 20, "completion_tokens": 10})


def text_pdf(text: str) -> bytes:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    escape = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(("BT /F1 12 Tf 20 200 Td (" + escape + ") Tj ET").encode("latin-1"))
    page[NameObject("/Contents")] = stream
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_upload_list_query_delete_and_cache_invalidation():
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp))
        client = EvidenceClient()
        service = DocumentRagService(store, client=client, embedder=BagEmbedder())
        doc = store.add_document("finance", "refund_policy.md", b"Refund policy: customers may request a refund within 30 days. Shipping is free on all orders.")
        assert doc["collection"] == "finance" and doc["chunk_count"] >= 1
        assert store.list_documents("finance")[0]["filename"] == "refund_policy.md"
        result = service.answer("finance", "What is the refund window?")
        assert result.answered is True and result.sources and result.retrieval_mode == "hybrid"
        assert result.sources[0]["title"].startswith("refund_policy.md")
        assert "Refund" in result.answer and "refund_policy" not in result.answer or result.sources[0]["id"] in result.answer
        removed = store.delete_document(doc["id"])
        assert removed["id"] == doc["id"] and store.list_documents("finance") == []
        try:
            service.answer("finance", "What is the refund window?")
        except DocumentError as exc:
            assert "No documents" in str(exc)
        else:
            raise AssertionError("query after delete should fail")


def test_pdf_upload_preserves_page_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp))
        pdf = text_pdf("Refund policy allows returns within 30 days.")
        pages = extract_pages("policy.pdf", pdf)
        assert len(pages) == 1 and pages[0][0] == 1 and "30 days" in pages[0][1]
        doc = store.add_document("finance", "policy.pdf", pdf)
        assert doc["pages"] == 1 and doc["chunk_count"] == 1
        chunks = store.knowledge_documents("finance")
        assert chunks[0]["title"] == "policy.pdf (page 1)" and "30 days" in chunks[0]["text"]


def test_document_validation_rejects_bad_collection_type_and_empty():
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp))
        for collection, filename, content in [("../bad", "a.md", b"hello"), ("ok", "a.exe", b"hello"), ("ok", "a.md", b"   ")]:
            try:
                store.add_document(collection, filename, content)
            except DocumentError:
                pass
            else:
                raise AssertionError("invalid upload should fail")


def test_document_api_upload_query_and_delete():
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp))
        docs = DocumentRagService(store, client=EvidenceClient(), embedder=BagEmbedder())
        config = make_config()
        service = GatewayService(config, backends={"small_backend": FakeBackend("small_backend"), "strong_backend": FakeBackend("strong_backend")})
        app = create_app(service=service, document_service=docs)
        with TestClient(app) as client:
            uploaded = client.post("/v1/documents", files={"file": ("refund.md", b"Refund policy: customers may request a refund within 30 days. Shipping is free.", "text/markdown")}, data={"collection": "finance"})
            assert uploaded.status_code == 200, uploaded.text
            doc_id = uploaded.json()["document"]["id"]
            listed = client.get("/v1/documents", params={"collection": "finance"}).json()
            assert listed["documents"][0]["id"] == doc_id
            answer = client.post("/v1/rag/query", json={"collection": "finance", "question": "What is the refund window?"})
            assert answer.status_code == 200, answer.text
            data = answer.json()
            assert data["answered"] is True and data["sources"] and data["collection"] == "finance"
            assert data["sources"][0]["id"] in data["answer"]
            deleted = client.delete("/v1/documents/" + doc_id)
            assert deleted.status_code == 200
            missing = client.post("/v1/rag/query", json={"collection": "finance", "question": "Refund?"})
            assert missing.status_code == 404


def test_demo_ui_has_auto_document_mode():
    html = (Path(__file__).resolve().parents[1] / "src" / "llm_gateway" / "static" / "demo.html").read_text(encoding="utf-8")
    assert 'id="docUpload"' in html and 'id="docFile"' in html
    assert "const coll='default'" in html and "/v1/rag/query" in html and "uploaded docs ·" in html
    assert "documents loaded · no model call" in html
    assert "if(dd.answered)" in html and "try{ const res=await fetch('/v1/chat/completions'" in html
    for removed in ('id="answerMode"', 'id="docAsk"', 'id="docCollection"', 'id="docAnswer"', 'Ask docs'):
        assert removed not in html


def test_duplicate_upload_and_nested_quote_json_rejected():
    from llm_gateway.agents.rag import _extract_json
    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp))
        a = store.add_document("resume", "resume.md", b"Python, Docker, FastAPI and LLM serving experience.")
        b = store.add_document("resume", "resume.md", b"Python, Docker, FastAPI and LLM serving experience.")
        assert b["id"] == a["id"] and b.get("duplicate") is True
        assert len(store.knowledge_documents("resume")) == a["chunk_count"]
    with pytest.raises(ValueError):
        _extract_json('{"id": "doc-x-c0", "quote": "a nested quote object"}')


def test_quote_spanning_adjacent_cited_chunks_is_accepted():
    from llm_gateway.agents.knowledge import KnowledgeBase
    from llm_gateway.agents.rag import RagService

    with tempfile.TemporaryDirectory() as tmp:
        store = DocumentStore(Path(tmp))
        store.add_document("resume", "resume.txt", ("Python data engineering skills and Docker experience. " * 40).encode())
        docs = store.knowledge_documents("resume")
        assert len(docs) >= 2
        normalized = [re.sub(r"\s+", " ", d["text"]).strip().casefold() for d in docs[:2]]
        combined = normalized[0]
        for piece in normalized[1:]:
            overlap = 0
            for size in range(min(len(combined), len(piece)), 19, -1):
                if combined.endswith(piece[:size]):
                    overlap = size
                    break
            combined += piece[overlap:]
        hits = [{"id": d["id"], "doc_id": d["id"], "title": d["title"], "url": d["url"], "text": d["text"], "score": 0.03} for d in docs[:2]]

        class Retriever:
            def search(self, query, k=5, *, mode="hybrid"):
                return hits

        class MergedClient:
            def complete(self, messages, tier, *, max_tokens=512, temperature=0.0):
                payload = {"answer": f"Skills include Python [{docs[0]['id']}]", "citations": [docs[0]["id"], docs[1]["id"]],
                           "quotes": [{"id": docs[0]["id"], "quote": combined}], "insufficient": False}
                return ModelReply(text=json.dumps(payload), model="fake", tier=tier, latency_ms=1.0)

        service = RagService(client=MergedClient(), knowledge_base=KnowledgeBase(docs), top_k=2, retrieval_mode="hybrid", hybrid_retriever=Retriever())
        result = service.answer("What skills are listed?")
        assert result.answered is True and result.attempts == 1
