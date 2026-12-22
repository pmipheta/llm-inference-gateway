"""Uploaded-document RAG: persistent per-collection store and query service."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agents.client import GatewayModelClient, ModelClient
from .agents.hybrid_rag import HybridRetriever, SentenceTransformerEmbedder
from .agents.knowledge import KnowledgeBase
from .agents.rag import RagService

ALLOWED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_DOCUMENTS_PER_COLLECTION = 50
MAX_PDF_PAGES = 100
CHUNK_CHARS = 500
CHUNK_OVERLAP = 80
COLLECTION_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


class DocumentError(ValueError):
    """User-facing document upload/RAG error."""


def validate_collection(collection: str) -> str:
    if not collection or not COLLECTION_RE.fullmatch(collection):
        raise DocumentError("collection must be 1-48 letters, digits, hyphens or underscores")
    return collection


def extract_pages(filename: str, content: bytes) -> list[tuple[int | None, str]]:
    """Return [(page_number_or_None, text)] from a text or PDF document."""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise DocumentError("Only .md, .markdown, .txt and .pdf documents are supported.")
    if not content:
        raise DocumentError("The uploaded document is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DocumentError("Document is too large (maximum 10 MB).")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise DocumentError("PDF support requires the pypdf package.") from exc
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted and not reader.decrypt(""):
                raise DocumentError("This PDF is password protected and cannot be read.")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise DocumentError(f"PDF has too many pages (maximum {MAX_PDF_PAGES}).")
            pages = []
            for number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    pages.append((number, text))
        except DocumentError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DocumentError(f"Could not read PDF: {exc}") from exc
        if not pages:
            raise DocumentError("No selectable text found in PDF. Scanned/image-only PDFs need OCR and are not supported.")
        return pages
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise DocumentError("Could not decode the document.") from exc
    if not text.strip():
        raise DocumentError("The document is empty.")
    return [(None, text)]


def chunk_text(text: str, *, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + max_chars)
        if end < len(normalized):
            cut = normalized.rfind(". ", start + max_chars // 2, end)
            if cut > start:
                end = cut + 1
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _public(doc: dict[str, Any]) -> dict[str, Any]:
    return {"id": doc["id"], "collection": doc["collection"], "filename": doc["filename"], "title": doc["title"],
            "pages": doc["pages"], "chunk_count": len(doc["chunks"]), "char_count": doc["char_count"], "added_at": doc["added_at"]}


class DocumentStore:
    def __init__(self, root: str | Path | None = None):
        if root is None:
            root = os.getenv("GATEWAY_DOCUMENTS_DIR") or (Path(__file__).resolve().parents[2] / "data" / "documents")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, collection: str) -> Path:
        return self.root / (validate_collection(collection) + ".json")

    def _load(self, collection: str) -> list[dict[str, Any]]:
        path = self._path(collection)
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8")).get("documents", [])

    def _save(self, collection: str, docs: list[dict[str, Any]]) -> None:
        path = self._path(collection)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"collection": collection, "documents": docs}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def add_document(self, collection: str, filename: str, content: bytes, title: str | None = None) -> dict[str, Any]:
        collection = validate_collection(collection)
        filename = Path(filename or "document.txt").name[:160]
        pages = extract_pages(filename, content)
        chunks: list[dict[str, Any]] = []
        char_count = 0
        for page_number, text in pages:
            char_count += len(text)
            for piece in chunk_text(text):
                chunks.append({"text": piece, "page": page_number})
        if not chunks:
            raise DocumentError("The document has no readable text.")
        digest = hashlib.sha256(content).hexdigest()
        with self._lock:
            docs = self._load(collection)
            for existing in docs:
                existing_digest = existing.get("sha256") or hashlib.sha256("\n".join(c["text"] for c in existing["chunks"]).encode("utf-8")).hexdigest()
                if existing_digest == digest or (existing["filename"] == filename and [c["text"] for c in existing["chunks"]] == [c["text"] for c in chunks]):
                    return {**_public(existing), "duplicate": True}
            if len(docs) >= MAX_DOCUMENTS_PER_COLLECTION:
                raise DocumentError(f"Maximum {MAX_DOCUMENTS_PER_COLLECTION} documents per collection.")
            doc_id = "doc-" + uuid.uuid4().hex[:12]
            doc = {"id": doc_id, "collection": collection, "filename": filename, "title": (title or Path(filename).stem).strip()[:120] or doc_id,
                   "sha256": digest, "added_at": datetime.now(UTC).isoformat(), "pages": len(pages), "char_count": char_count, "chunks": chunks}
            docs.append(doc)
            self._save(collection, docs)
            return _public(doc)

    def list_documents(self, collection: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if collection is not None:
                return [_public(doc) for doc in self._load(validate_collection(collection))]
            docs = []
            for path in sorted(self.root.glob("*.json")):
                try:
                    docs.extend(_public(doc) for doc in json.loads(path.read_text(encoding="utf-8")).get("documents", []))
                except (OSError, ValueError):
                    continue
            return docs

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
            raise DocumentError("Invalid document id.")
        with self._lock:
            for path in sorted(self.root.glob("*.json")):
                try:
                    docs = json.loads(path.read_text(encoding="utf-8")).get("documents", [])
                except (OSError, ValueError):
                    continue
                for index, doc in enumerate(docs):
                    if doc.get("id") == doc_id:
                        docs.pop(index)
                        tmp = path.with_suffix(".json.tmp")
                        tmp.write_text(json.dumps({"collection": doc["collection"], "documents": docs}, ensure_ascii=False), encoding="utf-8")
                        os.replace(tmp, path)
                        return _public(doc)
        raise DocumentError(f"Document {doc_id!r} was not found.")

    def knowledge_documents(self, collection: str) -> list[dict[str, str]]:
        docs = self._load(validate_collection(collection))
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for doc in docs:
            signature = doc.get("sha256") or hashlib.sha256("\n".join(c["text"] for c in doc["chunks"]).encode("utf-8")).hexdigest()
            if signature in seen:
                continue
            seen.add(signature)
            for index, chunk in enumerate(doc["chunks"]):
                page = chunk.get("page")
                title = doc["filename"] + (f" (page {page})" if page else "")
                out.append({"id": f"{doc['id']}-c{index}", "title": title,
                            "url": f"upload://{collection}/{doc['filename']}" + (f"#page={page}" if page else ""),
                            "text": chunk["text"]})
        return out


class DocumentRagService:
    def __init__(self, store: DocumentStore | None = None, client: ModelClient | None = None, embedder: Any | None = None):
        self.store = store or DocumentStore()
        self.client = client or GatewayModelClient()
        self.embedder = embedder or SentenceTransformerEmbedder()
        self._cache: dict[str, tuple[tuple[str, ...], KnowledgeBase, HybridRetriever]] = {}

    def _index(self, collection: str) -> tuple[KnowledgeBase, HybridRetriever]:
        docs = self.store.knowledge_documents(collection)
        if not docs:
            raise DocumentError(f"No documents found in collection {collection!r}. Upload a .md, .txt or .pdf first.")
        signature = tuple(item["id"] for item in docs)
        cached = self._cache.get(collection)
        if cached and cached[0] == signature:
            return cached[1], cached[2]
        kb = KnowledgeBase(docs)
        retriever = HybridRetriever(kb, embedder=self.embedder)
        self._cache[collection] = (signature, kb, retriever)
        return kb, retriever

    def answer(self, collection: str, question: str, *, top_k: int = 5, max_tokens: int = 768):
        collection = validate_collection(collection)
        kb, retriever = self._index(collection)
        rag = RagService(client=self.client, knowledge_base=kb, top_k=max(1, min(10, top_k)), retrieval_mode="hybrid", hybrid_retriever=retriever)
        result = rag.answer(question, max_tokens=max_tokens)
        if not result.answered:
            documents = self.store.list_documents(collection)
            names = ", ".join(d["filename"] for d in documents[:8])
            result.answer = (
                f"I searched {len(documents)} uploaded document(s) in collection '{collection}' ({names}) "
                "but did not find enough evidence to answer that question. "
                "Try asking about a specific fact or passage in the document."
            )
        return result
