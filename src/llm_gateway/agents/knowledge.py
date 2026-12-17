"""Local BM25 knowledge retriever for the RAG workflow."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "by", "with", "as", "at", "that", "this", "it", "from", "be", "which", "what", "who", "when", "where", "why", "how"}


def tokens(text: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


@dataclass(slots=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    url: str
    text: str
    position: int


class KnowledgeBase:
    def __init__(self, documents: list[dict[str, Any]], *, chunk_chars: int = 650, overlap_chars: int = 100):
        self.documents = documents
        self.chunks: list[Chunk] = []
        for doc in documents:
            text = " ".join(str(doc["text"]).split())
            start = 0
            position = 0
            while start < len(text):
                end = min(len(text), start + chunk_chars)
                if end < len(text):
                    cut = text.rfind(". ", start + chunk_chars // 2, end)
                    if cut > start:
                        end = cut + 1
                self.chunks.append(Chunk(f"{doc['id']}#{position}", doc["id"], doc["title"], doc.get("url", ""), text[start:end].strip(), position))
                position += 1
                if end >= len(text):
                    break
                start = max(start + 1, end - overlap_chars)
        self._tokenized = [tokens(chunk.text) for chunk in self.chunks]
        self._df: Counter[str] = Counter()
        for doc_tokens in self._tokenized:
            self._df.update(set(doc_tokens))
        self._avgdl = sum(len(t) for t in self._tokenized) / max(1, len(self._tokenized))
        self._n = len(self._tokenized)

    @classmethod
    def from_jsonl(cls, path: str | Path | None = None) -> KnowledgeBase:
        if path is None:
            path = Path(__file__).resolve().parents[3] / "data" / "knowledge_base.jsonl"
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"knowledge base not found: {path}. Run scripts/build_knowledge_base.py")
        documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(documents)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        query_tokens = tokens(query)
        if not query_tokens:
            return []
        scored = []
        k1, b = 1.5, 0.75
        for chunk, chunk_tokens in zip(self.chunks, self._tokenized, strict=True):
            counts = Counter(chunk_tokens)
            dl = len(chunk_tokens)
            score = 0.0
            for term in set(query_tokens):
                freq = counts.get(term, 0)
                if not freq:
                    continue
                denom = freq + k1 * (1 - b + b * dl / max(1.0, self._avgdl))
                score += self._idf(term) * freq * (k1 + 1) / denom
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"id": chunk.id, "doc_id": chunk.doc_id, "title": chunk.title, "url": chunk.url, "text": chunk.text, "score": round(score, 4)}
            for score, chunk in scored[:k]
        ]

    def search_documents(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        """Return up to k distinct documents, best chunk per document."""
        results = self.search(query, k=max(k * 4, 8))
        chosen: list[dict[str, Any]] = []
        seen = set()
        for result in results:
            if result["doc_id"] in seen:
                continue
            seen.add(result["doc_id"])
            chosen.append(result)
            if len(chosen) >= k:
                break
        return chosen
