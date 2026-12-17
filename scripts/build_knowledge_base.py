"""Build a local public knowledge base from Wikipedia intro extracts.

The KB is a snapshot for reproducible local RAG demos/evaluation. Attribution and
source URLs are stored with every document. Wikipedia text is CC BY-SA 4.0.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "knowledge_base.jsonl"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "llm-inference-gateway-rag-demo/1.0 (local educational project)"
TOPICS = [
    "Photosynthesis", "Cellular respiration", "DNA", "Mitochondrion", "Evolution", "Plate tectonics",
    "Atom", "Electron", "Periodic table", "Chemical bond", "Thermodynamics", "Gravity", "Black hole",
    "Solar System", "Mars", "Moon", "Water", "Carbon dioxide", "Climate change", "Renewable energy",
    "Electricity", "Magnetism", "Light", "Sound", "Quantum mechanics", "General relativity",
    "Newton's laws of motion", "Speed of light", "Human genome", "Immune system", "Vaccine", "Neuron",
    "Brain", "Heart", "Diabetes", "Cancer", "World War II", "Roman Empire", "Ancient Egypt",
    "French Revolution", "Industrial Revolution", "Cold War", "United Nations", "European Union",
    "Silk Road", "Renaissance", "Age of Enlightenment", "American Civil War", "Byzantine Empire",
    "Ottoman Empire", "Nile", "Amazon River", "Mount Everest", "Pacific Ocean", "Sahara", "Australia",
    "Canada", "Japan", "India", "Democracy", "Computer", "Internet", "Artificial intelligence",
    "Machine learning", "Cryptography", "Algorithm", "Binary number", "Python (programming language)",
    "Operating system", "Database", "Cloud computing", "Quantum computing", "Supply and demand",
    "Inflation", "Gross domestic product", "Bitcoin", "Blockchain", "Central bank", "Interest",
    "William Shakespeare", "Leonardo da Vinci", "Ludwig van Beethoven", "Wolfgang Amadeus Mozart",
    "Impressionism", "Jazz", "Association football", "Olympic Games", "Buddhism", "Christianity", "Islam",
    "Hinduism", "English language", "Spanish language",
]


def slug(title: str) -> str:
    return "wiki-" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def main() -> None:
    docs = []
    seen_titles = set()
    for start in range(0, len(TOPICS), 20):
        batch = TOPICS[start:start + 20]
        params = {
            "action": "query", "prop": "extracts", "explaintext": 1, "exintro": 1, "redirects": 1,
            "format": "json", "titles": "|".join(batch), "exlimit": "max",
        }
        response = requests.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
        response.raise_for_status()
        pages = response.json()["query"]["pages"]
        for page in pages.values():
            title = page.get("title")
            text = (page.get("extract") or "").strip()
            if not title or not text or title in seen_titles:
                continue
            seen_titles.add(title)
            docs.append({
                "id": slug(title), "title": title, "text": text,
                "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                "source": "Wikipedia intro extract", "license": "CC BY-SA 4.0",
            })
        time.sleep(0.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs), encoding="utf-8", newline="\n")
    manifest = {
        "name": "wikipedia_intro_knowledge_base", "documents": len(docs), "topics_requested": len(TOPICS),
        "total_chars": sum(len(d["text"]) for d in docs), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "source": API, "license": "Wikipedia text CC BY-SA 4.0", "retrieved_at": "2026-12-17",
        "note": "Local snapshot of intro extracts for RAG; not exhaustive and not a current encyclopedia.",
    }
    (OUT.parent / "knowledge_base_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
