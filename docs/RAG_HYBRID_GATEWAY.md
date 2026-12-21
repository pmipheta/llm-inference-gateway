# Gateway Hybrid RAG Milestone

First Gateway upgrade after AskData Local: retrieval only upgrade from BM25-only to BM25 + dense embeddings + reciprocal-rank fusion, behind an explicit promotion gate.

## What changed

- New source file src/llm_gateway/agents/hybrid_rag.py:
  - SentenceTransformerEmbedder using BAAI/bge-small-en-v1.5 on local CPU. Model cache is artifacts/hf_cache; GATEWAY_HF_HOME overrides.
  - HybridRetriever wraps existing KnowledgeBase chunks and BM25 index. Dense vectors are computed lazily. Modes: bm25, dense, hybrid.
  - Reciprocal rank fusion (k=60) over BM25 top20 and dense top20 returns top k chunks.
  - resolve_hybrid_mode reads reports/rag_hybrid_retrieval.json. Hybrid is default only when promotion_gate_passed is true; otherwise BM25. GATEWAY_RAG_MODE can explicitly force hybrid or bm25.
- RagService accepts retrieval_mode and hybrid_retriever. If hybrid mode cannot load the embedding backend it falls back to BM25 and records bm25-fallback instead of crashing.
- RagAnswer includes retrieval_mode.
- Optional extra: pip install -e ".[rag]" for sentence-transformers.

## Evaluation: same synthetic 16-doc / 34-question set used in AskData

Command: GATEWAY_HF_HOME points at the local cache; run scripts/evaluate_rag_hybrid.py with an environment that has sentence-transformers (AskData Local venv during development).

| Mode | Recall@5 | MRR | Top-1 | Median retrieval |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.9333 | 0.8833 | 0.8333 | 0.06 ms |
| Dense | 1.0000 | 1.0000 | 1.0000 | 13.96 ms |
| Hybrid RRF | 1.0000 | 0.9667 | 0.9333 | 13.13 ms |

Fixed gate: recall not below BM25 and recall +0.03 or MRR +0.05; median <=500 ms. Hybrid gains +0.0667 recall@5 and +0.0834 MRR over BM25; promotion gate passed. Default mode for the Gateway is now hybrid when the rag extra is installed; if unavailable it safely falls back to BM25.

Raw: reports/rag_hybrid_retrieval.json. Tests: 1255 passed, ruff clean.

## Still to do in the Gateway phase

- Evidence-quote validation in Gateway RAG answers (AskData already has this; Gateway currently uses citation ID audit).
- Grounded Auto route/abstention alignment with new retrieval mode and docs vocabulary.
- Docker sandbox integration into Gateway tool registry / Grounded Auto code route.
- Gateway-specific 3B distillation (routing/tool planning), separate trace set and gate.


## Evidence-quote answers + Grounded Auto alignment (follow-up)

Gateway RAG now requires JSON with answer, citations and VERBATIM evidence quotes; every cited id must be retrieved and every quote must be an exact normalized span from that source. Invalid/quoted-repair fails once then returns an honest refusal (answered=false, attempts). Grounded Auto now requires rag_answer.answered before accepting a RAG result; otherwise falls back to strong as before. Tests cover malicious non-verbatim quote evidence.

## Docker sandbox tool integration

Copied hardened DockerCodeSandbox into Gateway (image gateway-sandbox:py312; docker/sandbox/Dockerfile). default_tools registers optional docker_python only if sandbox.available(); otherwise existing safe python_snippet remains and no unsafe fallback appears. The tool runs untrusted code in the same hardened isolation: network none, read-only rootfs, read-only temp CSV mount, UID65534, cap-drop ALL, resource/time/output limits.

## Gateway-specific 3B distillation

Not started yet: it needs a separate Gateway trace set for routing/tool planning and its own held-out evaluation; the AskData SQL student is not silently repurposed here. Gateway phase is complete for retrieval, evidence audit, Grounded Auto alignment and sandbox tooling.


## Final runtime verification (Gateway phase complete)

- Built and tracked gateway-sandbox:py312.
- Installed Gateway rag extra; torch remains ROCm 2.15.0 with CUDA available.
- Live 14B Gateway RAG evaluation on 34 questions with evidence-quote JSON: 30/30 answerable with expected cited document, 0 invalid citations, 4/4 unanswerable refused, mean 3621.5 ms; gates passed. Report reports/rag_live_answer_eval.json.
- Gateway-specific 3B distillation: 14B teacher labels on 100 real_dev prompts verified 86/100; trained LoRA student on 86 verified traces (2 epochs); held-out real_bench subset 100 prompts: base Qwen2.5-3B-Instruct 35/100=35%, LoRA 3B 100/100=100% accuracy, median generation latency base1114ms vs LoRA1658ms. This is a small synthetic-style routing classification benchmark; no live routing was changed. Report reports/gateway_distill_router_metrics.json, teacher report reports/gateway_router_teacher_traces.jsonl.
- Residual: distillation is evaluation only, not promoted into live Gateway routing.
