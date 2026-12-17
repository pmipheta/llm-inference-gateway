# RAG and Verified Tool Results

## RAG demo (12 curated questions over 93 Wikipedia intro extracts)

- BM25 retrieval hit@3: **12/12**
- Expected citation present: **12/12**
- Keyword correctness: baseline strong **12/12**, RAG **12/12** (baseline already knew these simple facts)
- Avg RAG usage: 499.7 prompt tokens, 30.3 completion tokens

Files: reports/rag/demo_results.jsonl, reports/rag/demo_summary.json, eval/datasets/rag_demo_questions.jsonl, data/knowledge_base.jsonl. This is a small demo, not a general RAG benchmark. RAG adds grounded source URLs and explicit citations.

## Verified tools

| Workflow | N | Correct | Accuracy | Baseline |
| --- | ---: | ---: | ---: | ---: |
| Verified math on GSM8K subset | 40 | 33 | 82.5% | strong35% |
| Verified code tracing on synthetic code tests | 20 | 20 | 100% | strong50% |

Math verified_rate 95%; average latency 7.98s; avg prompt229.4 + completion60.8 tokens. Code trace uses no model call, just the restricted interpreter. Details docs/RAG_AND_VERIFIED_TOOLS.md.
