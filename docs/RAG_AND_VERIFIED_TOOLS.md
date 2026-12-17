# RAG Knowledge Workflow and Verified Math/Code Tools

## RAG knowledge workflow

A local knowledge base of **93 Wikipedia intro extracts** (~238k characters) is stored in data/knowledge_base.jsonl with source URLs, titles and CC BY-SA 4.0 attribution. Builder: scripts/build_knowledge_base.py; manifest data/knowledge_base_manifest.json.

- BM25 retrieval over sentence-sized chunks (650 chars with overlap) in src/llm_gateway/agents/knowledge.py.
- RagService (src/llm_gateway/agents/rag.py) sends the top 3 distinct documents to the strong model with an explicit grounding prompt and requires [document-id] citations.
- CLI: scripts/rag_ask.py "question" (or --json).
- The agent tool registry now includes knowledge_search. The planner is instructed to use it for factual/encyclopedic questions; the worker receives retrieved passages and source ids.
- Live example: photosynthesis question returned a correct answer citing [wiki-photosynthesis] and source URLs.
- Agent integration live check: planner selected knowledge_search, worker used it, reviewer approved. Note: the worker paraphrase replaced the bracket id with “Local Knowledge Source: Wikipedia”; the standalone RagService enforces doc-id citations better. Future prompt tightening could preserve exact ids in the agent path.

RAG demo evaluation (12 curated corpus-supported questions, not a general benchmark): retrieval hit@3 12/12, expected citation present 12/12, keyword correctness baseline 12/12 and RAG 12/12. The simple questions were already known by the strong model, so this demo demonstrates grounding/citations rather than an accuracy gain. Average RAG usage: 499.7 prompt tokens, 30.3 completion tokens. Raw: reports/rag/demo_results.jsonl, demo_summary.json.

## Verified math and code tracing

src/llm_gateway/agents/verified.py implements a narrow, deterministic verification workflow:

- **Code tracing:** extracts the fenced Python code from the prompt and executes it with the existing restricted safe_python_snippet interpreter. The printed stdout is the answer; no model guess is accepted. It supports assignments, loops, if, simple functions, slicing, builtins print/range/len/sum etc.; blocks imports, attributes, while, files/network and private names.
- **Math word problems:** the strong model writes a short Python snippet as JSON; the orchestrator executes it with safe_python_snippet; the printed result is returned as the verified answer. Invalid code is retried once with the error feedback. This is deterministic arithmetic verification, not a proof checker.
- CLI: scripts/verified_solve.py --mode math|code|auto "problem" [--json].
- Agent layer: python_snippet remains a planner-allowlisted tool for code tracing; planner instructions now also recommend it for math word problems and knowledge_search for factual questions.

Real evaluation:

| Workflow | Dataset | Accuracy | Baseline comparison |
| --- | --- | ---: | --- |
| Verified math | real_bench_200 math subset (40 GSM8K questions) | **33/40 = 82.5%** | always-strong math 14/40 = 35% |
| Verified code tracing | synthetic test code category (20 questions) | **20/20 = 100%** | always-strong code 10/20 = 50% |
| Verified math | single previously failed case real-gsm-001 | correct 4, verified, 1 attempt | strong answered 5 |

Verified math verified_rate 95% (38/40); average 7.98s and 290 total tokens per problem. Raw: reports/verified/math_real_bench40.jsonl and summary, code_trace_test20.jsonl and summary.

## Limitations

- RAG corpus is a small static Wikipedia snapshot, not exhaustive/current; BM25 is lexical and misses some paraphrases (one demo question initially missed until aligned to corpus coverage).
- RAG demo is small and baseline saturated; no claim of general accuracy improvement.
- Verified math is only as good as the model-written code: 2/40 failed to verify, 5/40 verified code produced wrong final answers. It is not a formal proof system.
- Verified code tracing only handles prompts with a fenced deterministic snippet; arbitrary code generation needs tests or a real sandbox.
- No model weights changed.
