# LLM Inference Gateway — Complete Project Guide

**A plain-English guide for someone who has never seen this repository.**

If you only read one page about this project, read this one. It explains what the project is, why it exists, how the pieces fit together, what was measured, how to run it, and what is intentionally not finished.

---

## 1. In one sentence

**LLM Inference Gateway is an OpenAI-compatible API server that runs multiple local Qwen language models on an AMD Radeon GPU, chooses how to answer requests, and adds verified math/code tools, local RAG, an agent team, and an honest evaluation harness.**

It is not just a chat wrapper. It is a small piece of AI infrastructure:

- one HTTP API on port **8000**
- local model servers behind it
- routing, caching, rate limits, retries, streaming and metrics
- evaluation datasets and reports that tell you what actually works
- quality workflows that can execute math/code or retrieve evidence
- a browser chat UI and a public portfolio page

The project was built and tested on **Windows** with an **AMD Radeon RX 9060 XT 16 GB** GPU.

---

## 2. The problem it solves

Running a local LLM is easy for a demo and hard for a real system.

A real system needs to answer questions such as:

- Which model should answer this request?
- What if the model is slow or fails?
- How do I stream tokens to a client?
- How do I cache repeated requests safely?
- How do I stop one client from using all the GPU?
- Is a smaller model good enough for this task?
- How do I know whether routing actually improved quality?
- How can I make math and code answers more reliable?
- How can I ground factual answers in evidence?
- How do I test all of this without a GPU in CI?

This project answers those questions with a **gateway** and a set of measured quality workflows.

---

## 3. The big picture

![Gateway architecture diagram](docs/diagrams/gateway-architecture.png)

*Diagram source: [docs/diagrams/gateway-architecture.html](docs/diagrams/gateway-architecture.html). Editable HTML/SVG and PNG are both in the repository.*

### The main request path

1. A client sends an OpenAI-style request to **http://127.0.0.1:8000/v1/chat/completions**.
2. The **Gateway :8000** applies authentication if configured, rate limiting, request validation, cache lookup, and routing.
3. The gateway chooses a **tier**: small, medium, or strong.
4. The selected tier calls a local Qwen2.5 model server:
   - **small** — Qwen2.5 0.5B, port 8001
   - **medium** — Qwen2.5 3B, port 8002
   - **strong** — Qwen2.5 14B Q5_K_M, port 8003
5. The gateway streams or returns the answer and records metrics and logs.

### Quality workflows around the gateway

- **Grounded Auto** is a task-family dispatcher. It sends math to verified code execution, fenced code to a safe interpreter, knowledge questions to RAG, and everything else to always-strong.
- **RAG + verified tools** provide local evidence retrieval, citation auditing, and restricted Python execution.
- **Agent team** adds a planner, workers, an independent reviewer, contracts, retries, and SQLite logs/memory.

These workflows still call the gateway for model generation. The gateway remains the single API surface.

---

## 4. What is in the repository

| Path | What it contains |
|---|---|
| src/llm_gateway/ | FastAPI gateway, routing, cache, rate limiter, backends, metrics |
| src/llm_gateway/agents/ | agent team, tools, RAG, verified workflows, Grounded Auto |
| configs/ | three-tier and strong-only configurations |
| scripts/ | start/stop scripts, CLIs, evaluation and training scripts |
| eval/datasets/ | synthetic, realistic dev, and frozen benchmark datasets |
| reports/ | raw benchmark results, summaries, router experiments, RAG/verified reports |
| docs/ | design notes, testing, deployment, diagrams, project history |
| site/ | static portfolio page deployed by GitHub Pages |
| src/llm_gateway/static/demo.html | local browser chat UI served at /demo |
| tests/ | 1,250 automated tests |

---

## 5. Models and GPU setup

The full mode runs three local Qwen2.5 tiers on one 16 GB Radeon:

| Tier | Model | Port | Purpose |
|---|---|---|---:|
| small | Qwen2.5 0.5B Q4_K_M | 8001 | cheapest/fastest |
| medium | Qwen2.5 3B Q4_K_M | 8002 | middle cost |
| strong | Qwen2.5 14B Q5_K_M | 8003 | best quality |

There are two GPU runtimes in the project:

- **ROCm/PyTorch** mode for evaluation and PyTorch-based inference experiments
- **Vulkan llama.cpp** mode for the fast product servers

The strong-only quality mode runs only the 14B model with:

- context **12288** total
- **2 slots** → 6144 tokens per slot
- gateway on port 8000
- default policy **always_strong**
- about **12.92 GiB** dedicated VRAM including desktop usage

**Current live mode is strong-only.** Three-tier mode remains available for routing experiments.

---

## 6. Routing policies

A policy chooses a tier for each request.

| Policy | What it does |
|---|---|
| always_strong | always calls the 14B model — current quality-first default |
| always_small / always_medium | constant tier for tests and baselines |
| rules | cheap heuristics based on prompt features |
| learned_v2 / v3 / v4 | trained task routers |
| confidence cascades | use small/medium confidence to decide whether to escalate |
| route:always_strong | explicit model name for the constant strong policy |

The honest result is important: **learned routers did not beat always-strong on the realistic frozen benchmark**. More synthetic training data did not help held-out accuracy. The project reports those negative results instead of hiding them.

The real quality gain came from the quality workflows, especially verified math and Grounded Auto.

---

## 7. Grounded Auto — the quality-first dispatcher

![Grounded Auto routing flowchart](docs/diagrams/grounded-auto-flow.png)

*Diagram source: [docs/diagrams/grounded-auto-flow.html](docs/diagrams/grounded-auto-flow.html).*

Grounded Auto is a client-side service that first predicts the task family with a TF-IDF + logistic-regression classifier:

- OOF accuracy on the realistic dev set: **100%**
- Accuracy on the frozen benchmark task-family labels: **99%**

Then it routes:

### Math word problem → verified math

1. The strong model writes a short safe Python snippet.
2. A restricted AST interpreter runs it.
3. The printed numeric result is returned only if execution succeeds.
4. Invalid code gets one retry with the error message.
5. If verification still fails, the request falls back to always-strong.

**Result: 33/40 = 82.5% on the realistic math subset, versus 35% for always-strong.**

### Fenced code snippet → verified code trace

1. Extract the fenced Python code from the prompt.
2. Run it with the restricted interpreter.
3. Return the exact printed stdout.

**Result: 20/20 = 100% on synthetic code-tracing tests, versus 50% for always-strong.**

This only covers code tracing, not arbitrary code generation. The interpreter is intentionally restricted: no imports, attributes, while loops, files, network, private names, or oversized ranges.

### Knowledge question → RAG with citation audit

1. BM25 retrieves the top 3 distinct Wikipedia extracts.
2. The strong model answers using only that evidence and must cite [document-id].
3. The answer is accepted only if the citation references a retrieved source.
4. Invalid citations or insufficient evidence fall back to always-strong.

**Result: 12/12 demo questions had hit@3 retrieval and 12/12 had expected citations.** The baseline strong model also answered all 12 simple facts, so this demo demonstrates grounding and citations, not an accuracy improvement.

### Everything else → always-strong fallback

Classification, grounded QA with a supplied passage, short-token benchmark prompts, and failed checks use the strong model.

**Full frozen benchmark: 157/200 = 78.5%, versus 141/200 = 70.5% for always-strong — a real +8 point improvement.**

---

## 8. RAG details

The local knowledge base has **93 Wikipedia intro extracts** (~238,000 characters) with titles, URLs, licenses and a manifest.

- Source: Wikipedia, CC BY-SA 4.0
- Builder: scripts/build_knowledge_base.py
- Storage: data/knowledge_base.jsonl
- Retriever: BM25 over sentence-sized chunks
- Chunking: about 650 characters with 100-character overlap
- Default: top 3 distinct documents
- Citation style: [wiki-photosynthesis] etc.

The knowledge base is small and static. BM25 is lexical, so it can miss paraphrases. This is a demo-quality local corpus, not an exhaustive or current Wikipedia search system.

---

## 9. Verified tools and safety

The restricted interpreter supports small deterministic Python programs: assignments, arithmetic, if, for, simple functions, lists/tuples, slicing, range, len, sum and print.

It rejects:

- imports
- attribute access
- while loops
- file/network access
- private names
- oversized ranges

The verified math workflow is **not a formal proof checker**. It verifies that code executes and prints a result; the model can still write wrong code. In the 40-question math evaluation, 2 failed verification and 5 verified programs produced a wrong final answer. That limitation is recorded in the reports.

---

## 10. Agent team

The agent layer turns one question into a small supervised workflow:

1. **Planner** creates a structured plan with bounded steps.
2. **Workers** execute steps using allowlisted tools.
3. **Reviewer** independently checks the answer against evidence and contracts.
4. If review fails, bounded retry/feedback is possible.
5. Runs, plan steps, worker results, evidence, costs and memory are stored in SQLite.

Tools include calculator, policy_lookup, python_snippet, and knowledge_search.

The planner is instructed to use:

- python_snippet for math verification and code tracing
- knowledge_search for factual/encyclopedic questions
- policy lookup for gateway policy questions

The agent team is a quality layer, not a replacement for the gateway API.

---

## 11. Gateway features

The FastAPI gateway provides:

- **POST /v1/chat/completions** — OpenAI-compatible chat
- **GET /v1/models** — available model names/policies
- **GET /health** — health and active config
- **GET /metrics** — Prometheus-style metrics
- **GET /admin/stats** — admin statistics
- **GET /docs** — Swagger API docs
- **GET /demo** — local browser chat UI

Also included:

- exact response cache with TTL and max entries
- token-bucket rate limiting
- bounded per-backend concurrency
- retry and timeout fallback
- Server-Sent Events streaming
- structured logs and trace IDs
- per-request usage/cost estimates
- optional API keys

The gateway is currently bound to localhost. It is not a public production service and does not have TLS or a shared Redis store.

---

## 12. Evaluation and results

The main benchmark is eval/datasets/real_bench_200.jsonl:

- **200 questions**
- 40 each from GSM8K math, SQuAD v2, MMLU, Banking77, HumanEval
- frozen: never used for training or threshold selection
- deterministic graders: numeric, short text, label, code tests

| Policy / workflow | Correct | Accuracy |
|---|---:|---:|
| small 0.5B | 49/200 | 24.5% |
| medium 3B | 122/200 | 61.0% |
| strong 14B | 141/200 | 70.5% |
| rules router | 139/200 | 69.5% |
| learned_v2 | 138/200 | 69.0% |
| learned_v4 | 139/200 | 69.5% |
| **Grounded Auto** | **157/200** | **78.5%** |

Other measured results:

- Verified math: **82.5%** vs strong **35%**
- Verified code tracing: **100%** vs strong **50%**
- RAG demo: **12/12** retrieval hit@3 and **12/12** expected citations
- Strong-only Qwen2.5 mode: context 12288, 2 slots, default always_strong
- Qwen3-14B Q4_K_M candidate: 72.5% vs old 70.5%, but it regressed knowledge/classification and verified-math examples, so the old Qwen2.5 model was kept

Raw reports live in reports/. The README and docs/GROUNDED_AUTO.md summarize the decisions.

---

## 13. Tests and CI

The project has **1,250 passing tests** and runs them in about 6–7 seconds with no GPU or network required.

Breakdown:

- 110 hand-written unit/contract tests for gateway, cache, routing, API, agents, evaluation, RAG, verified tools, UI
- 1,140 deterministic matrix cases:
  - 700 dataset item contract checks
  - 200 calculator oracle cases
  - 100 safe-Python program cases
  - 100 numeric grader format cases
  - 40 label grader cases

GitHub Actions runs lint and pytest on Python 3.13. Current CI and Pages deployments are green.

---

## 14. How to run it

From the project root:

~~~powershell
# Start the strong-only quality stack (current recommended mode)
powershell -ExecutionPolicy Bypass -File scripts/start_strong_only_product.ps1

# Browser chat UI
http://127.0.0.1:8000/demo

# API docs
http://127.0.0.1:8000/docs

# Grounded Auto CLI
.venv/Scripts/python.exe scripts/grounded_auto.py "What is 17 + 25? Return only the number."

# RAG CLI
.venv/Scripts/python.exe scripts/rag_ask.py "What is photosynthesis?"

# Verified math/code CLI
.venv/Scripts/python.exe scripts/verified_solve.py --mode math "A bakery packs 12 muffins in each box. How many in 4 boxes?"
.venv/Scripts/python.exe scripts/verified_solve.py --mode code "What does this code print? ..."

# Run the full tests
.venv/Scripts/python.exe -m pytest -q
~~~

Stop the stack with scripts/stop_strong_only_product.ps1.

To run the three-tier routing mode, use scripts/start_vulkan_product.ps1 after stopping the strong-only stack.

---

## 15. Portfolio and browser UI

- **Public static portfolio:** <https://pmipheta.github.io/llm-inference-gateway/>
- **Local interactive chat UI:** <http://127.0.0.1:8000/demo>
- The public site is hosted by GitHub Pages and is static. It does not need your PC to stay on.
- The local chat UI uses the real 14B model, streams answers, shows tier/cache/latency metadata and has suggested prompts.
- The browser UI is not exposed to the internet. No auth/TLS tunnel is configured.

---

## 16. What is done and what is intentionally not done

### Done

- OpenAI-compatible local gateway
- local Qwen2.5 three-tier serving
- strong-only quality mode
- rules/learned routers and confidence cascades
- cache, rate limits, retries, streaming, metrics
- evaluation harness with frozen public data
- agent team with reviewer and SQLite memory
- RAG with citations
- verified math/code tools
- Grounded Auto with +8 point benchmark gain
- 1,250 tests and green CI
- colorful portfolio site and local browser demo
- extensive reports and honest negative results

### Not done (optional future work)

- API authentication for public deployment, HTTPS, Redis, Grafana
- fine-tuning
- larger RAG corpus / embeddings
- true code-generation sandbox
- tool-calling support for OpenCode
- public live interactive demo with cloud GPU/API
- always-on home server
- formal proof checking

These are not required for the core portfolio project.

---

## 17. Glossary

- **LLM** — large language model. Here: Qwen2.5 models running locally.
- **Gateway** — the HTTP API in front of the model servers. It handles routing, caching, limits and metrics.
- **Tier** — small, medium, or strong model choice.
- **Policy / router** — logic that chooses a tier.
- **RAG** — retrieval-augmented generation: retrieve evidence first, then answer with citations.
- **BM25** — a lexical retrieval scoring method based on term frequency.
- **Verified math** — model writes Python, a restricted interpreter runs it, printed result is returned.
- **Safe Python interpreter** — restricted AST interpreter for small deterministic snippets.
- **Grounded Auto** — task-family-aware dispatcher for verified tools, RAG and strong fallback.
- **SSE** — Server-Sent Events, used for streaming tokens.
- **GGUF** — file format for llama.cpp models.
- **Q5_K_M / Q4_K_M** — quantization levels: smaller/faster but slightly less precise than full precision.
- **Frozen benchmark** — test set not used to train or tune the policy.
- **Oracle any-tier** — hypothetical policy that always picks the correct tier for each question.

---

## 18. Read next

- [README.md](README.md) — quick overview and commands
- [docs/GROUNDED_AUTO.md](docs/GROUNDED_AUTO.md) — dispatcher and strong-only results
- [docs/RAG_AND_VERIFIED_TOOLS.md](docs/RAG_AND_VERIFIED_TOOLS.md) — RAG and verified workflows
- [docs/TESTING.md](docs/TESTING.md) — test coverage
- [docs/PORTFOLIO_DEPLOY.md](docs/PORTFOLIO_DEPLOY.md) — Pages and local demo deployment
- [reports/real_bench/README.md](reports/real_bench/README.md) — benchmark report
- [docs/diagrams/](docs/diagrams/) — editable diagram HTML and PNG exports
