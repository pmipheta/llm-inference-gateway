# Resume Notes — LLM Inference Gateway Project

## LATEST UPDATE — Grounded Auto, strong-only mode, Qwen3 comparison

Implemented GroundedAutoService with task-family classifier (TF-IDF, real_dev500; OOF100%, benchmark99%): math→verified code-execution, fenced code→python_snippet, knowledge→RAG citation audit/fallback, else always-strong. Frozen real_bench_200:157/200=78.5% vs strong70.5% (+8pts); routes verified_math38, fallback162; math32/40=80% vs strong35%. Added strong-only quality config/launcher (one Qwen2.5-14B Q5_K_M, context12288,2 slots, gateway8000; VRAM dedicated~12.92GiB). Compared Qwen3-14B Q4_K_M:145/200=72.5% vs old141/200=70.5% but regressed knowledge/classification and verified-math examples; decision keep Qwen2.5, old model not deleted. Candidate remains local alternative. Docs docs/GROUNDED_AUTO.md, reports/grounded_auto, reports/model_compare. Tests94.

## LATEST UPDATE — RAG knowledge and verified math/code tools

Added local RAG: 93 Wikipedia intro extracts (~238k chars), BM25 chunk retrieval, top-3 grounded answers with [doc-id] citations, standalone scripts/rag_ask.py, and knowledge_search agent tool. RAG demo12/12 retrieval hit@3, 12/12 citations, keyword baseline and RAG both12/12 (simple facts baseline already knew; demonstrates grounding not accuracy gain). Added verified tools: math workflow asks strong model for safe Python snippet, executes via restricted safe_python_snippet, retries invalid code; scored33/40=82.5% on frozen GSM8K math subset vs strong35% (verified rate95%, avg7.98s). Verified code tracing executes exact fenced snippet; 20/20=100% vs strong50%. Files docs/RAG_AND_VERIFIED_TOOLS.md, reports/rag, reports/verified. Tests now92. Limitations: corpus small/lexical, not proof checker, arbitrary code generation not covered. Fine-tuning not started.

## LATEST UPDATE — realistic dev, router v4, per-category uncertainty, default switched to always-strong

Built realistic dev500 from separate public splits (GSM8K train, SQuAD v2 train, MMLU validation, Banking77 train, MBPP sanitized), zero overlap with frozen benchmark. Outcomes zero errors: small36.2%, medium60.8%, strong69.0%. Trained learned_v4 on realistic dev: OOF69.4%, frozen benchmark69.5% (not better than strong70.5/rules69.5). Collected1000 logprobs: AUROC shows mean/min confidence informative for classification/code/grounded (small mean .887/.805/.854), but small confidence near random for knowledge(.496)/math(.516); medium knowledge .786, math .699. Real-dev global cascade dev69.2%→benchmark68.5% (up from66.5% synthetic-calibrated, still below strong); per-category cascade dev70.4%→benchmark68.5%, no gain. Default switched to always_strong for quality-first; rules cheaper69.5%; learned routers/cascades optional. Added 429 retry and resume support to evaluator/logprob collector. 88 tests. Docs reports/real_dev/README.md, docs/REALISTIC_BENCHMARK.md. Fine-tuning still not started.

## LATEST UPDATE — realistic benchmark and confidence-cascade prototype

Built a frozen 200-item realistic benchmark from public datasets: GSM8K math40, SQuAD v2 groundedQA40, MMLU knowledge40, Banking77 classification40, HumanEval code40 (execution-graded). Fixed uppercase-label grading bug and added HumanEval execution grader + tests. Results on realistic tasks: strong70.5%, rules69.5%, learned_v2 69.0%, learned_v3 55.5%, learned_v3_quality70.0%, medium61.0%, small24.5%. Router gains on synthetic templates did not generalize; always-strong leads by a small margin. Confidence cascade calibrated on dev token logprobs (mean logprob thresholds) got81.6% dev but66.5% realistic, below strong/rules. No default changed. Added GitHub Actions CI. Key honest story: external benchmark exposed overfitting and motivated realistic dev data/uncertainty calibration. Details docs/REALISTIC_BENCHMARK.md, reports/real_bench/README.md, reports/cascade.

## LATEST UPDATE — router v3 trained on 1,250 questions; honest held-out result

Generated 1,000 new dev-only questions (200 per category; 1,000 unique, no overlap with frozen test), collected 3,000 new real GPU outcomes with zero errors, and trained router v3 on 1,250 total examples. New 1,000 accuracy: small51.5%, medium72.6%, strong83.3%. Combined OOF baselines: small51.36%, medium72.08%, strong82.80%, rules77.04%. New trainer option --selection-objective quality. Two v3 variants:
- learned_v3 latency-selected (text TF-IDF, C0.5, gate0.65): OOF82.24%/153.2ms, held-out 78% / 134.5ms, uses small35/medium12/strong53. Beats rules by4 points and is 51% lower avg latency than v2, but 3 points below v2/strong.
- learned_v3_quality max-OOF (text C4.0, gate0.95): OOF83.04%/230.4ms, held-out81% / 290.6ms, p95991ms; matches accuracy but v2 dominates (81% /275.5ms, p95323ms). Not default.
Conclusion: more data did NOT improve best held-out accuracy. learned_v2 remains default quality-first router. learned_v3 optional efficient option route:learned_v3. Fine-tuning not started. New docs: docs/ROUTER_V3.md, reports/router_v3/README.md. Artifacts configs/router_learned_v3*.joblib. No new tests beyond86 existing; full suite/ruff pass.

## LATEST UPDATE — quality-first agent team layer

Built a planner → strong workers → independent reviewer orchestration layer above the gateway. It uses Pydantic task contracts (objective, inputs, constraints, acceptance criteria, tool allow-list, budget), bounded retries (max1 review/revision round), structured AgentResult/ReviewResult validation, a quality-first strong-worker floor, strong escalation for empty results, and a strict reviewer that independently checks exact formats. Safe reusable tools: AST calculator, policy lookup from approved support policies, restricted Python snippet interpreter for code tracing (blocks imports/attributes/while/files). SQLite logs every run/step; approved runs become lexical episodic memory.

Frozen held-out agent test (20 prompts, 4 per category, memory off): agent team **18/20 = 90%** vs always-strong **16/20 = 80%**, always-medium 14/20, always-small 12/20. Agent fixed three strong misses (code-test-011, math-test-011, math-test-016) and lost one strong success (extraction format). Dev main run 19/20; the single code failure was a general tool-argument escaping bug, fixed and targeted rerun passed. Live ticket triage used policy_lookup and returned approved billing JSON; similar follow-up retrieved memory.

Cost is honest: agent average **23.9 s end-to-end** and **3,242 tokens** per task vs ~0.43 s backend and ~92 tokens for one strong call (~55x latency, ~35x tokens). Quality-first only; keep learned_v2 for cheap routing.

Feedback pipeline: scripts/export_agent_feedback.py exports verified single-tier runs, excludes evaluation logs by metadata.agent_eval, and reports readiness. Only4 real single-tier logs at time of writing (<50 required) so router retraining was NOT run. No self-modifying code or automatic retraining.

New resume bullets:
- Built a quality-first agent team layer above an OpenAI-compatible LLM gateway: Pydantic contracts, planner/worker/reviewer roles, bounded retries, independent review, tool allow-lists, SQLite audit logging and episodic memory.
- Added safe calculator, support-policy lookup and restricted Python-snippet verification tools; agent team reached 18/20 (90%) on a frozen held-out set vs 16/20 (80%) for single strong, at a documented ~55x latency and ~35x token cost.
- Added feedback export with evaluation-log exclusion and readiness gating for future router retraining; 86 tests passing.

See docs/AGENT_TEAM.md, reports/agent_v1/README.md, docs/ROUTER_V2.md.

## LATEST UPDATE — Vulkan slot tuning + improved learned router v2

**Serving optimization (real GPU, same 8-second load test):** Small stays at 2 slots / 2048 total context. Medium moved from 2 to 4 slots with 4096 total context (1024 per slot): c4 throughput 4.287 → 5.865 req/s (+36.8%). Strong 14B Q5_K_M moved from 1 to 2 slots with 4096 total context (2048 per slot): c2 0.498 → 0.851 req/s (+70.9%), c4 0.503 → 0.830 req/s (+65.0%), c4 p95 9.046 → 5.591 s (−38%). Small stayed at its low-latency setting after a 4-slot trial produced a worse tail for negligible gain. All three servers still use ~12.1 GiB dedicated VRAM, total dedicated ~14.39 GiB of 15.92 GiB, ~1.5 GiB headroom.

**Router v2:** Original binary learned router (100 dev, 13 handcrafted features, 61% vs 66% strong on old CPU fallback) is superseded. Built 150 new dev-only prompts for 250 training prompts (30/category), kept the original 100-prompt test untouched. Trained multinomial logistic regression over 13 handcrafted cues + TF-IDF word 1–2 grams (1288) + char_wb 3–5 grams (4729); target = cheapest correct tier else strong; 5-fold OOF selection of C and confidence gate. Selected full feature model C=1, gate threshold 0.85. OOF: 80.0% accuracy / 267.8 ms vs always-strong 80.8% / 491.5 ms and rules 75.6% / 134.5 ms. Handcrafted-only OOF was 64.8%, text-only 71.6%, full 72.0% before gate — better features measurably help.

**Held-out test (100 untouched prompts, real tuned GPU stack):** always-small 50.0%, always-medium 63.0%, always-strong 81.0% / 492.1 ms, rules 74.0% / 114.4 ms, **learned_v2 81.0% / 275.5 ms / p95 322.8 ms**. Learned v2 matches always-strong accuracy, beats rules by +7 prompts (paired bootstrap 95% CI +2 to +12 points), and uses 44.0% less average backend latency than strong (CI 28.2–59.3% reduction). It routes 21 prompts to small (95.2% correct, 94.5 ms avg) and 79 to strong (77.2% correct, 323.6 ms avg); medium is not selected at the 0.85 gate. The router is quality-first; rules remain cheaper and faster. Confidence gating uses classifier probability, not a true sequential retry cascade.

**New resume bullets:**

- Optimized a three-model AMD Vulkan serving stack within 16 GB VRAM by tuning parallel slots and context budgets: 3B tier c4 throughput +36.8%, 14B Q5_K_M tier c2/c4 throughput +65–71% and c4 p95 −38%, with zero errors and ~1.5 GiB headroom.
- Built a three-tier learned router on 250 dev-only prompts with TF-IDF word/character n-grams plus handcrafted features and confidence-gated escalation. On 100 untouched held-out prompts it reached 81.0% accuracy, matching always-strong while cutting average backend latency 44% (275.5 vs 492.1 ms) and beating keyword rules by 7 accuracy points.
- Added 150 new dev-only examples and 5-fold out-of-fold hyperparameter/threshold selection, preserving the original test split; added joblib artifact, runtime policy, tests (77 passing), reproducible reports and confidence intervals.

**Honest caveats:** synthetic template-based tasks, 100 test prompts, one split; router can exploit format cues and is not validated on open-ended chat. Learned v2 selects only small/strong at threshold 0.85 (medium is used by rules/explicit). The confidence gate is not a model self-verification cascade. See docs/ROUTER_V2.md, reports/router_v2/README.md, reports/vulkan_gpu_option_b_tuned/README.md.

## OPTION B UPDATE — three-tier GPU stack with Qwen2.5-14B Q5_K_M

The working Vulkan stack now serves three real GPU tiers on the 16 GB Radeon: Fast Qwen2.5-0.5B Q4_K_M (port 8001), Medium Qwen2.5-3B Q4_K_M (port 8002), and Strong Qwen2.5-14B Q5_K_M (port 8003), all behind the same gateway. The 14B model is three checksum-verified official shards totaling 10.52 GB. All three servers fit together: ~12.06 GiB dedicated for model servers, ~14.39 GiB total dedicated including desktop apps of 15.92 GiB, roughly 1.53 GiB headroom with modest contexts (2048 total fast/medium two slots; 4096 strong one slot).

Real GPU routing smoke tests passed: auto extraction → 0.5B (valid JSON, 0.154 s), classification → 3B (0.079 s), grounded QA → 3B (correct, 0.103 s), math word problem → 14B (correct 48, 0.402 s), Python code trace → 14B (correct 14, 0.185 s), cache hit, and SSE stream on 14B (42, 227.8 ms backend). All HTTP 200.

Real GPU 8-second closed-loop tests, max_tokens 64, zero errors:

| Tier | req/s at c=1 / 2 / 4 | p95 ms at c=4 | output tok/s at c=1 |
| --- | --- | ---: | ---: |
| small 0.5B Q4_K_M | 6.70 / 11.00 / 11.46 | 398.5 | 378.6 |
| medium 3B Q4_K_M | 2.27 / 4.09 / 4.29 | 1053.7 | 118.6 |
| strong 14B Q5_K_M | 0.42 / 0.50 / 0.50 | 9046.0 | 25.1 |

Strong-tier sample counts are low (4–7 per level); p95 is descriptive. 14B Q5_K_M is much slower than 3B but is a genuine capability upgrade. The gateway TierName was generalized to small/medium/strong, rule routing covers all three tiers, launcher and download scripts updated, and the test suite is now 76 passing tests. Quality of 14B and Q4/Q5 quantized models is not yet measured on the held-out suite; next step is three-tier evaluation.

Updated resume bullets:

- Deployed a three-tier local LLM serving stack on a 16 GB AMD Radeon RX 9060 XT using llama.cpp Vulkan: Qwen2.5-0.5B Q4_K_M for fast extraction, Qwen2.5-3B Q4_K_M for classification/grounded QA, and Qwen2.5-14B Q5_K_M for reasoning, math and code, all behind one OpenAI-compatible gateway with rule-based routing, caching, rate limiting, streaming and metrics.
- Fit three concurrent GPU models within 16 GB VRAM (about 12.1 GiB for model servers and 1.5 GiB headroom with desktop apps) by selecting quantization and modest context sizes; verified real GPU routing and correctness across all tiers.
- Measured real GPU throughput scaling with a closed-loop client: 0.5B 6.70→11.46 req/s, 3B 2.27→4.29 req/s, and 14B Q5_K_M 0.42→0.50 req/s from one to four clients, with zero errors; identified the 14B single-slot tier as the quality-first, latency-heavy option at ~25 output tokens/s.

## LATEST UPDATE — native ROCm repaired and verified on the Radeon GPU

The GPU problem is solved. Root cause: AMD COMGR could not create its compiler temp directory (permission denied), which caused HIP to crash while building internal transfer kernels. The fix was a writable project temp directory plus upgrading the project venv to ROCm 10.2 / PyTorch 2.15. Both native ROCm and Vulkan now run real models on the AMD Radeon RX 9060 XT 16 GB.

**Real GPU measurements — 2026-12-17, zero errors, 8-second closed-loop levels, max_tokens 64:**

| GPU backend + model | c=1 req/s | c=2 req/s | c=4 req/s | p95 at c=1 / c=4 |
| --- | --- | --- | --- | --- |
| Native ROCm Transformers, Qwen2.5-0.5B bf16 | 0.839 | 0.821 | 0.794 | 1.45 s / 5.45 s |
| Native ROCm Transformers, Qwen2.5-3B bf16 | 0.489 | 0.580 | 0.532 | 2.23 s / 7.87 s |
| Vulkan llama.cpp, Qwen2.5-0.5B Q4_K_M | 6.671 | 10.899 | 11.239 | 0.177 s / 0.406 s |
| Vulkan llama.cpp, Qwen2.5-3B Q4_K_M | 2.243 | 4.027 | 4.248 | 0.555 s / 1.049 s |

Sample counts for native ROCm are small (4–10 per level) because the simple serialized Transformers engine is slow; treat tail percentiles as descriptive. Native ROCm smoke checks through the gateway: auto JSON extraction routed to small and returned valid JSON; auto classification routed to strong and returned correct label; strong math answered 42; cache repeat hit; SSE stream returned 1 2 3 4 5. Engine load: both bf16 models on GPU ready in about 28–32 s, 8.824 GiB VRAM free after loading. Vulkan is faster because it uses optimized quantized kernels and two parallel server slots; native ROCm is the reference eager Transformers engine. Q4_K_M accuracy is not assumed equal to bf16.

**Updated GPU resume bullets:**

- Deployed and verified two real GPU serving paths on an AMD Radeon RX 9060 XT 16 GB on Windows: a native ROCm 10.2 / PyTorch 2.15 Transformers engine with Qwen2.5-0.5B and 3B in bfloat16, and a llama.cpp Vulkan backend with quantized Q4_K_M models, both behind the same OpenAI-compatible gateway.
- Diagnosed a native HIP access violation down to AMD COMGR failing to create compiler temporary directories; fixed it with a writable temp location and matching ROCm 10.2 wheels for gfx1200, restoring real GPU allocation, bf16 model loading, SSE streaming, routing, caching and inference.
- Benchmarked real GPU load: the native ROCm Transformers path reached 0.84 req/s for 0.5B and 0.49 req/s for 3B at concurrency 1 (p95 1.45 s and 2.23 s); the optimized Vulkan llama.cpp path reached 6.67 req/s and 2.24 req/s at concurrency 1, scaling to 11.24 req/s and 4.25 req/s at concurrency 4 with zero errors.
- Evaluated cost-aware routing on a deterministic 200-prompt suite (100 dev / 100 held-out) using the bf16 models; the dev-selected rule router scored 64.0% vs 66.0% always-strong on held-out prompts while reducing measured backend wall time per request by 48.6% in a labelled CPU-fallback run performed before the ROCm repair. Report this timing as CPU fallback, not as a GPU result.

Keep the earlier CPU-fallback bullets only if you explicitly label them as that historical run. The strongest current resume story is: real ROCm GPU debugging and repair + 73 tests + two verified AMD GPU backends + measured throughput/latency + honest held-out evaluation and negative learned-router result.

## One-line project pitch

Engineered an async LLM inference gateway with cost-aware routing, caching, rate limits, fallback, streaming, and telemetry; built a reproducible evaluation and load-testing harness and benchmarked real Qwen2.5 models.

## Short project description for a resume header

**LLM Inference Gateway — Python, FastAPI, PyTorch ROCm, Hugging Face Transformers, Docker**

Built a production-minded OpenAI-compatible gateway in front of tiered local LLMs, with an evaluation harness, learned cost-aware router, load tester, Prometheus metrics, 73 passing tests, and a measured HTML/Markdown report.

## Honest headline results

These are real outputs from Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct, but the full held-out policy comparison ran on **CPU fallback** after the AMD Radeon RX 9060 XT entered a Windows driver error state. Do not present these timings as GPU performance.

- Held-out suite: 100 prompts, 20 each in extraction, classification, grounded QA, math, and code tracing. No LLM judge; deterministic graders; temperature 0; cache bypassed.
- Always small (0.5B): **47.0%** accuracy (95% CI 37–56%).
- Always strong (3B): **66.0%** accuracy (95% CI 57–75%).
- Default rule router: **64.0%** accuracy (95% CI 55–73%), **97.0%** of always-strong accuracy, **48.6% less measured backend wall time per request** in the single-stream CPU-fallback run (2,672.9 ms → 1,372.7 ms). It sent 20 extraction requests to small and 80 requests to strong.
- Learned logistic router: 61.0% test accuracy vs 69.0% out-of-fold dev estimate. Rules generalized better. This is a useful, honest negative result about training a tiny router on 100 examples.
- Real AMD GPU verified live earlier: both models loaded concurrently in bfloat16 in **33.0 s**, about **8.8 GiB VRAM remained free** of 15.9 GiB, correct answers were generated, tokens streamed over SSE through the gateway, and a 100-prompt real GPU dev run completed. GPU throughput/cost numbers are intentionally not claimed because the full GPU benchmark was interrupted by the driver fault.

## Resume bullets (copy-ready, honest)

- Built an asynchronous, OpenAI-compatible LLM inference gateway in Python/FastAPI with tiered routing, tenant-scoped exact response caching, per-client token-bucket rate limiting, bounded concurrency, retries, timeout-based fallback, SSE streaming, and Prometheus-style metrics.
- Created a versioned 200-prompt verifiable evaluation suite across extraction, classification, grounded QA, math, and code tracing; trained a lightweight logistic router using dev data only and evaluated all policies on 100 untouched held-out prompts with deterministic grading and bootstrap confidence intervals.
- On the held-out suite, a transparent rule router scored 64.0% accuracy (95% CI 55–73%), achieving 97.0% of an always-3B-model baseline while reducing measured backend wall time per request by 48.6% in a single-stream CPU-fallback run; verified the same gateway and native ROCm Transformers engine live on an AMD Radeon RX 9060 XT 16 GB (both Qwen2.5 models loaded on GPU, generation and SSE streaming confirmed).
- Designed and ran closed-loop load tests, exposing that the serialized local Transformers engine plateaus near 0.55 requests/s and 23 output tokens/s for Qwen2.5-0.5B while p95 latency rises from about 2.2 s at concurrency 1 to 7.9 s at concurrency 4 (CPU fallback), motivating batching or vLLM for production serving.
- Implemented 73 automated tests and reproducible CLI tooling for dataset generation, model downloads, router training, evaluation resumption, load testing, metadata collection, and report generation; published an audited HTML/Markdown report that explicitly separates measured facts from assumptions.

## Compact 3-bullet version for a one-page resume

- **LLM Inference Gateway** — Built an OpenAI-compatible FastAPI gateway with cost-aware tiered routing, tenant-scoped TTL/LRU caching, token-bucket rate limits, bounded concurrency, retries/fallback, SSE streaming, and Prometheus metrics; verified real GPU generation on AMD RX 9060 XT via ROCm PyTorch.
- Built a deterministic 200-prompt evaluation suite and trained a lightweight logistic router on dev-only data; on 100 held-out prompts a transparent rule router retained 97% of the 3B baseline's accuracy with 48.6% lower backend wall time per request (CPU-fallback run; not a GPU timing).
- Load-tested a serialized Transformers engine with a closed-loop async client, quantified the latency/throughput queueing knee, wrote 73 automated tests, and generated a self-contained HTML/Markdown report with confidence intervals and explicit limitations.

## Skills demonstrated

Python, FastAPI, Pydantic, asynchronous HTTP with httpx, SSE streaming, OpenAI-compatible API design, PyTorch, ROCm/HIP on Windows, Hugging Face Transformers, tokenization/generation, routing, caching, rate limiting, resilience patterns, Prometheus exposition, metrics/telemetry, cost modeling, scikit-learn, imbalanced evaluation, bootstrap confidence intervals, reproducible experiment tracking, load testing, pytest, ruff, Docker, technical writing.

## Interview talking points

1. **Request lifecycle:** auth → token bucket → router → cache key → backend semaphore → retry/fallback → metrics. Explain why routing happens before the cache key and why cached responses do not inflate token/cost counters.
2. **Cache correctness:** exact match only for deterministic temperatures, tenant hashing, TTL+LRU, and no caching of fallback results under the primary key.
3. **Streaming failure:** fallback is safe only before first content token; after bytes are emitted the gateway emits a structured SSE error, marks the request failed, stops caching, releases the semaphore, and does not switch models mid-answer.
4. **Cost honesty:** local GPU has no per-token bill. Use backend wall time or explicitly labelled shadow prices; CPU-fallback cost proxies are not GPU costs.
5. **Measured negative result:** learned router OOF 69% vs test 61%; rule router test 64% vs strong baseline 66%. A small dev set makes learned routing look better than it generalizes. This shows scientific honesty and held-out discipline.
6. **Backpressure/load:** semaphores bound queueing but do not make a serialized engine faster; throughput stayed ~0.55 req/s while p95 went 2.18 s → 7.92 s from concurrency 1 to 4 in the CPU-fallback small-tier test. The fix is engine-level batching/optimized serving, not a bigger gateway queue.
7. **Hardware pragmatism:** vLLM is not native Windows-ready; used native ROCm PyTorch plus a simple Transformers engine behind an HTTP adapter so vLLM or llama.cpp can be swapped in without changing gateway logic.

## Do not claim

- Do not say the final held-out latency/throughput numbers are from the Radeon GPU. They are CPU fallback.
- Do not say the project achieved GPU cost savings or GPU throughput. The measured 48.6% reduction is backend wall time on CPU fallback (the dollar proxy is illustrative and linear in wall time).
- Do not claim production-scale multi-tenant reliability, real customer impact, or open-ended LLM-judge faithfulness. This is a strong portfolio system with 73 tests, real models, and explicit limitations.

## After rebooting and rerunning on the GPU

Use the GPU commands in the project README with a fresh run directory. Check that the generated report header says **real_local_rocm** (not CPU fallback) and that metadata hardware shows the Radeon GPU. Only then add GPU p95/TTFT/throughput or GPU cost-proxy figures to the bullets above. The committed CPU-fallback report remains the honest record of this session.
