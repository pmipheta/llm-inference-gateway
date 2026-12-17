# Resume Notes — LLM Inference Gateway Project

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
