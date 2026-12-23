# Final Explanation — LLM Inference Gateway

## What I built for you

A complete repository called **LLM Inference Gateway** in your workspace. It is not just a chat demo: it is the serving layer around two open-source language models, plus the tools to measure whether sending some requests to a smaller model is actually worth it.

The core idea is a smart receptionist. Your application sends every request to the gateway. The gateway decides whether a cached answer already exists, whether a request looks easy enough for the smaller Qwen2.5-0.5B-Instruct model, whether it needs the stronger Qwen2.5-3B-Instruct model, and what to do if a backend is slow, overloaded, or failing. Both models are real and run locally; no external AI API is needed.

## What is working

- **OpenAI-compatible API:** /v1/chat/completions plus /health, /v1/models, /metrics, /admin/stats, and auto-generated /docs.
- **Two tiers and routing:** explicit small/strong, always-small, always-strong, transparent keyword rules, and a learned logistic-regression router exported as pure JSON.
- **Serving protections:** exact tenant-scoped cache with TTL and LRU eviction, per-client token-bucket rate limits with Retry-After, bounded concurrency/queue timeout, retries with backoff, optional timeout fallback, safe mid-stream error handling, SSE streaming with final usage and gateway metadata.
- **Observability:** Prometheus counters/histograms for requests, latency, first-token latency, tokens, cost estimates, cache, rate limits and fallback; JSON request logs that omit prompt text.
- **Local engine:** FastAPI + Hugging Face Transformers runtime with real tokenizer usage, chat templates, greedy/sampling generation, stop strings, streaming via TextIteratorStreamer, per-model serialization lock, VRAM/health reporting. Device is configurable: ROCm GPU via device cuda or CPU fallback.
- **Evaluation:** frozen deterministic 200-prompt dataset (100 dev + 100 held-out test) across five verifiable categories, deterministic graders, bootstrap confidence intervals, raw JSONL records, resumable harness CLI.
- **Load testing:** closed-loop async client with per-concurrency latency percentiles, throughput, tokens/s and raw samples; a real CPU-fallback small-tier run is included.
- **Reproducibility:** 73 passing pytest tests, ruff clean, Docker demo files, model-download script, dataset manifest with SHA-256, dev-only router training artifact and dev report, measured metadata and report generator producing Markdown, self-contained HTML and SVG charts.

## Important hardware honesty: GPU versus this final run

You asked whether it uses your GPU. The project is designed and verified for your **AMD Radeon RX 9060 XT 16 GB** on Windows with ROCm PyTorch.

Live GPU evidence from this session:

- torch.cuda.is_available() reported True for the Radeon; 15.92 GiB VRAM, bfloat16 supported.
- Both Qwen2.5 models loaded concurrently on the GPU in bfloat16 in 33.0 s; about 8.8 GiB VRAM stayed free.
- Real generation was correct (for example 17 + 25 → 42 on both tiers), a token stream produced 1 2 3 4 5 with final usage/stop metadata through SSE, and real routed requests worked through the gateway.
- A first real dev run of always-small completed 100 prompts on the GPU with zero errors in 51.1 s (early stricter grader gave 34%; preserved as pilot evidence only).

During a later long-running engine process, Windows placed the Radeon in driver problem state 21 (will be removed). New PyTorch processes could no longer see the GPU, and restarting the device required administrator rights or a reboot, which could not be done unattended. To finish with real model outputs, I ran the complete final evaluation using the **same gateway and same engine code on CPU fallback with the same two Qwen models**. Therefore every number in the final report is real-model CPU-fallback data, clearly marked. It is **not** a Radeon GPU performance benchmark. The GPU configs are ready to rerun after a reboot.

## What the final measurements say

The real held-out results (100 prompts, deterministic grading, temperature 0, cache bypassed):

| Policy | Test accuracy (95% CI) | Correct | Avg backend wall time | Illustrative cost proxy / 1K | Requests sent to small / strong |
| --- | --- | --- | --- | --- | --- |
| Always small (0.5B) | 47.0% [37–56%] | 47/100 | 1,191.2 ms | $0.0662 | 100 / 0 |
| Always strong (3B) | 66.0% [57–75%] | 66/100 | 2,672.9 ms | $0.1485 | 0 / 100 |
| Rule router (default) | 64.0% [55–73%] | 64/100 | 1,372.7 ms | $0.0763 | 20 / 80 |
| Learned logistic router | 61.0% [52–71%] | 61/100 | 1,365.7 ms | $0.0759 | 28 / 72 |

Key reading:

- The default rule router retains **97.0% of always-strong accuracy** and reduces measured backend wall time per request by **48.6%** in this CPU-fallback single-stream setting. Since the dollar proxy is linear in wall time, its percentage change is identical; it is not a GPU cost result.
- The gap between strong 3B and small 0.5B is modest on this hard suite because both struggle on code tracing and multi-step math. Strong helps a lot on classification (100% vs 35%), which is why routing classification to strong was a safe rule. Extraction was perfect on both in dev, so sending that to small saved time. On test, extraction small was 90% vs strong 100%, which explains the 2-point drop from 66% to 64%.
- The learned router is a cautionary tale: it looked good out-of-fold on dev (69%), but got 61% on test and was slightly worse than simple rules. With only 100 dev examples, it overfit and sent some classification prompts to the weaker model. Reporting this negative result is better engineering than hiding it.
- Dev results: small 50%, strong 70%, rules 70%, learned actual integration 67%. Test numbers are the ones used for final claims.

## Load-test result

A short closed-loop run on the CPU-fallback small tier (8 general prompts, max_tokens 48, 10 s per level, cache bypassed) gave:

| Concurrency | Successful requests | Throughput | p50 latency | p95 latency | Output tok/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 6/6 | 0.55 req/s | 1,997 ms | 2,182 ms | 23.3 |
| 2 | 7/7 | 0.54 req/s | 3,633 ms | 4,310 ms | 22.7 |
| 4 | 9/9 | 0.55 req/s | 6,258 ms | 7,921 ms | 23.6 |

Throughput stays flat while latency grows because the simple Transformers engine serializes generation with a per-model lock; it is not doing continuous batching. The gateway's semaphore limits how many requests can queue but cannot make the engine faster. For production throughput on AMD, use an optimized serving engine such as vLLM on Linux/ROCm (or llama.cpp batching) behind the same HTTP adapter. These are CPU-fallback numbers, not GPU capacity numbers. Sample counts are small, so p95 values are coarse.

## Cost model in plain language

Your GPU is owned locally, so there is no real per-token bill. The configs use a transparent hypothetical rate of $0.20 per compute-hour applied to measured backend time. That turns backend seconds into a comparable dollar-like number and makes the trade-off visible. In the CPU-fallback report it is only an illustrative wall-time proxy, not a CPU price or GPU measurement. The assumption-free quantity is measured backend latency; token pricing is supported for hosted APIs.

## Why this stack instead of vLLM here

vLLM is excellent for production GPU serving but is Linux-first and was not a native Windows option on this machine, where ROCm PyTorch already worked. A small native Transformers engine let me verify real AMD GPU inference and keep one gateway interface that can switch to vLLM or llama.cpp later by changing a YAML URL. The trade-off is documented: no continuous batching, paged attention, or graph optimization, so do not use this engine's CPU load numbers to judge the Radeon's potential.

## How to run it after rebooting

From the project folder in PowerShell, with your working ROCm PyTorch environment:

    .\.venv\Scripts\Activate.ps1
    $env:HF_HOME = (Join-Path (Get-Location) ".models\hf")
    python -m llm_gateway.engine --config configs/amd.engine.yaml

Wait for http://127.0.0.1:8001/health to report ready=true. In a second terminal:

    .\.venv\Scripts\Activate.ps1
    python -m llm_gateway --config configs/amd.rocm.yaml
    Invoke-RestMethod http://127.0.0.1:8000/health

Then open http://127.0.0.1:8000/docs or send requests to http://127.0.0.1:8000/v1/chat/completions with model "auto". For a fresh GPU benchmark, follow README sections 5–6 using a new output directory such as reports/amd_rocm_gpu; the report generator will label it GPU only when metadata.execution_mode is real_local_rocm. Details are in docs/AMD_VERIFICATION.md.

## Where to look

- **README.md** — quick start, AMD GPU setup, API cheat sheet, evaluation/load/report commands, test instructions, limitations.
- **reports/cpu_fallback/report.html** — polished self-contained report with inline charts; open this first to see results.
- **reports/cpu_fallback/REPORT.md** — same report in Markdown with tables and auto-generated resume bullets; also visible to Scratchpad.
- **docs/RESUME_NOTES.md** — copy-ready honest resume bullets, skills keywords, interview talking points, and what not to claim.
- **docs/ARCHITECTURE.md** — components, request lifecycle, failure semantics, streaming details, engine internals, extension points.
- **docs/EVALUATION.md** — dataset, deterministic graders, router training math/selection, cost and load assumptions.
- **docs/AMD_VERIFICATION.md** — exactly what ran on the real GPU, what failed, and how to rerun.
- **reports/cpu_fallback/results/** — raw per-prompt outputs and grading decisions for every dev/test policy.
- **artifacts/router_dev_report.json** and **configs/router_learned.json** — learned-router training report and deployable artifact.
- **artifacts/amd_gpu_verification/dev_small_initial_summary.json** — preserved initial GPU pilot summary.
- **tests/** — 73 tests covering the gateway and evaluation tooling.

## Final status

The software project is complete, tested, and documented. The only unfinished item is a sustained GPU performance benchmark, blocked by the Radeon driver error state; the report and resume notes do not pretend otherwise. After a reboot, the GPU configs and rerun instructions are ready so you can replace the CPU-fallback timing numbers with real Radeon numbers before sending applications.


## UPDATE AFTER REPAIR — both GPU paths work

The story above was accurate when written, but the GPU fault has since been fully repaired. Native ROCm failed because AMD COMGR could not create its compiler temp directory; moving TEMP/TMP/TMPDIR/ROCM_COMGR_TEMP_DIR to a writable project folder and upgrading the project venv to ROCm 10.2 / PyTorch 2.15 fixed it. Both Qwen models now load in bf16 on the Radeon RX 9060 XT and serve real requests through the gateway (JSON, classification, math, cache hit, SSE streaming all passed).

Two working GPU choices are now available:

- Native ROCm engine: powershell -ExecutionPolicy Bypass -File scripts\start_rocm_product.ps1
- Faster Vulkan llama.cpp engine: powershell -ExecutionPolicy Bypass -File scripts\start_vulkan_product.ps1

Real GPU 8-second closed-loop measurements (zero errors; max_tokens 64):
- Native ROCm small bf16: 0.84 / 0.82 / 0.79 req/s at concurrency 1 / 2 / 4; p95 1.45 s / 2.86 s / 5.45 s.
- Native ROCm strong bf16: 0.49 / 0.58 / 0.53 req/s; p95 2.23 s / 4.42 s / 7.87 s.
- Vulkan small Q4_K_M: 6.67 / 10.90 / 11.24 req/s; p95 177 ms / 210 ms / 406 ms.
- Vulkan strong Q4_K_M: 2.24 / 4.03 / 4.25 req/s; p95 555 ms / 601 ms / 1049 ms.

The old CPU-fallback report remains historical and clearly labelled; it is not a GPU benchmark and no longer describes the current capability. See docs/ROCM_GPU_FIX.md and reports/rocm_gpu_fixed/README.md and reports/vulkan_gpu/README.md.


## UPDATE — Option B three-tier Vulkan stack implemented

At the time of this update, the optional Vulkan configuration was a three-tier real GPU stack: Fast Qwen2.5-0.5B Q4_K_M, Medium Qwen2.5-3B Q4_K_M, and Strong Qwen2.5-14B Q5_K_M (three checksum-verified official shards). All three run together on the Radeon RX 9060 XT 16 GB. Measured dedicated VRAM: ~9.5 GiB strong + ~2.0 GiB medium + ~0.5 GiB fast = ~12.1 GiB for the servers; ~14.4 GiB total dedicated including desktop apps, about 1.5 GiB headroom. Routing verified through the gateway: extraction→0.5B, classification and grounded QA→3B, math and code→14B; caching and streaming passed. Real 8-second GPU load tests with zero errors: small 6.70→11.46 req/s, medium 2.27→4.29 req/s, strong 14B Q5_K_M 0.42→0.50 req/s from concurrency 1→4; 14B decodes ~25 output tokens/s with one slot and is deliberately the quality-first, slow tier. Gateway tiers generalized to small/medium/strong, launcher now starts all three servers, 76 tests pass. See docs/OPTION_B_3TIER.md and reports/vulkan_gpu_option_b/README.md. The 14B/quantized model quality has not yet been re-evaluated on the held-out suite; the existing held-out quality report remains for the earlier bf16 0.5B/3B models.


## UPDATE — slot tuning and learned router v2

The three-tier Vulkan stack was optimized without exceeding 16 GB: small stays at 2 slots (ctx 2048 total), medium now has 4 slots (ctx 4096 total), strong 14B Q5_K_M has 2 slots (ctx 4096 total, 2048 per slot). Real 8-second load tests with zero errors: medium c4 4.287→5.865 req/s (+36.8%), strong c2 0.498→0.851 req/s (+70.9%), strong c4 0.503→0.830 req/s (+65.0%) and c4 p95 9.046→5.591 s (−38%). VRAM remains ~12.1 GiB for servers and ~14.39 GiB total dedicated including desktop, about 1.5 GiB headroom.

The learned router was rebuilt on 150 new dev-only prompts (250 total training prompts; original test100 untouched) using TF-IDF word/character n-grams + handcrafted features and confidence-gated three-tier routing. On the untouched held-out test set: learned_v2 81.0% accuracy / 275.5 ms avg backend latency, rules 74.0% / 114.4 ms, always-strong 81.0% / 492.1 ms, always-medium 63.0%, always-small 50.0%. Learned v2 matches always-strong accuracy and saves 44% average backend latency; it beats rules by 7 prompts (paired bootstrap 95% CI +2 to +12). It routes 21 prompts to small and 79 to strong; medium is not selected at its 0.85 confidence gate, so rules remains the cheaper option and explicit aliases still use medium. The gate is classifier confidence, not a true call-then-retry cascade. That update set learned_v2 as the then-current auto policy. After later realistic evaluation, the current product mode is strong-only with always_strong. See docs/ROUTER_V2.md, reports/router_v2/README.md and reports/vulkan_gpu_option_b_tuned/README.md. Tests now77.


## UPDATE — quality-first agent team layer

Added a planner → strong workers → independent reviewer layer above the gateway. It uses validated Pydantic contracts, bounded retries, a strong-worker quality floor, independent reviewer checks, safe allow-listed tools (calculator, support-policy lookup, restricted Python snippet interpreter), SQLite audit logging and approved-run episodic memory. On a frozen 20-prompt held-out agent test, the team reached 18/20 (90%) vs always-strong 16/20 (80%), always-medium 14/20 and always-small 12/20. It fixed three strong misses (code/math) and lost one extraction format case. Average agent latency was 23.9 s and ~3,242 tokens per task vs ~0.43 s backend and ~92 tokens for single strong — about 55x latency and 35x tokens. It is quality-first, not the cheap default. Real runs are in SQLite artifacts/agent_runs.sqlite3 (gitignored); feedback export excludes evaluation logs and is not ready to retrain the router (only4 real single-tier runs, threshold50). 86 tests pass. See docs/AGENT_TEAM.md and reports/agent_v1/README.md.


## UPDATE — router v3 trained on 1,250 questions

Generated1,000 new dev-only questions (200/category), collected3,000 new real GPU outcomes with zero errors, and trained v3 on1,250 total. New1000 accuracy small51.5%, medium72.6%, strong83.3%. On frozen test100: learned_v3 latency-selected 78% at134.5ms using all three tiers; learned_v3_quality max-OOF 81% at290.6ms; learned_v2 remains81% at275.5ms and remains default. More data did not improve best held-out accuracy; v3 latency-selected is a useful cheaper compromise, v3 quality does not dominate v2. Fine-tuning not started. See docs/ROUTER_V3.md and reports/router_v3/README.md.


## UPDATE — realistic public benchmark and confidence cascade

Added frozen 200-item realistic benchmark: GSM8K40 math, SQuAD v2 40 grounded QA, MMLU40 knowledge, Banking77 40 classification, HumanEval40 code execution tests. Results: strong70.5%, rules69.5%, learned_v2 69.0%, learned_v3 55.5%, learned_v3_quality70.0%, confidence cascade66.5%, medium61%, small24.5%. The synthetic router gains did not generalize to public tasks. The cascade using mean token logprob thresholds looked good on dev (81.6%) but was overconfident on realistic data. No default policy was changed. Added label-grader case-insensitive fix, HumanEval execution grader, CI workflow. See docs/REALISTIC_BENCHMARK.md and reports/real_bench/README.md.


## UPDATE — realistic dev follow-up and quality-first default

Built real_dev_500 from separate public splits (GSM8K train, SQuAD v2 train, MMLU validation, Banking77 train, MBPP sanitized). Collected 1500 zero-error GPU outcomes: small36.2%, medium60.8%, strong69.0%. Trained learned_v4 on realistic dev only: OOF69.4%, frozen benchmark69.5%, not better than always-strong70.5% or rules69.5%. Realistic-dev logprobs show confidence useful for classification/code/grounded but small-model confidence near random for knowledge/math; medium confidence better there. Real-dev global cascade improved to68.5% on frozen benchmark (from66.5% synthetic calibration) but still below strong/rules; per-category cascade also68.5%. Therefore switched quality-first default to always_strong, rules remains cheaper option, learned routers/cascades optional. Added evaluator 429 retry/resume. See reports/real_dev/README.md.


## UPDATE — RAG and verified math/code tools

Added local BM25 RAG over93 Wikipedia intro extracts with source URLs and [doc-id] citations (scripts/rag_ask.py, knowledge_search agent tool). Demo12/12 retrieval/citations; baseline and RAG both12/12 on simple facts. Added verified math workflow: strong model writes safe Python code, restricted interpreter executes it, retry on error; scored33/40=82.5% on realistic GSM8K subset vs strong35%. Verified code tracing runs exact fenced snippet;20/20=100% vs strong50%. Avg math latency7.98s, verified rate95%. See docs/RAG_AND_VERIFIED_TOOLS.md and reports/rag, reports/verified. No fine-tuning.


## UPDATE — Grounded Auto, strong-only mode, model comparison

GroundedAutoService uses a task-family classifier (99% frozen benchmark accuracy) to route math to verified code execution, code tracing to python_snippet, knowledge to RAG with citation audit, and everything else to always-strong fallback. Frozen real_bench_200:157/200=78.5% vs always-strong141/200=70.5%, math32/40 vs14/40. Added strong-only quality mode: one Qwen2.5-14B Q5_K_M server context12288,2 slots + gateway8000; gateway API/caching/streaming/metrics still work, only small/medium aliases/routers disabled. Compared Qwen3-14B Q4_K_M:145/200=72.5% vs old141/200=70.5%, but regressed knowledge/classification and verified math examples, so kept Qwen2.5 and did not delete old model. Candidate remains local. See docs/GROUNDED_AUTO.md, reports/grounded_auto/README.md, reports/model_compare/README.md.
