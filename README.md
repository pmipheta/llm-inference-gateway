# LLM Inference Gateway

## Watch the 86-second narrated demo

[![Play the 86-second narrated LLM Inference Gateway demo](site/assets/demo-poster.png)](site/assets/demo.mp4)

*The video walks through the architecture, bounded admission control, slot scaling, sustained mixed load, the Vulkan vs ROCm bake-off, and long-context boundaries. All charts use real measured data from this repo.*


[![CI](https://github.com/pmipheta/llm-inference-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/pmipheta/llm-inference-gateway/actions/workflows/ci.yml) · [Portfolio site](https://pmipheta.github.io/llm-inference-gateway/)

**New to this project? Start with [PROJECT_GUIDE.md](PROJECT_GUIDE.md)** — a plain-English walkthrough with architecture diagrams, results, commands and a glossary.

## Architecture diagrams

![Gateway architecture](docs/diagrams/gateway-architecture.png)

*The client calls the gateway on port 8000, which routes to local Qwen2.5 tiers on the Radeon GPU. Grounded Auto, RAG, verified tools and the agent team use the gateway; the agent workflow and verified tools are shown in the quality-workflows zone.*

![Grounded Auto routing flowchart](docs/diagrams/grounded-auto-flow.png)

*Grounded Auto classifies the task family, then routes to verified math, safe code tracing, RAG with citation audit, or always-strong fallback.*

See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) for the full plain-English explanation.

**Portfolio deployment:** the public GitHub Pages site is a static showcase and does not require your PC to be online. The interactive chat UI is served locally at http://127.0.0.1:8000/demo while the strong-only stack is running.

![Portfolio site preview](docs/screenshots/portfolio.png)
![Browser chat UI preview](docs/screenshots/chat-demo.png)

A production-minded, portfolio-ready **LLM inference gateway** with cost-aware tiered routing, exact response caching, per-client rate limiting, bounded concurrency, retries, timeout fallback, SSE streaming, and Prometheus-style metrics. It ships with a deterministic **evaluation harness**, a **learned router** trained from dev-split results, a **closed-loop load tester**, and a report generator.

Built and verified on a real **AMD Radeon RX 9060 XT 16 GB** on Windows. **Both GPU paths work:** native ROCm/PyTorch and faster llama.cpp Vulkan. Current local product mode is **strong-only**: one Qwen2.5-14B Q5_K_M Vulkan llama.cpp server (context 24,576 split across 4 slots of 6,144) plus Gateway on port 8000. The optional/experimental three-tier stack (small Qwen2.5-0.5B Q4_K_M, medium Qwen2.5-3B Q4_K_M, strong Qwen2.5-14B Q5_K_M) remains available through scripts/start_vulkan_product.ps1 and configs/vulkan.yaml. After evaluation on a frozen 200-item realistic public benchmark, the **quality-first default is always-strong**: 70.5% vs rules 69.5%, learned_v2 69.0%, learned_v3 55.5%, learned_v3_quality 70.0%, new realistic-dev learned_v4 69.5%, real-dev calibrated confidence cascades 68.5%. Synthetic 100-prompt results had favored learned_v2 (81% at 275 ms) but did not generalize. A realistic 500-example dev set from separate public splits is in eval/datasets/real_dev_500.jsonl. Grounded Auto reached 78.5% on the frozen benchmark. See [docs/REALISTIC_BENCHMARK.md](docs/REALISTIC_BENCHMARK.md), [reports/real_bench/README.md](reports/real_bench/README.md), [reports/real_dev/README.md](reports/real_dev/README.md), [docs/ROUTER_V3.md](docs/ROUTER_V3.md), [docs/OPTION_B_3TIER.md](docs/OPTION_B_3TIER.md), [docs/ROCM_GPU_FIX.md](docs/ROCM_GPU_FIX.md), and the historical [CPU-fallback report](reports/cpu_fallback/REPORT.md).

## CURRENT WORKING GPU SETUP — quick start

Both stacks are stopped at session end unless started with these commands. Use **one** stack at a time.

### A. Native ROCm / PyTorch on the Radeon (the original path — fixed)

Root cause was not a dead GPU: AMD COMGR could not create its compiler temp directory, so HIP crashed while building transfer kernels. Fixed with a writable project temp directory plus upgraded project-local ROCm 10.2 / PyTorch 2.15 wheels. Details: [docs/ROCM_GPU_FIX.md](docs/ROCM_GPU_FIX.md). Verified real GPU results: [reports/rocm_gpu_fixed/README.md](reports/rocm_gpu_fixed/README.md).

```powershell
cd C:\Users\computer\Documents\deepseek-harness\default-workspace\llm-inference-gateway
powershell -ExecutionPolicy Bypass -File scripts\start_rocm_product.ps1
```

Wait for READY, then open http://127.0.0.1:8000/docs. Stop with scripts\stop_rocm_product.ps1. The launcher sets TEMP/TMP/TMPDIR/ROCM_COMGR_TEMP_DIR to artifacts\rocm_tmp automatically and starts both bf16 models on the GPU plus the gateway.

### B. Vulkan llama.cpp — optional three-tier GPU setup (not the current default)

| Tier | Model | Port | Role |
| --- | --- | ---: | --- |
| small (Fast) | Qwen2.5-0.5B-Instruct Q4_K_M | 8001 | Structured extraction, easy formatting |
| medium | Qwen2.5-3B-Instruct Q4_K_M | 8002 | Classification, simple grounded QA, medium tasks |
| strong | Qwen2.5-14B-Instruct Q5_K_M | 8003 | Hard reasoning, math, coding, complex questions |

All three models and the gateway run together on the 16 GB Radeon. Measured VRAM used by the three llama-server processes is about **12.1 GiB** (9.5 GiB strong + 2.1 GiB medium + 0.5 GiB fast), with roughly **1.5 GiB headroom** on the card with desktop apps open. Optimized slot settings: **small** = 2 slots, context 2048 total (1024/slot); **medium** = 4 slots, context 4096 total (1024/slot); **strong** = 2 slots, context 4096 total (2048/slot).

```powershell
cd C:\Users\computer\Documents\deepseek-harness\default-workspace\llm-inference-gateway
powershell -ExecutionPolicy Bypass -File scripts\start_vulkan_product.ps1
```

Wait for READY, then open http://127.0.0.1:8000/docs or run scripts\chat.py. The launcher starts all three llama.cpp Vulkan servers and the gateway with configs/vulkan.yaml. Stop with scripts\stop_vulkan_product.ps1 before starting ROCm. Full details: [docs/OPTION_B_3TIER.md](docs/OPTION_B_3TIER.md). Optimized measurements: [reports/vulkan_gpu_option_b_tuned/README.md](reports/vulkan_gpu_option_b_tuned/README.md). Learned router: [reports/router_v2/README.md](reports/router_v2/README.md). The earlier unoptimized Option B measurements remain in [reports/vulkan_gpu_option_b/README.md](reports/vulkan_gpu_option_b/README.md) and the original two-tier results in [reports/vulkan_gpu/README.md](reports/vulkan_gpu/README.md). Model binaries and weights are local and gitignored.

### Easiest way to ask a question (no API knowledge needed)

With either GPU stack running:

```powershell
.\.venv\Scripts\python.exe scripts\chat.py
```

Type a question, press Enter, read the streamed answer. Type exit to quit. One-shot example:

```powershell
.\.venv\Scripts\python.exe scripts\chat.py "Explain caching in two sentences."
.\.venv\Scripts\python.exe scripts\chat.py --model medium "Classify this support ticket: my invoice was charged twice."
.\.venv\Scripts\python.exe scripts\chat.py --model strong "What is 17 + 25?"
```

The current strong-only config exposes only `auto`, `strong`, and `route:always_strong` in `/v1/models`; small/medium servers and learned routes are not running. When you start the optional three-tier config, `--model route:rules` selects the cheaper keyword policy (extraction→small, classification/grounded QA→medium, math/code→strong), and optional learned policies are `route:learned_v2`, `route:learned_v3`, `route:learned_v3_quality`, `route:learned_v4`. Force small/medium/strong explicitly with `--model`. Or open http://127.0.0.1:8000/docs in a browser and use POST /v1/chat/completions interactively.

### Realistic external benchmark (new)

A frozen 200-item benchmark from public datasets — GSM8K math, SQuAD v2 grounded QA, MMLU knowledge, Banking77 classification, and HumanEval code graded by unit tests — is available in eval/datasets/real_bench_200.jsonl. On this benchmark always-strong scored **70.5%**, rules **69.5%**, learned_v2 **69.0%**, learned_v3 **55.5%**, learned_v3_quality **70.0%**, and a logprob confidence-cascade prototype **66.5%**. The synthetic router gains did not generalize to realistic public tasks. Quality-first default is always-strong; other routing policies are optional experiments. Details: [docs/REALISTIC_BENCHMARK.md](docs/REALISTIC_BENCHMARK.md) and [reports/real_bench/README.md](reports/real_bench/README.md). GitHub Actions CI is configured in .github/workflows/ci.yml.

### Grounded Auto and strong-only quality mode (new)

- **Grounded Auto:** task-family dispatcher routes math to verified code execution, code tracing to python_snippet, knowledge to cited RAG, else always-strong fallback. Frozen real_bench_200: **157/200 = 78.5%** vs always-strong70.5%. Run scripts/grounded_auto.py "question".
- **Strong-only mode:** scripts/start_strong_only_product.ps1 runs only the chosen strong 14B model (Qwen2.5 Q5_K_M) with context24576 split across 4 slots (6144/slot) + gateway8000; launcher accepts -Slots, -Context and -GatewayConfig overrides. Gateway features still work; small/medium aliases/routers disabled. Stop with scripts/stop_strong_only_product.ps1.
- **Model comparison:** Qwen3-14B Q4_K_M scored72.5% vs old Qwen2.5 Q5_K_M70.5% on frozen benchmark, but regressed knowledge/classification and verified-math examples; old model kept. Details: [docs/GROUNDED_AUTO.md](docs/GROUNDED_AUTO.md), reports/grounded_auto/README.md, reports/model_compare/README.md.

### RAG knowledge and verified math/code tools (new)

- **RAG:** local BM25 knowledge base of 93 Wikipedia intro extracts (data/knowledge_base.jsonl), top-3 grounded answer with [doc-id] citations. Run scripts/rag_ask.py. The agent tool registry now includes knowledge_search.
- **Verified math:** strong model writes a safe Python snippet, restricted interpreter executes it, printed result is returned only if execution succeeds (one retry on error). Run scripts/verified_solve.py --mode math "..." — scored **33/40=82.5%** on realistic GSM8K math vs strong35%.
- **Verified code tracing:** extracts fenced Python and runs restricted python_snippet; **20/20=100%** on synthetic code tests vs strong50%. Run scripts/verified_solve.py --mode code "...".
- RAG demo: 12/12 retrieval hit@3 and 12/12 correct citations; baseline also got all 12 simple facts, so this demonstrates grounding/citations, not an accuracy gain.
- Details: [docs/RAG_AND_VERIFIED_TOOLS.md](docs/RAG_AND_VERIFIED_TOOLS.md), reports/rag/README.md, reports/verified/README.md. Tests now include RAG and verified workflows.

### Quality-first agent team (new)

A planner → strong workers → independent reviewer layer sits above the gateway. It uses structured Pydantic contracts, bounded retries, safe tools (calculator, support-policy lookup, restricted Python snippet verification), SQLite audit logs, and approved-run episodic memory. It never changes model weights and never executes arbitrary shell commands.

```powershell
# with the optimized Vulkan stack running
.\.venv\Scripts\python.exe -m llm_gateway.agents "Your task here."
.\.venv\Scripts\python.exe -m llm_gateway.agents "Your ticket task" --task-type ticket_triage --json
.\.venv\Scripts\python.exe -m llm_gateway.agents "Your task" --no-memory
```

Evaluation on 20 frozen held-out prompts (4 per category, memory off): **agent team 18/20 = 90%** vs **single always-strong 16/20 = 80%**, rules 74% on the full100. The agent fixed three strong misses (code/math) and lost one extraction format case. Cost: average **23.9 s** end-to-end and ~3,242 tokens per task vs ~0.43 s backend latency and ~92 tokens for one strong call — about 35× tokens and 55× latency. Use it for quality-first work; use the cheap learned router for routine traffic.

Details: [docs/AGENT_TEAM.md](docs/AGENT_TEAM.md) and [reports/agent_v1/README.md](reports/agent_v1/README.md). Real runs are logged to gitignored artifacts/agent_runs.sqlite3. Feedback export excludes evaluation logs and is gated (not enough real runs yet to retrain the router).

Measured summary (real Radeon GPU, 8-second closed-loop levels, max_tokens 64, zero errors):

| Backend + model | Concurrency 1 | Concurrency 2 | Concurrency 4 | p95 at c4 |
| --- | --- | --- | --- | --- |
| **Optimized Vulkan small 0.5B Q4_K_M** | 6.67 req/s | 11.02 req/s | 11.35 req/s | 403 ms |
| **Optimized Vulkan medium 3B Q4_K_M** | 2.25 req/s | 4.02 req/s | **5.87 req/s** | 1075 ms |
| **Optimized Vulkan strong 14B Q5_K_M** | 0.41 req/s | **0.85 req/s** | **0.83 req/s** | **5591 ms** |
| Original unoptimized Option B medium 3B | 2.27 req/s | 4.09 req/s | 4.29 req/s | 1054 ms |
| Original unoptimized Option B strong 14B | 0.42 req/s | 0.50 req/s | 0.50 req/s | 9046 ms |
| Native ROCm Transformers small 0.5B bf16 | 0.84 req/s | 0.82 req/s | 0.79 req/s | 5446 ms |
| Native ROCm Transformers strong 3B bf16 | 0.49 req/s | 0.58 req/s | 0.53 req/s | 7869 ms |

Tuning parallel slots raised medium c4 throughput **36.8%** and strong 14B c2/c4 throughput **65–71%**, while strong c4 p95 latency fell **38%**; small stayed at its low-latency two-slot setting. Strong sample counts remain small (4–10 per level), so p95 is descriptive. Native ROCm uses the simpler eager reference engine; Vulkan uses optimized quantized kernels. Model precision differs across paths; do not assume equal accuracy without evaluating them separately.

---

## Serving performance benchmark

Run the reproducible streaming benchmark:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_serving.py --concurrency 1 2 4 8 --samples 4 --max-tokens 96
```

Measured on AMD Radeon RX 9060 XT 16 GB, strong-only Qwen2.5-14B-Instruct Q5_K_M on Vulkan llama.cpp (2 backend slots, Gateway max_inflight 8), cold cache, streaming:

| Concurrency | Requests | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 374 ms | 378 ms | 3427 ms | 3952 ms | 26.54 | 23.98 |
| 2 | 4 | 484 ms | 560 ms | 3448 ms | 4225 ms | 25.88 | 43.92 |
| 4 | 4 | 607 ms | 4534 ms | 4400 ms | 7907 ms | 25.04 | 44.00 |
| 8 | 8 | 4531 ms | 11879 ms | 8096 ms | 14767 ms | 25.62 | 47.26 |

**Baseline finding:** all 20 requests succeeded with exact backend usage. Throughput scales ~1.83× from c=1→2, then plateaus at 44–47 tok/s because llama.cpp has **2 slots** while Gateway allowed 8 in-flight requests. Extra requests queued: p95 TTFT rose from 0.38 s at c=1 to 11.9 s at c=8. This motivated bounded admission control.

### Admission control: before vs after

The strong-only profile now uses `max_inflight: 2` (matches the two llama.cpp slots), `max_queue_depth: 2`, and `queue_timeout_s: 5`. When two requests are running and two are already waiting, further requests fail fast with **HTTP 429 `queue_full` + `Retry-After: 1`** instead of silently waiting 12 seconds.

![Serving benchmark: before vs after bounded admission](reports/charts/serving_benchmark_baseline_vs_admission.png)

*Raw chart files:* [PNG](reports/charts/serving_benchmark_baseline_vs_admission.png) · [SVG](reports/charts/serving_benchmark_baseline_vs_admission.svg)

| Concurrency | Answered | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 373 ms | 385 ms | 3369 ms | 3975 ms | 26.58 | 24.09 | 0.283 |
| 2 | 4/4 | 0 | 441 ms | 534 ms | 3526 ms | 4329 ms | 25.46 | 43.28 | 0.509 |
| 4 | 4/4 | 0 | 579 ms | 4281 ms | 4114 ms | 6964 ms | 26.88 | 48.81 | 0.574 |
| 8 | 4/8 | 4 | 672 ms | 4278 ms | 4114 ms | 7306 ms | 27.60 | 48.30 | 0.547 |

At c=8, accepted throughput is essentially unchanged (48.30 vs 47.26 tok/s before) while **p95 TTFT for admitted requests falls from 11.88 s to 4.28 s (−64%) and p95 end-to-end drops from 14.77 s to 7.31 s (−51%)**. Four excess requests fail immediately with 429 instead of consuming a 12-second queue slot. Latency panels include admitted requests only; rejection rate is shown explicitly. At c=4, two queued requests still wait one generation cycle, so tail latency remains high — truthful tradeoff of queue depth 2. Increasing llama.cpp slots or reducing queue depth to 1 are the next experiments.

### Parallel-slot scaling

![Slot scaling: capacity vs context tradeoffs](reports/charts/slot_scaling.png)

*PNG/SVG:* [chart](reports/charts/slot_scaling.png) · [SVG](reports/charts/slot_scaling.svg)

Sweep settings: backend `max_inflight=slots`, `max_queue_depth=0` to isolate decode capacity; total context fixed at 12288 except the final 24576 configuration. GPU dedicated memory sampled from Windows counters and includes other GPU users.

| Config | Slots | Total ctx | Ctx/slot | GPU dedicated | Peak throughput | Peak TTFT p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 slots, 12288 | 2 | 12288 | 6144 | ~14.0 GB | 42.0 tok/s @c=2 | 0.65 s @c=2 |
| 4 slots, 12288 | 4 | 12288 | 3072 | ~14.0 GB | 69.0 tok/s @c=4 | 0.74 s @c=4 |
| 8 slots, 12288 | 8 | 12288 | 1536 | ~14.2 GB | 83.1 tok/s @c=8 | 1.09 s @c=8 |
| **4 slots, 24576** | **4** | **24576** | **6144** | **~14.3 GB** | **63.7 tok/s @c=4** | **0.89 s @c=4** |

Findings:
- More slots increase total throughput: 4 slots at c=4 reach ~69 tok/s (same total context), and 8 slots reach ~83 tok/s at c=8.
- But splitting a fixed context budget shrinks per-slot context: 6144 → 3072 → 1536 tokens. Not safe for long RAG prompts.
- **4 slots with total context 24576 fits in ~14.3 GB**, preserves 6144 tokens per slot and lifts peak throughput from 42→64 tok/s at c=4 (+52%) versus the 2-slot same-context baseline. This is now the strong-only default: 4 slots, 6144 context per slot, `max_inflight=4`, `max_queue_depth=2`.
- 8 slots is the throughput winner (~83 tok/s) but only 1536 tokens/slot — suitable only for short prompts.

### Sustained mixed-load benchmark

Open-loop Poisson arrivals, not closed-loop fixed workers: short(max24) 40% / medium(max64) 35% / long(max128) 25%, unique cache-busted prompts. Nominal run: 60 s at 0.8 offered req/s (43 requests). Overload run: 30 s at 1.6 offered req/s (56 requests).

![Sustained mixed load before/after](reports/charts/mixed_load.png)

*PNG/SVG:* [chart](reports/charts/mixed_load.png) · [SVG](reports/charts/mixed_load.svg)

| Run | Profile | Offered | Answered | 429 rejected | Accepted tok/s | TTFT p95 | E2E p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal 0.8 req/s | 2 slots + queue2 | 43 | 43 | 0 | 28.2 | 1.90 s | 4.67 s |
| Nominal 0.8 req/s | **4 slots + queue2** | 43 | 43 | 0 | 27.7 | **0.57 s** | 5.07 s |
| Overload 1.6 req/s | 2 slots + queue2 | 56 | 33 | 23 | 40.9 | 3.63 s | 5.69 s |
| Overload 1.6 req/s | **4 slots + queue2** | 56 | **45** | **11** | **60.2** | **1.81 s** | 6.94 s |

Findings:
- Nominal sustained load: both profiles answer all 43; 4 slots cut p95 TTFT 1.90→0.57 s; p95 end-to-end is similar (4.67→5.07 s).
- Overload: 4 slots raise answered requests 33→45, cut rejections 23→11 and accepted throughput 40.9→60.2 tok/s; p95 TTFT 3.63→1.81 s.
- p95 end-to-end under overload rises 5.69→6.94 s because more long requests are accepted and each stream decodes slower under load. More capacity does not eliminate tail-latency tradeoffs — report both.
- All runs: 0 other errors, 0 estimated-usage requests. Reports: [slot metadata](reports/slot_sweep_metadata.json), [s2](reports/slot_sweep_s2.md), [s4](reports/slot_sweep_s4.md), [s8](reports/slot_sweep_s8.md), [s4 high-context](reports/slot_sweep_s4_ctx24576.md), [mixed nominal](reports/serving_mixed_load_s4.md), [mixed overload](reports/serving_mixed_load_s4_overload.md).


The benchmark also found and fixed a Gateway bug: streaming `stream_options.include_usage` was not forwarded to the backend, so streaming token usage was estimated rather than exact. Raw JSON/Markdown: [reports/serving_benchmark.md](reports/serving_benchmark.md), [reports/serving_benchmark.json](reports/serving_benchmark.json).

### Engine bake-off: Vulkan llama.cpp vs ROCm PyTorch

![Engine bake-off chart](reports/charts/engine_bakeoff.png)

*PNG/SVG:* [chart](reports/charts/engine_bakeoff.png) · [SVG](reports/charts/engine_bakeoff.svg)

Compared the two engines actually deployable on this Windows/Radeon machine with Qwen2.5-3B-Instruct. This is an engine+precision stack comparison: Vulkan llama.cpp used Q4_K_M GGUF with 8 slots / 24576 total context / zero queue; ROCm used native PyTorch bf16 HF weights through the existing engine.

| Metric at concurrency 8 | Vulkan llama.cpp Q4_K_M | ROCm PyTorch bf16 | Difference |
| --- | ---: | ---: | ---: |
| Aggregate output throughput | **157.53 tok/s** | 25.39 tok/s | **6.2× higher** |
| p95 TTFT | **2.06 s** | 20.96 s | **10.2× lower** |
| p95 end-to-end | **3.86 s** | 24.57 s | **6.4× lower** |
| Requests/s | **2.069** | 0.326 | 6.3× higher |
| Decode tok/s per active stream (p50) | 32.88 | 26.0 | — |

At c=1 Vulkan is 79.71 vs ROCm 19.3 aggregate tok/s. Vulkan also scales to c=8; ROCm PyTorch throughput stays ~25 tok/s while latency grows linearly, consistent with serialized generation.

**What is not measured:** vLLM is not installed; a pip dry-run selected vllm-0.35.0 source tarball and failed on Windows long-path extraction, so no vLLM ROCm numbers are claimed. A ROCm-built llama.cpp binary is also not present; only Vulkan llama.cpp is installed. This is not a same-precision kernel benchmark — Q4_K_M vs bf16 precision is part of the deployable difference. Summary: [reports/engine_bakeoff_summary.json](reports/engine_bakeoff_summary.json); raw: [Vulkan](reports/engine_vulkan_3b.md), [ROCm](reports/engine_rocm_3b.md).

### Long-context validation on the new 4-slot profile

![Long-context validation chart](reports/charts/long_context.png)

*PNG/SVG:* [chart](reports/charts/long_context.png) · [SVG](reports/charts/long_context.svg)

Sequential cold-cache streaming on strong-only Qwen2.5-14B Q5_K_M, 4 slots, 24576 total context (6144 per slot), max_tokens 32, two repetitions per prompt size (8 measured requests, warmup excluded).

| Actual prompt tokens | TTFT mean | End-to-end mean | Prompt processing tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 578 | 0.88 s | 2.34 s | 654 | 21.30 |
| 2109.5 | 2.52 s | 3.72 s | 837 | 15.79 |
| 4158.5 | 4.98 s | 5.54 s | 834 | 11.71 |
| 5658 | 7.19 s | 8.01 s | 787 | 9.75 |

All 8 measured requests succeeded. Prompt processing stays around 790–840 tok/s after warmup, while TTFT grows roughly linearly with prompt length and per-stream decode slows as KV context grows (21.3→9.75 tok/s). At ~5658 tokens only ~486 tokens remain in the 6144-token per-slot budget for output; larger RAG prompts need a larger context budget or fewer slots. A prompt near the slot limit can succeed, but this is a capacity boundary, not comfortable headroom. Raw: [reports/long_context_benchmark.json](reports/long_context_benchmark.json), [report](reports/long_context_benchmark.md).

### Uploaded-document RAG (Gateway document store)

The Gateway can now learn from files you upload — no separate AskData process needed. Use the **Uploaded documents** panel in the demo sidebar, or the API. The demo sidebar has one **Uploaded documents** panel: choose a file, click **Upload**, then ask normally in the chat box. There is no separate Ask docs button, answer-mode dropdown or collection field in the demo — the UI always uses collection `default` and the normal Send button tries RAG first, then falls back to normal 14B chat when the documents do not answer. Chat metadata shows `uploaded docs · filename · answered · latency`. Meta questions such as “do you see my resume?” are recognized as document-presence checks and answered clearly instead of a generic refusal. Generic insufficient RAG answers also name the searched documents.

```powershell
# upload .md / .markdown / .txt / .pdf into a collection (default collection if omitted)
curl.exe -F "file=@data/sample_documents/refund_policy.md" -F "collection=default" http://127.0.0.1:8000/v1/documents

# list / delete
curl.exe "http://127.0.0.1:8000/v1/documents?collection=default"
curl.exe -X DELETE http://127.0.0.1:8000/v1/documents/doc-e1a19cd79cd8

# ask over the uploaded documents
curl.exe -X POST http://127.0.0.1:8000/v1/rag/query -H "Content-Type: application/json" -d "{\"collection\":\"default\",\"question\":\"How long do customers have to request a refund?\"}"
```

- Text and selectable PDF pages are extracted (PDF page numbers retained); scanned image-only PDFs need OCR and are rejected clearly.
- Chunks ~500 chars with 80 overlap; hybrid BM25 + local dense embeddings + RRF; per-collection persistent JSON under ignored `data/documents/`.
- Limits: 10 MB per document, 100 PDF pages, 50 documents per collection. Collections are 1–48 letters/digits/underscore/hyphen.
- Answers use the same evidence protocol: JSON answer + citations + verbatim quotes; one repair then honest refusal. Citation IDs look like `doc-e1a19cd79cd8-c0`.
- Live verification: uploaded `data/sample_documents/refund_policy.md` and asked about refund timing. Response: 45 days / refunded within 5 business days, answered=true, attempts=1, retrieval_mode=hybrid, source `refund_policy.md`.
- Also live-tested an uploaded `prince_resume.pdf` (8 chunks): skills and candidate-name questions answered with citations on attempt 1 after fixing quote validation for adjacent cited chunks. Duplicate uploads are deduplicated by SHA-256 and ignored in retrieval.
- Document RAG default output budget is 768 tokens so evidence JSON is not truncated; the parser now rejects nested `{id,quote}` objects as if they were the top-level RAG reply.
- Tests: `tests/test_document_rag.py` covers upload/list/delete, PDF page metadata, validation, API, and cited query. Full Gateway suite: **1265 passed**.

## 1. What is in this repository?

| Area | What it does |
|---|---|
| OpenAI-compatible gateway | FastAPI service exposing /health, /v1/models, /v1/chat/completions, /metrics, /admin/stats |
| Configurable model tiers | Vulkan Option B: small 0.5B Q4_K_M, medium 3B Q4_K_M, strong 14B Q5_K_M. ROCm config: small 0.5B and strong 3B in bf16. The gateway supports small / medium / strong |
| Routing policies | **Default always_strong** (quality-first after realistic evaluation); rules (cheaper), learned_v2 (250 synthetic prompts), learned_v3/quality (1,250 synthetic prompts), learned_v4 (500 realistic dev prompts), constant tiers, earlier two-tier logistic router kept for history. Confidence cascades are evaluated prototypes, not default |
| Caching | exact-match, tenant-scoped, LRU + TTL, deterministic temperatures only, bypass header for evaluation |
| Rate limiting | per-client token bucket with burst, HTTP 429 + Retry-After |
| Backpressure | per-backend async semaphore, bounded queue timeout, backend retries with exponential backoff |
| Fallback | optional per-tier fallback target; never after a stream already emitted tokens |
| Streaming | SSE with final usage, gateway metadata, TTFT metric, cache replay, mid-stream error event |
| Metrics | counters/histograms for requests, latency, TTFT, tokens, estimated cost, cache, rate limits |
| Backend adapters | generic OpenAI-compatible HTTP (vLLM, llama.cpp server, LM Studio, Ollama /v1, hosted APIs) + clearly labelled mock |
| Local engine | Optional FastAPI + Hugging Face Transformers server with per-model lock, TextIteratorStreamer, health/VRAM info |
| Evaluation | Original 200 deterministic prompts (100 dev / 100 held-out), plus 150 new dev-only training prompts for router v2; no LLM judge; bootstrap confidence intervals |
| Learned router v2 | scikit-learn multinomial logistic regression on TF-IDF + handcrafted features, 250 dev-only examples, 5-fold OOF hyperparameter/threshold selection, joblib artifact. Held-out: 81% vs rules 74%, same as always-strong 81%, 44% less backend latency than strong |
| Load testing | closed-loop asyncio client, per-concurrency latency percentiles, throughput, output tok/s, estimated cost |
| Reports | Markdown + polished self-contained HTML with inline SVG charts, built only from measured artifacts |

## 2. Quick start: simulated demo (no GPU or models needed)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,report]"
python -m llm_gateway --config configs/demo.mock.yaml
```

In a second terminal:

```powershell
$body = @{
  model = "auto"
  messages = @(@{ role = "user"; content = "Calculate how many apples remain: 5 minus 2." })
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -Body $body -ContentType application/json
```

The demo uses **mock backends**. Every mock response starts with a simulated marker and /health reports simulated=true. Numbers from mock runs are never presented as model quality.

Docker (simulated mode):

```powershell
docker compose up --build
# or without Compose
docker build -t llm-gateway-demo .
docker run --rm -p 8000:8000 llm-gateway-demo
```

## 3. Real AMD ROCm setup on Windows (the intended hardware path)

Verified on this machine with Python 3.13, PyTorch 2.13.0+rocm10.0.0 (HIP 7.15), and a Radeon RX 9060 XT 16 GB. Both models load together in bfloat16 (about 7 GB of weights) with room for KV cache.

### Prerequisites

- Windows with a working ROCm-enabled PyTorch where python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))" prints True and AMD Radeon RX 9060 XT.
- Python 3.11+; the ROCm PyTorch wheel must match your Python version and GPU (follow AMD's ROCm-on-Windows instructions for the Radeon RX 9060 XT / gfx1200). CPU-only PyTorch works with the CPU fallback config but does not reproduce GPU performance.
- About 10 GB free disk for the two Hugging Face snapshots (cached under .models/hf in this workspace).

```powershell
# from the project root
python -m venv .venv --system-site-packages   # reuse an existing ROCm PyTorch install
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,report]"                 # torch/transformers already available with system-site-packages
$env:HF_HOME = (Join-Path (Get-Location) ".models\hf")
$env:HF_HUB_DISABLE_SYMLINKS = "1"            # needed on Windows without Developer Mode
python scripts/download_models.py              # downloads Qwen/Qwen2.5-0.5B-Instruct and Qwen/Qwen2.5-3B-Instruct
```

Terms: both Qwen2.5 checkpoints are Apache-2.0; review their model cards before redistribution. This repository does not bundle weights.

### Start the engine, then the gateway

Terminal A (local inference engine on port 8001):

```powershell
$env:HF_HOME = (Join-Path (Get-Location) ".models\hf")
$env:HF_HUB_OFFLINE = "1"          # use the already-downloaded snapshots; avoids slow online metadata checks
$env:TRANSFORMERS_OFFLINE = "1"
python -m llm_gateway.engine --config configs/amd.engine.yaml
```

Wait until the log prints Engine ready and http://127.0.0.1:8001/health reports ready=true. Cold loading both models takes roughly 30–55 s; the terminal stays silent while it is serving, which is normal. Cold loading both models took about 33 s in the real GPU verification.

Terminal B (gateway on port 8000):

```powershell
# Before router_learned.json exists, use the baseline config (no learned policy):
python -m llm_gateway --config configs/amd.baseline.yaml
# After training the router, the full config works:
python -m llm_gateway --config configs/amd.rocm.yaml
```

Quick real request:

```powershell
$body = @{ model = "auto"; messages = @(@{ role = "user"; content = "Extract order_id and refund_amount as JSON from: order ORD-777, refund 12.50 dollars. Return only JSON." }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -Body $body -ContentType application/json
```

Example streaming call with Python:

```python
import json, httpx
with httpx.stream("POST", "http://127.0.0.1:8000/v1/chat/completions", timeout=180, json={
    "model": "auto",
    "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
    "stream": True, "max_tokens": 32,
}) as response:
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            chunk = json.loads(line[6:])
            if chunk.get("choices"):
                print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)
```

### CPU fallback engine

When a ROCm GPU is unavailable (or for functional checks on a laptop), use the same engine and gateway with a CPU engine config:

```powershell
python -m llm_gateway.engine --config configs/cpu.fallback.engine.yaml   # terminal A
python -m llm_gateway --config configs/amd.baseline.yaml                 # terminal B; backend URL is identical
```

CPU timings are not GPU results. The full model-quality evaluation in this repository was run this way after the Radeon driver fault and is clearly labelled in the report.

### Using another OpenAI-compatible engine

The gateway does not depend on the bundled engine. Copy configs/amd.rocm.yaml and change the backend block:

```yaml
backends:
  rocm:
    type: openai_http
    max_inflight: 16
    openai:
      base_url: http://127.0.0.1:8001/v1   # vLLM/Linux ROCm, llama.cpp server, LM Studio, Ollama /v1, hosted URL
      api_key_env: HOSTED_LLM_API_KEY       # optional; name of an environment variable, never the key itself
      timeout_s: 180.0
```

Set models and pricing to match what that server serves. For hosted APIs, configure pricing.models.[model].input_per_million and output_per_million in the pricing section to get token-based cost estimates.

## 4. API cheat sheet

```http
POST /v1/chat/completions
Content-Type: application/json
X-Gateway-No-Cache: true        # optional; bypass cache for evaluation/debug
Authorization: Bearer <key>     # required only when server.api_keys is non-empty
```

Body fields supported: model, messages (system/user/assistant text), temperature, top_p, max_tokens, stream, stop, seed, n=1. model can be:

| model value | Meaning |
|---|---|
| auto / gateway | use routing.default_policy |
| small / strong | explicit tier; bypasses routing |
| route:rules, route:learned, route:always_small, route:always_strong | named routing policy for experiments or A/B tests |

Response is OpenAI-compatible with an extra gateway object: policy, tier, route_reason, actual_model, cache status, fallback_used, attempts, token usage, estimated cost and basis, latency and backend latency. Streaming responses end with a final chunk containing usage and gateway metadata.

Useful headers on responses: x-request-id, x-gateway-policy, x-gateway-tier, x-gateway-model, x-gateway-cache, x-gateway-fallback.

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, GET /metrics (Prometheus text), GET /admin/stats, GET /docs (Swagger UI).

Example: cache bypass and explicit policy:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -Headers @{ "X-Gateway-No-Cache" = "true" } -ContentType application/json -Body (@{ model = "route:rules"; messages = @(@{ role = "user"; content = "Extract the label." }) } | ConvertTo-Json -Depth 5)
```

## 5. Evaluation workflow

Dataset: [eval/datasets](eval/datasets) — dev.jsonl, test.jsonl, manifest.json. Regenerate deterministically with python scripts/build_eval_dataset.py; the files are committed so reported runs are reproducible.

1. Start engine and gateway (baseline config first).
2. Run dev baselines. Always disable cache in the harness (it sends X-Gateway-No-Cache automatically).
3. Train the learned router from dev results only.
4. Inspect configs/amd.rocm.yaml: switch policy rules to your dev-chosen rules before using the default auto. Then start the full gateway config.
5. Run held-out test policies once. Use --resume for long runs; completed prompt IDs are skipped and partial trailing lines are ignored.
6. Run load tests, collect metadata, generate report.

```powershell
$env:PYTHONUTF8 = "1"
# Dev baselines (only these are read by router training)
python -m llm_gateway.evaluation.harness --dataset eval/datasets/dev.jsonl --model small  --label dev_small  --output reports/amd_rocm/results/dev_small.jsonl  --summary reports/amd_rocm/summaries/dev_small.json  --timeout-s 240
python -m llm_gateway.evaluation.harness --dataset eval/datasets/dev.jsonl --model strong --label dev_strong --output reports/amd_rocm/results/dev_strong.jsonl --summary reports/amd_rocm/summaries/dev_strong.json --timeout-s 240
# Train and export pure-Python router artifact (never reads test.jsonl)
python -m llm_gateway.router_train --dev-small-results reports/amd_rocm/results/dev_small.jsonl --dev-strong-results reports/amd_rocm/results/dev_strong.jsonl --dataset eval/datasets/dev.jsonl --output configs/router_learned.json --report artifacts/router_dev_report.json
# Dev integration checks for routed policies (optional, actual requests through gateway)
python -m llm_gateway.evaluation.harness --dataset eval/datasets/dev.jsonl --model route:rules   --label dev_rules   --output reports/amd_rocm/results/dev_rules.jsonl   --summary reports/amd_rocm/summaries/dev_rules.json
python -m llm_gateway.evaluation.harness --dataset eval/datasets/dev.jsonl --model route:learned --label dev_learned --output reports/amd_rocm/results/dev_learned.jsonl --summary reports/amd_rocm/summaries/dev_learned.json
# Restart gateway with configs/amd.rocm.yaml, then held-out test policies
python -m llm_gateway.evaluation.harness --dataset eval/datasets/test.jsonl --model small  --label test_small  --output reports/amd_rocm/results/test_small.jsonl  --summary reports/amd_rocm/summaries/test_small.json
python -m llm_gateway.evaluation.harness --dataset eval/datasets/test.jsonl --model strong --label test_strong --output reports/amd_rocm/results/test_strong.jsonl --summary reports/amd_rocm/summaries/test_strong.json
python -m llm_gateway.evaluation.harness --dataset eval/datasets/test.jsonl --model route:rules   --label test_rules   --output reports/amd_rocm/results/test_rules.jsonl   --summary reports/amd_rocm/summaries/test_rules.json
python -m llm_gateway.evaluation.harness --dataset eval/datasets/test.jsonl --model route:learned --label test_learned --output reports/amd_rocm/results/test_learned.jsonl --summary reports/amd_rocm/summaries/test_learned.json
# Set default_policy to the dev-selected winner in configs/amd.rocm.yaml, then verify auto once
python -m llm_gateway.evaluation.harness --dataset eval/datasets/test.jsonl --model auto --label test_auto --output reports/amd_rocm/results/test_auto.jsonl --summary reports/amd_rocm/summaries/test_auto.json --limit 5
```

Note: dev_rules / dev_learned rows are optional integration runs; the training script reads only dev_small and dev_strong JSONL. For final reported measurements see the run directory and report; the commands above use reports/amd_rocm as a convenient template. Do not mix CPU timings and GPU timings in one report directory.

### Load test and report

```powershell
# Use configs/amd.loadtest.yaml for real hardware benchmarks (high rate-limit burst, log_requests off)
python -m llm_gateway.loadtest --gateway-url http://127.0.0.1:8000 --model small  --label small  --workload eval/loadtest_prompts.jsonl --concurrency 1,2,4,8 --duration 15 --max-tokens 96 --output reports/amd_rocm/load/load_small.json
python -m llm_gateway.loadtest --gateway-url http://127.0.0.1:8000 --model strong --label strong --workload eval/loadtest_prompts.jsonl --concurrency 1,2,4,8 --duration 15 --max-tokens 96 --output reports/amd_rocm/load/load_strong.json
python scripts/collect_run_metadata.py --run-dir reports/amd_rocm --config configs/amd.rocm.yaml
python -m llm_gateway.evaluation.report --run-dir reports/amd_rocm --config configs/amd.rocm.yaml
```

For a GPU run use a separate run directory (for example reports/amd_rocm_gpu) and pass it consistently to harness --output/--summary, loadtest --output, collect_run_metadata.py and report. The committed measured runs live under reports/cpu_fallback.

## 6. Routing policies

- constant: always_small, always_strong.
- rules: first matching regex in configs/amd.rocm.yaml wins; regexes are matched against the last user message only. Default tier applies otherwise. The shipped rules were selected using dev results and kept deliberately simple and transparent.
- learned: standardized logistic regression on 13 handcrafted prompt features (length, question marks, code/math/logic/negation/multi-step/explanation cues, etc.). It predicts whether small will answer correctly; route to small if probability ≥ tuned threshold. The artifact configs/router_learned.json contains weights, means, scales, and threshold so runtime needs only the standard library. Training code uses dev only, 5-fold stratified out-of-fold probabilities to pick C and threshold; selection minimizes mean measured backend latency (compute-cost proxy) subject to dev accuracy within a tolerance of always-strong. See [docs/EVALUATION.md](docs/EVALUATION.md).

## 7. Testing

```powershell
python -m pytest -q                 # 1265 deterministic unit/contract/property tests, no GPU or network required
python -m ruff check src tests
```

Tests cover cache TTL/LRU/tenant isolation, token bucket refill, routing rules/learned artifact math, HTTP adapter non-streaming/streaming/timeout/error mapping, service retries/fallback/mid-stream failure/semaphore backpressure, API validation/auth/rate-limit/SSE contracts, grading, dataset integrity and ground-truth sanity, router training, load summary math, and report rendering.

## 8. Project layout

```text
src/llm_gateway/
  app.py, service.py          FastAPI transport + gateway orchestration
  backends/                   openai_http.py, mock.py, factory.py, base.py
  routing/                    features.py, policies.py
  cache.py, rate_limit.py     in-memory exact cache, token bucket
  pricing.py, metrics.py      cost estimator, Prometheus/JSON metrics
  engine/                     local Transformers server + runtime
  evaluation/                 dataset.py, graders.py, metrics.py, harness.py, report.py
  router_train.py             dev-only learned router trainer/exporter
  loadtest/runner.py          closed-loop load test client
configs/                      mock demo, AMD engine/gateway/baseline/loadtest, CPU fallback engine
eval/datasets/                frozen dev.jsonl / test.jsonl / manifest.json (committed)
eval/loadtest_prompts.jsonl   fixed 8-prompt general-assistant workload
scripts/                      build_eval_dataset.py, download_models.py, collect_run_metadata.py
docs/                         ARCHITECTURE.md, EVALUATION.md, AMD_VERIFICATION.md, RESUME_NOTES.md, FINAL_EXPLANATION.md
reports/cpu_fallback/         measured real-model evaluation results, REPORT.md, report.html, charts, metadata
artifacts/amd_gpu_verification/ preserved evidence of the live AMD GPU verification
artifacts/router_dev_report.json  dev OOF router selection report (measured)
tests/                        pytest suite
```

## 9. Honest limitations

This is a single-process portfolio system, not a hardened multi-tenant production deployment. In-memory cache and rate limits are per process; use Redis or another shared store for replicas. The local engine is deliberately simple eager Transformers with no continuous batching and is CPU-fallback for the complete reported evaluation due to the GPU driver fault. Always-strong is a measured baseline, not an oracle. The synthetic 200-prompt verifiable suite is small and not a general leaderboard; confidence intervals are wide. See the report for full threats to validity.

## 10. License

MIT for the code in this repository. Qwen model weights are not included and remain under their own licenses.
