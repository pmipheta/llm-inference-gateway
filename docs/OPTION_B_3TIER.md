# Option B — Three-Tier GPU Setup (Fast / Medium / Strong)

> **UPDATED 2026-12-17 — optimized and learned routing.** The original Option B measurements below were made before tuning. Final slot settings are small 2 slots ctx 2048, medium 4 slots ctx 4096, strong 2 slots ctx 4096 (1024/1024/2048 per slot). Tuned throughput: medium c4 5.87 req/s (+36.8%), strong c2 0.85 and c4 0.83 req/s (+65–71%), strong c4 p95 5.59 s vs 9.05 s. VRAM servers ~12.1 GiB, total dedicated ~14.39 GiB, ~1.5 GiB headroom. Current default auto policy is always_strong (quality-first); learned_v2 is optional (see docs/REALISTIC_BENCHMARK.md). Optimized GPU report: reports/vulkan_gpu_option_b_tuned/README.md. The rest of this file is the original Option B design record.

## Chosen configuration

| Tier | API alias | Model | Quantization | Official GGUF size | llama.cpp port | Context / slots |
| --- | --- | --- | --- | ---: | ---: | --- |
| Fast | `small` | Qwen2.5-0.5B-Instruct | Q4_K_M | 0.49 GB | 8001 | 2048 total / 2 slots |
| Medium | `medium` | Qwen2.5-3B-Instruct | Q4_K_M | 2.10 GB | 8002 | 2048 total / 2 slots |
| Strong | `strong` | Qwen2.5-14B-Instruct | Q5_K_M | 10.52 GB (3 official shards) | 8003 | 4096 / 1 slot |

Gateway: FastAPI on port 8000, configuration configs/vulkan.yaml. All four processes run together on the AMD Radeon RX 9060 XT 16 GB through Vulkan.

The original request was Medium = 14B Q4_K_M and Strong = 14B Q5_K_M. Those two weight sets alone are about 19.5 GB, so they cannot both be resident on a 16 GB card. Option B keeps three useful tiers by using the existing 3B Q4_K_M as Medium and making the 14B Q5_K_M the Strong tier.

## Routing rules in configs/vulkan.yaml

1. **structured-extraction → small (0.5B)** when the last user message matches "Return only the JSON object".
2. **closed-set-classification → medium (3B)** when it matches "Classify the customer message into exactly one label".
3. **grounded-qa → medium (3B)** when it matches "Use the passage to answer the question".
4. **math-reasoning → strong (14B Q5_K_M)** when it matches "Give only the final number".
5. **code-tracing → strong (14B Q5_K_M)** when it matches "What does the following Python code print".
6. Default tier for everything else: **strong (14B Q5_K_M)**.

Explicit aliases small, medium, strong are also supported, plus route:rules, route:always_small, route:always_medium, route:always_strong. The earlier learned logistic router was a two-tier small-vs-strong experiment on the old 3B strong model; it is not used in the Option B config and was not retrained for the 14B tier.

## Gateway changes required

- TierName in src/llm_gateway/config.py generalized to small | medium | strong.
- configs/vulkan.yaml now defines three OpenAI-compatible backends on ports 8001/8002/8003 and three tiers.
- scripts/start_vulkan_product.ps1 starts all three llama.cpp servers and the gateway, waits for every model endpoint plus gateway health, and stores PIDs/mode in artifacts/runtime/vulkan_pids.json.
- scripts/download_gguf_models.py now verifies SHA-256 for all five GGUF files: 0.5B Q4_K_M, 3B Q4_K_M, and the three 14B Q5_K_M shards. llama.cpp automatically loads all three shards when given the 00001-of-00003 file.
- scripts/chat.py help and API model aliases include medium.
- Tests: tests/test_three_tier.py covers explicit medium routing, three-way rule routing, constant always_medium, public model IDs, real config structure and rejection of invalid tier names. Total suite is now 76 tests.

## Verified VRAM fit on the Radeon

Measured on 2026-12-17 with the three llama-server processes loaded and desktop apps open, using Windows GPU Process Memory dedicated counters:

| Process | Dedicated GPU memory |
| --- | ---: |
| qwen-strong (14B Q5_K_M) | 9744.0 MiB (9.52 GiB) |
| qwen-medium (3B Q4_K_M) | 2085.7 MiB (2.04 GiB) |
| qwen-small (0.5B Q4_K_M) | 515.3 MiB (0.50 GiB) |
| **Three model servers total** | **12345.0 MiB (12.06 GiB)** |
| Total dedicated GPU usage on the AMD adapter (including desktop apps) | 14738.9 MiB (14.39 GiB) of 16304 MiB (15.92 GiB) |
| Approximate remaining headroom while desktop is open | ~1565 MiB (~1.53 GiB) |

This fits, but it is tight. Keeping the large 14B context small (4096 total, one slot) and fast/medium contexts at 2048 total is deliberate. If you increase context, parallel slots, or run another GPU application, the 14B tier may run out of VRAM. To free memory, stop the Vulkan stack or lower strong context. For longer contexts, reduce strong to Q4_K_M (about 9 GB) or run fewer tiers.

The 14B Q5_K_M official files are split into three shards: 4.006 GB + 3.997 GB + 2.506 GB = 10.52 GB, each verified against the official SHA-256. Disk use is about 10.5 GB; model files are gitignored.

## Functional verification through the gateway

All requests used real models on the Radeon GPU via llama.cpp Vulkan, temperature 0, HTTP 200:

| Test | Route / tier | Served model | Observation |
| --- | --- | --- | --- |
| JSON extraction | rule:structured-extraction → small | qwen-small | 0.154 s wall, valid JSON |
| Support-ticket classification | rule:closed-set-classification → medium | qwen-medium | 0.079 s wall, label "billing" |
| Grounded library QA | rule:grounded-qa → medium | qwen-medium | 0.103 s wall, correct "22" |
| Muffin word problem | rule:math-reasoning → strong | qwen-strong | 0.402 s wall, correct "48" |
| Python precedence trace | rule:code-tracing → strong | qwen-strong | 0.185 s wall, correct "14" |
| Repeat of math request | cache hit | qwen-strong | cache=hit, estimated cost 0 |
| Streaming "17 + 25" | explicit strong | qwen-strong | 0.228 s backend, streamed "42", final usage present |

These are single-request smoke observations, not percentile benchmarks.

## Real GPU load tests

Method: same gateway load runner, 8-prompt general assistant workload, non-streaming, temperature 0, max_tokens 64, 8 seconds per concurrency level, 1 excluded warmup request, cache bypassed. Zero errors in every cell.

| Tier + model | Concurrency | OK / started | Throughput req/s | p50 ms | p95 ms | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small — 0.5B Q4_K_M | 1 | 54 / 54 | 6.697 | 164.4 | 179.0 | 378.6 |
| small — 0.5B Q4_K_M | 2 | 89 / 89 | 11.003 | 201.0 | 211.0 | 624.0 |
| small — 0.5B Q4_K_M | 4 | 95 / 95 | 11.463 | 360.4 | 398.5 | 649.4 |
| medium — 3B Q4_K_M | 1 | 19 / 19 | 2.273 | 529.1 | 548.2 | 118.6 |
| medium — 3B Q4_K_M | 2 | 35 / 35 | 4.091 | 566.1 | 593.1 | 212.2 |
| medium — 3B Q4_K_M | 4 | 37 / 37 | 4.287 | 957.5 | 1053.7 | 217.6 |
| strong — 14B Q5_K_M | 1 | 4 / 4 | 0.417 | 2555.3 | 2576.4 | 25.1 |
| strong — 14B Q5_K_M | 2 | 5 / 5 | 0.498 | 4444.9 | 4992.2 | 25.4 |
| strong — 14B Q5_K_M | 4 | 7 / 7 | 0.503 | 6981.5 | 9046.0 | 25.6 |

Strong-tier sample counts are small (4–7 requests per level), so p95/p99 are coarse descriptive numbers. The 14B Q5_K_M decodes at about 25 output tokens/s and serves roughly 0.42–0.50 requests/s in this workload; throughput is flat while latency grows because it has one slot. Medium is about five times faster and small about sixteen times faster at concurrency 1. These are real GPU measurements, not CPU fallback.

## How to use

Start:

    powershell -ExecutionPolicy Bypass -File scripts\start_vulkan_product.ps1

Then either open http://127.0.0.1:8000/docs, or chat from PowerShell:

    .\.venv\Scripts\python.exe scripts\chat.py
    .\.venv\Scripts\python.exe scripts\chat.py --model medium "Classify this: my invoice was charged twice."
    .\.venv\Scripts\python.exe scripts\chat.py --model strong "Explain why quicksort is O(n log n) on average."

With auto, the rule router assigns extraction to small, classification and grounded QA to medium, math/code to strong, and everything else to strong.

Stop:

    powershell -ExecutionPolicy Bypass -File scripts\stop_vulkan_product.ps1

Only one GPU stack should run at a time. Stop Vulkan before starting native ROCm because they share port 8001 and GPU memory.

## Quality caveat and next evaluation step

The earlier held-out quality report evaluated the bf16 0.5B/3B models via the ROCm/CPU path; it did not evaluate Qwen2.5-14B or the Q4/Q5 quantized GGUF files. The new tier improves capability in expectation, but quality should be measured, not assumed. The natural next step is to run the same deterministic 200-prompt suite with the three Vulkan tiers (always_small, always_medium, always_strong, rules) and retrain or replace the learned router using actual three-tier outcomes. This has not been done yet in this iteration.

## Files

- configs/vulkan.yaml — three backends, three tiers, rules, pricing.
- scripts/start_vulkan_product.ps1 / scripts/stop_vulkan_product.ps1 — lifecycle.
- scripts/download_gguf_models.py — checksum-verified downloads for all five files.
- scripts/chat.py — terminal chat, supports --model small|medium|strong|auto.
- src/llm_gateway/config.py — TierName includes medium.
- tests/test_three_tier.py — three-tier tests.
- reports/vulkan_gpu_option_b/README.md — measured results.
- reports/vulkan_gpu_option_b/load/load_small.json, load_medium.json, load_strong.json — raw samples and summaries.
