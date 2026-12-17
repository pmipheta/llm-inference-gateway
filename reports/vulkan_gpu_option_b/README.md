> **Historical baseline before optimization:** These are the original Option B measurements (2 slots small, 2 slots medium, 1 slot strong). The tuned final settings and new measurements are in [../vulkan_gpu_option_b_tuned/README.md](../vulkan_gpu_option_b_tuned/README.md).

# Option B — Real Three-Tier GPU Measurements

Date: 2026-12-17 (Asia/Bangkok). Hardware: AMD Radeon RX 9060 XT 16 GB on Windows 11. Backend: llama.cpp Vulkan build b13385 with three concurrent llama-server processes. Gateway: configs/vulkan.yaml, real openai_http backends (no simulated backends).

## Loaded tiers

| API tier | Model | Quantization | Port | Context / slots | Dedicated VRAM measured |
| --- | --- | --- | ---: | --- | ---: |
| small (Fast) | Qwen2.5-0.5B-Instruct | Q4_K_M | 8001 | 2048 total / 2 slots | 515.3 MiB |
| medium | Qwen2.5-3B-Instruct | Q4_K_M | 8002 | 2048 total / 2 slots | 2085.7 MiB |
| strong | Qwen2.5-14B-Instruct | Q5_K_M | 8003 | 4096 / 1 slot | 9744.0 MiB |

All three fit together: model servers used 12.06 GiB dedicated; total GPU dedicated usage including desktop apps was 14.39 GiB of 15.92 GiB, leaving about 1.53 GiB headroom. VRAM counters are from Windows GPU Process Memory dedicated usage while the system was running normally.

## Correctness smoke tests through the gateway

All HTTP 200, temperature 0, served on the Radeon:

- auto "Extract order_id and refund_amount as JSON ... Return only the JSON object." → qwen-small, 0.154 s wall, valid JSON.
- auto classification ticket → qwen-medium, 0.079 s wall, correct label "billing".
- auto grounded library passage question → qwen-medium, 0.103 s wall, correct "22".
- auto muffin word problem ("Give only the final number") → qwen-strong 14B, 0.402 s wall, correct "48".
- auto Python operator-precedence trace → qwen-strong 14B, 0.185 s wall, correct "14".
- cache repeat of math → cache hit, estimated cost 0.
- SSE stream strong "17 + 25?" → streamed "42", final usage {prompt 12, completion 1, total 13}, backend latency 227.8 ms.

Smoke timings are single interactive observations, not percentile benchmarks.

## Closed-loop GPU load results

Method: fixed 8-prompt general-assistant workload, non-streaming, temperature 0, max_tokens 64, cache bypassed, one excluded warmup, 8 seconds per concurrency level, client-side wall time per request. Zero errors in every cell.

| Tier + model | c | OK/started | req/s | p50 ms | p95 ms | p99 ms | output tok/s | avg output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small 0.5B Q4_K_M | 1 | 54/54 | 6.697 | 164.4 | 179.0 | 200.8 | 378.63 | 56.5 |
| small 0.5B Q4_K_M | 2 | 89/89 | 11.003 | 201.0 | 211.0 | 214.3 | 623.97 | 56.7 |
| small 0.5B Q4_K_M | 4 | 95/95 | 11.463 | 360.4 | 398.5 | 404.0 | 649.41 | 56.7 |
| medium 3B Q4_K_M | 1 | 19/19 | 2.273 | 529.1 | 548.2 | 548.4 | 118.55 | 52.2 |
| medium 3B Q4_K_M | 2 | 35/35 | 4.091 | 566.1 | 593.1 | 595.0 | 212.17 | 51.9 |
| medium 3B Q4_K_M | 4 | 37/37 | 4.287 | 957.5 | 1053.7 | 1105.9 | 217.61 | 50.8 |
| strong 14B Q5_K_M | 1 | 4/4 | 0.417 | 2555.3 | 2576.4 | 2577.2 | 25.14 | 60.2 |
| strong 14B Q5_K_M | 2 | 5/5 | 0.498 | 4444.9 | 4992.2 | 4997.1 | 25.41 | 51.0 |
| strong 14B Q5_K_M | 4 | 7/7 | 0.503 | 6981.5 | 9046.0 | 9372.5 | 25.56 | 50.9 |

Strong-tier sample counts are low (4–7 per level); p95/p99 are coarse descriptive statistics. The 14B tier has one slot and decodes ~25 tokens/s; queueing raises latency while throughput stays around 0.42–0.50 req/s. Medium has two slots and scales from 2.27 to 4.29 req/s. Small scales from 6.70 to 11.46 req/s. Raw per-request samples are in load_small.json, load_medium.json and load_strong.json in this directory.

## Scope / honesty

These are short 8-second real GPU load tests, not production capacity guarantees. The 14B model's answer quality is not benchmarked in this report; the earlier held-out evaluation covered bf16 0.5B/3B only. Next evaluation step: run the three-tier evaluation suite and compare accuracy/cost against the old two-tier stack. The earlier two-tier Vulkan measurements remain in reports/vulkan_gpu/README.md for historical comparison.
