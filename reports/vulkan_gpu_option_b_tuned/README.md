# Optimized Option B Vulkan GPU Measurements

Date: 2026-12-17 (Asia/Bangkok). Hardware: AMD Radeon RX 9060 XT 16 GB, Windows 11. Backend: llama.cpp Vulkan b13385. This report compares the original Option B slot settings with the tuned final settings. Both are real GPU measurements.

## What changed

| Tier | Original settings | Tuned final settings | Why |
| --- | --- | --- | --- |
| small 0.5B Q4_K_M | 2 slots, ctx 2048 total (1024/slot) | **unchanged** 2 slots, ctx 2048 total | A 4-slot trial raised c4 p95 from ~400 ms to ~1.1 s for only ~4% more throughput, so the low-latency setting was kept |
| medium 3B Q4_K_M | 2 slots, ctx 2048 total (1024/slot) | **4 slots, ctx 4096 total (1024/slot)** | More parallel slots; per-request context unchanged, total KV cache doubled; large throughput gain at c4 |
| strong 14B Q5_K_M | 1 slot, ctx 4096 | **2 slots, ctx 4096 total (2048/slot)** | Same total KV-cache budget, two slots for concurrent requests; per-request context is 2048 instead of 4096 |

Only server launch settings changed; gateway logic was not touched for this tuning. The final settings live in scripts/start_vulkan_product.ps1. Small stayed at two slots; medium went to four; strong went to two.

## VRAM after tuning

Measured with Windows GPU Process Memory dedicated counters, desktop apps open, all three models loaded and serving:

| Process | Dedicated VRAM |
| --- | ---: |
| qwen-strong (14B Q5_K_M, 2 slots) | 9741.7 MiB |
| qwen-medium (3B Q4_K_M, 4 slots) | 2139.1 MiB |
| qwen-small (0.5B Q4_K_M, 2 slots) | 508.6 MiB |
| **Three llama-server processes** | **12389.4 MiB (12.10 GiB)** |
| Total adapter dedicated usage incl. desktop | 14734.3 MiB (14.39 GiB) of 16304 MiB (15.92 GiB) |
| Approx. remaining headroom | ~1570 MiB (~1.53 GiB) |

VRAM remains tight, as expected for 14B Q5_K_M plus two other models. The larger slot counts still fit because strong keeps the same total context budget and medium's context remains only 1024 tokens per slot.

## Real GPU closed-loop load comparison

Method: same 8-prompt general workload, non-streaming, temperature 0, max_tokens 64, 8-second level per concurrency, one excluded warmup, cache bypassed. Zero errors in every original and tuned cell.

| Tier | Concurrency | Original req/s | Tuned req/s | Change | Original p95 ms | Tuned p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small 0.5B | 1 | 6.697 | 6.665 | ~same | 179.0 | 178.4 |
| small 0.5B | 2 | 11.003 | 11.017 | ~same | 211.0 | 207.1 |
| small 0.5B | 4 | 11.463 | 11.350 | ~same | 398.5 | 402.7 |
| medium 3B | 1 | 2.273 | 2.251 | ~same | 548.2 | 552.2 |
| medium 3B | 2 | 4.091 | 4.017 | ~same | 593.1 | 599.3 |
| medium 3B | 4 | 4.287 | **5.865** | **+36.8%** | 1053.7 | 1075.1 |
| strong 14B Q5_K_M | 1 | 0.417 | 0.408 | ~same | 2576.4 | 2636.1 |
| strong 14B Q5_K_M | 2 | 0.498 | **0.851** | **+70.9%** | 4992.2 | 2868.3 |
| strong 14B Q5_K_M | 4 | 0.503 | **0.830** | **+65.0%** | 9046.0 | **5590.8** |

Output tokens/sec changed the same way for strong: 24.56 tok/s at c1 (unchanged), 43.31 tok/s at c2 and 43.08 tok/s at c4 versus 25.41 and 25.56 originally. Medium reached 303.72 output tok/s at c4 versus 217.61. Small was unchanged (~641 output tok/s at c4).

Strong-tier sample counts are still modest (4 at c1, 8 at c2, 10 at c4), so p95 values are coarse descriptive statistics. Medium and small have tens of samples per level. Results are short 8-second tests, not production capacity guarantees.

## Interpretation

- The strongest optimization was giving the 14B tier two slots: at concurrency 2–4, total throughput rises ~65–71% and c4 p95 latency drops ~38%, while c1 is unchanged. Each slot now has 2048 tokens of context instead of 4096, which is plenty for the benchmark prompts but is a deliberate trade-off for longer conversations.
- The medium tier benefits from four slots at concurrency 4: throughput rises 36.8% while p95 stays roughly the same.
- The small tier was already saturated by two slots. Four slots caused a worse tail-latency outlier for negligible gain, so it stays at the original low-latency setting.
- All three model servers still fit in the 16 GB card with about 1.5 GiB headroom while desktop apps are open. Increasing contexts/slots further or running ROCm simultaneously is not recommended.

Raw summaries and per-request samples: reports/vulkan_gpu_option_b_tuned/load/load_small.json, load_medium.json, load_strong.json. Original measurements: reports/vulkan_gpu_option_b/README.md.
