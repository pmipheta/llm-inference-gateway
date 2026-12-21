# Gateway Serving Benchmark

- Timestamp: 2026-12-21T17:51:04.891950+00:00
- Gateway commit: 13433f260eb8d501a855863f28bd5673977fc478
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q5_K - Medium', 'total_slots': 2, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 373.7 ms | 378.1 ms | 3427.1 ms | 3952.4 ms | 26.54 | 23.98 | 0.290 |
| 2 | 4/4 | 484.3 ms | 560.2 ms | 3447.6 ms | 4225.0 ms | 25.88 | 43.92 | 0.521 |
| 4 | 4/4 | 606.6 ms | 4534.0 ms | 4400.4 ms | 7906.9 ms | 25.04 | 44.00 | 0.506 |
| 8 | 8/8 | 4531.0 ms | 11878.6 ms | 8095.7 ms | 14766.5 ms | 25.62 | 47.26 | 0.542 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
