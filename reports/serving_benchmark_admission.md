# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:05:32.278099+00:00
- Gateway commit: 75f83b67e314616ea0579de0035e1aa56121c643
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q5_K - Medium', 'total_slots': 2, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 372.5 ms | 384.6 ms | 3369.2 ms | 3974.5 ms | 26.58 | 24.09 | 0.283 |
| 2 | 4/4 | 0 | 440.8 ms | 534.4 ms | 3526.1 ms | 4329.4 ms | 25.46 | 43.28 | 0.509 |
| 4 | 4/4 | 0 | 579.3 ms | 4281.4 ms | 4114.0 ms | 6963.5 ms | 26.88 | 48.81 | 0.574 |
| 8 | 4/8 | 4 | 672.0 ms | 4277.6 ms | 4114.2 ms | 7305.5 ms | 27.60 | 48.30 | 0.547 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
