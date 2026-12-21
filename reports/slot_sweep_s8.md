# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:25:56.195107+00:00
- Gateway commit: 92f838a60d910d04e6fe36e6af7a52a2ea2b0371
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q5_K - Medium', 'total_slots': 8, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 368.9 ms | 387.5 ms | 3570.8 ms | 4064.6 ms | 25.70 | 23.68 | 0.276 |
| 2 | 4/4 | 0 | 579.7 ms | 610.0 ms | 4112.1 ms | 4473.3 ms | 24.27 | 42.39 | 0.466 |
| 4 | 4/4 | 0 | 799.1 ms | 799.9 ms | 4832.1 ms | 5275.6 ms | 20.63 | 64.43 | 0.758 |
| 8 | 8/8 | 0 | 1089.1 ms | 1093.9 ms | 7784.2 ms | 8493.5 ms | 12.84 | 83.10 | 0.942 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
