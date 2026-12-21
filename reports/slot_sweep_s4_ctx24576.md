# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:31:49.717673+00:00
- Gateway commit: 92f838a60d910d04e6fe36e6af7a52a2ea2b0371
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q5_K - Medium', 'total_slots': 4, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 389.7 ms | 394.8 ms | 3669.5 ms | 4104.2 ms | 25.92 | 23.93 | 0.277 |
| 2 | 4/4 | 0 | 571.9 ms | 600.6 ms | 3996.0 ms | 4605.3 ms | 23.72 | 40.69 | 0.465 |
| 4 | 4/4 | 0 | 586.4 ms | 887.8 ms | 4879.5 ms | 5401.1 ms | 20.35 | 63.68 | 0.740 |
| 8 | 4/8 | 4 | 899.2 ms | 899.7 ms | 4717.2 ms | 6091.3 ms | 18.30 | 56.79 | 0.656 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
