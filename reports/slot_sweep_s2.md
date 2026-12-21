# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:23:14.514531+00:00
- Gateway commit: 92f838a60d910d04e6fe36e6af7a52a2ea2b0371
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q5_K - Medium', 'total_slots': 2, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 381.7 ms | 416.8 ms | 3662.0 ms | 4123.3 ms | 25.48 | 23.21 | 0.261 |
| 2 | 4/4 | 0 | 480.0 ms | 649.1 ms | 4016.4 ms | 4571.4 ms | 23.59 | 42.00 | 0.468 |
| 4 | 2/4 | 2 | 540.3 ms | 541.7 ms | 3922.7 ms | 4428.9 ms | 24.24 | 40.41 | 0.451 |
| 8 | 2/8 | 6 | 709.9 ms | 711.7 ms | 3737.5 ms | 4166.1 ms | 24.46 | 38.60 | 0.480 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
