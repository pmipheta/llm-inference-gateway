# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:56:12.131380+00:00
- Gateway commit: c782ec4f655792cf55ae7c25098596f1a5c03dcf
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 384.0 ms | 411.1 ms | 3214.2 ms | 4452.8 ms | 20.30 | 19.30 | 0.272 |
| 2 | 4/4 | 0 | 2595.8 ms | 3437.2 ms | 5404.7 ms | 6406.5 ms | 27.01 | 25.82 | 0.339 |
| 4 | 4/4 | 0 | 3458.3 ms | 10000.4 ms | 6464.9 ms | 12274.5 ms | 26.94 | 25.58 | 0.326 |
| 8 | 8/8 | 0 | 9862.4 ms | 20955.3 ms | 12290.2 ms | 24574.4 ms | 26.00 | 25.39 | 0.326 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
