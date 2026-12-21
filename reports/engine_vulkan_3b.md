# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:58:18.481952+00:00
- Gateway commit: c782ec4f655792cf55ae7c25098596f1a5c03dcf
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q4_K - Medium', 'total_slots': 8, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 292.2 ms | 314.1 ms | 874.5 ms | 1017.6 ms | 118.27 | 79.71 | 1.115 |
| 2 | 4/4 | 0 | 336.4 ms | 506.7 ms | 1111.8 ms | 1258.6 ms | 106.47 | 130.02 | 1.672 |
| 4 | 4/4 | 0 | 803.3 ms | 804.2 ms | 1827.2 ms | 1968.4 ms | 70.27 | 152.83 | 2.031 |
| 8 | 8/8 | 0 | 1225.8 ms | 2055.1 ms | 3656.7 ms | 3864.7 ms | 32.88 | 157.53 | 2.069 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
