# Gateway Serving Benchmark

- Timestamp: 2026-12-21T18:24:35.313005+00:00
- Gateway commit: 92f838a60d910d04e6fe36e6af7a52a2ea2b0371
- GPU: {'name': 'AMD Radeon RX 9060 XT', 'total_memory_gb': 15.92}
- Backend: {'model_alias': 'qwen-strong', 'model_ftype': 'Q5_K - Medium', 'total_slots': 4, 'endpoint_metrics': False}
- Model: auto, max_tokens=96, cold cache, streaming with usage

| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 0 | 376.5 ms | 389.9 ms | 3616.6 ms | 3878.3 ms | 26.05 | 24.03 | 0.280 |
| 2 | 4/4 | 0 | 408.7 ms | 575.5 ms | 3936.9 ms | 4459.7 ms | 24.09 | 42.95 | 0.479 |
| 4 | 4/4 | 0 | 737.8 ms | 738.2 ms | 4625.8 ms | 5058.6 ms | 21.64 | 68.98 | 0.791 |
| 8 | 4/8 | 4 | 784.4 ms | 786.2 ms | 5107.5 ms | 5443.3 ms | 20.40 | 66.12 | 0.735 |

All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose.
