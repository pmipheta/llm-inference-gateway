# Quality regression on the 4-slot profile

- Date: 2026-12-21T19:21:01.030Z
- Profile: Qwen2.5-14B-Instruct Q5_K_M, Vulkan llama.cpp, 4 slots, 24576 total context (6144 per slot), Gateway max_inflight=4, max_queue_depth=2.
- Gateway tests: **1258 passed**
- AskData tests: **175 passed, 7 Docker integration tests skipped in this shell** (CI runs real Docker tests)

## Results vs previous profile

| Check | Result | Gate |
| --- | ---: | --- |
| Gateway Grounded Auto · real_bench_200 | **157/200 = 78.5%** | unchanged from 78.5% |
| Gateway RAG citations | **30/30 answered, expected citation support 1.0, invalid 0, unanswerable refusal 1.0** | passed |
| AskData RAG answers | **30/30 answered, expected citation support 1.0, invalid 0, unanswerable refusal 1.0** | passed |

Grounded Auto route counts: {"strong_fallback":162,"verified_math":38}. Average latency: 4383.229 ms (average completion tokens 32.315). Gateway RAG average latency: 5417.9 ms. AskData RAG average latency: 9138.5 ms.

**Conclusion:** no quality regression detected after moving to 4 slots / 24576 context with bounded admission. Latency under concurrent multi-job regression work is not a serving benchmark and is not compared to single-job latency.
