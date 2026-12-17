# Real ROCm GPU Verification and Short Load Test

Date: 2026-12-17 (Asia/Bangkok). Hardware: AMD Radeon RX 9060 XT 16 GB, Windows 11. Runtime: PyTorch 2.15.0+rocm10.2.0, HIP 7.17.26434, Transformers 5.8.0, native FastAPI/Transformers engine with both models loaded in bfloat16 on the GPU. Gateway default policy: rules. Data are real GPU requests after fixing COMGR's temp-directory permission problem (see docs/ROCM_GPU_FIX.md).

## Smoke tests through the gateway

| Test | Served model | Wall time | Result |
| --- | --- | --- | --- |
| Auto structured-extraction JSON | qwen-small | first call 2.75 s including warm-up; later 2.68 s | Valid JSON |
| Auto closed-set classification | qwen-strong | 0.081–0.086 s | Correct label |
| Explicit strong math 17 + 25 | qwen-strong | 0.114–0.116 s | 42 |
| SSE stream count 1..5 | qwen-strong | 0.366 s backend | "1 2 3 4 5", correct final usage |
| Cache repeat | qwen-strong | hit | cache=hit, estimated cost 0 |

These are interactive single-request observations, not percentile benchmarks.

## Closed-loop load test

Same 8-prompt workload and gateway load runner used for the other measurements: non-streaming, temperature 0, max_tokens 64, 8 seconds per level, one excluded warmup request, cache bypassed, zero errors in every cell. Sample counts are small (4–10 successful requests per level) because this native Transformers engine serializes generation per model and is not optimized for throughput. Treat p95/p99 as descriptive, not precise.

| Model | Concurrency | OK / started | Throughput req/s | p50 ms | p95 ms | Output tok/s | Avg output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-small (0.5B bf16 ROCm) | 1 | 7 / 7 | 0.839 | 1429.1 | 1446.6 | 44.59 | 53.1 |
| qwen-small | 2 | 8 / 8 | 0.821 | 2245.0 | 2862.1 | 44.76 | 54.5 |
| qwen-small | 4 | 10 / 10 | 0.794 | 4453.3 | 5445.6 | 44.79 | 56.4 |
| qwen-strong (3B bf16 ROCm) | 1 | 4 / 4 | 0.489 | 2225.6 | 2230.0 | 28.73 | 58.8 |
| qwen-strong | 2 | 5 / 5 | 0.580 | 3692.5 | 4418.9 | 28.98 | 50.0 |
| qwen-strong | 4 | 7 / 7 | 0.532 | 7179.2 | 7869.0 | 28.75 | 54.0 |

Interpretation: native ROCm runs correctly on the Radeon but the simple eager Hugging Face engine is latency-bound under concurrent load; throughput stays nearly flat while latency grows with queueing. The intended production fix is an optimized serving engine such as vLLM on Linux/ROCm, not a larger gateway queue. Raw per-request samples and full summary JSON are in reports/rocm_gpu_fixed/load/load_small.json and load_strong.json.

The earlier reports/cpu_fallback evaluation remains a historical real-model quality comparison run while ROCm was broken. It is not a GPU timing report. These new measurements do not replace its held-out model-quality numbers.
