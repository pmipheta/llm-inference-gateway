> **Historical two-tier setup:** This report measured the earlier Vulkan stack (0.5B Q4_K_M + 3B Q4_K_M). The current Option B three-tier setup uses 0.5B Q4_K_M + 3B Q4_K_M + 14B Q5_K_M; see [../vulkan_gpu_option_b/README.md](../vulkan_gpu_option_b/README.md).

# Real Vulkan GPU Verification and Short Load Test

Date: 2026-12-17 (Asia/Bangkok). Hardware: AMD Radeon RX 9060 XT 16 GB, Windows 11. Serving path: prebuilt llama.cpp build b13385 with Vulkan backend; Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct official Q4_K_M GGUF quantizations running on the GPU via Vulkan, two server slots each, context 4096 (small) / 8192 (strong). Gateway config: configs/vulkan.yaml, policy rules. No simulated backends.

## Verified behavior

- llama.cpp --list-devices showed Vulkan0: AMD Radeon RX 9060 XT (16304 MiB, 15419 MiB free).
- Both model servers loaded and responded on ports 8001 (qwen-small) and 8002 (qwen-strong).
- Through the gateway: auto JSON extraction routed to qwen-small and returned valid JSON; auto classification routed to qwen-strong and returned correct label; explicit strong math 17 + 25 returned 42; cache repeat was a hit; SSE streaming returned correct content and final usage. All tested requests HTTP 200.
- Real GPU smoke times during testing: auto extraction 0.094–0.117 s wall; strong classification 0.079–0.646 s (warm-up affects first calls); strong math 0.053–0.059 s wall; streaming small JSON completed correctly.

## Closed-loop GPU load test

Same 8-prompt general workload, non-streaming, temperature 0, max_tokens 64, 8 seconds per level, one excluded warmup, cache bypassed. Zero errors in every cell. These are real Vulkan GPU results; sample counts vary with model speed.

| Model | Concurrency | OK / started | Throughput req/s | p50 ms | p95 ms | p99 ms | Output tok/s | Avg output tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen-small Q4_K_M | 1 | 54 / 54 | 6.671 | 166.7 | 176.8 | 180.1 | 377.14 | 56.5 |
| qwen-small Q4_K_M | 2 | 89 / 89 | 10.899 | 204.8 | 210.1 | 212.4 | 616.73 | 56.6 |
| qwen-small Q4_K_M | 4 | 93 / 93 | 11.239 | 369.4 | 406.3 | 408.4 | 634.92 | 56.5 |
| qwen-strong Q4_K_M | 1 | 19 / 19 | 2.243 | 535.8 | 554.8 | 557.2 | 117.02 | 52.2 |
| qwen-strong Q4_K_M | 2 | 34 / 34 | 4.027 | 524.1 | 600.9 | 601.4 | 207.40 | 51.5 |
| qwen-strong Q4_K_M | 4 | 37 / 37 | 4.248 | 970.5 | 1049.1 | 1058.1 | 215.41 | 50.7 |

Raw samples are in reports/vulkan_gpu/load/load_small.json and load_strong.json.

## Why Vulkan is faster here than the native ROCm path

The Vulkan path uses llama.cpp's optimized quantized Q4_K_M inference kernels and two parallel server slots. The native ROCm path is the project's deliberately simple eager Hugging Face Transformers engine with bfloat16 weights and one serialization lock per model. It is excellent for a clear reference implementation and evaluation, but it is not a throughput-optimized serving engine. The GPU is working in both paths. For high-throughput production on AMD, a vLLM ROCm/Linux backend or llama.cpp Vulkan backend is preferable; the gateway adapter supports either without changing gateway logic.

Note the model precision differs: Vulkan uses official Q4_K_M GGUF quantizations; native ROCm uses bf16 HF checkpoints. Do not compare accuracy numbers across these paths without evaluating the quantized models separately.

## How to start Vulkan

    powershell -ExecutionPolicy Bypass -File scripts\start_vulkan_product.ps1

Stop with scripts\stop_vulkan_product.ps1 before starting the ROCm stack, since both use port 8001 and the gateway uses 8000.
