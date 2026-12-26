# LLM Inference Gateway

Local-first, OpenAI-compatible LLM serving on an **AMD Radeon RX 9060 XT 16 GB**. One Gateway for Qwen2.5 chat, streaming, routing, caching, verified math/code tools, RAG and evaluation.

[Project site](https://pmipheta.github.io/llm-inference-gateway/) · [Local demo](http://127.0.0.1:8000/demo) · [API docs](http://127.0.0.1:8000/docs)

![Gateway demo UI](docs/screenshots/chat-demo.png)

## What it does

- Serves **Qwen2.5-14B-Instruct Q5_K_M** locally through llama.cpp Vulkan
- Exposes an **OpenAI-compatible API** with streaming SSE and token usage
- Supports optional tiered routing, learned routers and **Grounded Auto** task routing
- Runs **hybrid RAG** and **uploaded-document RAG** with citations/quote audit
- Adds verified math, safe code tracing and a planner→worker→reviewer agent team
- Includes exact caching, rate limits, admission control, retries and metrics
- Ships with evaluation benchmarks, load tests and a browser demo

## Current mode: strong-only quality-first

The active product config is **configs/vulkan-strong-only.yaml**:

- one 14B Vulkan server on port **8003**
- Gateway on port **8000**
- **4 slots**, 24,576 context total (6,144 per slot)
- default policy **always_strong**
- `/v1/models` exposes: **auto**, **strong**, **route:always_strong**

~~~powershell
cd C:\Users\computer\Documents\deepseek-harness\default-workspace\llm-inference-gateway
.\scripts\start_strong_only_product.ps1
~~~

Then open **http://127.0.0.1:8000/demo**. Stop with:

~~~powershell
.\scripts\stop_strong_only_product.ps1
~~~

### Optional multi-tier mode

The repo also contains the **optional three-tier** stack: small Qwen2.5-0.5B, medium Qwen2.5-3B, strong Qwen2.5-14B, plus rules/learned routers. It is not active in strong-only mode. See [OPTION_B_3TIER.md](docs/OPTION_B_3TIER.md).

~~~powershell
.\scripts\stop_strong_only_product.ps1
.\scripts\start_vulkan_product.ps1
~~~

## Results at a glance

| Area | Measured result |
| --- | ---: |
| Grounded Auto · frozen 200-item benchmark | **78.5%** (157/200) |
| Verified math · GSM8K sample | **82.5%** |
| Verified code tracing | **100%** |
| Vulkan vs ROCm PyTorch · Qwen2.5-3B, c=8 | **157.5 vs 25.4 aggregate tok/s** |
| Admission control · 14B, c=8 | p95 TTFT **11.9 s → 4.3 s** among accepted requests; **4/8 rejected** (baseline 8/8 accepted) |
| Long-context validation | ~**5,658 prompt tokens** |
| Test suite | **1,265 passed** |

The throughput row is a separate Qwen2.5-3B comparison (Vulkan Q4_K_M vs bfloat16 PyTorch/ROCm), not 14B throughput. The admission-control row compares short runs on different gateway commits; its p95 TTFT is among the four accepted requests.

Benchmarks are in [reports](reports); methodology is in [docs/EVALUATION.md](docs/EVALUATION.md) and [docs/REALISTIC_BENCHMARK.md](docs/REALISTIC_BENCHMARK.md).

## Quick API test

~~~powershell
curl.exe http://127.0.0.1:8000/v1/models

curl.exe -X POST http://127.0.0.1:8000/v1/chat/completions ^
  -H "Content-Type: application/json" ^
  -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25?\"}],\"stream\":false}"
~~~

## Uploaded-document RAG

In the demo sidebar: choose a **.md / .txt / .pdf**, click **Upload**, then ask normally in the chat box. Normal Send tries uploaded documents first and falls back to normal 14B chat. PDFs with selectable text are supported; image-only scans need OCR.

## Architecture

![Gateway architecture](docs/diagrams/gateway-architecture.png)

Client → Gateway :8000 → routing/cache/limits → local GPU servers. Grounded Auto classifies tasks and routes to verified math, code tracing, cited RAG or always-strong fallback. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/GROUNDED_AUTO.md](docs/GROUNDED_AUTO.md).

## Documentation map

| Topic | Document |
| --- | --- |
| Architecture & design | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Grounded Auto | [GROUNDED_AUTO.md](docs/GROUNDED_AUTO.md) |
| RAG + verified tools | [RAG_AND_VERIFIED_TOOLS.md](docs/RAG_AND_VERIFIED_TOOLS.md) · [RAG_HYBRID_GATEWAY.md](docs/RAG_HYBRID_GATEWAY.md) |
| Evaluation & benchmarks | [EVALUATION.md](docs/EVALUATION.md) · [REALISTIC_BENCHMARK.md](docs/REALISTIC_BENCHMARK.md) |
| Routing research | [ROUTER_V2.md](docs/ROUTER_V2.md) · [ROUTER_V3.md](docs/ROUTER_V3.md) |
| Agent team | [AGENT_TEAM.md](docs/AGENT_TEAM.md) |
| AMD ROCm / GPU setup | [ROCM_GPU_FIX.md](docs/ROCM_GPU_FIX.md) · [AMD_VERIFICATION.md](docs/AMD_VERIFICATION.md) |
| Testing | [TESTING.md](docs/TESTING.md) |
| Deployment & site | [PORTFOLIO_DEPLOY.md](docs/PORTFOLIO_DEPLOY.md) |
| Project guide | [PROJECT_GUIDE.md](PROJECT_GUIDE.md) · [FINAL_EXPLANATION.md](docs/FINAL_EXPLANATION.md) |

## Tests & development

~~~powershell
.venv\Scripts\python.exe -m pytest -q       # 1,265 tests, no GPU required
.venv\Scripts\python.exe -m ruff check src tests
~~~

Main code is in src/llm_gateway; evaluation data/scripts live in eval/ and scripts/. See [TESTING.md](docs/TESTING.md) for the test layers.

## Operational scope and limitations

Deployment scope is one Gateway process and one local Radeon GPU. Cache and rate limits are in-memory per process; use Redis or another shared store for multiple replicas. The local Transformers engine is an eager implementation without continuous batching and is retained as an alternative path. Always-strong is a measured baseline, not an oracle. The frozen 200-item benchmark is small and not a general leaderboard; confidence intervals are wide. See reports for full threats to validity.

## License

MIT for code in this repository. Qwen model weights are not included and remain under their own licenses.
