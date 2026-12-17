# Grounded Auto, Strong-Only Mode, and Model Comparison

## Grounded Auto

GroundedAutoService (src/llm_gateway/agents/grounded_auto.py) is a client-side quality-first dispatcher. It uses a task-family classifier trained on real_dev_500 (TF-IDF word+char + logistic regression, OOF 100%, frozen-benchmark family accuracy 99%):

- math → verified code-execution workflow (model writes safe Python, restricted interpreter runs it)
- code with fenced snippet → verified python_snippet execution
- knowledge / generic factual question → local RAG with citation audit; short benchmark answers fallback to strong
- classification, grounded QA with passage, other → always strong
- any failed verification/RAG citation check → always-strong fallback

CLI: scripts/grounded_auto.py "question" [--max-tokens 512] [--json]. This is a workflow CLI; the gateway API remains OpenAI-compatible. In the live strong-only setup, gateway and GroundedAuto both call the same strong server.

Frozen real_bench_200 evaluation: **157/200 = 78.5%** vs always-strong141/200=70.5% (+8 points). Routes: verified_math38, strong_fallback162. Per-category: math32/40=80% (strong14/40=35%), classification39/40, code32/40, groundedQA30/40, knowledge24/40. Math verified route handled38 questions; two math prompts fell back. Task-family accuracy99% (198/200), misclassifications fell back to strong. Average latency/tokens recorded in reports/grounded_auto/summaries/real_bench.json. This is the best end-to-end quality result so far. It uses verified math only on the math route; RAG was not used on benchmark knowledge because max_tokens=8 is too short for citations, so those fell back to strong.

## Strong-only quality mode

Files:
- configs/vulkan-strong-only.yaml: one tier strong, one backend vulkan-strong port8003, routing always_strong, no learned policies.
- scripts/start_strong_only_product.ps1: stops previous Vulkan product, starts only Qwen2.5-14B Q5_K_M with context12288 total and 2 slots (6144 per slot), then gateway on8000.
- scripts/stop_strong_only_product.ps1.

The gateway still works: /v1/chat/completions, /v1/models (auto, strong, route:always_strong), caching, rate limiting, streaming, metrics, API docs. Only small/medium aliases/routers are unavailable. Live check: gateway health ok, default always_strong, tiers strong; prompt returned42. VRAM dedicated ~12.92GiB total including desktop with ~2.2GiB more headroom than three-tier; context per slot6144 vs2048.

## Priority 6 model comparison

Downloaded official Qwen3-14B-Q4_K_M.gguf (9.00GB, sha256 verified) into .models/gguf-qwen3. Served strong-only with --reasoning off, context12288,2 slots. Same frozen real_bench_200, temperature0, cache bypassed:

| Strong model | Accuracy | Avg latency | Per-category |
| --- | ---: | ---: | --- |
| Qwen2.5-14B-Instruct Q5_K_M (current) | 141/200=70.5% | 990ms | class97%, code82%, grounded78%, knowledge60%, math35% |
| Qwen3-14B Q4_K_M | 145/200=72.5% | 1222ms | class92.5%, code90%, grounded90%, knowledge55%, math35% |

Qwen3 gains +2 points overall (code/grounded), but regresses knowledge/classification and two verified-math examples (real-gsm-001 and real-gsm-036) that Qwen2.5 solved. The overall difference is small (4 items on200) and not uniform; it also takes longer. Decision: **do not switch**; keep Qwen2.5-14B Q5_K_M as strong default. Old model was NOT deleted. Qwen3 candidate remains local as evaluated alternative (.models/gguf-qwen3) but is not loaded/tracked. If switching later, update the model path in launchers and remove old shards only after re-running benchmark and GroundedAuto checks.

Raw: reports/model_compare/results/qwen3_strong.jsonl, summaries/qwen3_strong.json; reports/grounded_auto/results/real_bench.jsonl, summaries/real_bench.json. Current live stack: strong-only Qwen2.5-14B Q5_K_M, gateway port8000.
