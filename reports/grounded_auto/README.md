# Grounded Auto Benchmark Results

Frozen real_bench_200, temperature0, cache bypassed. GroundedAutoService task classifier trained on real_dev_500.

- Overall: **157/200 = 78.5%** vs always-strong **141/200 = 70.5%** (+8 points)
- Routes: verified_math 38, strong_fallback 162
- Per category: classification 39/40, code 32/40, grounded QA 30/40, knowledge 24/40, math **32/40=80%** (strong14/40=35%)
- Task-family classifier accuracy on benchmark: 99% (198/200); errors fell back to strong
- Live examples: real-gsm-001 strong answered5, Grounded Auto verified math answered4; code-dev-011 strong answered12, Grounded Auto verified code answered20; photosynthesis question routed to RAG with citations.
- Raw: reports/grounded_auto/results/real_bench.jsonl; summary reports/grounded_auto/summaries/real_bench.json.
- Limitation: knowledge benchmark prompts have max_tokens8 so citation-based RAG is bypassed (strong fallback); RAG is only used for knowledge queries with enough token budget. Math verified rate and failures need per-case review.
