# Model Comparison — Qwen3-14B Q4_K_M vs Qwen2.5-14B Q5_K_M

Frozen real_bench_200, strong-only stack, temperature0, cache bypassed.

| Model | Correct | Accuracy | Avg latency | classification | code | grounded QA | knowledge | math |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-14B-Instruct Q5_K_M current | 141 | 70.5% | 990ms | 97% | 82% | 78% | 60% | 35% |
| Qwen3-14B Q4_K_M candidate | 145 | 72.5% | 1222ms | 92.5% | 90% | 90% | 55% | 35% |

Qwen3 Q4 gained +2 points overall but regressed knowledge/classification and two verified-math examples that old model solved. Decision: keep Qwen2.5-14B Q5_K_M; old model was not deleted; Qwen3 candidate remains local alternative only. Candidate download sha256 verified 500a8806…; run with --reasoning off.

Raw results: reports/model_compare/results/qwen3_strong.jsonl, summaries/qwen3_strong.json. Old strong results: reports/real_bench/results/strong.jsonl.
