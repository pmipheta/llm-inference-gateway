# Realistic External Benchmark — Results and Findings

Date: 2026-12-17. Hardware: AMD Radeon RX 9060 XT 16 GB, optimized Vulkan three-tier stack. This benchmark is separate from the synthetic 100-prompt suite and was never used for training or router selection.

## Benchmark

200 frozen questions sampled deterministically (seed 20261218), 40 per category, from public datasets:

| Category | Source | Sample | License |
| --- | --- | ---: | --- |
| math | GSM8K test | 40 | MIT |
| grounded_qa | SQuAD v2 dev, answerable only | 40 | CC BY-SA 4.0 |
| knowledge | MMLU test, multiple choice | 40 | MIT |
| classification | Banking77 test, 10 common intents | 40 | CC BY 4.0 |
| code | HumanEval function completion, graded by unit tests | 40 | MIT |

Files: eval/datasets/real_bench_200.jsonl, real_bench_200_manifest.json; builder scripts/build_real_benchmark.py. Code answers run in a separate timed Python subprocess using the public HumanEval tests (scripts/evaluate_real_bench.py, src/llm_gateway/evaluation/code_grader.py).

A real bug was found and fixed in the existing label grader: uppercase choices (MMLU A/B/C/D) were compared case-sensitively against lowercased predictions. Regression test added.

## Held-out realistic benchmark results

All 200 items, temperature 0, cache bypassed, real GPU requests, zero request errors.

| Policy | Correct | Accuracy | Avg latency | p95 latency | Tiers served |
| --- | ---: | ---: | ---: | ---: | --- |
| small 0.5B | 49/200 | 24.5% | 172.9 ms | 637.9 ms | small 200 |
| medium 3B | 122/200 | 61.0% | 265.8 ms | 1246.6 ms | medium 200 |
| **strong 14B** | **141/200** | **70.5%** | 990.2 ms | 4763.9 ms | strong 200 |
| rules | 139/200 | 69.5% | **872.0 ms** | 4492.0 ms | medium 80, strong 120 |
| learned_v2 | 138/200 | 69.0% | 945.6 ms | 4509.7 ms | small 6, strong 194 |
| learned_v3 | 111/200 | 55.5% | 877.1 ms | 4470.2 ms | small 59, strong 141 |
| learned_v3_quality | 140/200 | 70.0% | 946.5 ms | 4514.0 ms | small 1, strong 199 |

Per-category strong: classification 97%, code 82%, grounded QA 78%, knowledge 60%, math 35%. Small/medium/strong knowledge: 3% / 47% / 60%; math: 3% / 17% / 35%.

## Honest conclusion

- On realistic public tasks, **routers trained on the synthetic suite do not reproduce their synthetic gains**. learned_v2 (69.0%) is 1.5 points below always-strong (70.5%) and slower than rules (69.5% at 872 ms). learned_v3 is much worse (55.5%). learned_v3_quality is close to strong (70.0% vs 70.5%) but saves little latency.
- Always-strong is the accuracy leader on this benchmark. The difference from v3_quality is one prompt; the benchmark is 200 items and should not be over-interpreted.
- Follow-up: built realistic dev500 from separate public splits, trained v4 and calibrated global/per-category cascades. They did not beat strong: v4 69.5%, real-dev global cascade68.5%, per-category cascade68.5%. Quality-first default was therefore switched to **always_strong**; rules remains the cheaper option. See reports/real_dev/README.md.

## Confidence cascade prototype

Dev-only calibration: collected small+medium token logprobs on the 250 dev prompts (scripts/collect_logprobs.py). Confidence = mean non-EOS token logprob. Policy: small if confidence >= t_small, else medium if >= t_medium, else strong. Thresholds chosen on dev only (scripts/train_cascade.py).

- Dev selected quality threshold: t_small=-0.01775, t_medium=-0.000163; dev accuracy 81.6% vs strong 80.8%, avg 325.0 ms vs 491.5 ms; tier counts small30/medium54/strong166.
- **Realistic benchmark result: 133/200 = 66.5%**, avg 843.0 ms, p95 3993.8 ms, tier counts small9/medium51/strong140. It is 4 points below always-strong (70.5%) and below rules (69.5%).
- Conclusion: logprob thresholds calibrated on synthetic dev prompts are overconfident on realistic prompts and escalate too rarely. A useful cascade needs realistic calibration data (or a held-out realistic calibration split) and per-task confidence checks. No default policy was changed.

Raw results: reports/real_bench/results/*.jsonl, reports/cascade/results/cascade_quality_real.jsonl, reports/cascade/summaries/*.json, reports/cascade/thresholds_quality.json, calibration_logprobs.jsonl.
