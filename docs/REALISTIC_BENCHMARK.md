# Realistic Benchmark and Next Router Direction

## What was added

1. A frozen 200-item external-style benchmark from public datasets: GSM8K (40), SQuAD v2 (40 answerable), MMLU (40), Banking77 (40 from 10 intents), HumanEval (40 graded by unit tests).
2. Execution-based HumanEval grader and case-insensitive label grader fix.
3. Full evaluation of small, medium, strong, rules, learned_v2, learned_v3 and learned_v3_quality.
4. A confidence cascade prototype using llama.cpp token logprobs, calibrated only on dev prompts.
5. GitHub Actions CI workflow and README badge.

## Headline findings

On 200 realistic public tasks: strong70.5%, rules69.5%, learned_v2 69.0%, learned_v3 55.5%, learned_v3_quality70.0%, medium61.0%, small24.5%. Confidence cascade66.5%. The synthetic router gains did not generalize to public tasks. Always-strong leads accuracy by a small margin. Do not claim learned_v2 beats strong on general tasks.

The confidence cascade looked good on synthetic dev (81.6% vs strong80.8%) but dropped to66.5% on realistic items: mean-token-logprob thresholds were overconfident. It is not default. Next router step: collect realistic development labels (not the test benchmark), calibrate confidence per task family or use better uncertainty (min-logprob, answer self-check), and validate on a separate realistic held-out set.

## Defaults

No default policy changed. learned_v2 remains routing.default_policy for now. The new benchmark is a warning; more realistic validation is needed before changing defaults. CI added at .github/workflows/ci.yml. Tests now include uppercase label grading and HumanEval execution grader.

Full report: reports/real_bench/README.md.
