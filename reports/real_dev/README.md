# Realistic Development Set and Router v4 / Calibrated Cascades

Date: 2026-12-17. This development set is separate from the frozen 200-item benchmark and was used for training/calibration. The benchmark was not used for training or threshold selection.

## Realistic dev set

500 items, 100 per category, deterministic seed 20261219, no prompt overlap with the frozen benchmark:

| Category | Source split/dataset |
| --- | --- |
| math | GSM8K train |
| grounded_qa | SQuAD v2 train answerable |
| knowledge | MMLU validation |
| classification | Banking77 train, 10 common intents |
| code | MBPP sanitized, unit tests executed |

Files: eval/datasets/real_dev_500.jsonl, real_dev_500_manifest.json, scripts/build_real_dev.py.

## Dev outcomes (real GPU, zero errors)

| Tier | Correct | Accuracy | Avg backend latency |
| --- | ---: | ---: | ---: |
| small 0.5B | 181/500 | 36.2% | 88.6 ms |
| medium 3B | 304/500 | 60.8% | 142.8 ms |
| strong 14B | 345/500 | 69.0% | 652.8 ms |

Per-category strong: classification92%, code66%, groundedQA73%, knowledge77%, math37%. Small was initially rate-limited on 100 classification/code requests; evaluator got retry-on-429 logic and small was rerun with zero errors.

## Router v4 (trained on realistic dev only)

Feature/model selection on 500 dev examples with 5-fold OOF, quality objective. Baselines OOF: small36.2%, medium60.8%, strong69.0%, rules66.4%. Best threshold-free families: handcrafted61.2%, text60.0%, full60.2%. Selected full features C0.1 threshold0.65: OOF69.4%, avg621.3 ms, tier counts small35/medium1/strong464. Artifact configs/router_learned_v4.joblib.

Frozen benchmark: **139/200 = 69.5%**, 25 small +175 strong. This is not better than always-strong70.5% or rules69.5%; it is essentially rules-level accuracy. The benchmark latency summary for v4 was distorted by long code-generation outliers (avg2862ms, p9513744ms); accuracy is the main result. Realistic dev did not produce a router that beats always-strong. No new learned router became default.

## Confidence calibration on realistic dev

Collected small+medium logprobs on all 500 dev items (1000 records). Mean non-EOS token logprob and min token logprob AUROC by category/tier:

| Category | small mean / min AUROC | medium mean / min AUROC |
| --- | --- | --- |
| classification | 0.887 / 0.791 | 0.735 / 0.730 |
| code | 0.805 / 0.631 | 0.807 / 0.755 |
| grounded_qa | 0.854 / 0.745 | 0.738 / 0.721 |
| knowledge | 0.496 / 0.593 | 0.786 / 0.787 |
| math | 0.516 / 0.545 | 0.699 / 0.642 |

Confidence is informative for classification, code and grounded QA (especially small), but small confidence is essentially random for knowledge and math. Medium confidence is more useful there. This explains why a single global threshold is insufficient.

### Global cascade calibrated on realistic dev

Selected quality thresholds: t_small=-0.01982, t_medium=-1.85e-6; dev69.2% at616.6ms (small20/medium66/strong414), vs strong69.0% at652.8ms. Latency-best threshold gave dev68.0% at469.7ms. On frozen benchmark the quality-selected cascade scored **137/200 = 68.5%**, avg853.3ms, tier counts small12/medium17/strong171. This improves over the synthetic-calibrated cascade66.5%, but remains below strong70.5% and rules69.5%.

### Per-category cascade calibrated on realistic dev

Selected mean-logprob thresholds per category (quality objective); dev accuracy: classification92%, code67%, groundedQA77%, knowledge78%, math38% (352/500=70.4% overall). On frozen benchmark: **137/200 = 68.5%**, avg933.2ms, tiers small5/medium64/strong131. Per-category calibration improved dev but did not generalize to the frozen benchmark. Confidence analysis still useful: small logprobs are weak on knowledge/math, medium is better; future work should use a different signal or fallback for those categories.

## Decision

After realistic evidence, **quality-first default changed to always_strong** (70.5% on frozen benchmark). route:rules remains the cheaper option (69.5% at872ms). Learned v2/v3/v4 and confidence cascades remain available but are not default. No model weights were fine-tuned.

Raw results: reports/real_dev/results/*.jsonl, summaries/*.json; reports/cascade/uncertainty_analysis_realdev.json; thresholds_realdev_quality.json; thresholds_realdev_per_category.json; cascade results/summaries. Benchmark numbers in reports/real_bench/README.md.
