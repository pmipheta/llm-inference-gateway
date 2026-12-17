# Router v3 — 1,250-question training report

Date: 2026-12-17. Hardware/backend: optimized three-tier Vulkan stack (0.5B Q4_K_M, 3B Q4_K_M, 14B Q5_K_M) on AMD Radeon RX 9060 XT 16 GB. The frozen original 100-prompt test set was not used for training, feature selection, or threshold selection.

## Data

- Previous dev training set: 250 prompts (50 per category), including 150 generated earlier.
- New dev-only set: **1,000 prompts**, exactly 200 per category: 200 classification (new parameterized messages), 200 extraction, 200 grounded QA, 200 math, 200 code (fresh-seed deterministic templates with strict uniqueness).
- Combined training set: **1,250 prompts**, 250 per category.
- Checked: 1,000 new prompts are unique and none appears in dev/test; frozen test.jsonl SHA-256 remains 2181d802…ce4979.
- New real GPU calls: 1,000 prompts × 3 tiers = **3,000 calls, zero errors**. Earlier 250 outcomes were reused and merged in dataset order.
- Files: eval/datasets/train_extra_1000.jsonl, router_train_1250.jsonl, router_train_1250_manifest.json; generator scripts/build_router_train_1000.py; combiner scripts/combine_router_v3_results.py.
- Raw outcomes: reports/router_v3/results/train1000_*.jsonl and combined train1250_*.jsonl. Summaries: reports/router_v3/summaries/train1000_*.json.

## New 1,000-prompt accuracy

| Tier | Accuracy | Avg backend latency |
| --- | ---: | ---: |
| small 0.5B | 51.5% | 69.1 ms |
| medium 3B | 72.6% | 119.6 ms |
| strong 14B | 83.3% | 481.6 ms |

Per category: strong extraction 100%, classification 94%, code 80.5%, grounded QA 80.5%, math 61.5%. Medium classification 95.5%, code 73.5%, extraction 100%, grounded 54.5%, math 39.5%. Small extraction 95%, grounded 51.5%, classification 41.5%, math 38.5%, code 31%.

## 1,250-example OOF results

Target label = cheapest tier correct; otherwise strong. 5-fold out-of-fold predictions, 250 per category.

| Policy | Accuracy | Avg backend latency |
| --- | ---: | ---: |
| Always small | 51.36% | 70.0 ms |
| Always medium | 72.08% | 119.8 ms |
| Always strong | 82.80% | 483.6 ms |
| Rules | 77.04% | 123.6 ms |
| Best handcrafted-only candidate | 66.56% | 86.3 ms |
| Best text-only threshold-free | 77.76% | 104.0 ms |
| Best full (hand+text) threshold-free | 77.92% | 104.7 ms |

Feature family selected: TF-IDF text only (word 1–2 grams + char_wb 3–5 grams); handcrafted features did not add value with 1,250 examples. The trainer now supports two selection objectives:

1. **Latency-selected learned_v3** (old default objective: minimum OOF backend latency within 1 point of always-strong): text C=0.5, threshold=0.65, OOF accuracy 82.24%, avg 153.2 ms, tier counts small469 / medium142 / strong639.
2. **Quality-selected learned_v3_quality** (new objective: maximum OOF accuracy, ties lower latency): text C=4.0, threshold=0.95, OOF accuracy 83.04%, avg 230.4 ms, tier counts small296 / medium44 / strong910.

Artifacts: configs/router_learned_v3.joblib (latency-selected) and configs/router_learned_v3_quality.joblib (quality-selected). Reports: artifacts/router_v3_dev_report.json and router_v3_quality_dev_report.json.

## Frozen held-out test results (100 prompts)

| Policy | Accuracy | Avg backend latency | p95 backend latency | Tiers selected |
| --- | ---: | ---: | ---: | --- |
| Always small | 50.0% | 68.5 ms | 233.0 ms | small 100 |
| Always medium | 63.0% | 125.1 ms | 387.7 ms | medium 100 |
| Always strong | 81.0% | 492.1 ms | 1665.5 ms | strong 100 |
| Rules | 74.0% | 114.4 ms | 230.9 ms | small20 medium40 strong40 |
| learned_v2 (250 training) | **81.0%** | 275.5 ms | 322.8 ms | small21 strong79 |
| **learned_v3** latency-selected | 78.0% | **134.5 ms** | 254.3 ms | small35 medium12 strong53 |
| **learned_v3_quality** max-OOF | **81.0%** | 290.6 ms | 991.3 ms | small19 medium1 strong80 |

### Interpretation

- More data did **not** improve best held-out accuracy: learned_v2 and learned_v3_quality both reach 81%, matching always-strong. The quality-selected v3 is slightly slower than v2 on average and has a worse tail; it does not dominate v2. Therefore **learned_v2 remains the default quality-first router**.
- The latency-selected v3 is a useful new efficient option: 78% accuracy at 134.5 ms, much faster than v2/strong and +4 points above rules. It uses all three tiers. It is 51.2% lower average backend latency than v2 (paired bootstrap 95% CI 26.7–65.5% reduction) but its accuracy point estimate is 3 points lower (CI −7 to 0).
- learned_v3_quality matches always-strong exactly on correctness flags in this test subset and reduces average backend latency by 40.9% vs always-strong, but learned_v2 already reduces it 44.0% with a much better p95. Quality-selected v3 is not better than v2 on this test.
- These are honest negative/neutral results for “more data = better.” The OOF numbers improved modestly with more data, but held-out accuracy did not. The balanced v3 variant is kept as an optional speed/quality compromise.

## What is default

configs/vulkan.yaml still has routing.default_policy: learned_v2. New optional policies:

- route:learned_v3 — latency-selected 1,250-example router.
- route:learned_v3_quality — max-OOF accuracy 1,250-example router.
- route:learned_v2 — previous quality-first router and still default.

Fine-tuning of model weights was intentionally not started; user requested router training first. No model weights were changed.

## Files

- scripts/build_router_train_1000.py, scripts/combine_router_v3_results.py
- src/llm_gateway/router_v2_train.py (new --selection-objective latency|quality)
- configs/router_learned_v3.joblib, configs/router_learned_v3_quality.joblib
- artifacts/router_v3_dev_report.json, artifacts/router_v3_quality_dev_report.json
- reports/router_v3/results/test_learned_v3*.jsonl, summaries
