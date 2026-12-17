# Router v2 — Three-Tier Learned Routing with More Data and TF-IDF Features

## Why the old learned router failed

The original learned router was a binary small-vs-strong logistic regression trained on only 100 development prompts and 13 handcrafted features. On the old held-out set it scored 61% versus 66% always-strong and 64% rules. It had little signal and overfit the dev split.

## What changed

1. **More development data.** Added 150 dev-only examples (30 per category) for 250 total training prompts: fresh-seed extraction, grounded QA, math and code prompts plus 30 newly written classification messages. They are unique and checked against frozen dev/test prompts. The original 100 test prompts were never used for training, feature selection, or threshold selection.
2. **Better features.** Added TF-IDF word 1–2 grams (1288 features after min_df=2) and character_wb 3–5 grams (4729 features after min_df=3) alongside the 13 handcrafted cues. In OOF tests, handcrafted-only accuracy was 64.8%, text-only 71.6%, full 72.0% before confidence gating.
3. **Three-tier multinomial target.** The target is the cheapest tier that answered correctly: small if small is correct; else medium if medium is correct; else strong (including strong-only and all-wrong). This lets the model choose among all three tiers rather than only small/strong.
4. **Confidence-gated escalation.** If predicted small or medium with predicted probability below the selected threshold, escalate to strong. This is a classifier-confidence gate, not a sequential "call small, then retry" cascade.
5. **Disciplined selection.** 5-fold OOF predictions on 250 dev prompts. Hyperparameter C and gate threshold were chosen by minimizing OOF average backend latency subject to OOF accuracy within 1 percentage point of always-strong. No held-out test data was consulted.

## Selected model

- Family: full = handcrafted + word TF-IDF + char_wb TF-IDF
- LogisticRegression C = 1.0, multinomial, lbfgs, max_iter 5000
- Gate threshold = 0.85
- Classes: medium, small, strong
- Artifact: configs/router_learned_v2.joblib (106 KB), format_version 2
- Runtime: src/llm_gateway/routing/learned_v2.py, policy type learned_v2
- Training: src/llm_gateway/router_v2_train.py; dev candidate grid report artifacts/router_v2_dev_report.json
- Data: eval/datasets/train_extra.jsonl (150), router_train_250.jsonl (250), manifest.json; generator scripts/build_router_extra.py

OOF selected result: 80.0% accuracy, 267.8 ms avg backend latency, versus always-strong 80.8% / 491.5 ms and rules 75.6% / 134.5 ms. It selected small 48 times and strong 202 times; medium was not confident enough to clear the 0.85 gate.

## Held-out results (100 frozen test prompts)

| Policy | Accuracy | Avg backend latency | p95 backend latency |
| --- | ---: | ---: | ---: |
| Always small | 50.0% | 68.5 ms | 233.0 ms |
| Always medium | 63.0% | 125.1 ms | 387.7 ms |
| Always strong | 81.0% | 492.1 ms | 1665.5 ms |
| Rules | 74.0% | 114.4 ms | 230.9 ms |
| **Learned v2 (new default)** | **81.0%** | **275.5 ms** | **322.8 ms** |

Learned v2 improves over rules by +7 correct prompts, with paired bootstrap 95% CI +2 to +12 points. It matches always-strong accuracy (difference 0, CI −3 to +3 points) and reduces average backend latency by 44.0% (paired bootstrap 95% CI 28.2–59.3% reduction). It sent 21 prompts to small (95.2% correct) and 79 to strong (77.2% correct). Per-category gains vs rules: classification 100% vs 95%, extraction 95% vs 85%, grounded QA 90% vs 70%, code 50% vs 50%, math 70% vs 70%.

Full results, CIs and limitations: reports/router_v2/README.md.

## How to use

At the time of this report configs/vulkan.yaml had routing.default_policy: learned_v2. After realistic public-benchmark evaluation the quality-first default was switched to always_strong; learned_v2 remains an optional policy. Other options:

- model="route:rules" — cheap keyword rules; uses medium and is much faster on average but 7 points lower held-out accuracy.
- model="small" | "medium" | "strong" — force a tier.
- model="route:always_small" | "route:always_medium" | "route:always_strong" — baselines.

Restart the gateway after config/artifact changes using scripts/stop_vulkan_product.ps1 then scripts/start_vulkan_product.ps1.

## Reproduce

    .\.venv\Scripts\python.exe scripts\build_router_extra.py
    # collect real outcomes for small/medium/strong on router_train_250.jsonl and test.jsonl
    .\.venv\Scripts\python.exe -m llm_gateway.evaluation.harness --dataset eval\datasets\router_train_250.jsonl --model small --label train250_small --output reports\router_v2\results\train250_small.jsonl --summary reports\router_v2\summaries\train250_small.json
    # ... repeat for medium, strong and test ...
    .\.venv\Scripts\python.exe -m llm_gateway.router_v2_train --dataset eval/datasets/router_train_250.jsonl --results-dir reports/router_v2/results --prefix train250 --output configs/router_learned_v2.joblib --report artifacts/router_v2_dev_report.json
    .\.venv\Scripts\python.exe -m llm_gateway.evaluation.harness --dataset eval\datasets\test.jsonl --model route:learned_v2 --label test_learned_v2 --output reports\router_v2\results\test_learned_v2.jsonl --summary reports\router_v2\summaries\test_learned_v2.json

## Limitations

- Synthetic, template-based tasks; one 100-prompt held-out split. Intervals reported, but external validity is limited.
- Router may learn task-format cues; not tested on open-ended chat or other languages.
- Learned v2 is quality-first and currently never selects medium on the test set. Medium remains available via rules and explicit alias.
- The confidence gate uses classifier probability, not model logprobs or answer self-verification. A true cascade that calls a smaller model first and retries only on failure is future work.
- The older two-tier learned router and its CPU-fallback evaluation are historical and not directly comparable.
