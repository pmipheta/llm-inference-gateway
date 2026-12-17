# Router v2 — More Data, Better Features, and Confidence-Gated Escalation

Date: 2026-12-17. All model outcomes were collected from the real three-tier Vulkan GPU stack after tuning: small Qwen2.5-0.5B Q4_K_M, medium Qwen2.5-3B Q4_K_M, strong Qwen2.5-14B Q5_K_M. The 100-prompt held-out test set was untouched until the router and threshold were finalized on development data.

## Data

- Original dev: 100 prompts (20 per category).
- New dev-only extra data: **150 prompts** (30 per category) with fresh seeds/values for extraction, grounded QA, math and code, plus 30 new hand-written classification messages. All 150 prompts are unique and none appears in frozen dev or test.
- Combined training data: **250 dev prompts** (50 per category). No test prompt is used for training, feature selection, or threshold selection.
- Frozen held-out test: 100 prompts, unchanged original file.
- Artifacts: eval/datasets/train_extra.jsonl, eval/datasets/router_train_250.jsonl, eval/datasets/router_train_manifest.json, scripts/build_router_extra.py.

The held-out test split is original eval/datasets/test.jsonl and was not modified. The earlier binary learned router artifact remains for the old two-tier experiment; the new policy is learned_v2 and its artifact is configs/router_learned_v2.joblib.

## Features and model

The new router is a multinomial logistic regression predicting the cheapest tier that is expected to answer correctly: small if the fast model is sufficient, medium if small is insufficient, otherwise strong (including all-wrong cases). It was compared across three feature families using 5-fold out-of-fold (OOF) predictions on the 250 dev examples:

| Feature family | Best C | OOF accuracy | OOF avg backend ms |
| --- | ---: | ---: | ---: |
| Handcrafted cues only (13 features) | 2.0 | 64.8% | 89.2 |
| TF-IDF text only (word 1–2 grams + char_wb 3–5 grams) | 2.0 | 71.6% | 97.9 |
| **Full: handcrafted + word TF-IDF + character TF-IDF** | **1.0** | **72.0%** | **96.5** |

The fitted full pipeline has 1288 word n-grams, 4729 character n-grams, and the standardized handcrafted features. Handcrafted features alone substantially underperform; adding text features improves OOF accuracy by 7.2 percentage points.

A confidence gate then escalates uncertain small/medium predictions to strong. Threshold and C were selected only from OOF predictions on dev: minimize OOF average backend latency subject to accuracy within 1 percentage point of always-strong. The selected full model is C=1.0 with threshold=0.85.

## Development OOF results (250 prompts)

| Policy | Accuracy | Avg backend latency |
| --- | ---: | ---: |
| Always small | 50.8% | 73.6 ms |
| Always medium | 70.0% | 120.9 ms |
| Always strong | 80.8% | 491.5 ms |
| Rules (three-tier, configs/vulkan.yaml) | 75.6% | 134.5 ms |
| **Learned v2 (C=1, gate 0.85)** | **80.0%** | **267.8 ms** |

Selected OOF predictions used small 48 times and strong 202 times; medium was never confident enough to pass the 0.85 gate. OOF accuracy is 0.8 points below always-strong (within the pre-set 1-point tolerance), while average measured backend latency is 45.5% lower.

The learned router is a quality-first setting. The rules policy remains the cheap/fast option and is the only default policy that uses medium on typical prompts. Confidence gating is based on the classifier's predicted probability, not the language model's own confidence; it is not a sequential "call small, then retry" cascade.

## Untouched held-out results (100 test prompts)

| Policy | Accuracy (95% bootstrap CI) | Avg backend latency | p95 backend latency | Tiers selected |
| --- | --- | ---: | ---: | --- |
| Always small | 50.0% (40.0–60.0) | 68.5 ms | 233.0 ms | small 100 |
| Always medium | 63.0% (54.0–72.0) | 125.1 ms | 387.7 ms | medium 100 |
| Always strong | 81.0% (74.0–88.0) | 492.1 ms | 1665.5 ms | strong 100 |
| Rules | 74.0% (65.0–82.0) | 114.4 ms | 230.9 ms | small 20, medium 40, strong 40 |
| **Learned v2** | **81.0% (73.0–88.0)** | **275.5 ms** | **322.8 ms** | **small 21, strong 79, medium 0** |

Key held-out findings:

- Learned v2 reaches **81/100**, matching always-strong and beating rules by **+7 correct prompts**.
- On the same 100 prompts, learned v2 is **44.0% lower average backend latency** than always-strong (275.5 vs 492.1 ms). A paired bootstrap over prompts gives a 95% interval of **28.2–59.3% reduction**.
- Paired accuracy difference vs rules: **+7 points**, bootstrap 95% CI **+2 to +12 points**. vs always-strong: 0 points, CI **−3 to +3 points** (non-inferior at this sample size).
- Of 21 prompts sent to small, 95.2% were correct, average 94.5 ms. Of 79 sent to strong, 77.2% were correct, average 323.6 ms.
- Learned vs rules: learned correct and rules wrong on 7 prompts; rules correct and learned wrong on 0. Per-category accuracy: classification 100 vs 95, extraction 95 vs 85, grounded QA 90 vs 70, code 50 vs 50, math 70 vs 70.
- p95 backend latency improves from 1665.5 ms for always-strong to 322.8 ms for learned v2. The rules policy is still much faster on average (114.4 ms) and is the better choice when latency is more important than the last 7 accuracy points.

Raw held-out results: reports/router_v2/results/test_learned_v2.jsonl, test_rules_v2.jsonl, test_small.jsonl, test_medium.jsonl, test_strong.jsonl. Summaries: reports/router_v2/summaries/. OOF candidate grid and selected hyperparameters: artifacts/router_v2_dev_report.json. Training: src/llm_gateway/router_v2_train.py. Runtime policy: src/llm_gateway/routing/learned_v2.py. Artifact: configs/router_learned_v2.joblib.

## Limitations

- The suite is synthetic and template-based; 100 held-out prompts and one split are small. Confidence intervals are reported above.
- The router may exploit task-format cues; it has not been tested on external or open-ended chat workloads.
- The learned v2 policy did not select medium on held-out prompts. Medium remains used by explicit aliases and by route:rules. This is a quality-first router, not the cheapest one.
- Confidence gating uses classifier probability, not model log-probabilities or self-verification. A true cascade that calls a smaller model first and escalates on a failed answer remains future work.
- The old two-tier learned artifact and old held-out evaluation are historical and should not be compared directly to these numbers.

## How to use

configs/vulkan.yaml now sets routing.default_policy: learned_v2. With model="auto", the gateway uses the new router. To use the cheaper keyword policy explicitly, send model="route:rules". Force a tier with small/medium/strong. Both policies run against the same optimized three-tier GPU stack. The gateway and all servers are started by scripts/start_vulkan_product.ps1.

For a quick terminal test:

    .\.venv\Scripts\python.exe scripts\chat.py "Return only the JSON object ..."
    .\.venv\Scripts\python.exe scripts\chat.py --model route:rules "Classify the customer message ..."

