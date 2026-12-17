# Evaluation design and protocol

## 1. What is measured

The project asks: can a gateway send easy requests to a cheaper/faster model, preserve enough accuracy, and stay reliable under limits and failures? The evaluation suite is a self-contained set of verifiable task-style requests, not a general assistant benchmark and not an LLM-judge preference test.

Primary metric: binary task correctness with an exact or deterministic grader. Errors count as incorrect. Reported uncertainty is a 95% bootstrap confidence interval over prompts (2,000 resamples, seed 12345). Secondary metrics: per-category and easy/hard accuracy, end-to-end and backend latency percentiles, token totals, estimated cost per 1,000 requests, served-model counts, error rate under load. No claim of statistical significance between narrow adjacent policies is made.

## 2. Dataset

Files: eval/datasets/dev.jsonl, eval/datasets/test.jsonl, eval/datasets/manifest.json. Generator: scripts/build_eval_dataset.py. Total 200 unique prompts, 100 dev and 100 held-out test, 20 per category per split.

| Category | Prompt style | Grader | Examples |
|---|---|---|---|
| extraction | Note/invoice/booking/review/shipment → JSON fields | json_fields | order id + refund number; multi-field shipment resolution |
| classification | Support message → exactly one of billing/technical/account/shipping | label | billing vs technical vs account vs shipping |
| grounded_qa | Short synthetic passage + question, single- or multi-step | short_text | library inventory, workshop schedule, team roles, return policy, warranty |
| math | Word problems, one- or multi-step, final number only | number | muffin boxes, truck bottles, discount + shipping, tax |
| code | Short Python snippet → printed output only | exact | operator precedence, loops, slicing, functions, comprehensions |

The suite is synthetic/self-authored but realistic in format and verifiable. Parameters were generated deterministically and split-specific pools avoid duplicate prompts across dev and test (all 200 unique). Ground-truth acceptability is covered by tests: gold answers pass and obvious wrong answers fail for every item.

Output budgets: extraction 128 new tokens, classification 16, grounded QA 64, math 128, code 64. Budgets were raised after an initial dev run showed verbose reasoning being truncated; this tuning used dev only and never inspected test outputs. The frozen dataset hashes live in manifest.json.

## 3. Graders (deterministic, no LLM judge)

- **json_fields:** parse fenced or embedded JSON (also tolerate a Python-literal dict as a format fallback, recorded as non-strict). All expected keys must be present, no extra keys, values match. Numeric expected values accept numeric strings with currency symbols/commas such as "$474"; string values compare case-insensitively after whitespace normalization and stripping an optional leading article; booleans compare carefully (int 1 is not bool True). Strict JSON types and format are tracked in format_ok per record. Correctness with harmless surface variation is the headline score; strict compliance can be audited from results.
- **label:** normalize case/punctuation/code fences. If exact allowed label, use it. Otherwise collect allowed labels with whole-word matching, ignore occurrences negated by a short preceding cue ("not billing", "rather than refund"), and take the last remaining mention. No allowed label → wrong. This intentionally handles a model that explains before concluding, while penalizing wrong final labels.
- **number:** take the last numeric token in the response; tolerate currency, commas, unary signs and decimal; compare with tolerance max(1e-6, 1e-6 × |expected|). A verbose explanation ending in the right number can pass; a wrong final number or no number fails.
- **short_text:** normalize lowercase alphanumeric. Exact canonical match against acceptable variants (case/punctuation/whitespace tolerant), optional "Answer:" or "The answer is" prefixes, yes/no direct leading answer accepted even with an explanation, numeric expected accepts the last number in a short sentence, named entities/clock times accepted when the expected canonical phrase appears inside a short sentence. Wrong values and wrong yes/no polarity fail. This grader measures short-answer correctness, not citation faithfulness.
- **exact:** strip surrounding code fences, matching quotes and one trailing period; compare case-sensitively. Used for code trace output, where the printed value is exact.

No judge model is called for headline quality. Therefore there is no judge-bias or judge-agreement concern, but also no measure of open-ended writing, nuanced helpfulness, faithfulness on long-form answers, or safety. Grounded QA is short-answer accuracy on provided passages, not a token-attribution faithfulness metric.

## 4. Policy evaluation protocol

1. Start the real engine with the two tiers; verify /health reports both loaded on the intended device/dtype.
2. Run dev always-small and always-strong through the gateway at temperature 0, non-streaming, one request at a time, cache bypassed. These are real generations, not mocks.
3. Train the learned router only from dev baseline labels and prompt features. Inspect out-of-fold dev metrics for C/threshold selection. Rules are designed from dev per-category outcomes.
4. Evaluate dev routed policies as integration checks. These are not held-out evidence.
5. Evaluate test policies on the untouched split: always-small, always-strong, rule router, learned router. Each test policy sees the same 100 prompts and output budgets. The always-small and always-strong runs are the baselines; routed runs reveal actual routing composition and actual seeded no-cache behavior.
6. Report accuracy, CI, per-category and per-difficulty accuracy, served models, average backend latency, estimated cost proxy per 1,000 requests and error count.

Greedy decoding at temperature 0 means repeated sampling of the same model is not used to estimate decoding variance. This is a limitation: a different seed or sampling temperature could change results, and greedy output can be sensitive to backend numerics. The test was run once per policy. Bootstrap intervals quantify prompt-sampling uncertainty only.

## 5. Router training details

Features (13): log_chars, words_per_100, sentences_per_10, numbers_per_10, question_marks, backtick_flag, json_format_cues, code_cues, math_cues, logic_cues, negation_cues, multi_step_cues, explanation_cues. They are computed from the last user message only and cost microseconds.

Model: sklearn Pipeline(StandardScaler, LogisticRegression lbfgs max_iter=2000). Target y=1 if small model was correct on dev. Cross-validation: StratifiedKFold(n_splits=5, shuffle=True, random_state=42), cross_val_predict predict_proba. Candidate C grid: 0.02,0.05,0.1,0.25,0.5,1,2,5. Candidate thresholds: 0.02..0.98 step 0.005 plus an all-strong candidate. For each C and threshold, routed OOF accuracy uses actual correctness of small when placed small, strong when placed strong; cost proxy uses actual measured CPU/GPU backend wall time of that chosen request. Selection minimizes mean backend time among policies whose OOF accuracy is within an absolute tolerance (default 0.01) of always-strong dev accuracy. Ties prefer accuracy then more small traffic. Refit on all dev with chosen C; export weights/bias/means/scales/threshold to configs/router_learned.json. The test split is never read by trainer.

This is a tiny model selection exercise on 100 prompts: OOF estimates have noise, and selecting C/threshold on the same OOF predictions is an optimistic model-selection bias. Held-out test numbers are the honest check. Rules were also considered on dev; if they dominate learned OOF on both accuracy and cost proxy, rules is the default and learned remains a reported alternative. The report shows both test policies.

## 6. Cost proxy

Self-hosted inference has no per-token invoice. The AMD configs assign a transparent shadow price: $0.20 per compute-hour = $0.0000555556 per second, multiplied by measured backend wall time. For GPU runs this is a hypothetical rented-GPU equivalent rate on the owned Radeon, not real spend. For the CPU fallback run, the same constant is only an illustrative linear wall-time proxy; CPU timings are not GPU timings. The assumption-free quantity is backend latency/seconds per request or per 1,000 requests. Ratios such as "cost reduction" here equal the backend wall-time ratio because the rate is constant. Hosted APIs can use token prices instead; the estimator reports its basis.

## 7. Load testing

The load runner sends non-streaming chat completions to a fixed 8-prompt general-assistant workload with cache bypass, temperature 0, max_tokens=96, and two excluded warmup requests. Closed-loop workers wait for each response before sending the next. Per level it records started/successful/error counts, client latency p50/p95/p99, throughput, completion tokens/s, served models, cost proxy per 1K and raw samples. Closed-loop throughput is not open-loop capacity; it cannot reveal queueing under a fixed arrival rate. TTFT was verified with live SSE streams, not by the closed-loop table. GPU load tests were not completed because the Radeon device became unavailable; CPU fallback or simulated numbers are never labelled as GPU capacity.
