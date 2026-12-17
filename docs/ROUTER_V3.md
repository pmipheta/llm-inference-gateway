# Router v3 — 1,250-Question Training and Findings

## Summary

I expanded dev-only router training data from 250 to **1,250 questions** (250 per category), collected 3,000 new real GPU outcomes with zero errors, and trained two new TF-IDF + confidence-gated three-tier routers. On the frozen 100-prompt test set:

- learned_v2 (250 training): **81% accuracy**, 275.5 ms avg backend latency.
- learned_v3 latency-selected: 78% accuracy, **134.5 ms** avg latency — efficient optional router.
- learned_v3_quality max-OOF: **81% accuracy**, 290.6 ms avg latency — no better than v2.
- always strong: 81%, 492.1 ms; rules: 74%, 114.4 ms.

**Conclusion at that time:** more data did not improve synthetic held-out accuracy, so learned_v2 remained default then. Later realistic-benchmark evaluation showed all learned routers failed to beat always-strong, and the quality-first default was switched to always_strong. learned_v3 remains an optional efficient policy; learned_v3_quality is optional.

## Data construction

- 1,000 new dev-only prompts: 200 each classification, extraction, grounded QA, math, code.
- Fresh seeds/deterministic templates for extraction, grounded QA, math, code with strict uniqueness checks; 200 new parameterized classification messages with label-aware patterns. None overlap original dev/test.
- Existing250 + new1000 =1250, 250 per category.
- Frozen test.jsonl hash unchanged. No test prompt was used for training or hyperparameter selection.

## Outcomes

New1000 accuracy: small51.5%, medium72.6%, strong83.3%; 3,000 calls zero errors. Combined1250 OOF baselines: small51.36%, medium72.08%, strong82.80%, rules77.04%. Combined class targets: small642, medium334, strong274. Best threshold-free family text77.76%, full77.92%, handcrafted66.56%.

## New trainer option

router_v2_train now accepts --selection-objective latency|quality. Latency selects minimum OOF backend latency within1 point of always-strong; quality selects maximum OOF accuracy (ties lower latency). Outputs:
- learned_v3: text C0.5, gate0.65, OOF82.24%,153.2ms, tiers small469/medium142/strong639.
- learned_v3_quality: text C4.0, gate0.95, OOF83.04%,230.4ms, tiers small296/medium44/strong910.

## How to use

configs/vulkan.yaml has policies learned_v3 and learned_v3_quality (type learned_v2, artifacts router_learned_v3*.joblib). Default stays learned_v2. Use model="route:learned_v3" for the efficient option. Restart gateway after config changes. Full report: reports/router_v3/README.md.

## Fine-tuning

Not started. User asked router training first; model fine-tuning will be ordered separately.
