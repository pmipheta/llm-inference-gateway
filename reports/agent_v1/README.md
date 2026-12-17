# Agent Team v1 — Quality-First Evaluation Report

Date: 2026-12-17. Models: optimized three-tier Vulkan stack on AMD Radeon RX 9060 XT 16 GB. Orchestrator: planner strong 14B Q5_K_M → strong worker(s) with allow-listed tools → independent strong reviewer with bounded revision. Memory disabled for evaluation to prevent leakage.

## Held-out agent test (20 frozen prompts, 4 per category)

| Policy | Correct | Accuracy | Latency | Avg prompt tokens | Avg completion tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always small 0.5B | 12/20 | 60% | 65.8 ms backend | — | — |
| Always medium 3B | 14/20 | 70% | 110.2 ms backend | — | — |
| Always strong 14B | 16/20 | 80% | 433.4 ms backend | 83.2 | 9.1 |
| **Agent team v1** | **18/20** | **90%** | **23,858.8 ms end-to-end** | **2,832.8** | **409.3** |

The agent fixed three always-strong misses: code-test-011 (14), math-test-011 (60), math-test-016 (45). It lost one always-strong success: ext-test-011 returned a summary sentence instead of a JSON object. Remaining misses: code-test-016 (worker validation failed after retries) and ext-test-011 (extraction format). Per-category agent accuracy: classification 4/4, code 3/4, extraction 3/4, grounded QA 4/4, math 4/4. Approved rate 18/20. Average end-to-end latency includes planner, worker, tool, reviewer and possible retry calls; the single-strong number is backend latency only.

This is a quality-first trade-off: +10 percentage points over single strong, but about 35x tokens and 55x latency. For routine use choose the cheap router; choose the agent team when quality matters more than cost.

## Dev evaluation

20 dev prompts, memory off: 19/20 = 95.0% in the main run. The only miss was code-dev-016, caused by double-escaped quotes/newlines in the worker's python_snippet tool argument. Fixed generally by decoding one JSON-style escape layer when needed; a targeted rerun of that dev case then returned yawetag correctly. A full rerun was not performed because the test evaluation was already frozen with the fix in place.

## Live tool and memory checks

- Ticket triage: duplicate Team-plan billing charge → planner/worker/reviewer approved, policy_lookup used, JSON category billing + polite policy-grounded draft reply.
- Similar Basic-plan follow-up: approved, memory_used included the first ticket run id.
- Python tracing: strong worker used python_snippet on exact code and corrected code-dev-011 from 12 to the correct 20. code-dev-016 reverse-string task corrected after escaping fix.

## Feedback retraining gate

Real user DB has 5 runs: 3 approved, 2 rejected, 3 memories. Exported 4 single-tier verified feedback rows; readiness false (requires >=50 single-tier verified runs, >=20 approved, >=5 rejected). Evaluation DB had 68 evaluation runs excluded from feedback by metadata.agent_eval. No router retraining was performed on too few logs; this protects quality and avoids test leakage.

## Raw files

- reports/agent_v1/results/dev20.jsonl
- reports/agent_v1/results/test20.jsonl
- reports/agent_v1/summaries/dev20.json
- reports/agent_v1/summaries/test20.json
- artifacts/agent_runs.sqlite3 (local, gitignored) — real runs
- artifacts/agent_feedback.jsonl (local, gitignored) — exported real feedback, not yet enough to retrain
- docs/AGENT_TEAM.md — architecture, contracts, tools, safety and limitations
