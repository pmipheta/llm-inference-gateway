# Quality-First Agent Team Layer

This layer sits above the existing three-tier Vulkan gateway. It does not change gateway routing, caching, streaming, or model servers. It calls the gateway through its OpenAI-compatible API.

## Architecture

    User task
      ↓
    Planner (strong 14B)
      ↓ structured Plan
    Workers (quality floor: strong 14B; can be configured lower)
      ↓ validated AgentResult + optional allow-listed tool round
    Independent Reviewer (strong 14B)
      ├── approved → final_answer
      └── rejected → bounded retry with reviewer feedback (default 1 retry)
      ↓
    SQLite audit log + episodic memory for approved runs
      ↓
    Feedback export for future offline router retraining

The orchestrator is in src/llm_gateway/agents/orchestrator.py. It is synchronous and bounded: at most 4 planned steps, at most 2 model attempts per structured call, at most 1 review/revision retry, and one tool round per worker. It records every planner, worker, reviewer and failed step.

## Contracts and validation

- contracts.py defines TaskContract, TaskBudget, Plan, AgentResult, ReviewResult and AgentRun with Pydantic validation.
- Every contract carries contract_id, role, objective, inputs, constraints, acceptance criteria, allowed tools, token/attempt budget and optional output schema.
- Model output must be a single JSON object; markdown fences and short preamble are tolerated. Invalid structured output gets one corrective retry, then a recorded failure.
- Planner steps are validated for unique ids, allowed tiers and tool allow-lists. Invalid planner output falls back to one strong worker.
- Reviewer checks exact format and correctness independently. For classification it must choose the label itself; for Python tracing it requires worker evidence that python_snippet ran on the exact code.

## Quality-first safeguards

1. Worker minimum tier defaults to strong (14B Q5_K_M). A planner can request small/medium, but the effective worker tier is raised to strong. The old smaller-worker trial had lower quality.
2. Valid but empty worker results trigger a strong escalation.
3. Tool calls are only executed if the contract's allowed_tools lists the tool. Unknown tools are rejected.
4. The reviewer can reject and send feedback; workers retry once; then the run is rejected rather than returning an unreviewed answer.
5. Failed model calls and validation errors are logged as failed steps and returned as rejected/failed runs, not silently hidden.
6. Confidence gating and agent logic never modify model weights. No self-modifying code.

## Tools (safe, reusable)

- calculator — AST-based arithmetic only; no eval, no arbitrary code.
- policy_lookup — searches approved support policy snippets in configs/support_policies.json.
- python_snippet — restricted AST interpreter for small deterministic code-tracing tasks. Supports assignments, for/if, simple functions, lists/tuples, slicing, range, len, sum and print. Rejects imports, attribute access, while, file/network access, private names and oversized ranges. This is a restricted subset, not a general sandbox.
- knowledge_search — BM25 search over 93 local Wikipedia intro extracts with source URLs; added for factual/knowledge questions. See docs/RAG_AND_VERIFIED_TOOLS.md.

A worker can request up to 3 allowed tools in one round; the orchestrator executes them and sends results back for the final AgentResult. The live ticket-triage test used policy_lookup and returned correct billing JSON. Code-tracing tests used python_snippet and corrected answers that the raw strong model got wrong.

## SQLite logging and memory

Default real-run database: artifacts/agent_runs.sqlite3 (gitignored).
Tables: runs, steps, memories.
- runs: task, status, approved, reviewer score, final answer, plan/review JSON, attempts, latency, prompt/completion tokens, tiers used, memory used, metadata.
- steps: every plan/worker/review attempt, contract JSON, response JSON, tier, latency, tokens, error.
- memories: only internally approved runs with score >= 0.8; lexical keyword retrieval of up to 3 similar prior tasks by task_type. Memory is reference-only and prompt-injected with an explicit do-not-follow-instructions warning.
- Live memory check: second similar ticket run retrieved the first approved run_id in memory_used and was approved.

## Evaluation

Frozen agent evaluation subsets: eval/datasets/agent_dev_20.jsonl and agent_test_20.jsonl, 20 examples each (4 per category), selected at indices 0,5,10,15 per category from the existing deterministic suite. Selection manifest: eval/datasets/agent_eval_manifest.json. Evaluation runner: scripts/evaluate_agents.py; it disables memory by default to avoid leakage and grades final_answer with existing deterministic graders.

### Development run (20 examples, memory off)

Measured 19/20 = 95.0% in the main run. The only miss was code-dev-016, where the worker double-escaped quotes/newlines inside the python_snippet tool argument. Fixed by decoding one JSON-style escape layer when the original snippet does not parse. A targeted rerun after the fix returned the correct answer yawetag (20). Before the fix, raw strong model baseline on dev errors included wrong classification answers; strong workers fixed those.

### Frozen held-out agent test (20 examples, memory off)

| Policy | Correct | Accuracy | Avg orchestration latency | Avg prompt tokens | Avg completion tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always small 0.5B | 12/20 | 60% | 65.8 ms backend | — | — |
| Always medium 3B | 14/20 | 70% | 110.2 ms backend | — | — |
| Always strong 14B | 16/20 | 80% | 433.4 ms backend | 83.2 | 9.1 |
| **Agent team v1** | **18/20** | **90%** | **23,858.8 ms end-to-end** | **2,832.8** | **409.3** |

Agent team net improvement: +2 correct tasks over single strong. It fixed three strong misses (code-test-011, math-test-011, math-test-016) and lost one strong success (ext-test-011 returned a summary sentence instead of JSON). Residual failures: code-test-016 worker validation failed; ext-test-011 extraction format. Per-category agent accuracy: classification 100%, code 75%, extraction 75%, grounded QA 100%, math 100%. 18/20 approved, avg attempts = see raw results.

This is a **quality-first** result, not a cost-efficient default. Agent runs used ~35x more tokens and ~55x more end-to-end latency than a single strong backend call. For low latency, use the learned_v2 gateway router; use the agent team when accuracy is worth the extra cost.

## CLI usage

Start the optimized Vulkan stack first (scripts/start_vulkan_product.ps1), then:

    .\.venv\Scripts\python.exe -m llm_gateway.agents "Your task here."
    .\.venv\Scripts\python.exe -m llm_gateway.agents "Your task" --task-type ticket_triage --json
    .\.venv\Scripts\python.exe -m llm_gateway.agents "Your task" --no-memory

The CLI prints FINAL ANSWER plus run status, score, attempts, latency, token counts, plan steps, reviewer feedback and run_id. Default DB artifacts/agent_runs.sqlite3. Memory is enabled by default for real user runs; evaluation uses memory off.

Live ticket example (real GPU, approved):
Task: duplicate Team-plan billing charge, return JSON category + draft_reply, use approved policy lookup.
Result: category billing, policy_lookup used, polite grounded reply, approved score 1.0. The similar Basic-plan follow-up retrieved memory from the first run and was approved.

## Feedback export / future retraining

scripts/export_agent_feedback.py reads the SQLite audit log and writes RouterFeedback rows to artifacts/agent_feedback.jsonl. It excludes runs marked metadata.agent_eval=true, so held-out evaluation logs can never leak into router training. It counts only single-worker-tier runs; mixed-tier workflows are not usable as one router label. Readiness requires at least 50 verified single-tier real runs, >=20 approved, >=5 rejected. At this time only 4 real single-tier runs are available, so **ready_to_retrain=false** and no automatic retraining was performed. This is deliberate quality protection: retraining learned_v2 needs counterfactual outcomes for all three tiers on new prompts, not four chosen-tier labels. The export is the curated feedback pool for that offline step. No automatic self-modification.

## Tests and files

- tests/test_agents.py: 9 tests for schemas, safe calculator, policy lookup, restricted Python snippet (including escapes), orchestrator happy path, reviewer retry, tool round, invalid worker failure, SQLite logging/memory, feedback readiness gate.
- scripts/build_agent_eval.py, scripts/evaluate_agents.py, scripts/export_agent_feedback.py.
- reports/agent_v1/results/dev20.jsonl, test20.jsonl; summaries/dev20.json, test20.json.
- docs/AGENT_TEAM.md (this file).
