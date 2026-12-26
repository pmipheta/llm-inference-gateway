# Testing Coverage

Current suite: **1,265 tests**, no GPU or network required. The 1,265 cases run in about 6 seconds because the largest matrices are deterministic parameterized tests.

| Module | Tests | Focus |
| --- | ---: | --- |
| test_agents.py | 9 | contracts, safe tools, orchestrator, SQLite, feedback |
| test_api.py | 6 | HTTP API surface |
| test_backends.py | 13 | backend adapters and protocol errors |
| test_cache.py | 4 | exact cache semantics |
| test_demo_ui.py | 1 | /demo page and root link |
| test_document_rag.py | 7 | uploaded-document RAG and PDF handling |
| test_evaluation.py | 14 | graders, dataset, evaluation harness, HumanEval execution, uppercase labels |
| test_grounded_auto.py | 12 | Grounded Auto math/code/RAG routes, invalid citations, fallbacks, chunking |
| test_hybrid_rag.py | 5 | hybrid retrieval and its promotion gate |
| test_loadtest_report.py | 5 | load tester and reports |
| test_metrics.py | 3 | metrics |
| test_pricing.py | 4 | cost estimates |
| test_rag_verified.py | 8 | BM25 retrieval, RAG, citation audit, task classifier, verified math/code |
| test_rate_limit.py | 4 | token bucket |
| test_routing.py | 8 | routing policies and learned router |
| test_service.py | 15 | gateway orchestration, streaming, fallback |
| test_matrix.py | 1140 | 700 dataset item contracts, 200 calculator oracle cases, 100 safe-Python programs, 100 numeric-format cases, 40 label-grading cases |
| test_strong_only.py | 3 | strong-only config, router, API surface |
| test_three_tier.py | 4 | three-tier config, routing, learned_v2 artifact |

Run locally:

    .\.venv\Scripts\python.exe -m pytest -q

CI runs the same suite in .github/workflows/ci.yml.
