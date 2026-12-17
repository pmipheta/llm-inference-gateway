# Portfolio Deployment

## What is deployed publicly

GitHub Pages hosts the static portfolio page in site/index.html:

https://pmipheta.github.io/llm-inference-gateway/

It contains architecture, real benchmark results, quick-start instructions and links. It does not contain the model, an API key, or a live backend. No home PC needs to stay on for this page.

Workflow: .github/workflows/pages.yml (checkout → configure-pages → upload site artifact → deploy-pages). Pages build type is workflow, HTTPS enforced.

## Interactive demo

The real browser chat UI is served by the local gateway at:

http://127.0.0.1:8000/demo

It streams answers via /v1/chat/completions, lists available models, shows model/tier/cache/latency metadata and includes suggested prompts. It is a local-only UI: server binds 127.0.0.1, no data leaves the machine. To use it, start the strong-only stack with scripts/start_strong_only_product.ps1. Stop with scripts/stop_strong_only_product.ps1.

## Public live backend (not enabled)

Do not expose the local gateway without authentication and HTTPS. For a real public live demo, use a cloud deployment or a secure tunnel plus auth. The portfolio page is intentionally static for now.
