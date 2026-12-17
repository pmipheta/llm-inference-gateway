# Architecture

## 1. Design goals

1. **Keep the gateway engine-agnostic.** All model serving is behind an async Backend interface; production engines and test doubles are interchangeable.
2. **Make every policy decision measurable.** Routing, cache, fallback and cost metadata travel with each response so the evaluation harness can attribute quality, latency and cost.
3. **Fail in bounded, predictable ways.** Rate limits return 429 quickly, backend capacity waits are bounded, retries are limited, and fallback never hides corruption after a stream has begun.
4. **Be honest about hardware trade-offs.** The AMD path uses native Windows ROCm PyTorch where vLLM is not a drop-in option. That engine is simple and serialized, and the report states that limitation.

## 2. Component map

```text
Client / evaluation harness / load generator
                    |
                    v
             FastAPI app.py
   auth -> validate Pydantic ChatCompletionRequest
             -> trace id -> GatewayService
                    |
   +----------------+-----------------+-------------------+
   |                |                 |                   |
RateLimiter     Router            ResponseCache      MetricsRegistry
per-client      constant/rules/   tenant-scoped      Prometheus + JSON
token bucket    learned           TTL + LRU          hist/counters
   |                |                 |
   +----------------+-----------------+-------------------+
                    |
             tier target selection (primary/fallback)
                    |
          per-backend asyncio.Semaphore
                    |
        Backend.complete / Backend.stream
           |                         |
OpenAIHTTPBackend               MockBackend (simulated, tests/demo)
   |  httpx AsyncClient
   v
Bundled engine or external engine
   |  FastAPI /v1/chat/completions
   v
ModelRuntime: Qwen2.5-0.5B or 3B on ROCm GPU (bf16) or CPU fallback
```

## 3. Request lifecycle

1. **Transport validation.** Pydantic validates messages, temperature, max_tokens syntax, n=1. Unknown fields are ignored for OpenAI-client compatibility. Roles limited to system/user/assistant text.
2. **Authentication.** If server.api_keys is non-empty, a Bearer token or X-API-Key must match using constant-time comparison. Otherwise local requests are bucketed by peer IP. Plain static keys are intentionally a minimal baseline.
3. **Rate limit.** A token bucket per client id allows bursts up to rate_limit.burst and refills at requests_per_minute / 60. Rejection returns HTTP 429, Retry-After, and an OpenAI-style error body.
4. **Routing.** auto uses routing.default_policy. A model can also force small/strong or name a route policy. Rules match the last user message; the learned router extracts features from that message and predicts small-pass probability.
5. **Output budget.** max_tokens defaults to gateway.default_max_tokens and is rejected above gateway.max_tokens_limit before any backend is called.
6. **Cache lookup.** Only deterministic temperatures listed in cache.cache_temperatures (default 0.0) are eligible. The SHA-256 key covers cache version, hashed tenant scope, actual primary model alias, normalized messages, temperature, top_p, resolved max_tokens, stop and seed. Cache entries are tenant-isolated and never shared with a fallback result.
7. **Backend call.** Each target is retried up to max_retries only for retryable failures. Primary exhaustion moves to the optional fallback target. A per-backend semaphore limits in-flight work; waiting longer than queue_timeout_s returns 503 queue_timeout. Semaphores belong to backend instances, so two tiers sharing one engine share its capacity.
8. **Response.** Standard OpenAI fields plus a gateway metadata object. Headers expose request id, policy, tier, actual model, cache status and fallback flag.
9. **Telemetry.** Inflight gauge, request counts and durations, TTFT for successful streams, token counters, fallback successes, cache lookups, rate-limited count, error codes and estimated cost are recorded. Request logs contain routing/latency/token metadata, not prompt contents.

## 4. Failure semantics

| Failure | Handling |
|---|---|
| Upstream 5xx, 429, 408, timeout, connection error | Retryable; retry up to budget, then fallback if configured |
| Upstream 400/422 | Non-retryable; may still try a fallback target, then surface invalid_request if all fail |
| Upstream 404/other non-retryable | No retry; fallback may still be attempted |
| Queue wait exceeds queue_timeout_s | HTTP 503 queue_timeout immediately, no retry |
| All targets fail | HTTP 502/503/504 all_backends_failed (or 400 upstream_rejected) |
| Stream error before first event | Safe to retry or fall back because nothing was returned to the client yet |
| Stream error after bytes emitted | Emit an SSE error object then [DONE]; record failure; never switch models mid-answer; release semaphore; do not cache |
| Client cancels a stream | Generator finally closes upstream and releases slot; CPU/GPU generation already running in the runtime thread may finish in the background because the model lock/state must remain consistent. Early GPU cancellation is a documented future improvement. |
| Cache hit | No backend call, cost 0, basis cache_hit, usage returned for client compatibility but token/cost counters are not inflated |

A fallback result is deliberately not cached under the primary model key, so a recovered primary is used on the next request.

## 5. Streaming wire format

Gateway emits SSE lines of the form data: {json}\n\n. Content chunks follow OpenAI chat.completion.chunk shape with delta.content. After upstream completion the gateway emits one final chunk with empty delta, finish_reason, usage and gateway metadata, followed by data: [DONE]. This final chunk is always emitted even if the caller did not request stream_options.include_usage. A cached stream replays the cached content as one content chunk plus the same final shape. HTTP backend SSE parsing tolerates provider comments, blank lines, role-only deltas, usage-only chunks and error objects.

TTFT is measured from gateway entry to first non-empty content chunk. A cache replay is not counted as a new first-token sample, and cached hits record zero backend compute cost. TTFT histogram is populated only for streaming misses.

## 6. Learned router

Feature extraction is deterministic stdlib Python on the last user message: log character length, words per 100, sentences per 10, numeric tokens per 10, question marks, backtick presence, and cue counts for JSON/format, code, math, logic, negation, multi-step and explanation language. Features are standardized using dev means/scales; logistic weights and bias produce P(small passes). The artifact JSON also stores threshold and metadata. Decision: small if probability ≥ threshold, else strong. No sklearn dependency is needed at gateway runtime.

Training is a separate offline module that reads only dev baseline JSONL plus the dev dataset. C and threshold are chosen using stratified 5-fold out-of-fold predictions; test data is never loaded. See docs/EVALUATION.md for the selected model and assumptions.

## 7. Native local engine

The engine is optional and deliberately small:

- FastAPI serving /health, /v1/models, /v1/chat/completions, OpenAI-compatible nonstream responses and SSE.
- Loads every configured model sequentially during lifespan startup; logs load time and reports per-model device/dtype/VRAM.
- Applies the tokenizer chat template with add_generation_prompt=True, then model.generate.
- temperature 0 → greedy do_sample=False; temperature >0 → sampling with top_p; optional seed and stop strings are supported.
- bfloat16 on ROCm where PyTorch exposes the GPU through the cuda-compatible API; device: cpu is the fallback path.
- One threading.Lock per model serializes generation. A non-streaming call runs in asyncio.to_thread; streaming starts a generation thread and reads decoded text pieces through Hugging Face TextIteratorStreamer, bridged with asyncio.to_thread(next, ...).
- Usage counts are real tokenizer token ids (prompt tokens, generated tokens including EOS when the model emits it); finish_reason is length when the max_new_tokens budget is reached without EOS, else stop.
- Transformers emits on its own token boundaries; early pieces may be partial words. The gateway concatenates them unchanged, and the engine flushes the remainder at end of stream.

This engine is a way to get a real, understandable model onto an AMD Windows machine without pretending it is a high-throughput production engine. It lacks continuous batching, paged attention, speculative decoding, tensor parallelism and graph capture. For high-throughput production on ROCm Linux, point the gateway's HTTP adapter at vLLM. For llama.cpp or Ollama, the adapter works without code changes.

## 8. State and deployment

- Cache and rate limits are in-process. Multiple gateway workers would have independent state; use Redis or equivalent before horizontal scaling.
- /metrics is Prometheus text exposition, suitable for scraping. /admin/stats is a JSON debugging view and should be protected in a public deployment.
- Logs are structured JSON on the llm_gateway logger. Raw prompts are not logged by gateway request metadata; engine stack traces may log exceptions.
- Dockerfile and Compose demonstrate the gateway only in simulated-backend demo mode. No ROCm runtime is included. Real local GPU inference requires the Windows prerequisites or a separate Linux ROCm engine container.
- API keys are static shared secrets; there is no user database, TLS termination, quota billing or persistence. Treat this as a strong portfolio/back-end service baseline, not a finished public SaaS.

## 9. Extension points

- Add an engine: implement Backend.complete/stream and register in backends/factory.py; or just point openai_http at it.
- Add routing policy: implement Router and extend PolicySettings union; rule policies need no code.
- Add grader: implement deterministic function in evaluation/graders.py and register in dataset validation.
- Add hosted pricing: pricing.models.<alias> input_per_million / output_per_million; cost_basis reports tokens.
- Add fallback: tiers.small.fallback to another backend/model; metrics x-gateway-fallback and gateway.fallback_used report actual use.
- Add a tool-call or JSON-mode path: extend the request schema and both backend adapters; intentionally out of scope for the verifiable text suite.
