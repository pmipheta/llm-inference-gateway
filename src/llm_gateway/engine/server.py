"""OpenAI-compatible FastAPI server for the local ROCm Transformers engine."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from ..schemas import ChatCompletionRequest
from .runtime import ModelRuntime

logger = logging.getLogger("llm_gateway.engine")


def _sse(payload: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


def create_engine_app(engine_config: Any) -> FastAPI:
    active: dict[str, Any] = {"runtimes": {}, "ready": False}
    config = engine_config

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        runtimes: dict[str, ModelRuntime] = {}
        for alias, model_path in config.models.items():
            runtime = await asyncio.to_thread(
                ModelRuntime,
                alias,
                model_path,
                device=config.device,
                dtype=config.dtype,
                max_new_tokens_limit=config.max_new_tokens_limit,
            )
            runtimes[alias] = runtime
        active["runtimes"] = runtimes
        active["ready"] = True
        active["load_seconds"] = time.perf_counter() - started
        logger.info("Engine ready with models %s in %.1fs", sorted(runtimes), active["load_seconds"])
        try:
            yield
        finally:
            active["ready"] = False
            runtimes.clear()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    app = FastAPI(title="AMD ROCm Transformers Engine", version="0.1.0", lifespan=lifespan)
    app.state.engine = active

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        message = f"Invalid request: {first.get('msg', 'validation failed')}"
        return JSONResponse(status_code=422, content={"error": {"message": message, "type": "invalid_request_error", "code": "validation_error"}})

    @app.get("/health")
    async def health() -> dict[str, Any]:
        runtimes: dict[str, ModelRuntime] = active["runtimes"]
        result: dict[str, Any] = {
            "status": "ok" if active.get("ready") else "starting",
            "service": "llm-gateway-rocm-engine",
            "ready": bool(active.get("ready")),
            "load_seconds": round(active.get("load_seconds", 0.0), 3),
            "models": {alias: runtime.info() for alias, runtime in runtimes.items()},
        }
        try:
            import torch

            result["torch_version"] = torch.__version__
            result["hip_version"] = getattr(torch.version, "hip", None)
            result["gpu_count"] = torch.cuda.device_count()
            if torch.cuda.is_available():
                result["gpu_name"] = torch.cuda.get_device_name(0)
                free, total = torch.cuda.mem_get_info(0)
                result["gpu_memory_free_gib"] = round(free / 2**30, 3)
                result["gpu_memory_total_gib"] = round(total / 2**30, 3)
        except Exception as exc:
            result["torch_error"] = type(exc).__name__
        return result

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": alias, "object": "model", "owned_by": "local-rocm-engine"} for alias in active["runtimes"]],
        }

    def _runtime_for(model_name: str) -> ModelRuntime:
        runtimes: dict[str, ModelRuntime] = active["runtimes"]
        if model_name not in runtimes:
            raise HTTPException(status_code=404, detail=f"Unknown model {model_name!r}; available: {sorted(runtimes)}")
        return runtimes[model_name]

    def _max_tokens(request: ChatCompletionRequest) -> int:
        requested = request.max_tokens if request.max_tokens is not None else config.default_max_new_tokens
        if requested > config.max_new_tokens_limit:
            raise HTTPException(
                status_code=400,
                detail=f"max_tokens={requested} exceeds engine limit {config.max_new_tokens_limit}",
            )
        return requested

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest):
        runtime = _runtime_for(payload.model)
        max_new_tokens = _max_tokens(payload)
        messages = [message.model_dump() for message in payload.messages]
        stop = payload.stop_list()
        if not payload.stream:
            try:
                result = await asyncio.to_thread(
                    runtime.generate,
                    messages=messages,
                    max_new_tokens=max_new_tokens,
                    temperature=payload.temperature,
                    top_p=payload.top_p,
                    seed=payload.seed,
                    stop=stop,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("Generation failed")
                raise HTTPException(status_code=500, detail=f"Generation failed: {type(exc).__name__}") from exc
            return {
                "id": "chatcmpl-" + uuid.uuid4().hex[:24],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": payload.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result["content"]},
                        "finish_reason": result["finish_reason"],
                    }
                ],
                "usage": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                },
            }

        async def event_stream() -> AsyncIterator[bytes]:
            completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            try:
                async for item in runtime.stream_generate(
                    messages=messages,
                    max_new_tokens=max_new_tokens,
                    temperature=payload.temperature,
                    top_p=payload.top_p,
                    seed=payload.seed,
                    stop=stop,
                ):
                    if "content" in item:
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": payload.model,
                            "choices": [{"index": 0, "delta": {"content": item["content"]}, "finish_reason": None}],
                        }
                        yield _sse(chunk)
                    elif "result" in item:
                        result = item["result"]
                        final = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": payload.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": result["finish_reason"]}],
                            "usage": {
                                "prompt_tokens": result["prompt_tokens"],
                                "completion_tokens": result["completion_tokens"],
                                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                            },
                        }
                        yield _sse(final)
            except ValueError as exc:
                yield _sse({"error": {"message": str(exc), "type": "invalid_request_error", "code": "generation_failed"}})
            except Exception as exc:
                logger.exception("Streaming generation failed")
                yield _sse({"error": {"message": f"Generation failed: {type(exc).__name__}", "type": "server_error", "code": "generation_failed"}})
            yield b"data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
