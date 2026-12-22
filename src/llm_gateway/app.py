"""FastAPI transport layer for the LLM inference gateway."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .agents.client import GatewayModelClient, ModelClientError
from .config import GatewayConfig, load_gateway_config
from .documents import DocumentError, DocumentRagService, DocumentStore
from .errors import AuthenticationError, GatewayError
from .schemas import ChatCompletionRequest
from .service import GatewayService

logger = logging.getLogger("llm_gateway")
_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "demo.mock.yaml"


class RagQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    collection: str = Field(default="default", min_length=1, max_length=48, pattern=r"^[A-Za-z0-9_-]+$")
    top_k: int = Field(default=5, ge=1, le=10)
    max_tokens: int = Field(default=384, ge=32, le=1024)


def resolve_client_id(request: Request, service: GatewayService) -> str:
    """Authenticate when API keys are configured, then return a stable bucket identifier."""
    configured_keys = service.config.server.api_keys
    authorization = request.headers.get("authorization", "")
    token = ""
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        token = request.headers.get("x-api-key", "").strip()
    if configured_keys:
        valid = any(hmac.compare_digest(token, expected) for expected in configured_keys)
        if not valid:
            raise AuthenticationError()
        return "key:" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]
    host = request.client.host if request.client and request.client.host else "unknown"
    return f"ip:{host}"


def create_app(
    config: GatewayConfig | None = None,
    *,
    service: GatewayService | None = None,
    document_service: DocumentRagService | None = None,
) -> FastAPI:
    if service is None:
        if config is None:
            config = load_gateway_config(os.environ.get("GATEWAY_CONFIG", str(_DEFAULT_CONFIG)))
        service = GatewayService(config)
    active_service = service

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        await active_service.start()
        try:
            yield
        finally:
            await active_service.aclose()

    app = FastAPI(
        title="LLM Inference Gateway",
        version=__version__,
        description="Cost-aware routing, caching, rate limiting, fallback, and evaluation-ready telemetry for LLM serving.",
        lifespan=lifespan,
    )
    app.state.service = active_service
    document_service_ref = document_service

    def get_documents() -> DocumentRagService:
        nonlocal document_service_ref
        if document_service_ref is None:
            host = active_service.config.server.host
            if host in {"0.0.0.0", "::"}:
                host = "127.0.0.1"
            base_url = f"http://{host}:{active_service.config.server.port}"
            keys = active_service.config.server.api_keys
            client = GatewayModelClient(base_url=base_url, api_key=keys[0] if keys else None)
            document_service_ref = DocumentRagService(DocumentStore(), client=client)
        return document_service_ref

    app.state.document_service = document_service

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        supplied = request.headers.get("x-request-id", "")
        trace_id = supplied if _TRACE_ID_RE.fullmatch(supplied) else "gw-" + os.urandom(8).hex()
        request.state.trace_id = trace_id
        response = await call_next(request)
        response.headers["x-request-id"] = trace_id
        return response

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_body(), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        location = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        message = f"Invalid request: {location + ': ' if location else ''}{first.get('msg', 'validation failed')}"
        return JSONResponse(
            status_code=422,
            content={"error": {"message": message, "type": "invalid_request_error", "code": "validation_error"}},
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled gateway error")
        return JSONResponse(
            status_code=500,
            content={"error": {"message": "Internal gateway error", "type": "server_error", "code": "internal_error"}},
        )

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "name": "llm-inference-gateway",
            "version": __version__,
            "docs": "/docs",
            "demo": "/demo",
            "health": "/health",
            "chat_completions": "/v1/chat/completions",
            "documents": "/v1/documents",
            "rag_query": "/v1/rag/query",
        }

    @app.get("/demo", include_in_schema=False)
    async def demo_page() -> FileResponse:
        return FileResponse(Path(__file__).resolve().parent / "static" / "demo.html", media_type="text/html")

    @app.get("/health")
    async def health() -> dict:
        return active_service.health()

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict:
        resolve_client_id(request, active_service)
        return {"object": "list", "data": active_service.public_models()}

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest, request: Request):
        client_id = resolve_client_id(request, active_service)
        bypass_cache = request.headers.get("x-gateway-no-cache", "").lower() in {"1", "true", "yes"}
        trace_id = getattr(request.state, "trace_id", None)
        reply = await active_service.chat_completion(
            payload, client_id=client_id, trace_id=trace_id, bypass_cache=bypass_cache
        )
        if reply.stream is None:
            return JSONResponse(content=reply.body, status_code=reply.status_code, headers=reply.headers)
        headers = {
            **reply.headers,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return StreamingResponse(reply.stream, media_type="text/event-stream", headers=headers)


    @app.post("/v1/documents")
    async def upload_document(
        file: UploadFile = File(...), collection: str = Form("default"), title: str | None = Form(None)  # noqa: B008
    ):
        content = await file.read(10 * 1024 * 1024 + 1)
        try:
            document = get_documents().store.add_document(collection, file.filename or "document.txt", content, title)
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"document": document, "collection": collection}

    @app.get("/v1/documents")
    async def list_documents(collection: str | None = None) -> dict:
        try:
            documents = get_documents().store.list_documents(collection)
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"collection": collection or "all", "documents": documents}

    @app.delete("/v1/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict:
        try:
            document = get_documents().store.delete_document(doc_id)
        except DocumentError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": document}

    @app.post("/v1/rag/query")
    async def rag_query(payload: RagQueryRequest) -> dict:
        try:
            answer = await asyncio.to_thread(
                get_documents().answer, payload.collection, payload.question, top_k=payload.top_k, max_tokens=payload.max_tokens
            )
        except DocumentError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelClientError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        result = answer.as_dict()
        result["collection"] = payload.collection
        return result

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        return PlainTextResponse(active_service.metrics.prometheus_text(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.get("/admin/stats")
    async def admin_stats() -> JSONResponse:
        return JSONResponse(content=active_service.admin_stats())

    return app


def configure_logging(level: str = "info") -> None:
    logging.basicConfig(
        level=getattr(logging, str(level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def main(argv: list[str] | None = None) -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the LLM inference gateway.")
    parser.add_argument("--config", default=os.environ.get("GATEWAY_CONFIG", str(_DEFAULT_CONFIG)))
    args = parser.parse_args(argv)
    path = args.config
    config = load_gateway_config(path)
    configure_logging(config.server.log_level)
    logger.info(json.dumps({"event": "starting_gateway", "config": str(Path(path).resolve()), "simulated": any(b.type == "mock" for b in config.backends.values())}))
    app = create_app(config)
    uvicorn.run(app, host=config.server.host, port=config.server.port, log_level=config.server.log_level, access_log=False)
