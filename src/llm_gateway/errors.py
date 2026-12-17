"""Error types shared by the gateway and its backends."""

from __future__ import annotations


class GatewayError(Exception):
    """An error that can be safely rendered as an OpenAI-style error response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_type: str = "server_error",
        code: str = "internal_error",
        retryable: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.retryable = retryable
        self.headers = headers or {}

    def to_body(self) -> dict:
        return {"error": {"message": self.message, "type": self.error_type, "code": self.code}}


class BackendError(Exception):
    """A failure while calling an inference backend."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = True,
        status_code: int = 502,
        code: str = "backend_error",
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
        self.code = code
        self.upstream_status = upstream_status


class BackendTimeout(BackendError):
    def __init__(self, message: str = "Backend request timed out", *, upstream_status: int | None = None) -> None:
        super().__init__(message, retryable=True, status_code=504, code="backend_timeout", upstream_status=upstream_status)


class BackendUnavailable(BackendError):
    def __init__(self, message: str = "Backend is unavailable", *, upstream_status: int | None = None) -> None:
        super().__init__(message, retryable=True, status_code=503, code="backend_unavailable", upstream_status=upstream_status)


class BackendProtocolError(BackendError):
    def __init__(self, message: str = "Backend returned an invalid response") -> None:
        super().__init__(message, retryable=False, status_code=502, code="backend_protocol_error")


class BadRequest(GatewayError):
    def __init__(self, message: str, code: str = "invalid_request") -> None:
        super().__init__(message, status_code=400, error_type="invalid_request_error", code=code)


class AuthenticationError(GatewayError):
    def __init__(self, message: str = "Invalid or missing API key") -> None:
        super().__init__(message, status_code=401, error_type="authentication_error", code="invalid_api_key")


class RateLimitError(GatewayError):
    def __init__(self, message: str, retry_after_s: float) -> None:
        retry_after = str(max(1, int(retry_after_s + 0.999)))
        super().__init__(
            message,
            status_code=429,
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            retryable=True,
            headers={"Retry-After": retry_after},
        )
        self.retry_after_s = retry_after_s


class ModelNotFound(GatewayError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"Unknown model or routing policy: {model!r}",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
        )
