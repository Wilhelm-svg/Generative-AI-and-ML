"""One error envelope, matching the other four services.

WHY THIS EXISTS

FastAPI's default error body is `{"detail": ...}`. The Node services all answer
`{"error", "code", "requestId"}`, and the cross-service contract suite in
`pythonProject/tests` asserts that envelope against every service it covers. A
service with a different error shape cannot join that suite, so a client that
handles the other four has to special-case this one.

The second reason is disclosure. Handlers here used to raise
`HTTPException(500, detail=f"Audio extraction failed: {exc}")`, which forwards the
underlying exception text to the caller — psycopg2 messages name the host, port and
database; yt-dlp messages name filesystem paths. The rule the Node services follow,
and this now follows: a dependency failure names the *condition* to the client and
the *cause* to stderr beside the correlation id. Validation errors are the
exception — they echo the rejected value, because the caller already knows what
they sent, so repeating it discloses nothing.
"""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """An error with a machine-readable code and a client-safe message.

    `cause` is never serialised. It exists so the handler can log it.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        cause: BaseException | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.cause = cause
        self.headers = headers or {}


def error_body(request: Request, code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build the shared envelope, echoing the correlation id the middleware set."""
    return {
        "error": message,
        "code": code,
        "requestId": getattr(request.state, "request_id", "unknown"),
        **extra,
    }


def json_error(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    *,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=error_body(request, code, message, **extra),
        headers=headers or {},
    )


# Codes used across the service, named here so a typo is a NameError rather than a
# silently different string in a response body.
UNAUTHORIZED = "unauthorized"
FORBIDDEN = "forbidden"
NOT_FOUND = "not_found"
METHOD_NOT_ALLOWED = "method_not_allowed"
INVALID_FIELD = "invalid_field"
INVALID_JSON = "invalid_json"
UNSAFE_INPUT = "unsafe_input"
PAYLOAD_TOO_LARGE = "payload_too_large"
RATE_LIMITED = "rate_limited"
UPSTREAM_UNAVAILABLE = "upstream_unavailable"
# The model answered, but cut off at the token limit or with nothing. Not a
# refusal, and not worth retrying unchanged.
UPSTREAM_INCOMPLETE = "upstream_incomplete"
DATABASE_UNAVAILABLE = "database_unavailable"
TRANSCRIPTION_FAILED = "transcription_failed"
AUDIO_EXTRACTION_FAILED = "audio_extraction_failed"
INTERNAL = "internal_error"
