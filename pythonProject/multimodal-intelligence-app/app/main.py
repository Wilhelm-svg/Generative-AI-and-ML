"""Multimodal intelligence service: video in, transcript + summary + grounded Q&A out.

WHAT CHANGED, AND WHY

This module previously had no authentication of any kind. `/process` would
download, transcribe and summarise an arbitrary URL for any caller who could reach
the port — unbounded compute and unbounded model spend, unauthenticated — and it
handed that URL straight to yt-dlp, which will fetch `file://` paths and internal
addresses. `/telemetry` served the request ledger to anyone.

It also reported figures nobody had measured. `/telemetry` hardcoded
`modelId: "llama-3.3-70b-versatile"` (a model Groq has decommissioned) together
with `tokensIn: 0, tokensOut: 0, costUsd: 0.0`, while the `request_logs` table has
had columns for all four all along. And its only INSERT was written against
columns that do not exist, with the failure swallowed by a bare `except`, so
`/process` returned 200 and a session id that had been persisted nowhere.

The structure now matches the other four services: one `authorize` call per
protected route, one `{error, code, requestId}` envelope, `X-Request-Id` on every
response, `/health` for liveness and `/status` for readiness.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import db
from app.admission import AdmissionDenied, process_admission
from app.audio import AudioTooLargeError, extract_audio
from app.auth import Principal, authorize, generate_token, token_endpoint_enabled
from app.config import MAX_BODY_BYTES, PROCESS_RETRY_AFTER_S, model_id
from app.embeddings import describe as describe_embedder
from app.errors import (
    AUDIO_EXTRACTION_FAILED,
    DATABASE_UNAVAILABLE,
    INTERNAL,
    INVALID_FIELD,
    INVALID_JSON,
    METHOD_NOT_ALLOWED,
    NOT_FOUND,
    PAYLOAD_TOO_LARGE,
    RATE_LIMITED,
    TRANSCRIPTION_FAILED,
    UPSTREAM_INCOMPLETE,
    UPSTREAM_UNAVAILABLE,
    ApiError,
    json_error,
)
from app.llm import ModelConfigurationError, ModelIncompleteError, ModelUnavailableError
from app.models import QAResponse
from app.qa import answer
from app.security import (
    detect_prompt_injection,
    screen_input,
    validate_question,
    validate_video_url,
)
from app.summarizer import summarize
from app.transcriber import transcribe

logger = logging.getLogger("multimodal-intelligence-app")

SERVICE = "multimodal-intelligence-app"

# Sessions are held in PostgreSQL. There is deliberately no in-process cache:
# the previous version kept one in a module-level dict while the Dockerfile ran
# `uvicorn --workers 2`, so a session created by one worker was invisible to the
# other and `/qa` returned 404 for roughly half of all valid requests.


def _required_env() -> list[str]:
    """Environment variables the service cannot run without.

    GROQ_API_KEY is genuinely required — summarisation and Q&A are the service.
    DATABASE_URL is required because sessions must outlive a single process for
    `/qa` to work behind more than one worker.

    The value is stripped before being judged. `os.environ.get(name)` alone
    treats a whitespace-only value as present, and
    `GROQ_API_KEY: "${GROQ_API_KEY} "` in a compose file — or any variable that
    expanded to nothing but kept its surrounding space — would then pass startup
    and fail on the first model call instead, several layers from the cause.
    """
    return [
        name
        for name in ("GROQ_API_KEY", "DATABASE_URL")
        if not (os.environ.get(name) or "").strip()
    ]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Validate configuration at startup, and release the pool at shutdown.

    This replaces a module-level `sys.exit(1)`. Exiting during import meant the
    module could not be imported at all without a full environment — so the test
    suite could not even be collected in CI, where no environment was set. A
    startup check fails just as loudly for a real deployment while leaving the
    module importable.
    """
    missing = _required_env()
    if missing:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing)}. "
            f"Set them and restart."
        )
    try:
        yield
    finally:
        db.close_pool()


app = FastAPI(title="Multimodal Intelligence App", lifespan=lifespan)


# ── CORS ──────────────────────────────────────────────────────────────────────
#
# `allow_origins=["*"]` together with `allow_credentials=True` was the previous
# setting. Browsers reject that combination outright, so it never did what it
# looked like it did — but it declared an intent to accept credentialed requests
# from any origin, which is the shape of a CSRF hole.
#
# Absent CORS_ORIGIN no cross-origin header is sent at all, matching the Node
# services: a service that nobody has configured for browser access should not
# invite it.
_cors_origin = os.environ.get("CORS_ORIGIN")
if _cors_origin:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in _cors_origin.split(",") if origin.strip()],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type", "X-Request-Id"],
    )


# ── Correlation and body limit ────────────────────────────────────────────────


@app.middleware("http")
async def correlate_and_limit(request: Request, call_next: Callable[..., Any]) -> Response:
    """Attach a correlation id, adopt an inbound one, and cap the body size.

    An inbound `X-Request-Id` is adopted so a trace can span services, which is
    what makes the id useful across this platform rather than only within one hop.

    The body limit is enforced from `Content-Length` before the handler reads
    anything. Checking after buffering — which is the mistake the automation
    system shipped — means the memory has already been spent by the time the
    request is rejected.
    """
    request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    request.state.request_id = request_id

    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > MAX_BODY_BYTES:
                return json_error(
                    request,
                    413,
                    PAYLOAD_TOO_LARGE,
                    f"Request body must be at most {MAX_BODY_BYTES} bytes",
                )
        except ValueError:
            return json_error(request, 400, INVALID_FIELD, "Invalid Content-Length header")

    response: Response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    return response


# ── Error handlers: one envelope for every failure ────────────────────────────


@app.exception_handler(ApiError)
async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    if exc.cause is not None:
        # The cause goes to the log beside the correlation id, never to the client.
        logger.warning(
            "%s %s -> %s (%s): %s",
            request.method,
            request.url.path,
            exc.code,
            request.state.request_id,
            exc.cause,
        )
    return json_error(request, exc.status_code, exc.code, exc.message, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Translate FastAPI's validation errors into the shared envelope.

    Validation errors echo which field was rejected, because the caller already
    knows what they sent — repeating it discloses nothing and saves a round trip.
    """
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    detail = first.get("msg", "Request body failed validation")
    code = INVALID_JSON if first.get("type") == "json_invalid" else INVALID_FIELD
    message = f"Field '{location}': {detail}" if location else detail
    return json_error(request, 400, code, message)


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """404 and 405 in the shared envelope.

    A known path with the wrong verb is a different mistake from an unknown path,
    and all five services are expected to say so the same way: 405 with an `Allow`
    header rather than a bare 404.
    """
    if exc.status_code == 405:
        return json_error(
            request,
            405,
            METHOD_NOT_ALLOWED,
            f"{request.method} is not allowed on {request.url.path}",
            headers=dict(getattr(exc, "headers", None) or {}),
        )
    if exc.status_code == 404:
        return json_error(
            request,
            404,
            NOT_FOUND,
            "No such route",
            endpoints=["/health", "/status", "/token", "/process", "/qa", "/telemetry"],
        )
    return json_error(request, exc.status_code, INTERNAL, str(exc.detail))


@app.exception_handler(Exception)
async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Last resort.

    The client is told the condition; the cause goes to stderr with the
    correlation id. Driver messages name the host, port and database, and yt-dlp
    messages name filesystem paths — none of that belongs in a response body.
    """
    logger.exception(
        "unhandled error on %s %s (%s)", request.method, request.url.path, request.state.request_id
    )
    return json_error(request, 500, INTERNAL, "Unexpected server error")


# ── Schemas ───────────────────────────────────────────────────────────────────


class TokenRequest(BaseModel):
    userId: str = Field(min_length=1, max_length=200)
    role: str = "user"


class ProcessRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2_000)


class QARequestBody(BaseModel):
    session_id: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1)
    use_embeddings: bool = False


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness. Touches no dependencies, on purpose.

    A database outage must not fail this check: restarting the container would not
    fix the database, it would just remove a process that is itself working.
    Readiness lives on `/status`.
    """
    return {
        "status": "healthy",
        "service": SERVICE,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@app.get("/status")
def status(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Readiness, plus operational detail for admins only.

    Every value here is measured at request time. The previous service had no
    `/status` at all, and its `/telemetry` substituted literals for the ones it
    could not be bothered to read.
    """
    database_reachable = db.database_url() is not None and db.is_reachable()
    embedder = describe_embedder()

    body: dict[str, Any] = {
        "status": "ok" if database_reachable else "degraded",
        "service": SERVICE,
        "model": model_id(),
        "database": "connected" if database_reachable else "unavailable",
        "embedder": {
            "provider": embedder.provider,
            "dimensions": embedder.dimensions,
            # False when the hash fallback is live, so "semantic search" is a
            # claim a caller can verify instead of assume.
            "semantic": embedder.semantic,
        },
        "pipelines": ["process", "qa"],
    }

    # Spend is admin-only, matching the other four services.
    try:
        authorize(authorization, "telemetry")
    except ApiError:
        return body

    if not database_reachable:
        # The key is present for an admin even when the figures are not, because
        # the cross-service contract suite asserts an authenticated caller gets
        # `observability` from every service — and because omitting it entirely
        # is indistinguishable from "nothing has happened yet". `available:
        # false` says which of the two it is; zeros would have claimed the wrong
        # one, the same way the old /telemetry claimed zero cost.
        body["observability"] = {
            "available": False,
            "reason": "the request ledger is unreachable",
        }
        return body

    body["sessions"] = db.count_sessions_by_status()
    recent = db.recent_requests(limit=200)
    priced = [r["costUsd"] for r in recent if r["costUsd"] is not None]
    body["observability"] = {
        "available": True,
        "requests": len(recent),
        "total_cost_usd": round(sum(priced), 6),
        # Distinguishable from "cost nothing": a request against a model with no
        # entry in the price table has an unknown cost, not a zero one.
        "unpriced_requests": len(recent) - len(priced),
    }
    body["security_events"] = len(db.recent_security_events(limit=200))
    return body


@app.post("/token")
async def token(req: TokenRequest, request: Request) -> dict[str, Any]:
    """Demo token issuer.

    Mints a token for any identity asked for, including `admin`, so it is disabled
    under `APP_ENV=production` unless `ENABLE_DEMO_TOKEN_ENDPOINT=true`. The local
    compose stack sets that, because the walkthrough, the smoke script and the
    evaluation harness all need to mint tokens.
    """
    if not token_endpoint_enabled():
        return json_error(request, 404, NOT_FOUND, "No such route")  # type: ignore[return-value]
    issued, expires_in = generate_token(req.userId, req.role)  # type: ignore[arg-type]
    return {"token": issued, "tokenType": "Bearer", "expiresIn": expires_in, "role": req.role}


@app.post("/process", status_code=201)
def process_video(
    req: ProcessRequest, request: Request, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    """Transcribe and summarise a video, and persist the session.

    A plain `def`, not `async def`: every step here blocks (yt-dlp, Whisper, the
    LLM call, psycopg2), and Starlette runs a sync handler in its threadpool. As
    `async def` one request froze the event loop, `/health` included.

    `execute`, not `read`: this downloads a video, runs Whisper over it and spends
    model tokens. `readonly` cannot reach it.
    """
    principal = authorize(authorization, "execute")
    started = time.monotonic()

    # Allowlisted host and scheme. This is the SSRF control — see app/security.py.
    url = validate_video_url(req.url)
    _screen_or_refuse(url, field="url", user_id=principal.user_id)

    # Admission is decided here, after the cheap refusals and before any work, and
    # never waits: a full service answers 429 at once rather than parking another
    # thread. See app/admission.py for why the limit is well below the pool size.
    try:
        with process_admission.slot(principal.user_id):
            return _process_admitted(url, request, principal, started)
    except AdmissionDenied as exc:
        raise ApiError(
            429,
            RATE_LIMITED,
            (
                "You have too many videos processing; wait for one to finish."
                if exc.scope == "user"
                else "The service is processing as many videos as it can; try again shortly."
            ),
            headers={"Retry-After": str(PROCESS_RETRY_AFTER_S)},
            cause=exc,
        ) from exc


def _process_admitted(
    url: str, request: Request, principal: Principal, started: float
) -> dict[str, Any]:
    """The download, transcription, summary and persistence for one admitted call."""
    try:
        audio_bytes = extract_audio(url)
    except AudioTooLargeError as exc:
        # 413, not 400: the URL is fine, the caller exceeded a documented limit.
        # Reported separately so the message can name the limit and the knob.
        raise ApiError(413, PAYLOAD_TOO_LARGE, str(exc), cause=exc) from exc
    except ValueError as exc:
        raise ApiError(
            400, INVALID_FIELD, "The video could not be downloaded from that URL", cause=exc
        ) from exc
    except Exception as exc:
        raise ApiError(502, AUDIO_EXTRACTION_FAILED, "Audio extraction failed", cause=exc) from exc

    try:
        transcript = transcribe(audio_bytes)
    except Exception as exc:
        raise ApiError(500, TRANSCRIPTION_FAILED, "Transcription failed", cause=exc) from exc

    # The transcript is model-facing text from an untrusted source. It is flagged
    # rather than refused — see `_flag_transcript` for why refusing here was both
    # redundant and expensive.
    transcript_flagged = _flag_transcript(transcript, user_id=principal.user_id)

    try:
        result = summarize(transcript)
    except ModelConfigurationError as exc:
        # Permanent: an operator has to change GROQ_MODEL or GROQ_API_KEY.
        raise ApiError(503, UPSTREAM_UNAVAILABLE, str(exc), cause=exc) from exc
    except ModelUnavailableError as exc:
        raise ApiError(503, UPSTREAM_UNAVAILABLE, str(exc), cause=exc) from exc
    except ModelIncompleteError as exc:
        raise ApiError(502, UPSTREAM_INCOMPLETE, str(exc), cause=exc) from exc
    except RuntimeError as exc:
        raise ApiError(
            502, UPSTREAM_UNAVAILABLE, "The model returned an unusable summary", cause=exc
        ) from exc

    session_id = str(uuid.uuid4())
    try:
        db.save_session(
            session_id,
            url,
            transcript,
            result.summary,
            result.highlights,
            user_id=principal.user_id,
            flags={"transcriptInjectionFlagged": transcript_flagged},
        )
    except Exception as exc:
        # Not swallowed. A session that was not stored cannot be queried, so
        # reporting success here is the failure that made the original schema bug
        # invisible: /process answered 200 and /qa then 404'd forever.
        raise ApiError(
            503, DATABASE_UNAVAILABLE, "The session could not be stored", cause=exc
        ) from exc

    _record(
        request,
        "/process",
        principal.user_id,
        started,
        "success",
        usage=result.usage,
    )

    return {
        "sessionId": session_id,
        "transcript": transcript,
        "summary": result.summary,
        "highlights": result.highlights,
        # Surfaced, not just logged. A caller summarising untrusted video should
        # be able to see that the transcript addressed the model directly.
        "transcriptInjectionFlagged": transcript_flagged,
        "usage": _usage_body(result.usage),
    }


@app.post("/qa")
def qa(
    req: QARequestBody, request: Request, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    """Answer a question about an already-processed video.

    A plain `def` for the same reason as `/process`: the session read and the
    model call both block.
    """
    principal = authorize(authorization, "execute")
    started = time.monotonic()

    question = validate_question(req.question)
    _screen_or_refuse(question, field="question", user_id=principal.user_id)

    try:
        # Scoped to the caller. Without the scope this read returned any
        # session's transcript to any authenticated caller, which for this
        # service means the entire spoken content of somebody else's video.
        # Admins read across tenants, as they do on the other four services.
        transcript = db.load_session(
            req.session_id,
            user_id=principal.user_id,
            unrestricted=principal.role == "admin",
        )
    except Exception as exc:
        raise ApiError(
            503, DATABASE_UNAVAILABLE, "The session store is unavailable", cause=exc
        ) from exc

    if transcript is None:
        # One 404 for both "no such session" and "not yours", deliberately.
        # Session ids are unguessable UUIDs and a distinguishable 403 would turn
        # this endpoint into an oracle for which ids exist.
        raise ApiError(404, NOT_FOUND, f"No session '{req.session_id}'")

    try:
        response: QAResponse = answer(
            question=question, transcript=transcript, use_embeddings=req.use_embeddings
        )
    except (ModelConfigurationError, ModelUnavailableError) as exc:
        raise ApiError(503, UPSTREAM_UNAVAILABLE, str(exc), cause=exc) from exc
    except ModelIncompleteError as exc:
        # 502, not a `found: false`: an answer cut off at the token limit is a
        # failed call, and reporting it as a refusal is what made a reasoning
        # model that ran out of tokens look like a correct NOT_FOUND.
        raise ApiError(502, UPSTREAM_INCOMPLETE, str(exc), cause=exc) from exc

    _record(request, "/qa", principal.user_id, started, "success", usage=response.usage)

    return {
        "answer": response.answer,
        "found": response.found,
        "retrieval": response.retrieval,
        "contextMode": response.context_mode,
        "usage": _usage_body(response.usage),
    }


@app.get("/telemetry")
def telemetry(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """The request ledger. Admin only.

    An object, not a bare array — the other services answer an object here and the
    contract suite asserts it. Every figure comes from `request_logs`; none is a
    literal.
    """
    authorize(authorization, "telemetry")
    if db.database_url() is None:
        raise ApiError(503, DATABASE_UNAVAILABLE, "Telemetry requires DATABASE_URL")
    try:
        requests = db.recent_requests(limit=50)
    except Exception as exc:
        raise ApiError(
            503, DATABASE_UNAVAILABLE, "The telemetry store is unavailable", cause=exc
        ) from exc
    return {"project": SERVICE, "requests": requests}


# ── Helpers ───────────────────────────────────────────────────────────────────


def _record_security_event(
    *, event_type: str, user_id: str, raw_input: str, reason: str, severity: str
) -> None:
    """Persist a security event, never failing the request over it.

    Same contract as `_record`: observability must not become a new failure
    mode. The warning keeps a storage failure visible rather than silent.
    """
    try:
        db.log_security_event(
            event_type=event_type,
            user_id=user_id,
            raw_input=raw_input,
            reason=reason,
            severity=severity,
        )
    except Exception:
        logger.warning("could not write security_events row for %s", event_type)


def _screen_or_refuse(text: str, *, field: str, user_id: str) -> None:
    """Refuse an injection-shaped input, and record that it was refused.

    For fields the caller supplies directly — the URL and the question. Both are
    cheap to reject: nothing has been spent yet when they are.
    """
    try:
        screen_input(text, field=field)
    except ApiError:
        _record_security_event(
            event_type="prompt_injection_blocked",
            user_id=user_id,
            raw_input=text,
            reason=f"refused field '{field}'",
            severity="high",
        )
        raise


def _flag_transcript(transcript: str, *, user_id: str) -> bool:
    """Whether the transcript looks injection-shaped. Never refuses.

    WHY THIS DOES NOT REFUSE

    `/process` used to call `screen_input` on the transcript and return 400. By
    that point the video had been downloaded and Whisper had run, so the cost was
    already sunk — and the 400 named a `transcript` field the caller never sent.
    A legitimate video *about* prompt injection, or any conference talk quoting
    "ignore all previous instructions", was unprocessable.

    Indirect injection is handled the way the rest of the platform handles it,
    which the root README states: the payload is in the document, so the document
    is flagged and the prompt frames it as quoted material. Both `_SYSTEM_PROMPT`
    in `summarizer.py` and `_SYSTEM` in `qa.py` already carry that framing — this
    screen was a second, lossier copy of a control that was already in place.

    The flag is recorded against the session and as a security event, so a
    reviewer can find every transcript that tripped it.
    """
    matched = detect_prompt_injection(transcript)
    if matched is None:
        return False

    _record_security_event(
        event_type="prompt_injection_flagged",
        user_id=user_id,
        raw_input=transcript,
        reason="transcript contains instruction-shaped text; summarised as quoted data",
        severity="low",
    )
    return True


def _usage_body(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    return {
        "model": usage.model,
        "tokensIn": usage.tokens_in,
        "tokensOut": usage.tokens_out,
        # None, not 0, when the model is not in the price table. "Not measured"
        # and "measured as free" are different claims.
        "costUsd": usage.cost_usd,
    }


def _record(
    request: Request,
    endpoint: str,
    user_id: str,
    started: float,
    status_text: str,
    *,
    usage: Any = None,
    error_msg: str | None = None,
) -> None:
    """Write one request-log row. Never raises into the response path.

    A failure to record telemetry must not fail a request that otherwise
    succeeded, but it must be visible — hence the log line rather than a bare
    `except: pass`.
    """
    try:
        db.log_request(
            request_id=request.state.request_id,
            endpoint=endpoint,
            user_id=user_id,
            latency_ms=int((time.monotonic() - started) * 1000),
            status=status_text,
            tokens_in=usage.tokens_in if usage else 0,
            tokens_out=usage.tokens_out if usage else 0,
            cost_usd=usage.cost_usd if usage else None,
            model=usage.model if usage else None,
            error_msg=error_msg,
        )
    except Exception:
        logger.warning(
            "could not write request_logs row for %s (%s)", endpoint, request.state.request_id
        )


__all__ = ["app"]
