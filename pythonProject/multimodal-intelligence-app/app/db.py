"""A PostgreSQL connection pool, and SQL that matches the shipped schema.

WHY THIS EXISTS

Two separate problems.

1. Every database call opened its own connection with `psycopg2.connect(...)` and
   closed it again — one TCP connect, one TLS handshake and one authentication
   round trip per log line. Under any concurrency that exhausts
   `max_connections` long before it exhausts anything else.

2. The only INSERT in this service was written against columns that do not exist.
   `video_sessions` declares `video_url`, and the statement wrote `url`. It wrote
   a `highlights` column, which the table does not have at all. And it never
   supplied `status`, which is `TEXT NOT NULL CHECK (status IN (...))` with no
   default. So the insert failed every time — and the failure was caught by a bare
   `except Exception: print(...)`, so the endpoint returned 200 with a session id
   that had been persisted nowhere.

   This is exactly the defect the automation system shipped, for exactly the same
   reason: the tests mocked the database. It is caught by the integration suite in
   `tests/test_db_integration.py`, which runs against `infra/postgres/init.sql`.

Highlights live in `metadata` because there is no column for them. Inventing one
would mean a schema migration for a field that is already JSON-shaped, and
`metadata JSONB DEFAULT '{}'` is exactly where a list of strings belongs.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from psycopg2 import pool as pg_pool
from psycopg2.extras import Json

from app.config import env_int, env_str

_pool: pg_pool.ThreadedConnectionPool | None = None
# One slot per pooled connection. psycopg2's `getconn` does not wait: with every
# connection checked out it raises `PoolError("connection pool exhausted")` at
# once. With forty request threads and eight connections that is ordinary load,
# not a fault, and it surfaced as a 503 for a caller who only needed to queue for
# a few milliseconds. Taking a slot first turns "exhausted" into "wait".
_slots: threading.BoundedSemaphore | None = None
_pool_lock = threading.Lock()


class PoolTimeoutError(RuntimeError):
    """No connection became free within `PG_POOL_TIMEOUT_MS`.

    Callers already turn any database exception into 503
    `database_unavailable`, so this needs no new handling. It is its own type so
    a log line can tell "the pool was saturated" from "the database is down".
    """


def database_url() -> str | None:
    """The DSN, or None when unset or blank.

    Blank counts as unset — see `config.env_str`. `/telemetry` branches on
    `database_url() is not None`, and an empty string is not None, so without
    this a service configured with `DATABASE_URL=` would try to open a pool
    against "" and report a 503 whose cause named the driver rather than the
    configuration.
    """
    return env_str("DATABASE_URL")


def _statement_timeout_ms() -> int:
    """Cap how long any one statement may run.

    Without this a single pathological query holds a pooled connection open
    indefinitely and the pool drains.
    """
    return env_int("PG_STATEMENT_TIMEOUT_MS", 15_000)


def _pool_timeout_ms() -> int:
    """How long a request waits for a free connection before giving up.

    Bounded because an unbounded wait just moves the pile-up from the pool to the
    thread pool. Five seconds is longer than any statement should hold a
    connection here (`PG_STATEMENT_TIMEOUT_MS` is 15s, and the statements are
    single-row reads and inserts) and shorter than a client or probe will wait.
    """
    return env_int("PG_POOL_TIMEOUT_MS", 5_000)


def get_pool() -> pg_pool.ThreadedConnectionPool | None:
    """The process-wide pool, created on first use. None when unconfigured."""
    global _pool, _slots
    url = database_url()
    if not url:
        return None
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                maxconn = env_int("PG_POOL_MAX", 8)
                _slots = threading.BoundedSemaphore(maxconn)
                _pool = pg_pool.ThreadedConnectionPool(
                    minconn=1,
                    maxconn=maxconn,
                    dsn=url,
                    options=f"-c statement_timeout={_statement_timeout_ms()}",
                )
    return _pool


def close_pool() -> None:
    global _pool, _slots
    with _pool_lock:
        if _pool is not None:
            _pool.closeall()
            _pool = None
            _slots = None


@contextmanager
def connection() -> Iterator[Any]:
    """Borrow a pooled connection, always returning it.

    Commits on success and rolls back on failure. Returning the connection in a
    `finally` is the part that matters: a leaked connection is indistinguishable
    from a slow query until the pool is empty.
    """
    current = get_pool()
    slots = _slots
    if current is None or slots is None:
        raise RuntimeError("DATABASE_URL is not configured")
    if not slots.acquire(timeout=_pool_timeout_ms() / 1000):
        raise PoolTimeoutError(f"No database connection became free within {_pool_timeout_ms()}ms.")
    try:
        conn = current.getconn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            current.putconn(conn)
    finally:
        # Released after the connection is back in the pool, so a waiter that
        # wakes always finds one to take.
        slots.release()


def is_reachable() -> bool:
    """Whether the database actually answers. Used by /status, not /health."""
    try:
        with connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            return cur.fetchone() is not None
    except Exception:
        return False


# ── Sessions ──────────────────────────────────────────────────────────────────


def save_session(
    session_id: str,
    video_url: str,
    transcript: str,
    summary: str,
    highlights: list[str],
    *,
    user_id: str,
    status: str = "completed",
    flags: dict[str, Any] | None = None,
) -> None:
    """Persist a completed session.

    `user_id` is keyword-only and has no default, which is the point: a session
    written without an owner is readable by nobody except an admin, and the way
    that happens by accident is an optional parameter somebody forgets. There is
    no call path here that legitimately does not know who is calling.

    Every column named here exists in `infra/postgres/init.sql`, and `status` is
    supplied because it is NOT NULL with no default. `completed_at` is set for a
    terminal status so "finished" is a fact in the row rather than an inference.

    `flags` records properties of the session worth keeping beside it — currently
    whether the transcript tripped the injection screen. It goes in `metadata`
    for the same reason `highlights` does: the data is already JSON-shaped and
    inventing a column for it would mean a migration.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO video_sessions
                (session_id, user_id, video_url, transcript, summary, metadata,
                 status, completed_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
            ON CONFLICT (session_id) DO UPDATE
               SET transcript   = EXCLUDED.transcript,
                   summary      = EXCLUDED.summary,
                   metadata     = EXCLUDED.metadata,
                   status       = EXCLUDED.status,
                   completed_at = EXCLUDED.completed_at
            """,
            (
                session_id,
                user_id,
                video_url,
                transcript,
                summary,
                Json({"highlights": highlights, **(flags or {})}),
                status,
            ),
        )


def load_session(session_id: str, *, user_id: str, unrestricted: bool) -> str | None:
    """The transcript for a session the caller is allowed to read, or None.

    Both scope arguments are keyword-only and required. The previous signature
    took `session_id` alone and the query had no ownership predicate, so any
    authenticated caller could read any session's transcript by id — the full
    spoken content of somebody else's video. It was not a hypothetical: the smoke
    script already performed that cross-tenant read and printed the result as an
    observation rather than failing on it.

    `unrestricted` is for `admin`, matching how the other four services scope
    reads: admins see everything, everyone else sees only their own rows. It is a
    separate flag rather than a sentinel `user_id` so that there is no string a
    caller could be assigned that would widen their scope.

    A session whose `user_id` is NULL — written before the column existed — is
    returned only in the unrestricted case. Those rows have no owner to compare
    against, and treating "unknown owner" as "everyone's" is the bug this
    function exists to close.
    """
    with connection() as conn, conn.cursor() as cur:
        if unrestricted:
            cur.execute(
                "SELECT transcript FROM video_sessions WHERE session_id = %s",
                (session_id,),
            )
        else:
            cur.execute(
                "SELECT transcript FROM video_sessions " "WHERE session_id = %s AND user_id = %s",
                (session_id, user_id),
            )
        row = cur.fetchone()
        return None if row is None else row[0]


def count_sessions_by_status() -> dict[str, int]:
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT status, COUNT(*) FROM video_sessions GROUP BY status")
        return {str(status): int(count) for status, count in cur.fetchall()}


# ── Request log ───────────────────────────────────────────────────────────────


def log_request(
    *,
    request_id: str,
    endpoint: str,
    user_id: str | None,
    latency_ms: int,
    status: str,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: float | None = None,
    model: str | None = None,
    error_msg: str | None = None,
) -> None:
    """Record one request.

    The previous version wrote five of thirteen columns: it never supplied
    `request_id`, `user_id`, `tokens_in`, `tokens_out`, `cost_usd` or `model`,
    even though every one of them exists in `request_logs`. `/telemetry` then
    filled the gap with literals — a hardcoded model name and zeros — so the
    ledger looked complete and was fabricated.

    `cost_usd` is NULL for an unpriced model rather than 0, because the column
    means "what this cost", and 0 is a measurement.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO request_logs
                (request_id, project, endpoint, user_id, latency_ms,
                 tokens_in, tokens_out, cost_usd, model, status, error_msg)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                request_id,
                "multimodal-intelligence-app",
                endpoint,
                user_id,
                latency_ms,
                tokens_in,
                tokens_out,
                cost_usd,
                model,
                status,
                error_msg,
            ),
        )


# ── Security events ───────────────────────────────────────────────────────────


def log_security_event(
    *,
    event_type: str,
    user_id: str,
    raw_input: str,
    reason: str,
    severity: str = "medium",
) -> None:
    """Record a refused or flagged input.

    This service wrote nothing to `security_events` while all four Node services
    wrote to it through `shared/security.ts`, so a platform-wide query for
    "what has been refused lately" silently omitted a fifth of the platform.

    The input is stored as a truncated SHA-256 hash and never in clear, matching
    the comment on the table in `infra/postgres/init.sql`. A refused prompt is
    still attacker-controlled text, and a security table is the last place that
    should become a second copy of it. The hash is enough to tell "the same
    payload, 400 times" from "400 different payloads".
    """
    digest = hashlib.sha256(raw_input.encode("utf-8", errors="replace")).hexdigest()[:32]
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO security_events
                (project, event_type, user_id, input_hash, reason, severity)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (
                "multimodal-intelligence-app",
                event_type,
                user_id,
                digest,
                reason,
                severity,
            ),
        )


def recent_security_events(limit: int = 50) -> list[dict[str, Any]]:
    """Recent refusals and flags, for /status."""
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT event_type, user_id, input_hash, reason, severity, created_at
            FROM security_events
            WHERE project = 'multimodal-intelligence-app'
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (limit,),
        )
        return [
            {
                "eventType": row[0],
                "userId": row[1],
                "inputHash": row[2],
                "reason": row[3],
                "severity": row[4],
                "timestamp": row[5].isoformat(),
            }
            for row in cur.fetchall()
        ]


def recent_requests(limit: int = 50) -> list[dict[str, Any]]:
    """The request ledger, reporting what was actually recorded.

    No literals. A record that was written without token counts reports zero
    because zero is what the column holds; a record for an unpriced model reports
    `costUsd: None`, which is distinguishable from free.
    """
    with connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT request_id, id, endpoint, user_id, latency_ms,
                   tokens_in, tokens_out, cost_usd, model, status, created_at
            FROM request_logs
            WHERE project = 'multimodal-intelligence-app'
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (limit,),
        )
        return [
            {
                "requestId": row[0],
                "queryId": str(row[1]),
                "endpoint": row[2],
                "userId": row[3],
                "latencyMs": int(row[4]),
                "tokensIn": int(row[5]),
                "tokensOut": int(row[6]),
                "costUsd": None if row[7] is None else float(row[7]),
                "modelId": row[8],
                "success": row[9] == "success",
                "timestamp": row[10].isoformat(),
            }
            for row in cur.fetchall()
        ]


__all__ = [
    "close_pool",
    "connection",
    "count_sessions_by_status",
    "database_url",
    "get_pool",
    "is_reachable",
    "load_session",
    "log_request",
    "log_security_event",
    "recent_requests",
    "recent_security_events",
    "save_session",
]
