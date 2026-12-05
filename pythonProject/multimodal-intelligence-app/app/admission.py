"""Admission control for the one endpoint that holds a thread for minutes.

WHY THIS EXISTS

Every route here is a plain `def`, so Starlette runs it in a worker thread, and
all of them draw on one pool. `starlette.concurrency.run_in_threadpool` calls
`anyio.to_thread.run_sync(func)` with no limiter argument, which uses anyio's
default `CapacityLimiter(40)` (anyio 4.16.0, `_backends/_asyncio.py`,
`AsyncIOBackend.current_default_thread_limiter`; starlette 1.10.0,
`concurrency.py`, `run_in_threadpool`). That is 40 threads for the whole process.

`/process` holds its thread for the entire download, Whisper run and model call:
minutes, not milliseconds. About 40 of them in flight leave `/qa`, `/status` and
`/telemetry` waiting for a thread that will not free up, and a readiness probe
that times out gets the container restarted, which drops the 40 jobs too.

Nothing queued the excess or turned it away, so the only limit was the pool
itself. This turns it away instead, before any work is done, and without
blocking: a caller that is refused is told so at once and when to come back.

THE NUMBERS

  thread pool (anyio default)               40
  /process, all users, per worker process    8   (`PROCESS_MAX_CONCURRENT`)
  /process, one user, per worker process     2   (`PROCESS_MAX_PER_USER`)
  left for /qa, /status, /telemetry         32

`config.py` refuses a global limit above half the pool, so no setting of the
environment variable can let `/process` take enough threads to starve the rest.
Eight also matches what is behind it: transcription is already capped at two
concurrent Whisper runs (`transcriber.py`), so a ninth `/process` would only be a
thread waiting on that lock.

The limits are per worker process, because the pool and this counter are. The
Dockerfile runs two uvicorn workers, so the container as a whole admits up to
sixteen `/process` calls and a single user up to four. The per-user figure is a
fairness bound, not a quota.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from app.config import PROCESS_MAX_CONCURRENT, PROCESS_MAX_PER_USER


class AdmissionDenied(Exception):
    """No slot is free. `scope` is "user" or "global"."""

    def __init__(self, scope: str) -> None:
        super().__init__(f"no /process slot free ({scope})")
        self.scope = scope


class ProcessAdmission:
    """A non-blocking counter, global and per user.

    A lock around two integers rather than a semaphore: a `Semaphore.acquire(
    blocking=False)` would answer "full" but could not say *whose* limit was hit,
    and the per-user count needs a dict anyway.
    """

    def __init__(self, max_total: int, max_per_user: int) -> None:
        self.max_total = max_total
        self.max_per_user = max_per_user
        self._lock = threading.Lock()
        self._total = 0
        self._per_user: dict[str, int] = {}

    def _enter(self, user_id: str) -> None:
        with self._lock:
            # The user's own limit is checked first, so a caller who is simply
            # over their share is not told the service is full.
            if self._per_user.get(user_id, 0) >= self.max_per_user:
                raise AdmissionDenied("user")
            if self._total >= self.max_total:
                raise AdmissionDenied("global")
            self._total += 1
            self._per_user[user_id] = self._per_user.get(user_id, 0) + 1

    def _leave(self, user_id: str) -> None:
        with self._lock:
            self._total -= 1
            remaining = self._per_user.get(user_id, 1) - 1
            if remaining <= 0:
                # Dropped rather than left at zero, so the dict does not grow by
                # one key for every user the process has ever seen.
                self._per_user.pop(user_id, None)
            else:
                self._per_user[user_id] = remaining

    @contextmanager
    def slot(self, user_id: str) -> Iterator[None]:
        """Hold a slot for the body, releasing it however the body ends."""
        self._enter(user_id)
        try:
            yield
        finally:
            self._leave(user_id)

    def in_flight(self) -> int:
        with self._lock:
            return self._total


process_admission = ProcessAdmission(PROCESS_MAX_CONCURRENT, PROCESS_MAX_PER_USER)
