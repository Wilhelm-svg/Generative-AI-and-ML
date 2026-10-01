"""Configuration validation at startup, and pool release at shutdown.

WHY THIS FILE EXISTS

`tests/conftest.py` already told the reader it did: "startup validation is
covered directly in `test_startup.py`". It did not exist. A docstring pointing
at a file nobody wrote is worse than silence, because it answers the reviewer's
question incorrectly.

WHAT IS ACTUALLY WORTH ASSERTING

`app/main.py` used to call `sys.exit(1)` at import time when `GROQ_API_KEY` or
`DATABASE_URL` were unset. CI set neither, so pytest could not collect the suite
at all — the module could not be imported without a full environment. Moving the
check into the FastAPI lifespan keeps it just as loud for a real deployment while
leaving the module importable.

That trade is only safe if the check genuinely still fires. These tests are the
evidence: the module imports with nothing set, and startup refuses.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from app.main import _required_env, app

# ── The check still reports, rather than exiting the interpreter ──────────────


def test_missing_variables_are_reported_not_exited(monkeypatch: pytest.MonkeyPatch) -> None:
    """The replacement for `sys.exit(1)` at import time.

    `_required_env` is reachable with an empty environment and returns a list.
    Importing this module to call it is itself the assertion that import no
    longer depends on configuration.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    missing = _required_env()

    assert "GROQ_API_KEY" in missing
    assert "DATABASE_URL" in missing


def test_nothing_is_reported_when_the_environment_is_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "a-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:5432/db")

    assert _required_env() == []


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_value_counts_as_missing(monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
    """An empty string in a compose file is a far more common mistake than an
    absent variable, and `os.environ.get(name)` alone treats "" as present."""
    monkeypatch.setenv("GROQ_API_KEY", blank)
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:5432/db")

    assert "GROQ_API_KEY" in _required_env()


# ── Startup refuses, loudly ───────────────────────────────────────────────────


@pytest.mark.parametrize("missing", ["GROQ_API_KEY", "DATABASE_URL"])
def test_startup_fails_when_a_required_variable_is_absent(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GROQ_API_KEY", "a-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:5432/db")
    monkeypatch.delenv(missing, raising=False)

    # Entering the context manager is what runs the lifespan; the bare
    # `TestClient(app)` used everywhere else deliberately does not.
    with pytest.raises(RuntimeError, match=missing), TestClient(app):
        pass


def test_the_failure_names_every_missing_variable_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One restart per missing variable is a bad way to learn you need two."""
    from fastapi.testclient import TestClient

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError) as caught, TestClient(app):
        pass

    message = str(caught.value)
    assert "GROQ_API_KEY" in message
    assert "DATABASE_URL" in message


# ── Shutdown releases the pool ────────────────────────────────────────────────


def test_startup_succeeds_and_shutdown_releases_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pool that outlives the process it was opened for holds server-side
    connections until they time out."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GROQ_API_KEY", "a-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:5432/db")

    with patch("app.main.db.close_pool") as close_pool:
        with TestClient(app) as client:
            # /health touches no dependencies, so this works against a database
            # that is not there.
            assert client.get("/health").status_code == 200
        close_pool.assert_called_once()


def test_the_pool_is_released_even_when_a_request_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The release is in a `finally`, and this is what says so."""
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GROQ_API_KEY", "a-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:5432/db")

    with patch("app.main.db.close_pool") as close_pool:
        with TestClient(app) as client:
            # 401: no token. Any handled failure will do.
            assert client.get("/telemetry").status_code == 401
        close_pool.assert_called_once()


def test_health_does_not_require_the_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """Liveness and readiness are different questions.

    If `/health` consulted the database, an outage would kill a container that is
    itself working, and the restart would not fix the database.
    """
    from fastapi.testclient import TestClient

    monkeypatch.setenv("GROQ_API_KEY", "a-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@127.0.0.1:1/unreachable")

    with patch("app.main.db.close_pool"), TestClient(app) as client:
        body: dict[str, Any] = client.get("/health").json()

    assert body["status"] == "healthy"
