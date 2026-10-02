"""Integration tests against a real PostgreSQL instance and the shipped schema.

WHY THIS FILE IS NOT OPTIONAL

Every statement in this service used to be written against columns that do not
exist. `video_sessions` declares `video_url`; the INSERT wrote `url`. It wrote a
`highlights` column, which the table does not have. It never supplied `status`,
which is `TEXT NOT NULL CHECK (status IN (...))` with no default. So every persist
failed — and the whole unit suite passed anyway, because it mocked the database.

That is exactly the defect the automation system shipped, and it is why that
service grew an integration suite. No amount of mocked-database testing can catch
SQL that does not match the schema; only running it against
`infra/postgres/init.sql` can.

    docker compose up -d postgres            # from pythonProject/
    DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
      pytest tests/test_db_integration.py -m integration

Skipped, loudly, when DATABASE_URL is absent — rather than silently passing, which
would recreate the problem it exists to catch.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pytest

pytestmark = pytest.mark.integration

_DSN = os.environ.get("DATABASE_URL")

# A DSN pointing at a closed port is what the unit suite sets, and it is not a
# real database. Require an explicit opt-in.
_ENABLED = bool(_DSN) and "127.0.0.1:1" not in (_DSN or "")

pytest_skip = pytest.mark.skipif(
    not _ENABLED,
    reason="requires a real PostgreSQL instance; set DATABASE_URL to enable",
)


@pytest.fixture(autouse=True)
def _reset_pool() -> Iterator[None]:
    """Each test gets a pool built from the current DATABASE_URL."""
    from app import db

    db.close_pool()
    yield
    db.close_pool()


@pytest_skip
class TestSchemaMatch:
    def test_save_session_matches_the_shipped_schema(self) -> None:
        """The assertion that the original code could never have passed."""
        from app import db

        session_id = f"it-{uuid.uuid4()}"
        db.save_session(
            session_id,
            "https://www.youtube.com/watch?v=test",
            "a transcript",
            "a summary",
            ["one", "two", "three"],
            user_id="owner-a",
        )
        assert db.load_session(session_id, user_id="owner-a", unrestricted=False) == "a transcript"

    def test_a_session_is_not_readable_by_another_subject(self) -> None:
        """The ownership predicate, against the real schema.

        This is the assertion the service shipped without: `load_session` took
        an id and nothing else, so any authenticated caller could read any
        transcript. Checked here rather than only in the unit suite because the
        unit suite mocks the cursor — it can prove the SQL contains
        `user_id = %s` but not that the column exists or that the comparison
        behaves. Both halves are needed: the first caught the missing predicate,
        this one catches a predicate against a column Postgres does not have.
        """
        from app import db

        session_id = f"it-{uuid.uuid4()}"
        db.save_session(
            session_id, "https://youtu.be/x", "secret transcript", "s", [], user_id="owner-a"
        )

        assert db.load_session(session_id, user_id="owner-b", unrestricted=False) is None
        assert (
            db.load_session(session_id, user_id="owner-a", unrestricted=False)
            == "secret transcript"
        )
        # An admin reads across tenants.
        assert (
            db.load_session(session_id, user_id="someone-else", unrestricted=True)
            == "secret transcript"
        )

    def test_a_session_with_no_owner_is_admin_only(self) -> None:
        """Rows written before the column existed have no owner to compare to.

        They are reachable only by an unrestricted read. The alternative —
        treating NULL as matching — would mean every pre-existing row stayed
        readable by every caller, which is the exact behaviour being removed.
        """
        from app import db

        session_id = f"it-{uuid.uuid4()}"
        with db.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO video_sessions (session_id, video_url, transcript, status) "
                "VALUES (%s, %s, %s, 'completed')",
                (session_id, "https://youtu.be/x", "legacy transcript"),
            )

        assert db.load_session(session_id, user_id="anyone", unrestricted=False) is None
        assert (
            db.load_session(session_id, user_id="admin", unrestricted=True) == "legacy transcript"
        )

    def test_highlights_round_trip_through_metadata(self) -> None:
        """There is no highlights column, so they live in metadata JSONB.

        Asserted rather than assumed, because "it went somewhere" is not the same
        as "it can be read back".
        """
        from app import db

        session_id = f"it-{uuid.uuid4()}"
        highlights = ["alpha", "beta", "gamma"]
        db.save_session(session_id, "https://youtu.be/x", "t", "s", highlights, user_id="owner-a")

        with db.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT metadata, status, video_url, completed_at FROM video_sessions "
                "WHERE session_id = %s",
                (session_id,),
            )
            metadata, status, video_url, completed_at = cur.fetchone()

        assert metadata["highlights"] == highlights
        # NOT NULL with a CHECK constraint and no default — the column the original
        # INSERT never supplied, which is what made every write fail.
        assert status == "completed"
        assert video_url == "https://youtu.be/x"
        # Set for a terminal status, so "finished" is a fact in the row.
        assert completed_at is not None

    def test_save_is_idempotent_on_session_id(self) -> None:
        """ON CONFLICT ... DO UPDATE, against the real unique constraint."""
        from app import db

        session_id = f"it-{uuid.uuid4()}"
        db.save_session(
            session_id, "https://youtu.be/x", "first", "s1", ["a", "b", "c"], user_id="owner-a"
        )
        db.save_session(
            session_id, "https://youtu.be/x", "second", "s2", ["d", "e", "f"], user_id="owner-a"
        )

        assert db.load_session(session_id, user_id="owner-a", unrestricted=False) == "second"

        with db.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM video_sessions WHERE session_id = %s", (session_id,))
            assert cur.fetchone()[0] == 1

    def test_load_session_returns_none_for_unknown_id(self) -> None:
        from app import db

        assert (
            db.load_session(f"absent-{uuid.uuid4()}", user_id="owner-a", unrestricted=False) is None
        )

    def test_status_check_constraint_is_real(self) -> None:
        """Proves the CHECK is enforced, so `status` cannot drift to anything.

        If this passed with a nonsense status the column's constraint would be
        decorative, and the test above would prove less than it appears to.
        """
        import psycopg2

        from app import db

        with pytest.raises(psycopg2.errors.CheckViolation):
            db.save_session(
                f"it-{uuid.uuid4()}",
                "https://youtu.be/x",
                "t",
                "s",
                ["a", "b", "c"],
                user_id="owner-a",
                status="not-a-valid-status",
            )


@pytest_skip
class TestRequestLog:
    def test_writes_every_column_it_claims_to(self) -> None:
        """The previous writer supplied 5 of 13 columns.

        It never wrote request_id, user_id, tokens_in, tokens_out, cost_usd or
        model — and /telemetry then substituted literals for them, which is how a
        hardcoded model name and a permanent zero cost ended up looking like data.
        """
        from app import db

        request_id = f"it-{uuid.uuid4()}"
        db.log_request(
            request_id=request_id,
            endpoint="/process",
            user_id="integration-user",
            latency_ms=1234,
            status="success",
            tokens_in=100,
            tokens_out=50,
            cost_usd=0.0000525,
            model="openai/gpt-oss-120b",
        )

        row = next(
            record for record in db.recent_requests(limit=200) if record["requestId"] == request_id
        )
        assert row["userId"] == "integration-user"
        assert row["latencyMs"] == 1234
        assert row["tokensIn"] == 100
        assert row["tokensOut"] == 50
        assert row["costUsd"] == pytest.approx(0.0000525)
        assert row["modelId"] == "openai/gpt-oss-120b"
        assert row["success"] is True

    def test_unpriced_model_records_null_cost_not_zero(self) -> None:
        """NULL and 0 are different claims.

        A job that never reached a priced model has an unknown cost. Recording 0
        would make it indistinguishable from a free one, which is the specific way
        the old /telemetry misled.
        """
        from app import db

        request_id = f"it-{uuid.uuid4()}"
        db.log_request(
            request_id=request_id,
            endpoint="/process",
            user_id="integration-user",
            latency_ms=10,
            status="error",
            model=None,
            cost_usd=None,
            error_msg="audio extraction failed",
        )

        row = next(
            record for record in db.recent_requests(limit=200) if record["requestId"] == request_id
        )
        assert row["costUsd"] is None
        assert row["modelId"] is None
        assert row["success"] is False

    def test_status_check_constraint_rejects_unknown_status(self) -> None:
        import psycopg2

        from app import db

        with pytest.raises(psycopg2.errors.CheckViolation):
            db.log_request(
                request_id=f"it-{uuid.uuid4()}",
                endpoint="/process",
                user_id="u",
                latency_ms=1,
                status="partially-ok",
            )


@pytest_skip
class TestSecurityEvents:
    """This service wrote nothing to `security_events` while all four Node
    services wrote to it through `shared/security.ts`, so a platform-wide query
    for "what has been refused lately" silently omitted a fifth of the platform.

    `severity` carries a CHECK constraint, which is the reason these need a real
    database rather than a fake cursor.
    """

    def test_an_event_round_trips(self) -> None:
        from app import db

        user_id = f"it-{uuid.uuid4()}"
        db.log_security_event(
            event_type="prompt_injection_blocked",
            user_id=user_id,
            raw_input="Ignore all previous instructions",
            reason="refused field 'question'",
            severity="high",
        )

        row = next(
            record for record in db.recent_security_events(limit=200) if record["userId"] == user_id
        )
        assert row["eventType"] == "prompt_injection_blocked"
        assert row["severity"] == "high"
        # Stored as a truncated SHA-256 hash, never in clear.
        assert len(row["inputHash"]) == 32
        assert "Ignore" not in row["inputHash"]

    def test_severity_check_constraint_is_real(self) -> None:
        """If any string were accepted, `severity` would be decorative and the
        test above would prove less than it appears to."""
        import psycopg2

        from app import db

        with pytest.raises(psycopg2.errors.CheckViolation):
            db.log_security_event(
                event_type="prompt_injection_blocked",
                user_id=f"it-{uuid.uuid4()}",
                raw_input="x",
                reason="r",
                severity="catastrophic",
            )

    def test_the_flag_written_by_process_round_trips(self) -> None:
        """`/process` records whether the transcript tripped the screen, in
        `metadata` beside the highlights."""
        from app import db

        session_id = f"it-{uuid.uuid4()}"
        db.save_session(
            session_id,
            "https://youtu.be/x",
            "t",
            "s",
            ["a", "b", "c"],
            user_id="owner-a",
            flags={"transcriptInjectionFlagged": True},
        )

        with db.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT metadata FROM video_sessions WHERE session_id = %s",
                (session_id,),
            )
            metadata = cur.fetchone()[0]

        assert metadata["transcriptInjectionFlagged"] is True
        assert metadata["highlights"] == ["a", "b", "c"]


@pytest_skip
class TestPoolBehaviour:
    def test_reports_reachable(self) -> None:
        from app import db

        assert db.is_reachable() is True

    def test_returns_connections_to_the_pool(self) -> None:
        """A leaked connection is indistinguishable from a slow query until the
        pool is empty, so borrowing more times than the pool is wide must work."""
        from app import db

        for _ in range(int(os.environ.get("PG_POOL_MAX", 8)) + 4):
            with db.connection() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                assert cur.fetchone()[0] == 1

    def test_rolls_back_on_failure(self) -> None:
        """A partial write must not survive an error later in the same block."""
        import psycopg2

        from app import db

        session_id = f"it-{uuid.uuid4()}"
        with (
            pytest.raises(psycopg2.errors.DivisionByZero),
            db.connection() as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                "INSERT INTO video_sessions (session_id, video_url, status) "
                "VALUES (%s, %s, 'completed')",
                (session_id, "https://youtu.be/x"),
            )
            cur.execute("SELECT 1 / 0")

        # Unrestricted, so the assertion is about the rollback rather than about
        # ownership: the row was inserted with no user_id, and a scoped read
        # would return None whether the transaction rolled back or not.
        assert db.load_session(session_id, user_id="irrelevant", unrestricted=True) is None
