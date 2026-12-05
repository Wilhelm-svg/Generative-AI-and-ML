"""Admission control for /process: it is refused, never queued, and it cannot
take enough threads to starve the other endpoints.

Sync handlers share anyio's default limiter of 40 threads (anyio 4.16.0
`current_default_thread_limiter` -> `CapacityLimiter(40)`; starlette's
`run_in_threadpool` passes no limiter). The scenario test below shrinks that
limiter to make the arithmetic visible with a handful of requests instead of
forty: the ratio under test is "admission limit is at most half the pool", which
is the same ratio `config.py` enforces on the real numbers.
"""

from __future__ import annotations

import asyncio
import importlib
import threading
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import anyio.to_thread
import httpx
import pytest

from app import config, main
from app.admission import AdmissionDenied, ProcessAdmission
from app.auth import authorize
from app.models import SummaryResult, Usage

_USAGE = Usage(model="openai/gpt-oss-120b", tokens_in=1, tokens_out=1, cost_usd=0.0)
_URL = {"url": "https://www.youtube.com/watch?v=x"}


class TestProcessAdmission:
    def test_the_global_limit_is_enforced(self) -> None:
        admission = ProcessAdmission(max_total=2, max_per_user=2)
        with admission.slot("a"), admission.slot("b"):
            with pytest.raises(AdmissionDenied) as denied, admission.slot("c"):
                pass
            assert denied.value.scope == "global"

    def test_the_per_user_limit_is_enforced_and_reported_first(self) -> None:
        admission = ProcessAdmission(max_total=5, max_per_user=1)
        with admission.slot("a"):
            with pytest.raises(AdmissionDenied) as denied, admission.slot("a"):
                pass
            assert denied.value.scope == "user"
            # Another user is unaffected by a.
            with admission.slot("b"):
                assert admission.in_flight() == 2

    def test_a_slot_is_released_when_the_body_raises(self) -> None:
        admission = ProcessAdmission(max_total=1, max_per_user=1)
        with pytest.raises(RuntimeError), admission.slot("a"):
            raise RuntimeError("download failed")
        assert admission.in_flight() == 0
        with admission.slot("a"):
            pass

    def test_per_user_bookkeeping_does_not_accumulate(self) -> None:
        admission = ProcessAdmission(max_total=3, max_per_user=1)
        for user in ("a", "b", "c", "d"):
            with admission.slot(user):
                pass
        assert admission._per_user == {}

    def test_exactly_the_limit_is_admitted_under_contention(self) -> None:
        """Twelve threads race for three slots. Admitted callers hold their slot
        until every caller has been decided, so the outcome cannot depend on how
        quickly any one of them finishes."""
        admission = ProcessAdmission(max_total=3, max_per_user=3)
        callers = 12
        start = threading.Barrier(callers)
        decided = threading.Semaphore(0)
        release = threading.Event()
        lock = threading.Lock()
        admitted: list[int] = []
        denied: list[int] = []

        def caller(index: int) -> None:
            start.wait()
            try:
                with admission.slot(f"user-{index}"):
                    with lock:
                        admitted.append(index)
                    decided.release()
                    release.wait(timeout=10)
            except AdmissionDenied:
                with lock:
                    denied.append(index)
                decided.release()

        threads = [threading.Thread(target=caller, args=(i,)) for i in range(callers)]
        for thread in threads:
            thread.start()
        for _ in range(callers):
            assert decided.acquire(timeout=10)

        assert len(admitted) == 3
        assert len(denied) == 9
        assert admission.in_flight() == 3

        release.set()
        for thread in threads:
            thread.join(timeout=10)
        assert admission.in_flight() == 0


class TestAdmissionConfig:
    @pytest.fixture(autouse=True)
    def _restore_config(self) -> Iterator[None]:
        yield
        importlib.reload(config)

    def test_defaults_leave_most_of_the_pool_for_other_endpoints(self) -> None:
        assert config.THREADPOOL_THREADS == 40
        assert config.PROCESS_MAX_CONCURRENT <= config.THREADPOOL_THREADS // 2
        assert config.PROCESS_MAX_PER_USER <= config.PROCESS_MAX_CONCURRENT
        assert config.PROCESS_RETRY_AFTER_S > 0

    def test_a_limit_above_half_the_pool_is_refused_not_clamped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PROCESS_MAX_CONCURRENT", "21")
        with pytest.raises(ValueError, match="PROCESS_MAX_CONCURRENT"):
            importlib.reload(config)

    def test_half_the_pool_is_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PROCESS_MAX_CONCURRENT", "20")
        importlib.reload(config)
        assert config.PROCESS_MAX_CONCURRENT == 20

    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_a_limit_below_one_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("PROCESS_MAX_CONCURRENT", value)
        with pytest.raises(ValueError, match="PROCESS_MAX_CONCURRENT"):
            importlib.reload(config)

    def test_a_per_user_limit_above_the_global_one_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PROCESS_MAX_CONCURRENT", "4")
        monkeypatch.setenv("PROCESS_MAX_PER_USER", "5")
        with pytest.raises(ValueError, match="PROCESS_MAX_PER_USER"):
            importlib.reload(config)


def _pipeline_patches() -> list[Any]:
    return [
        patch("app.main.extract_audio", return_value=b"audio"),
        patch("app.main.transcribe", return_value="a transcript"),
        patch(
            "app.main.summarize",
            return_value=SummaryResult(summary="s", highlights=["a", "b", "c"], usage=_USAGE),
        ),
        patch("app.main.db.save_session", return_value=None),
        patch("app.main.db.log_request", return_value=None),
    ]


class TestProcessEndpoint:
    def _post(self, client: Any, token: str) -> Any:
        return client.post("/process", json=_URL, headers={"Authorization": f"Bearer {token}"})

    def test_a_full_service_answers_429_with_retry_after_and_does_no_work(
        self, client: Any, user_token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        admission = ProcessAdmission(max_total=1, max_per_user=1)
        monkeypatch.setattr(main, "process_admission", admission)

        with (
            admission.slot("somebody-else"),
            patch("app.main.extract_audio") as extract,
        ):
            response = self._post(client, user_token)

        assert response.status_code == 429
        body = response.json()
        assert body["code"] == "rate_limited"
        assert "requestId" in body
        assert response.headers["Retry-After"] == str(config.PROCESS_RETRY_AFTER_S)
        extract.assert_not_called()

    def test_a_user_over_their_share_is_told_it_is_theirs(
        self, client: Any, user_token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        admission = ProcessAdmission(max_total=5, max_per_user=1)
        monkeypatch.setattr(main, "process_admission", admission)
        subject = authorize(f"Bearer {user_token}", "execute").user_id

        with admission.slot(subject):
            response = self._post(client, user_token)

        assert response.status_code == 429
        assert "too many videos" in response.json()["error"]
        assert response.headers["Retry-After"]

    def test_the_slot_is_released_after_success_and_after_failure(
        self, client: Any, user_token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        admission = ProcessAdmission(max_total=1, max_per_user=1)
        monkeypatch.setattr(main, "process_admission", admission)

        patches = _pipeline_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            assert self._post(client, user_token).status_code == 201
        assert admission.in_flight() == 0

        with (
            patch("app.main.extract_audio", side_effect=ValueError("bad url")),
            patch("app.main.db.log_request", return_value=None),
        ):
            assert self._post(client, user_token).status_code == 400
        assert admission.in_flight() == 0

        # Both calls above were admitted, so a third is not refused for leakage.
        patches = _pipeline_patches()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            assert self._post(client, user_token).status_code == 201

    def test_other_endpoints_are_not_gated(
        self, client: Any, user_token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        admission = ProcessAdmission(max_total=1, max_per_user=1)
        monkeypatch.setattr(main, "process_admission", admission)

        with admission.slot("x"), patch("app.main.db.load_session", return_value=None):
            qa = client.post(
                "/qa",
                json={"session_id": "s", "question": "what?"},
                headers={"Authorization": f"Bearer {user_token}"},
            )
            health = client.get("/health")

        assert qa.status_code == 404
        assert health.status_code == 200


def test_process_cannot_starve_status_even_when_the_pool_is_busy(
    user_token: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three /process calls hold three of six threads; a fourth is refused at once
    and /status still gets a thread. With an unbounded /process the fourth would
    have taken a thread too, and so on until /status waited behind all of them."""
    monkeypatch.setattr(main, "process_admission", ProcessAdmission(max_total=3, max_per_user=3))
    started = threading.Semaphore(0)
    release = threading.Event()

    def slow_transcribe(_: bytes) -> str:
        started.release()
        release.wait(timeout=10)
        return "a transcript"

    headers = {"Authorization": f"Bearer {user_token}"}

    async def scenario() -> tuple[list[int], httpx.Response, httpx.Response]:
        # The default limiter belongs to this event loop, so this does not leak.
        anyio.to_thread.current_default_thread_limiter().total_tokens = 6
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            running = [
                asyncio.create_task(http.post("/process", json=_URL, headers=headers))
                for _ in range(3)
            ]
            for _ in range(3):
                assert await asyncio.to_thread(started.acquire, True, 10)

            refused = await asyncio.wait_for(http.post("/process", json=_URL, headers=headers), 5)
            status = await asyncio.wait_for(http.get("/status"), 5)

            release.set()
            finished = await asyncio.gather(*running)
            return [r.status_code for r in finished], refused, status

    with (
        patch("app.main.extract_audio", return_value=b"audio"),
        patch("app.main.transcribe", side_effect=slow_transcribe),
        patch(
            "app.main.summarize",
            return_value=SummaryResult(summary="s", highlights=["a", "b", "c"], usage=_USAGE),
        ),
        patch("app.main.db.save_session", return_value=None),
        patch("app.main.db.log_request", return_value=None),
        patch("app.main.db.is_reachable", return_value=False),
    ):
        finished, refused, status = asyncio.run(scenario())

    assert refused.status_code == 429
    assert status.status_code == 200
    assert finished == [201, 201, 201]
