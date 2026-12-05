"""Blocking work must not run on the event loop.

`/process` downloads a video, runs Whisper and calls an LLM, all synchronously.
Declared `async def`, one request froze the loop and `/health` stalled behind it.
These tests pin the fix: the handlers are plain `def` (so Starlette runs them in
its threadpool), and the Whisper cache and concurrency bound hold under threads.

`TestClient` gives every request its own event loop, so it cannot observe a
frozen loop. The in-flight test drives the ASGI app through one shared loop
instead, which is the situation a real server is in.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app import main, transcriber
from app.models import SummaryResult, Usage

_USAGE = Usage(model="openai/gpt-oss-120b", tokens_in=1, tokens_out=1, cost_usd=0.0)


@pytest.fixture(autouse=True)
def _clear_model_cache() -> Iterator[None]:
    transcriber._models.clear()
    yield
    transcriber._models.clear()


@pytest.mark.parametrize("handler", [main.process_video, main.qa, main.status, main.telemetry])
def test_blocking_handlers_are_not_coroutines(handler: Any) -> None:
    assert not inspect.iscoroutinefunction(handler)


def test_health_answers_while_process_is_in_flight(user_token: str) -> None:
    started = threading.Event()
    release = threading.Event()
    timed_out: list[bool] = []

    def slow_transcribe(_: bytes) -> str:
        started.set()
        # If the event loop were blocked here, nothing could set `release`.
        timed_out.append(not release.wait(timeout=5))
        return "a transcript"

    async def scenario() -> int:
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            slow = asyncio.create_task(
                http.post(
                    "/process",
                    json={"url": "https://www.youtube.com/watch?v=x"},
                    headers={"Authorization": f"Bearer {user_token}"},
                )
            )
            await asyncio.to_thread(started.wait, 5)
            health = await asyncio.wait_for(http.get("/health"), timeout=3)
            release.set()
            response = await slow
            assert health.status_code == 200
            return response.status_code

    with (
        patch("app.main.extract_audio", return_value=b"audio"),
        patch("app.main.transcribe", side_effect=slow_transcribe),
        patch(
            "app.main.summarize",
            return_value=SummaryResult(summary="s", highlights=["a", "b", "c"], usage=_USAGE),
        ),
        patch("app.main.db.save_session", return_value=None),
        patch("app.main.db.log_request", return_value=None),
    ):
        status_code = asyncio.run(scenario())

    assert status_code == 201
    assert timed_out == [False], "/health did not answer until the slow request gave up"


def test_get_model_loads_once_under_concurrent_calls() -> None:
    loads: list[str] = []

    def slow_load(name: str, **_: Any) -> MagicMock:
        loads.append(name)
        time.sleep(0.05)
        return MagicMock()

    barrier = threading.Barrier(8)
    seen: list[Any] = []

    def worker() -> None:
        barrier.wait()
        seen.append(transcriber._get_model("base"))

    with patch("app.transcriber.whisper.load_model", side_effect=slow_load):
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert loads == ["base"]
    assert len({id(model) for model in seen}) == 1


def test_concurrent_transcriptions_are_bounded() -> None:
    lock = threading.Lock()
    running = 0
    peak = 0

    def slow_transcribe(_: str) -> dict[str, str]:
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.05)
        with lock:
            running -= 1
        return {"text": "hello"}

    model = MagicMock()
    model.transcribe = slow_transcribe

    with patch.object(transcriber, "_get_model", return_value=model):
        threads = [threading.Thread(target=transcriber.transcribe, args=(b"x",)) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert 1 <= peak <= 2
