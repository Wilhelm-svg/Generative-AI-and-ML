"""Local Whisper transcription.

The previous version of this file mocked `tempfile.NamedTemporaryFile` with a
MagicMock, so the staging logic never ran — the test asserted that a mock
returned what the mock had been told to return. Only the expensive part is
mocked here: loading a Whisper model costs hundreds of megabytes and seconds of
CPU. The temporary file is real, which is what makes the cleanup guarantee
testable.

Three defects are pinned by name below. Every one of them shipped a
plausible-looking transcript rather than an error, which is why each gets a test
rather than a comment.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app import transcriber
from app.transcriber import transcribe

# ── helpers ───────────────────────────────────────────────────────────────────


def _model_returning(text: object) -> MagicMock:
    """A stand-in Whisper model whose transcribe() yields `text`."""
    model = MagicMock()
    model.transcribe = MagicMock(return_value={"text": text})
    return model


@pytest.fixture(autouse=True)
def _clear_model_cache() -> Iterator[None]:
    """The model cache is process-global; leaking it between tests hides bugs."""
    transcriber._models.clear()
    yield
    transcriber._models.clear()


@pytest.fixture
def temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point tempfile at an empty directory so a leaked file is detectable."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


# ── Happy path ────────────────────────────────────────────────────────────────


def test_returns_the_transcript() -> None:
    with patch.object(transcriber, "_get_model", return_value=_model_returning("Hello world.")):
        assert transcribe(b"FAKEAUDIO") == "Hello world."


def test_strips_surrounding_whitespace() -> None:
    with patch.object(transcriber, "_get_model", return_value=_model_returning("  spaced  ")):
        assert transcribe(b"FAKEAUDIO") == "spaced"


@given(text=st.text(alphabet=st.characters(codec="utf-8"), min_size=1, max_size=500))
@settings(
    max_examples=50,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
def test_property_result_is_always_a_nonempty_string(text: str) -> None:
    """For any audio Whisper can read, the result is a non-empty str.

    Whitespace-only text is excluded by `assume`, not by filtering the strategy:
    an all-whitespace transcript is a documented error, asserted separately.
    """
    if not text.strip():
        return

    with patch.object(transcriber, "_get_model", return_value=_model_returning(text)):
        result = transcribe(b"FAKEAUDIO")

    assert isinstance(result, str)
    assert result


# ── Failure paths ─────────────────────────────────────────────────────────────


def test_empty_audio_is_refused_before_loading_a_model() -> None:
    """Loading a model to discover there is nothing to transcribe wastes seconds."""
    with (
        patch.object(transcriber, "_get_model") as get_model,
        pytest.raises(RuntimeError, match="empty audio"),
    ):
        transcribe(b"")

    get_model.assert_not_called()


def test_whisper_failure_is_wrapped_and_chained() -> None:
    model = MagicMock()
    model.transcribe = MagicMock(side_effect=Exception("GPU OOM"))

    with (
        patch.object(transcriber, "_get_model", return_value=model),
        pytest.raises(RuntimeError, match="Transcription failed") as caught,
    ):
        transcribe(b"FAKEAUDIO")

    # Chained, not swallowed: the original cause stays diagnosable.
    assert isinstance(caught.value.__cause__, Exception)
    assert "GPU OOM" in str(caught.value.__cause__)


@pytest.mark.parametrize("empty", ["", "   ", "\n\t "])
def test_empty_transcript_is_an_error_not_an_empty_answer(empty: str) -> None:
    """Silence summarised into a confident empty summary is worse than a 500."""
    with (
        patch.object(transcriber, "_get_model", return_value=_model_returning(empty)),
        pytest.raises(RuntimeError, match="empty transcript"),
    ):
        transcribe(b"FAKEAUDIO")


def test_missing_text_key_is_an_error() -> None:
    model = MagicMock()
    model.transcribe = MagicMock(return_value={})

    with (
        patch.object(transcriber, "_get_model", return_value=model),
        pytest.raises(RuntimeError, match="empty transcript"),
    ):
        transcribe(b"FAKEAUDIO")


def test_none_text_does_not_reach_the_caller() -> None:
    """`.get("text", "")` returns None when the key exists and is None, and
    `None.strip()` is an AttributeError two frames away from here."""
    with (
        patch.object(transcriber, "_get_model", return_value=_model_returning(None)),
        pytest.raises(RuntimeError, match="empty transcript"),
    ):
        transcribe(b"FAKEAUDIO")


# ── Defect 1: the cache ignored the model name ────────────────────────────────


def test_model_cache_is_keyed_by_name() -> None:
    """`_get_model("base")` then `_get_model("medium")` used to return "base".

    No error, no warning — just a transcript from a model nobody asked for.
    """
    loaded: list[str] = []

    def fake_load(name: str) -> MagicMock:
        loaded.append(name)
        return _model_returning(name)

    with patch("app.transcriber.whisper.load_model", side_effect=fake_load):
        assert transcribe(b"AUDIO", model_name="base") == "base"
        assert transcribe(b"AUDIO", model_name="medium") == "medium"

    assert loaded == ["base", "medium"]


def test_model_is_loaded_once_per_name() -> None:
    """The caching the single global was there for, kept."""
    with patch("app.transcriber.whisper.load_model") as load_model:
        load_model.return_value = _model_returning("cached")

        transcribe(b"AUDIO", model_name="base")
        transcribe(b"AUDIO", model_name="base")

    assert load_model.call_count == 1


# ── Defect 2: the size was hardcoded ──────────────────────────────────────────


def test_default_size_comes_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_CACHE_DIR", raising=False)

    with patch("app.transcriber.whisper.load_model") as load_model:
        load_model.return_value = _model_returning("ok")
        transcribe(b"AUDIO")

    # "base" is what the root README advertises and what the coverage omit note
    # in pyproject.toml describes (~74M parameters).
    load_model.assert_called_once_with("base")


def test_size_is_overridable_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.delenv("WHISPER_CACHE_DIR", raising=False)

    with patch("app.transcriber.whisper.load_model") as load_model:
        load_model.return_value = _model_returning("ok")
        transcribe(b"AUDIO")

    load_model.assert_called_once_with("tiny")


# ── The weights are loaded from where the image put them ──────────────────────


def test_weights_are_loaded_from_the_configured_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Dockerfile pre-downloads `base` into /opt/models/whisper and sets
    WHISPER_CACHE_DIR to match.

    Whisper does not read that variable itself, so without this the runtime
    resolved `~/.cache/whisper` — a different directory, owned by `appuser` —
    and re-downloaded ~74MB inside the first request while the build-time copy
    sat unused. docker-compose then mounted a cache volume at a third path,
    `/root/.cache/whisper`, which the unprivileged process never touched.
    """
    monkeypatch.setenv("WHISPER_CACHE_DIR", "/opt/models/whisper")

    with patch("app.transcriber.whisper.load_model") as load_model:
        load_model.return_value = _model_returning("ok")
        transcribe(b"AUDIO")

    load_model.assert_called_once_with("base", download_root="/opt/models/whisper")


def test_whisper_default_cache_is_used_when_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset means Whisper's own default, not an empty path."""
    monkeypatch.delenv("WHISPER_CACHE_DIR", raising=False)

    with patch("app.transcriber.whisper.load_model") as load_model:
        load_model.return_value = _model_returning("ok")
        transcribe(b"AUDIO")

    load_model.assert_called_once_with("base")


# ── Defect 3: the staged audio file could leak ────────────────────────────────


def test_audio_is_staged_on_disk_for_whisper(temp_root: Path) -> None:
    """Whisper reads a path, so assert the bytes actually arrive at one."""
    seen: dict[str, bytes] = {}

    def capture(path: str) -> dict[str, str]:
        seen["bytes"] = Path(path).read_bytes()
        return {"text": "read it"}

    model = MagicMock()
    model.transcribe = MagicMock(side_effect=capture)

    with patch.object(transcriber, "_get_model", return_value=model):
        assert transcribe(b"ID3-REAL-AUDIO-BYTES") == "read it"

    assert seen["bytes"] == b"ID3-REAL-AUDIO-BYTES"


def test_staged_file_is_removed_on_success(temp_root: Path) -> None:
    with patch.object(transcriber, "_get_model", return_value=_model_returning("done")):
        transcribe(b"FAKEAUDIO")

    assert list(temp_root.iterdir()) == []


def test_staged_file_is_removed_when_transcription_fails(temp_root: Path) -> None:
    """The leak that mattered: a failure used to leave the audio on disk."""
    model = MagicMock()
    model.transcribe = MagicMock(side_effect=Exception("decode error"))

    with (
        patch.object(transcriber, "_get_model", return_value=model),
        pytest.raises(RuntimeError),
    ):
        transcribe(b"FAKEAUDIO")

    assert list(temp_root.iterdir()) == []


def test_already_deleted_staged_file_does_not_mask_the_real_error(temp_root: Path) -> None:
    """Cleanup must not raise over its own success.

    If Whisper (or anything else) removes the file first, an unguarded `finally`
    would raise FileNotFoundError and replace the genuine failure with a
    misleading one.
    """

    def delete_then_fail(path: str) -> dict[str, str]:
        os.unlink(path)
        raise Exception("decode error")

    model = MagicMock()
    model.transcribe = MagicMock(side_effect=delete_then_fail)

    with (
        patch.object(transcriber, "_get_model", return_value=model),
        pytest.raises(RuntimeError, match="Transcription failed"),
    ):
        transcribe(b"FAKEAUDIO")

    assert list(temp_root.iterdir()) == []
