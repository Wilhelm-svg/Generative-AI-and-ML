"""Speech-to-text transcription using OpenAI Whisper, run locally.

WHY THIS EXISTS

Transcription is the one step in this pipeline that does not call a hosted API.
Audio never leaves the container and there is no per-minute charge, which is the
trade the root README records: slower on CPU, free and private.

Three defects fixed here, all of them the quiet kind:

1. THE MODEL CACHE IGNORED THE MODEL NAME. `_get_model` cached into a single
   global and returned it on every later call regardless of the name requested,
   so `_get_model("base")` followed by `_get_model("medium")` handed back
   "base" — with no error, and a transcript that looked perfectly normal. The
   cache is now keyed by name.

2. THE SIZE WAS HARDCODED, AND WRONG IN TWO PLACES. The literal was "small"
   while this module's own docstring said "base" and the root README advertised
   "Whisper-base (local), 74M parameters". It now comes from
   `config.whisper_model_id()`, so there is one answer and it is overridable.

3. A TEMPORARY FILE COULD LEAK. Whisper reads from a path, not from bytes, so
   the audio has to be staged on disk. The old code created the file with
   `delete=False` and only then entered the `try` that unlinked it: a failure
   while writing left the audio sitting in the temp directory. Creation and
   cleanup are now in the same `try`/`finally`, so the file is removed on every
   path out of the function — including the ones that raise.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from typing import Any

import whisper

from app.config import whisper_download_root, whisper_model_id

# Keyed by model name. Whisper models are hundreds of megabytes and take seconds
# to load, so loading once per process matters; loading the *wrong* one matters
# more, which is what the previous single-slot cache did.
_models: dict[str, Any] = {}

# `/process` runs in the threadpool, so several requests can reach this module at
# once. The lock makes the load happen once per name; the semaphore keeps two
# CPU-bound Whisper runs from competing for the same cores and memory.
_models_lock = threading.Lock()
_transcribe_slots = threading.BoundedSemaphore(2)


def _get_model(model_name: str) -> Any:
    """Lazy-load and cache the Whisper model of the given size.

    `download_root` is passed explicitly. Without it Whisper resolves
    `~/.cache/whisper`, which is not where the Dockerfile puts the weights it
    pre-downloads — see `config.whisper_download_root`.
    """
    model = _models.get(model_name)
    if model is None:
        with _models_lock:
            # Re-checked under the lock: another thread may have finished the
            # load while this one waited.
            model = _models.get(model_name)
            if model is None:
                root = whisper_download_root()
                model = (
                    whisper.load_model(model_name, download_root=root)
                    if root
                    else whisper.load_model(model_name)
                )
                _models[model_name] = model
    return model


def transcribe(audio: bytes, model_name: str | None = None) -> str:
    """Convert audio bytes to a plain-text transcript.

    Args:
        audio: Raw audio bytes (mp3, wav, m4a — whatever FFmpeg can open).
        model_name: Whisper size. Defaults to `config.whisper_model_id()`,
            which is "base" unless `WHISPER_MODEL` says otherwise.

    Returns:
        The transcript, stripped, guaranteed non-empty.

    Raises:
        RuntimeError: Empty input, an empty transcript, or any underlying
            failure. The cause is chained rather than swallowed.
    """
    if not audio:
        raise RuntimeError("Cannot transcribe empty audio bytes.")

    size = model_name or whisper_model_id()

    try:
        model = _get_model(size)

        # Whisper takes a path, so the bytes have to land on disk first. The
        # descriptor is opened and closed before transcribing: Whisper reopens
        # the path itself, and leaving our own handle open breaks on Windows.
        fd, tmp_path = tempfile.mkstemp(suffix=".mp3")
        try:
            with os.fdopen(fd, "wb") as staged:
                staged.write(audio)
            with _transcribe_slots:
                result = model.transcribe(tmp_path)
        finally:
            # Already-gone is success, not an error worth masking the real one.
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)

        # `result` is typed as containing Any, so the text is coerced explicitly.
        # Without the `str()` this function returns Any while claiming to return
        # str, which is the kind of hole that lets a None reach a caller that
        # only ever calls string methods on it.
        text = str(result.get("text") or "").strip()
        if not text:
            raise RuntimeError("Whisper returned an empty transcript.")
        return text

    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Transcription failed: {exc}") from exc
