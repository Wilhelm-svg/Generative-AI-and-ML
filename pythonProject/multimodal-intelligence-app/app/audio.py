"""Audio extraction from allowlisted video URLs, via yt-dlp.

WHY THIS EXISTS IN THIS SHAPE

The host allowlist that stops this being a request-forgery primitive lives in
`app/security.py` and runs before anything here. This module assumes the URL has
already been through it.

Three defects fixed here:

1. NO BOUND ON COST. `extract_audio` would download a video of any length and
   read all of it into memory with a single `f.read()`. The caller then paid for
   Whisper over the whole thing and a summarisation prompt sized to the result.
   `/qa` has capped its question length since it was written, for precisely this
   reason; the far more expensive endpoint had nothing. Duration is now checked
   against `MAX_VIDEO_DURATION_S` from the metadata probe, before the transfer
   starts, and the file size against `MAX_AUDIO_BYTES` before the read.

2. NON-DETERMINISTIC OUTPUT SELECTION. The old code returned the first entry
   `os.listdir` happened to yield. Directory order is arbitrary, and when
   FFmpeg's post-processor leaves the source container beside the converted mp3
   that is a coin flip between the audio Whisper should read and the one it
   should not. Selection is now explicit: the preferred codec first, then the
   largest remaining file.

3. A SILENT EMPTY RESULT. `if os.path.isfile(...)` plus `return f.read()` would
   happily return `b""` for a zero-byte file, and the caller's only check was
   that transcription produced no text — reported as a transcription failure,
   several steps away from the empty download that actually caused it.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import yt_dlp

from app.config import MAX_AUDIO_BYTES, MAX_VIDEO_DURATION_S, env_int

_PREFERRED_CODEC = "mp3"


class AudioTooLargeError(ValueError):
    """The video is longer, or its audio larger, than the configured limit.

    A subclass of ValueError so existing callers that catch ValueError keep
    working, but distinguishable so `/process` can report "too large" as a limit
    the caller exceeded rather than as a URL it got wrong.
    """


def _ydl_options(output_template: str, max_bytes: int = MAX_AUDIO_BYTES) -> dict[str, Any]:
    return {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        # Without this a stalled connection holds the request open indefinitely.
        "socket_timeout": env_int("YTDLP_SOCKET_TIMEOUT_S", 30),
        # A playlist URL would otherwise download every entry in it.
        "noplaylist": True,
        # Stops the transfer at the ceiling instead of after it. Videos with no
        # reported duration get past the duration check, so this is their bound.
        "max_filesize": max_bytes,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": _PREFERRED_CODEC,
                "preferredquality": "128",
            }
        ],
    }


def _duration_seconds(info: dict[str, Any] | None) -> float | None:
    """Duration from a yt-dlp info dict, if it reports one usably.

    Live streams report no duration, or zero. Treating "unknown" as "fine" is
    what the byte cap is for.
    """
    if not isinstance(info, dict):
        return None
    raw = info.get("duration")
    if isinstance(raw, int | float) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return None


def _select_audio_file(tmpdir: str) -> str | None:
    """The file in `tmpdir` that Whisper should read.

    Preferred codec wins; otherwise the largest file, which is the audio rather
    than any thumbnail or metadata sidecar left behind.
    """
    candidates = [
        os.path.join(tmpdir, name)
        for name in os.listdir(tmpdir)
        if os.path.isfile(os.path.join(tmpdir, name))
    ]
    if not candidates:
        return None

    preferred = [path for path in candidates if path.endswith(f".{_PREFERRED_CODEC}")]
    pool = preferred or candidates
    return max(pool, key=os.path.getsize)


def extract_audio(
    url: str,
    *,
    max_duration_s: int | None = None,
    max_bytes: int | None = None,
) -> bytes:
    """Download the audio track of a video and return it as bytes.

    Args:
        url: A video URL that has already passed `security.validate_video_url`.
        max_duration_s: Duration ceiling. Defaults to `MAX_VIDEO_DURATION_S`.
        max_bytes: Size ceiling for the downloaded audio. Defaults to
            `MAX_AUDIO_BYTES`.

    Returns:
        Raw audio bytes (mp3 when FFmpeg's post-processor ran).

    Raises:
        AudioTooLargeError: The video exceeds the duration or size ceiling.
        ValueError: The URL is unusable, inaccessible, or produced no audio.
    """
    if not url or not isinstance(url, str):
        raise ValueError("URL must be a non-empty string.")

    duration_ceiling = MAX_VIDEO_DURATION_S if max_duration_s is None else max_duration_s
    byte_ceiling = MAX_AUDIO_BYTES if max_bytes is None else max_bytes

    with tempfile.TemporaryDirectory() as tmpdir:
        output_template = os.path.join(tmpdir, "audio.%(ext)s")
        ydl_opts = _ydl_options(output_template, byte_ceiling)

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Probe first. This is the whole point of the duration cap: an
                # over-long video must cost a metadata call, not a full transfer.
                probe = ydl.extract_info(url, download=False)
                if isinstance(probe, dict) and probe.get("is_live"):
                    # A live stream has no end, so neither ceiling can hold.
                    raise AudioTooLargeError(
                        "Live streams cannot be processed; the video must have a fixed length."
                    )
                duration = _duration_seconds(probe)
                if duration is not None and duration > duration_ceiling:
                    raise AudioTooLargeError(
                        f"Video is {int(duration)}s long; the limit is "
                        f"{duration_ceiling}s. Set MAX_VIDEO_DURATION_S to change it."
                    )

                info = ydl.extract_info(url, download=True)
                if info is None:
                    raise ValueError(f"Could not retrieve video info for URL: {url}")
        except AudioTooLargeError:
            raise
        except yt_dlp.utils.DownloadError as exc:
            raise ValueError(f"Failed to download audio from '{url}': {exc}") from exc
        except yt_dlp.utils.ExtractorError as exc:
            raise ValueError(f"Invalid or unsupported URL '{url}': {exc}") from exc

        path = _select_audio_file(tmpdir)
        if path is None:
            raise ValueError(f"Audio extraction produced no output for URL: {url}")

        size = os.path.getsize(path)
        if size > byte_ceiling:
            # Checked before the read, so the memory is never spent.
            raise AudioTooLargeError(
                f"Extracted audio is {size} bytes; the limit is {byte_ceiling}. "
                f"Set MAX_AUDIO_BYTES to change it."
            )
        if size == 0:
            # Returning b"" here surfaced three steps later as "transcription
            # produced no text", which named the wrong cause.
            raise ValueError(f"Audio extraction produced an empty file for URL: {url}")

        with open(path, "rb") as handle:
            return handle.read()
