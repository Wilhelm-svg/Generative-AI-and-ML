"""Audio extraction from allowlisted video URLs, via yt-dlp.

WHY THIS EXISTS IN THIS SHAPE

The host allowlist that stops this being a request-forgery primitive lives in
`app/security.py` and runs before anything here. This module assumes the URL has
already been through it.

Four defects fixed here (the fourth is at the bottom of this docstring):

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

4. A URL THAT WAS NOT ONE VIDEO. `noplaylist` only decides what a URL does when it
   names a video *and* a playlist (`--no-playlist`: "Download only the video, if
   the URL refers to a video and a playlist"). A pure playlist or channel URL is
   not affected, so the probe resolved every entry and `download=True` then
   fetched every one: one request, unbounded transfers, each past a duration
   check that only ever looked at the first result. A missing duration was also
   waved through on the strength of the byte cap, which is a bound on one file
   and says nothing about how many files there are. Now:

   * the probe is flat inside playlists (`extract_flat="in_playlist"`, "Do not
     process inside playlist/multi_video") and asks for one entry
     (`playlist_items="1"`), so a playlist costs one listing page, not N
     extractions;
   * anything whose `_type` is not a single video is refused, as is a video with
     no usable duration;
   * `max_downloads=1` is the backstop if a playlist ever reaches the download;
   * `allowed_extractors` (the API name for `--use-extractors`) names only the
     extractors that match this URL, with `generic` removed. The generic
     extractor accepts any http(s) URL and follows whatever media it finds there,
     which is how a host on the allowlist could still redirect a fetch elsewhere.

   References: yt-dlp `YoutubeDL.py` (the option docstring for `extract_flat`,
   `allowed_extractors`, `max_downloads`, `playlist_items`; `process_info`'s
   `check_max_downloads`; `add_default_info_extractors`) and `options.py`
   (`--no-playlist`, `--max-downloads`, `--use-extractors`, dest
   `allowed_extractors`).
"""

from __future__ import annotations

import os
import re
import tempfile
from typing import Any

import yt_dlp
from yt_dlp.extractor import gen_extractor_classes

from app.config import MAX_AUDIO_BYTES, MAX_VIDEO_DURATION_S, env_int

_PREFERRED_CODEC = "mp3"


class AudioTooLargeError(ValueError):
    """The video is longer, or its audio larger, than the configured limit.

    A subclass of ValueError so existing callers that catch ValueError keep
    working, but distinguishable so `/process` can report "too large" as a limit
    the caller exceeded rather than as a URL it got wrong.
    """


def _allowed_extractors(url: str) -> list[str]:
    """Anchored regexes for the extractors that can handle `url`, never `generic`.

    `allowed_extractors` takes regexes matched against lower-cased extractor
    names (`add_default_info_extractors` uses `use_regex=True`), so each name is
    escaped and anchored: `youtube` must not also admit `youtube:tab` by prefix
    or `youtubewatchlater` by accident. The list is derived from the URL rather
    than hardcoded to YouTube because `ALLOWED_VIDEO_HOSTS` is configurable, and
    a hardcoded list would silently refuse whatever host an operator added.

    An empty result means no site-specific extractor claims the URL. That is
    refused here, because an empty list handed to yt-dlp is "no extractors" and
    the failure would surface as a download error naming no cause.
    """
    known = {
        name for ie in gen_extractor_classes() if (name := str(ie.IE_NAME).lower()) != "generic"
    }
    matched = {
        str(ie.IE_NAME).lower()
        for ie in gen_extractor_classes()
        if str(ie.IE_NAME).lower() != "generic" and ie.suitable(url)
    }
    if not matched:
        raise ValueError("No supported site extractor handles that URL.")
    # A site's tab extractor claims a `watch?v=...&list=...` URL and, under
    # `noplaylist`, hands the single video back as a `url` result for the site's
    # own extractor. `extract_info(ie_key=...)` only looks in the allowed set, so
    # without that extractor the one URL a user copies from a playlist fails with
    # "no suitable InfoExtractor". The parent (`youtube` for `youtube:tab`) is
    # added; `generic` still is not.
    matched |= {name.split(":", 1)[0] for name in matched} & known
    return [f"^{re.escape(name)}$" for name in sorted(matched)]


def _ydl_options(
    output_template: str,
    max_bytes: int = MAX_AUDIO_BYTES,
    extractors: list[str] | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        # Without this a stalled connection holds the request open indefinitely.
        "socket_timeout": env_int("YTDLP_SOCKET_TIMEOUT_S", 30),
        # Only decides a URL that names a video AND a playlist. A pure playlist
        # or channel URL ignores it, which is why the next three exist.
        "noplaylist": True,
        # Do not resolve entries inside a playlist, and list only the first, so
        # the probe of a playlist or channel is one listing rather than N
        # extractions. Top-level redirects (`url` results) are still resolved,
        # which `extract_flat=True` would not do.
        "extract_flat": "in_playlist",
        "playlist_items": "1",
        # Backstop: yt-dlp raises MaxDownloadsReached once one file is done.
        "max_downloads": 1,
        # Stops the transfer at the ceiling instead of after it.
        "max_filesize": max_bytes,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": _PREFERRED_CODEC,
                "preferredquality": "128",
            }
        ],
    }
    if extractors is not None:
        # The Python-API name for `--use-extractors`.
        options["allowed_extractors"] = extractors
    return options


def _duration_seconds(info: dict[str, Any] | None) -> float | None:
    """Duration from a yt-dlp info dict, if it reports one usably.

    Live streams report no duration, or zero. Unknown is refused by the caller:
    the byte cap bounds one file, not the length of the recording.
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
        ydl_opts = _ydl_options(output_template, byte_ceiling, _allowed_extractors(url))

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Probe first. This is the whole point of the duration cap: an
                # over-long video must cost a metadata call, not a full transfer.
                probe = ydl.extract_info(url, download=False)
                if not isinstance(probe, dict):
                    raise ValueError(f"Could not retrieve video info for URL: {url}")
                # A missing `_type` means a plain video: `process_info` asserts
                # `info_dict.get('_type', 'video') == 'video'`. Anything else is
                # a playlist, a multi-video page or an unresolved URL result.
                if probe.get("_type", "video") != "video":
                    raise ValueError(
                        "That URL is a playlist or channel; submit the URL of a single video."
                    )
                if probe.get("is_live"):
                    # A live stream has no end, so neither ceiling can hold.
                    raise AudioTooLargeError(
                        "Live streams cannot be processed; the video must have a fixed length."
                    )
                duration = _duration_seconds(probe)
                if duration is None:
                    # Unknown length cannot be checked against the ceiling, and
                    # the byte cap only bounds the file, not the work around it.
                    raise AudioTooLargeError(
                        "The video reports no duration, so it cannot be checked "
                        "against MAX_VIDEO_DURATION_S."
                    )
                if duration > duration_ceiling:
                    raise AudioTooLargeError(
                        f"Video is {int(duration)}s long; the limit is "
                        f"{duration_ceiling}s. Set MAX_VIDEO_DURATION_S to change it."
                    )

                try:
                    info = ydl.extract_info(url, download=True)
                except yt_dlp.utils.MaxDownloadsReached:
                    # `max_downloads=1` raises once the single allowed file is
                    # on disk (`process_info` ends in `check_max_downloads`), and
                    # `extract_info` does not swallow it the way `download()`
                    # does. It is the success path here, not a failure.
                    info = probe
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
