"""Audio extraction: cost ceilings, output selection, and error translation.

WHAT THESE REPLACE

The previous file mocked `tempfile.TemporaryDirectory` with a MagicMock, created
a second real directory by hand, and cleaned it up with an `shutil.rmtree` after
the asserts — so a failing assert leaked the directory. It also carried a
`_make_ydl_mock` helper that nothing called.

The fake here reads `outtmpl` out of the options it is constructed with and
writes into whatever directory the real `tempfile.TemporaryDirectory` made. That
is where real yt-dlp would write, so the production path — temp directory
lifecycle, file selection, size checks — runs for real and only the network is
simulated.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
import yt_dlp

from app.audio import AudioTooLargeError, _allowed_extractors, extract_audio

# ── fake yt-dlp ───────────────────────────────────────────────────────────────


def _ydl_factory(
    files: dict[str, bytes],
    *,
    duration: float | None = 60.0,
    is_live: bool = False,
    probe_type: str | None = "video",
    raise_max_downloads: bool = True,
    download_error: Exception | None = None,
    download_returns_none: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """A stand-in YoutubeDL class, plus a record of how it was called.

    The record is what makes "the duration cap runs before the download" an
    assertion rather than a hope.

    `raise_max_downloads` defaults to True because real yt-dlp does it: with
    `max_downloads=1` `process_info` ends in `check_max_downloads`, which raises
    `MaxDownloadsReached` once the one file is written, and `extract_info` lets
    it out. A fake that returned normally would pin a path production never takes.
    `probe_type=None` leaves `_type` out, as a plain video's info dict may.
    """
    calls: dict[str, Any] = {"probe": 0, "download": 0, "opts": None}

    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            calls["opts"] = opts
            self._dir = os.path.dirname(opts["outtmpl"])

        def __enter__(self) -> FakeYDL:
            return self

        # Returns None rather than False: a bool return type tells mypy the
        # manager might swallow exceptions, which this one must never do.
        def __exit__(self, *_: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = False) -> dict[str, Any] | None:
            if not download:
                calls["probe"] += 1
                info: dict[str, Any] = {"id": "abc123", "duration": duration, "is_live": is_live}
                if probe_type is not None:
                    info["_type"] = probe_type
                return info

            calls["download"] += 1
            if download_error is not None:
                raise download_error
            for name, content in files.items():
                with open(os.path.join(self._dir, name), "wb") as handle:
                    handle.write(content)
            if download_returns_none:
                return None
            if raise_max_downloads:
                raise yt_dlp.utils.MaxDownloadsReached("Maximum number of downloads reached")
            return {"id": "abc123", "duration": duration}

    return FakeYDL, calls


@pytest.fixture
def patch_ydl(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Install a fake YoutubeDL and hand back its call record."""

    def install(files: dict[str, bytes], **kwargs: Any) -> dict[str, Any]:
        fake, calls = _ydl_factory(files, **kwargs)
        monkeypatch.setattr("app.audio.yt_dlp.YoutubeDL", fake)
        return calls

    return install


# ── Happy path ────────────────────────────────────────────────────────────────


def test_returns_the_downloaded_audio_bytes(patch_ydl: Any) -> None:
    patch_ydl({"audio.mp3": b"ID3FAKEMP3DATA"})

    assert extract_audio("https://www.youtube.com/watch?v=abc123") == b"ID3FAKEMP3DATA"


def test_sets_options_that_bound_the_download(patch_ydl: Any) -> None:
    """A stalled connection and a playlist URL are both unbounded work."""
    calls = patch_ydl({"audio.mp3": b"data"})

    extract_audio("https://www.youtube.com/watch?v=abc123")

    opts = calls["opts"]
    assert opts["noplaylist"] is True
    assert opts["socket_timeout"] > 0
    assert opts["quiet"] is True


def test_options_bound_playlists_and_downloads(patch_ydl: Any) -> None:
    """`noplaylist` alone does nothing for a pure playlist or channel URL."""
    calls = patch_ydl({"audio.mp3": b"data"})

    extract_audio("https://www.youtube.com/watch?v=abc123")

    opts = calls["opts"]
    # Flat inside playlists: the probe lists, it does not extract every entry.
    assert opts["extract_flat"] == "in_playlist"
    assert opts["playlist_items"] == "1"
    assert opts["max_downloads"] == 1


def test_generic_extractor_is_not_allowed(patch_ydl: Any) -> None:
    """The generic extractor claims any http(s) URL, so it must not be loadable."""
    calls = patch_ydl({"audio.mp3": b"data"})

    extract_audio("https://www.youtube.com/watch?v=abc123")

    assert calls["opts"]["allowed_extractors"] == ["^youtube$"]


def test_allowed_extractors_are_anchored_names_and_never_generic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Tab:
        IE_NAME = "youtube:tab"

        @classmethod
        def suitable(cls, url: str) -> bool:
            return True

    class Other:
        IE_NAME = "vimeo"

        @classmethod
        def suitable(cls, url: str) -> bool:
            return False

    class Generic:
        IE_NAME = "generic"

        @classmethod
        def suitable(cls, url: str) -> bool:
            return True

    monkeypatch.setattr("app.audio.gen_extractor_classes", lambda: [Generic, Other, Tab])

    assert _allowed_extractors("https://www.youtube.com/@x") == ["^youtube:tab$"]


def test_a_tab_extractor_brings_in_its_sites_video_extractor_but_not_generic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`watch?v=...&list=...` is claimed by `youtube:tab`, which under `noplaylist`
    returns the single video as a `url` result for `youtube`. yt-dlp's
    `extract_info(ie_key=...)` only searches the allowed set, so `youtube` has to
    be in it or the URL a user copies out of a playlist fails."""

    def ie(name: str, suits: bool) -> Any:
        class Fake:
            IE_NAME = name

            @classmethod
            def suitable(cls, url: str) -> bool:
                return suits

        return Fake

    monkeypatch.setattr(
        "app.audio.gen_extractor_classes",
        lambda: [ie("Generic", True), ie("youtube", False), ie("youtube:tab", True)],
    )

    assert _allowed_extractors("https://www.youtube.com/watch?v=a&list=b") == [
        "^youtube$",
        "^youtube:tab$",
    ]


def test_url_no_site_extractor_claims_is_refused_before_yt_dlp(patch_ydl: Any) -> None:
    """With only `generic` left there is nothing safe to hand to yt-dlp."""
    calls = patch_ydl({"audio.mp3": b"data"})

    with pytest.raises(ValueError, match="extractor"):
        extract_audio("https://media.example.test/clip")

    assert calls["opts"] is None, "yt-dlp must not be constructed"


# ── Input validation ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("url", ["", None, 42, b"https://youtu.be/x"])
def test_rejects_unusable_urls(url: object) -> None:
    """Empty, None, int and bytes all raise before yt-dlp is constructed.

    Host validation is a separate concern and lives in `app/security.py`; this
    only covers values that are not a usable string at all.
    """
    with pytest.raises(ValueError):
        extract_audio(url)  # type: ignore[arg-type]


def test_empty_url_names_the_problem() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        extract_audio("")


# ── Cost ceilings ─────────────────────────────────────────────────────────────


def test_over_long_video_is_refused_before_downloading(patch_ydl: Any) -> None:
    """The point of the duration cap: an over-long video costs a probe, not a
    full transfer."""
    calls = patch_ydl({"audio.mp3": b"x" * 100}, duration=4 * 60 * 60)

    with pytest.raises(AudioTooLargeError, match="limit"):
        extract_audio("https://www.youtube.com/watch?v=long", max_duration_s=600)

    assert calls["probe"] == 1
    assert calls["download"] == 0, "the download must not start for an over-long video"


def test_duration_message_names_the_knob(patch_ydl: Any) -> None:
    patch_ydl({"audio.mp3": b"x"}, duration=7_200)

    with pytest.raises(AudioTooLargeError, match="MAX_VIDEO_DURATION_S"):
        extract_audio("https://www.youtube.com/watch?v=long", max_duration_s=60)


def test_video_at_the_limit_is_allowed(patch_ydl: Any) -> None:
    """A boundary worth pinning: the cap is a ceiling, not an exclusive bound."""
    patch_ydl({"audio.mp3": b"data"}, duration=600.0)

    assert extract_audio("https://www.youtube.com/watch?v=x", max_duration_s=600) == b"data"


@pytest.mark.parametrize("duration", [None, 0])
def test_unknown_duration_is_refused_before_downloading(
    patch_ydl: Any, duration: float | None
) -> None:
    """This used to download. The byte cap bounds one file, not the length of the
    recording or the Whisper time spent on it, so an unknown duration is refused."""
    calls = patch_ydl({"audio.mp3": b"data"}, duration=duration)

    with pytest.raises(AudioTooLargeError, match="no duration"):
        extract_audio("https://www.youtube.com/watch?v=live")

    assert calls["probe"] == 1
    assert calls["download"] == 0


@pytest.mark.parametrize("probe_type", ["playlist", "multi_video", "url", "url_transparent"])
def test_non_video_result_is_refused_before_downloading(patch_ydl: Any, probe_type: str) -> None:
    calls = patch_ydl({"audio.mp3": b"data"}, probe_type=probe_type)

    with pytest.raises(ValueError, match="single video"):
        extract_audio("https://www.youtube.com/playlist?list=PL123")

    assert calls["probe"] == 1
    assert calls["download"] == 0, "a playlist must never reach the download"


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/playlist?list=PLabc",
        "https://www.youtube.com/@somechannel/videos",
        "https://www.youtube.com/channel/UCabc",
    ],
)
def test_playlist_and_channel_urls_are_refused_not_expanded(patch_ydl: Any, url: str) -> None:
    """Pure playlist and channel URLs are not stopped by `noplaylist`."""
    calls = patch_ydl({"audio.mp3": b"data"}, probe_type="playlist", duration=None)

    with pytest.raises(ValueError, match="playlist or channel"):
        extract_audio(url)

    assert calls["download"] == 0


def test_missing_type_is_a_plain_video(patch_ydl: Any) -> None:
    """yt-dlp's own default: `info_dict.get('_type', 'video')`."""
    patch_ydl({"audio.mp3": b"data"}, probe_type=None)

    assert extract_audio("https://www.youtube.com/watch?v=x") == b"data"


def test_max_downloads_reached_is_the_success_path(patch_ydl: Any) -> None:
    calls = patch_ydl({"audio.mp3": b"data"}, raise_max_downloads=True)

    assert extract_audio("https://www.youtube.com/watch?v=x") == b"data"
    assert calls["download"] == 1


def test_normal_return_from_download_still_works(patch_ydl: Any) -> None:
    patch_ydl({"audio.mp3": b"data"}, raise_max_downloads=False)

    assert extract_audio("https://www.youtube.com/watch?v=x") == b"data"


def test_oversized_audio_is_refused_before_being_read(patch_ydl: Any) -> None:
    patch_ydl({"audio.mp3": b"x" * 5_000})

    with pytest.raises(AudioTooLargeError, match="MAX_AUDIO_BYTES"):
        extract_audio("https://www.youtube.com/watch?v=big", max_bytes=1_000)


def test_audio_at_the_byte_limit_is_allowed(patch_ydl: Any) -> None:
    patch_ydl({"audio.mp3": b"x" * 1_000})

    assert len(extract_audio("https://www.youtube.com/watch?v=x", max_bytes=1_000)) == 1_000


# ── Output selection ──────────────────────────────────────────────────────────


def test_prefers_the_converted_mp3_over_the_source_container(patch_ydl: Any) -> None:
    """The defect this pins: the old code returned whatever `os.listdir` yielded
    first, so when FFmpeg left the source beside the mp3 it was a coin flip
    between the audio Whisper should read and the one it should not."""
    patch_ydl(
        {
            # Deliberately larger, so "largest file" alone would pick the wrong one.
            "audio.webm": b"W" * 4_000,
            "audio.mp3": b"M" * 1_000,
        }
    )

    assert extract_audio("https://www.youtube.com/watch?v=x").startswith(b"M")


def test_picks_the_largest_file_when_there_is_no_mp3(patch_ydl: Any) -> None:
    """Thumbnails and metadata sidecars are small; the audio is not."""
    patch_ydl(
        {
            "audio.jpg": b"J" * 10,
            "audio.m4a": b"A" * 2_000,
            "audio.info.json": b"{}",
        }
    )

    assert extract_audio("https://www.youtube.com/watch?v=x").startswith(b"A")


def test_no_output_is_an_error(patch_ydl: Any) -> None:
    patch_ydl({})

    with pytest.raises(ValueError, match="no output"):
        extract_audio("https://www.youtube.com/watch?v=x")


def test_zero_byte_output_is_an_error_not_empty_bytes(patch_ydl: Any) -> None:
    """Returning b"" surfaced three steps later as "transcription produced no
    text", which named the wrong cause."""
    patch_ydl({"audio.mp3": b""})

    with pytest.raises(ValueError, match="empty file"):
        extract_audio("https://www.youtube.com/watch?v=x")


# ── Error translation ─────────────────────────────────────────────────────────


def test_download_error_becomes_value_error(patch_ydl: Any) -> None:
    patch_ydl({}, download_error=yt_dlp.utils.DownloadError("not found"))

    with pytest.raises(ValueError, match="Failed to download"):
        extract_audio("https://www.youtube.com/watch?v=invalid")


def test_extractor_error_becomes_value_error(patch_ydl: Any) -> None:
    patch_ydl({}, download_error=yt_dlp.utils.ExtractorError("unsupported"))

    with pytest.raises(ValueError, match="Invalid or unsupported"):
        extract_audio("https://www.youtube.com/watch?v=weird")


def test_missing_info_becomes_value_error(patch_ydl: Any) -> None:
    patch_ydl({"audio.mp3": b"data"}, download_returns_none=True, raise_max_downloads=False)

    with pytest.raises(ValueError, match="Could not retrieve video info"):
        extract_audio("https://www.youtube.com/watch?v=x")


def test_size_limit_error_is_a_value_error_subclass() -> None:
    """Callers that only catch ValueError keep working; `/process` catches the
    subclass first so it can answer 413 instead of 400."""
    assert issubclass(AudioTooLargeError, ValueError)


def test_live_stream_is_refused_before_downloading(patch_ydl: Any) -> None:
    """A live stream has no duration and no end, so only an up-front refusal bounds it."""
    calls = patch_ydl({"audio.mp3": b"data"}, duration=None, is_live=True)

    with pytest.raises(AudioTooLargeError, match="Live"):
        extract_audio("https://www.youtube.com/watch?v=live")

    assert calls["probe"] == 1
    assert calls["download"] == 0


def test_byte_ceiling_is_passed_to_yt_dlp(patch_ydl: Any) -> None:
    """Without `max_filesize` the whole file was on disk before the cap applied."""
    from app.audio import _ydl_options
    from app.config import MAX_AUDIO_BYTES

    assert _ydl_options("out.%(ext)s")["max_filesize"] == MAX_AUDIO_BYTES

    calls = patch_ydl({"audio.mp3": b"data"})
    extract_audio("https://www.youtube.com/watch?v=x", max_bytes=1_234)
    assert calls["opts"]["max_filesize"] == 1_234
