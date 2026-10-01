"""Reading configuration from the environment.

WHY THIS FILE EXISTS

Every setting in this service used `os.environ.get(name, default)`, which only
falls back when the key is **absent**. `docker-compose.yml` passes variables
through as `FOO=${FOO:-}`, which does not leave the key absent — it sets it to
the empty string. So for every variable the compose file forwards but `.env`
does not define, the service read `""` instead of its default.

That was not theoretical. It put the container in a restart loop:

    File "/app/app/config.py", line 136, in <module>
      MAX_VIDEO_DURATION_S = int(os.environ.get("MAX_VIDEO_DURATION_S", 45 * 60))
    ValueError: invalid literal for int() with base 10: ''

The crash was the lucky outcome. The same bug on the string settings is silent,
and one of those is a security control — see
`test_a_blank_allowlist_does_not_disable_the_ssrf_control`.

No unit test could have caught this, because the unit suite sets a complete
environment. Only starting the real container with the real compose file did.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator

import pytest

from app import config


@pytest.fixture(autouse=True)
def _restore_config() -> Iterator[None]:
    """Some assertions reload `config`, whose module-level constants are read
    at import. Reload again afterwards so later tests see the real values."""
    yield
    importlib.reload(config)


# ── env_str ───────────────────────────────────────────────────────────────────


class TestEnvStr:
    def test_absent_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SOME_SETTING", raising=False)
        assert config.env_str("SOME_SETTING") is None

    def test_empty_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The case compose creates, and the one `os.environ.get` gets wrong."""
        monkeypatch.setenv("SOME_SETTING", "")
        assert config.env_str("SOME_SETTING") is None

    @pytest.mark.parametrize("blank", ["   ", "\t", "\n"])
    def test_whitespace_is_none(self, monkeypatch: pytest.MonkeyPatch, blank: str) -> None:
        monkeypatch.setenv("SOME_SETTING", blank)
        assert config.env_str("SOME_SETTING") is None

    def test_a_real_value_is_returned_stripped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOME_SETTING", "  a-value  ")
        assert config.env_str("SOME_SETTING") == "a-value"


# ── env_int ───────────────────────────────────────────────────────────────────


class TestEnvInt:
    def test_absent_uses_the_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SOME_LIMIT", raising=False)
        assert config.env_int("SOME_LIMIT", 42) == 42

    def test_empty_uses_the_default_rather_than_raising(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """This exact case crashed the container at import."""
        monkeypatch.setenv("SOME_LIMIT", "")
        assert config.env_int("SOME_LIMIT", 42) == 42

    def test_a_real_value_is_parsed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOME_LIMIT", "1234")
        assert config.env_int("SOME_LIMIT", 42) == 1234

    def test_a_malformed_value_is_reported_not_swallowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An operator who typed `96MB` should be told, not quietly given the
        default and left wondering why their limit had no effect."""
        monkeypatch.setenv("SOME_LIMIT", "96MB")

        with pytest.raises(ValueError, match="SOME_LIMIT"):
            config.env_int("SOME_LIMIT", 42)


# ── The settings that would have failed silently ──────────────────────────────


class TestBlankValuesFallBackToDefaults:
    def test_blank_groq_model_does_not_become_the_model_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`GROQ_MODEL=""` would have asked Groq for a model called `""`."""
        monkeypatch.setenv("GROQ_MODEL", "")
        assert config.model_id() == config.DEFAULT_MODEL

    def test_blank_whisper_model_falls_back_to_base(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("WHISPER_MODEL", "")
        assert config.whisper_model_id() == "base"

    def test_blank_whisper_cache_dir_is_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """None means "use Whisper's own default", not "look in the empty path"."""
        monkeypatch.setenv("WHISPER_CACHE_DIR", "")
        assert config.whisper_download_root() is None

    def test_a_blank_allowlist_does_not_disable_the_ssrf_control(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The most dangerous instance of this bug.

        `ALLOWED_VIDEO_HOSTS=""` split the empty string, filtered out the single
        blank element, and produced an empty frozenset. An empty allowlist
        rejects *every* URL — so `/process` would have refused legitimate
        YouTube links while every SSRF test still passed, because those only
        assert that hostile hosts are refused. A control that refuses
        everything is indistinguishable from one that works.
        """
        monkeypatch.setenv("ALLOWED_VIDEO_HOSTS", "")
        reloaded = importlib.reload(config)

        assert reloaded.ALLOWED_VIDEO_HOSTS, "blank allowlist must fall back, not empty out"
        assert "www.youtube.com" in reloaded.ALLOWED_VIDEO_HOSTS

    def test_an_explicit_allowlist_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ALLOWED_VIDEO_HOSTS", "vimeo.com, Player.Vimeo.com ")
        reloaded = importlib.reload(config)

        assert frozenset({"vimeo.com", "player.vimeo.com"}) == reloaded.ALLOWED_VIDEO_HOSTS
        # Replacing the list replaces it: YouTube is no longer allowed.
        assert "www.youtube.com" not in reloaded.ALLOWED_VIDEO_HOSTS

    def test_blank_integer_limits_use_their_documented_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """All four at once, because compose forwards all four."""
        for name in (
            "MAX_BODY_BYTES",
            "MAX_QUESTION_CHARS",
            "MAX_VIDEO_DURATION_S",
            "MAX_AUDIO_BYTES",
        ):
            monkeypatch.setenv(name, "")

        reloaded = importlib.reload(config)

        assert reloaded.MAX_BODY_BYTES == 64 * 1024
        assert reloaded.MAX_QUESTION_CHARS == 2_000
        assert reloaded.MAX_VIDEO_DURATION_S == 45 * 60
        assert reloaded.MAX_AUDIO_BYTES == 96 * 1024 * 1024

    def test_blank_base_url_falls_back_to_groq(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_BASE_URL", "")
        reloaded = importlib.reload(config)

        assert reloaded.GROQ_BASE_URL.startswith("https://api.groq.com")
