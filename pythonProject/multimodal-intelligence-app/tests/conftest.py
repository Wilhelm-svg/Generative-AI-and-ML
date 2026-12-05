"""Pytest configuration.

Two jobs: stub the heavy optional dependencies so the suite runs without a ~2GB
torch install, and supply the environment the app needs so importing it does not
fail.

That second job used to be impossible. `app/main.py` called `sys.exit(1)` at import
time when `GROQ_API_KEY` or `DATABASE_URL` were unset, and the CI job set neither —
so pytest could not even collect the suite. Configuration validation now happens in
the FastAPI lifespan, which is just as loud for a real deployment and leaves the
module importable.
"""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest


def _stub_module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    sys.modules[name] = module
    return module


# ── Environment ───────────────────────────────────────────────────────────────
# A fixed test key, not a bypass mode. The service refuses to start without these,
# and a test suite that exercised a "no key needed" path would be testing a code
# path that does not ship.
#
# DATABASE_URL points at a database that is not there on purpose: the unit suite
# asserts how the service behaves when persistence fails, and the integration suite
# overrides it with a real one.
import os  # noqa: E402  (must follow the stub helper definition)

os.environ.setdefault("GROQ_API_KEY", "test-key-not-a-real-credential")
os.environ.setdefault("JWT_SECRET", "test-secret-do-not-use-outside-tests")
os.environ.setdefault("DATABASE_URL", "postgresql://unused:unused@127.0.0.1:1/unused")
# Keep the demo token issuer available to the suite regardless of APP_ENV.
os.environ.setdefault("ENABLE_DEMO_TOKEN_ENDPOINT", "true")


# ── Heavy optional dependencies ───────────────────────────────────────────────

if "whisper" not in sys.modules:
    whisper_stub = _stub_module("whisper")
    whisper_stub.Whisper = type("Whisper", (), {})  # type: ignore[attr-defined]
    whisper_stub.load_model = MagicMock(return_value=MagicMock())  # type: ignore[attr-defined]

if "yt_dlp" not in sys.modules:
    yt_dlp_stub = _stub_module("yt_dlp")

    class _DownloadError(Exception):
        pass

    class _ExtractorError(Exception):
        pass

    class _MaxDownloadsReached(Exception):
        pass

    utils = types.ModuleType("yt_dlp.utils")
    utils.DownloadError = _DownloadError  # type: ignore[attr-defined]
    utils.ExtractorError = _ExtractorError  # type: ignore[attr-defined]
    utils.MaxDownloadsReached = _MaxDownloadsReached  # type: ignore[attr-defined]
    sys.modules["yt_dlp.utils"] = utils
    yt_dlp_stub.utils = utils  # type: ignore[attr-defined]
    yt_dlp_stub.YoutubeDL = MagicMock()  # type: ignore[attr-defined]

    class _YoutubeIE:
        """The shape of a site extractor: a name and a URL predicate."""

        IE_NAME = "youtube"

        @classmethod
        def suitable(cls, url: str) -> bool:
            return "youtube.com/" in url or "youtu.be/" in url

    class _GenericIE:
        """Claims every URL, as the real generic extractor does."""

        IE_NAME = "generic"

        @classmethod
        def suitable(cls, url: str) -> bool:
            return True

    extractor = types.ModuleType("yt_dlp.extractor")
    extractor.gen_extractor_classes = lambda: [_YoutubeIE, _GenericIE]  # type: ignore[attr-defined]
    sys.modules["yt_dlp.extractor"] = extractor
    yt_dlp_stub.extractor = extractor  # type: ignore[attr-defined]


@pytest.fixture
def client() -> Any:
    """A TestClient with the lifespan suppressed.

    The lifespan validates configuration and would otherwise try to reach the
    unreachable DATABASE_URL on every test module. Routes are what is under test
    here; startup validation is covered directly in `test_startup.py`.
    """
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)


@pytest.fixture
def admin_token() -> str:
    from app.auth import generate_token

    token, _ = generate_token("test-admin", "admin")
    return token


@pytest.fixture
def user_token() -> str:
    from app.auth import generate_token

    token, _ = generate_token("test-user", "user")
    return token


@pytest.fixture
def readonly_token() -> str:
    from app.auth import generate_token

    token, _ = generate_token("test-readonly", "readonly")
    return token
