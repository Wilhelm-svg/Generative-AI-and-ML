"""Configuration, read from the environment once.

WHY THIS EXISTS

The model id used to be a string literal repeated in three files —
`summarizer.py`, `qa.py`, and again inside the `/telemetry` response — and that
literal was `llama-3.3-70b-versatile`, which Groq has decommissioned. It returns
404 `model_not_found`. The root README already documented the platform standard as
`openai/gpt-oss-120b` overridable with `GROQ_MODEL`, so this service contradicted
its own documentation in three places at once.

A literal in three files is three places to miss. One overridable constant is one.
"""

from __future__ import annotations

import os

# ── Reading the environment safely ────────────────────────────────────────────


def env_str(name: str) -> str | None:
    """The variable's value, or None when it is unset **or blank**.

    WHY THIS EXISTS, AND WHY IT IS NOT PEDANTRY

    `os.environ.get(name, default)` only falls back to `default` when the key is
    *absent*. docker-compose's `FOO=${FOO:-}` does not leave the key absent — it
    sets it to the empty string. So for every variable the compose file passes
    through but `.env` does not define, every `get(name, default)` in this
    service returned `""` rather than the default.

    That is not a subtle degradation. It took the container down in a restart
    loop at import time:

        File "/app/app/config.py", line 136, in <module>
          MAX_VIDEO_DURATION_S = int(os.environ.get("MAX_VIDEO_DURATION_S", 45 * 60))
        ValueError: invalid literal for int() with base 10: ''

    And the failures that did not crash were worse, because they were silent:
    `GROQ_MODEL=""` would have asked Groq for a model named `""`, and
    `ALLOWED_VIDEO_HOSTS=""` would have produced an *empty allowlist* — which
    rejects every URL, so the SSRF control would have looked like it was working
    perfectly while actually having stopped doing its job.

    The value is also stripped, for the same reason `main._required_env` strips:
    a variable that expanded to nothing but kept its surrounding whitespace is a
    common compose mistake and is not a configured value.
    """
    value = os.environ.get(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def env_int(name: str, default: int) -> int:
    """An integer setting, falling back when unset, blank, or not a number.

    A malformed number is reported rather than swallowed: an operator who typed
    `MAX_AUDIO_BYTES=96MB` should be told, not quietly given the default and
    left wondering why their limit had no effect.
    """
    raw = env_str(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be an integer — received {raw!r}. "
            f"Unset it to use the default of {default}."
        ) from exc


# ── Model ─────────────────────────────────────────────────────────────────────

# `openai/gpt-oss-120b` matches the other four services. Overridable because the
# lesson of the retired model is that provider catalogues change without warning
# and a hardcoded id turns that into a code change.
DEFAULT_MODEL = "openai/gpt-oss-120b"

GROQ_BASE_URL = env_str("GROQ_BASE_URL") or "https://api.groq.com/openai/v1"


def model_id() -> str:
    """The model this service actually asks for.

    Read at call time rather than import time so tests can set it without
    reimporting the module, and so a restart is enough to change it.
    """
    return env_str("GROQ_MODEL") or DEFAULT_MODEL


# ── Transcription ─────────────────────────────────────────────────────────────

# Whisper size, named once for the same reason the Groq model is. This had gone
# three ways at once: `transcriber.py` hardcoded "small", its own docstring said
# the default was "base", and the root README advertised "Whisper-base (local),
# 74M parameters". Only one of the three could be true.
#
# "base" is the one kept, because it is the figure already published and the
# service has to run on a CPU container: base is 74M parameters, small is 244M —
# roughly 3x the memory and the time for an accuracy gain nobody here measured.
# Overridable for anyone who has the hardware to spend on it.
DEFAULT_WHISPER_MODEL = "base"


# ── Q&A context budget ────────────────────────────────────────────────────────

# Context windows from Groq's model pages (console.groq.com/docs/model/<id>):
# both gpt-oss models list "CONTEXT WINDOW 131,072" and "MAX OUTPUT TOKENS
# 65,536". A model that is not listed gets a deliberately small default, so an
# unknown model falls to retrieval rather than being sent a prompt it may refuse.
_CONTEXT_WINDOWS: dict[str, int] = {
    "openai/gpt-oss-120b": 131_072,
    "openai/gpt-oss-20b": 131_072,
}
DEFAULT_CONTEXT_WINDOW_TOKENS = 8_192

# Tokens reserved for everything in the prompt that is not the transcript: the
# system prompt (~300), the fence and instructions (~150), and a question of up
# to MAX_QUESTION_CHARS (2,000 chars, ~700 tokens at 3 chars per token).
QA_PROMPT_ALLOWANCE_TOKENS = 1_500

# `max_completion_tokens` for /qa. On a reasoning model this bounds the reasoning
# and the answer together (see `llm.completion_text`), and 512 was small enough
# for the reasoning alone to use all of it. Answers are short, so the headroom is
# for thinking and costs nothing when unused.
QA_MAX_COMPLETION_TOKENS = env_int("QA_MAX_COMPLETION_TOKENS", 4_096)


# `max_completion_tokens` for the summary. Same reasoning as above: a reasoning
# model's thinking counts against it, and a summary is up to 200 words plus seven
# highlights, so 4,096 leaves room for both.
SUMMARY_MAX_COMPLETION_TOKENS = env_int("SUMMARY_MAX_COMPLETION_TOKENS", 4_096)


def context_window_tokens(model: str) -> int:
    """The context window /qa budgets against for `model`.

    `QA_CONTEXT_WINDOW_TOKENS` overrides the table. It exists for a model that is
    not listed and for a provider tier whose per-request token limit is lower than
    the model's window; either way the operator, not a guess, sets the number.
    """
    return env_int("QA_CONTEXT_WINDOW_TOKENS", _CONTEXT_WINDOWS.get(model, 0)) or (
        DEFAULT_CONTEXT_WINDOW_TOKENS
    )


def supports_reasoning_effort(model: str) -> bool:
    """Whether Groq accepts `reasoning_effort` for this model.

    Groq's `reasoning_effort` parameter documents per-model value sets and says
    "Values outside a model's supported set are rejected with a 400". The two
    gpt-oss models accept low, medium and high (default medium). Anything else
    is not sent the parameter, because a 400 here would take /qa down for an
    operator who set `GROQ_MODEL` to a model that has no such knob.
    """
    return model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


def whisper_model_id() -> str:
    """The Whisper size this service loads."""
    return env_str("WHISPER_MODEL") or DEFAULT_WHISPER_MODEL


def whisper_download_root() -> str | None:
    """Where Whisper should look for, and cache, its weights.

    This exists because three places disagreed about it.

    The Dockerfile pre-downloads `base` at build time into
    `/opt/models/whisper` and sets `WHISPER_CACHE_DIR` to match, with a comment
    explaining that the first transcription should not pay a ~74MB download
    inside the request. But `WHISPER_CACHE_DIR` is not a variable Whisper reads:
    `whisper.load_model(name)` with no `download_root` resolves
    `~/.cache/whisper`. The container runs as `appuser`, so that is
    `/home/appuser/.cache/whisper` — not the directory the build populated. The
    weights were therefore downloaded twice: once into the image, where they
    were never read, and again on the first request.

    Meanwhile docker-compose mounted a cache volume at `/root/.cache/whisper`,
    which is a third path that nothing uses, because the process is not root.

    Reading the variable here and passing it to `load_model` is what makes the
    build-time download actually count. Returns None when unset, which gives
    Whisper's own default.
    """
    return env_str("WHISPER_CACHE_DIR")


# ── Pricing, for honest cost attribution ──────────────────────────────────────

# USD per million tokens, matching shared/observability.ts so a cost reported by
# this service is comparable with one reported by the Node services.
#
# Only models whose price is actually known are listed. An unknown model reports
# `cost_usd = NULL` rather than 0, because "not measured" and "measured as free"
# are different claims and the previous /telemetry made them look identical.
_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
}


def is_priced_model(model: str) -> bool:
    return model in _PRICES_PER_MTOK


def compute_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float | None:
    """Cost in USD, or None when the model's price is not known.

    Returning None rather than 0.0 is the whole point. The previous /telemetry
    hardcoded `costUsd: 0.0` for every record, which made the pipeline look free —
    and a spend report that always reads zero is worse than no spend report,
    because it gets believed.
    """
    price = _PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    in_rate, out_rate = price
    return (tokens_in / 1_000_000) * in_rate + (tokens_out / 1_000_000) * out_rate


# ── Request limits ────────────────────────────────────────────────────────────

# A transcript Q&A body is small; a megabyte of JSON is not a legitimate request.
MAX_BODY_BYTES = env_int("MAX_BODY_BYTES", 64 * 1024)

# Unbounded question length meant unbounded prompt cost per request.
MAX_QUESTION_CHARS = env_int("MAX_QUESTION_CHARS", 2_000)

# ── Video limits ──────────────────────────────────────────────────────────────
#
# `/process` had no bound of any kind on what it would accept. Adding
# authentication fixed who could call it; it did not fix what one call could
# cost. A three-hour upload is a multi-hundred-megabyte download, read into
# memory in one `f.read()`, then transcribed by Whisper on CPU at roughly
# real-time, then summarised as a prompt billed per token. One request.
#
# `/qa` already had MAX_QUESTION_CHARS for exactly this reason. These are the
# same control on the far more expensive endpoint.
#
# The duration cap is enforced from the metadata probe *before* downloading, so
# an over-long video costs one cheap API call rather than the whole transfer.
MAX_VIDEO_DURATION_S = env_int("MAX_VIDEO_DURATION_S", 45 * 60)

# Checked against the file on disk before it is read into memory. A video that
# reports no duration still cannot blow the process up.
MAX_AUDIO_BYTES = env_int("MAX_AUDIO_BYTES", 96 * 1024 * 1024)

# ── Admission control for /process ────────────────────────────────────────────
#
# See `app/admission.py` for the reasoning and the arithmetic. In short: sync
# handlers share anyio's default limiter of 40 threads, and `/process` holds one
# for minutes, so it is capped well below the pool.
THREADPOOL_THREADS = 40
PROCESS_MAX_CONCURRENT = env_int("PROCESS_MAX_CONCURRENT", 8)
PROCESS_MAX_PER_USER = env_int("PROCESS_MAX_PER_USER", 2)
# Sent as `Retry-After` on a 429. A /process call takes minutes, so retrying in
# a second would only be refused again.
PROCESS_RETRY_AFTER_S = env_int("PROCESS_RETRY_AFTER_S", 30)

# A refused configuration rather than a clamped one: an operator who set 30 should
# be told it cannot be honoured, not left believing /process has 30 slots while
# /qa quietly starves.
if not 1 <= PROCESS_MAX_CONCURRENT <= THREADPOOL_THREADS // 2:
    raise ValueError(
        f"PROCESS_MAX_CONCURRENT must be between 1 and {THREADPOOL_THREADS // 2} "
        f"(half the {THREADPOOL_THREADS}-thread pool, so /qa and /status keep the rest) "
        f"— received {PROCESS_MAX_CONCURRENT}."
    )
if not 1 <= PROCESS_MAX_PER_USER <= PROCESS_MAX_CONCURRENT:
    raise ValueError(
        f"PROCESS_MAX_PER_USER must be between 1 and PROCESS_MAX_CONCURRENT "
        f"({PROCESS_MAX_CONCURRENT}) — received {PROCESS_MAX_PER_USER}."
    )

# ── Egress allowlist ──────────────────────────────────────────────────────────

# `extract_audio` used to receive whatever URL the caller sent and hand it
# straight to yt-dlp. yt-dlp will happily fetch a file:// path or an internal
# address, so an unauthenticated POST was a server-side request forgery primitive
# pointed at anything the container could reach, including cloud metadata.
#
# An allowlist of hosts is the control. It is deliberately a list of exact
# hostnames rather than a substring match, because `youtube.com.evil.test`
# contains "youtube.com".
DEFAULT_VIDEO_HOSTS = "youtube.com,www.youtube.com,m.youtube.com,youtu.be,www.youtu.be"

# `env_str` rather than `os.environ.get(..., default)` matters most here of
# anywhere in this file. With `ALLOWED_VIDEO_HOSTS=""` — which is what compose
# produces for a variable `.env` does not set — the old expression split the
# empty string, filtered out the one blank element, and produced an **empty
# frozenset**. An empty allowlist rejects every URL, so `/process` would have
# answered 400 for legitimate YouTube links while the SSRF tests still passed,
# because they only assert that bad hosts are refused. A control that refuses
# everything looks identical to a control that works.
ALLOWED_VIDEO_HOSTS = frozenset(
    host.strip().lower()
    for host in (env_str("ALLOWED_VIDEO_HOSTS") or DEFAULT_VIDEO_HOSTS).split(",")
    if host.strip()
)
