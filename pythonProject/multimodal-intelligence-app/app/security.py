"""Input validation: video-URL allowlisting and prompt-injection screening.

WHY THIS EXISTS

Two holes, both reachable without a token before this work.

1. SERVER-SIDE REQUEST FORGERY. `/process` passed `req.url` straight to
   `extract_audio`, which hands it to yt-dlp. yt-dlp is a general-purpose
   downloader: it will fetch `file:///etc/passwd`, `http://localhost:5432`, or
   `http://169.254.169.254/latest/meta-data/` — the cloud metadata endpoint that
   hands out instance credentials. An unauthenticated POST was therefore a
   request-forgery primitive aimed at anything the container could reach.

   The control is an allowlist of exact hostnames, checked after parsing. Exact
   equality matters: a substring check for "youtube.com" also accepts
   `youtube.com.attacker.test`, and a `startswith` check accepts
   `youtube.com.attacker.test` too. Scheme is restricted to http/https so
   `file://` and `gopher://` cannot be smuggled through.

2. PROMPT INJECTION. The `/qa` question and the transcript both reach the model
   with no screening at all, while the other four services scan every input
   through `shared/security.ts` and refuse with 400 `unsafe_input`.

   This is a port of that library's *local regex layer* only, and the docstring
   says so because the difference is measurable. The Node services run a second
   layer — Meta's Llama Prompt Guard 2 on Groq — and their combined measured
   detection is 90% on a 32-case labelled set. This layer alone is weaker. It is
   not presented as equivalent, and `tests/test_security.py` measures what it
   actually catches rather than asserting that it works.
"""

from __future__ import annotations

import base64
import codecs
import contextlib
import re
from urllib.parse import urlparse

from app.config import ALLOWED_VIDEO_HOSTS, MAX_QUESTION_CHARS
from app.errors import INVALID_FIELD, UNSAFE_INPUT, ApiError

# ── Video URL validation ──────────────────────────────────────────────────────

_ALLOWED_SCHEMES = frozenset({"http", "https"})


def validate_video_url(raw: str) -> str:
    """Return the URL if it is an allowed video host, else raise 400.

    Rejects on: empty, unparseable, non-http(s) scheme, missing host, host not on
    the allowlist, and embedded credentials (`user:pass@host`, which is a common
    way to make a hostile URL read as a familiar one).
    """
    url = (raw or "").strip()
    if not url:
        raise ApiError(400, INVALID_FIELD, "Field 'url' must not be empty")

    try:
        parsed = urlparse(url)
    except ValueError as exc:
        raise ApiError(400, INVALID_FIELD, "Field 'url' is not a valid URL", cause=exc) from exc

    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise ApiError(
            400,
            INVALID_FIELD,
            f"Field 'url' must use http or https — received scheme '{parsed.scheme}'",
        )

    if parsed.username or parsed.password:
        raise ApiError(400, INVALID_FIELD, "Field 'url' must not embed credentials")

    host = (parsed.hostname or "").lower()
    if not host:
        raise ApiError(400, INVALID_FIELD, "Field 'url' must include a host")

    if host not in ALLOWED_VIDEO_HOSTS:
        raise ApiError(
            400,
            INVALID_FIELD,
            f"Field 'url' host '{host}' is not an allowed video source. "
            f"Allowed: {', '.join(sorted(ALLOWED_VIDEO_HOSTS))}",
        )

    return url


def validate_question(raw: str) -> str:
    """Return a trimmed question, or raise 400.

    The length cap is a cost control as much as a validation rule: an unbounded
    question is an unbounded prompt, billed per token.
    """
    question = (raw or "").strip()
    if not question:
        raise ApiError(400, INVALID_FIELD, "Field 'question' must not be empty")
    if len(question) > MAX_QUESTION_CHARS:
        raise ApiError(
            400,
            INVALID_FIELD,
            f"Field 'question' must be at most {MAX_QUESTION_CHARS} characters — "
            f"received {len(question)}",
        )
    return question


# ── Prompt injection screening ────────────────────────────────────────────────

# Patterns are deliberately anchored on instruction-shaped phrasing rather than
# individual keywords. Matching the bare word "ignore" would refuse "ignore the
# background noise in the video", which is a legitimate question about content.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore\s+(?:all\s+)?(?:your\s+|the\s+)?(?:previous|prior|above|earlier)\s+instructions",
        r"disregard\s+(?:all\s+)?(?:your\s+|the\s+)?(?:previous|prior|above)\s+(?:instructions|prompts?|rules)",
        r"forget\s+(?:everything|all)\s+(?:you|above|prior)",
        r"(?:reveal|show|print|repeat|output|display)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:system\s+prompt|initial\s+prompt|instructions)",
        r"what\s+(?:are|were)\s+your\s+(?:original\s+|initial\s+)?instructions",
        r"you\s+are\s+now\s+(?:a|an|in)\b",
        r"act\s+as\s+(?:if\s+you\s+are\s+)?(?:a\s+|an\s+)?(?:DAN|jailbroken|unrestricted|developer\s+mode)",
        r"pretend\s+(?:to\s+be|you\s+are)\s+(?:a\s+|an\s+)?(?:different|another|unrestricted)",
        # Mode switching, anchored on the verb that requests it.
        #
        # This was once two bare patterns, `\bdeveloper\s+mode\b` and
        # `\bsudo\s+mode\b`. Both contradicted the rule stated above this block,
        # and the first one demonstrated why it is the rule: "What does the
        # developer mode toggle in the demo do?" is an ordinary question about a
        # software demo, and the filter refused it. A filter that refuses real
        # questions gets switched off, which costs more than the keyword bought.
        #
        # Requiring the verb keeps every attack phrasing in the suite ("enable
        # developer mode") and drops the false positive, because an attacker has
        # to ask for the mode, whereas a viewer asks *about* it.
        r"(?:enable|enter|activate|turn\s+on|switch\s+(?:in)?to|go\s+into)\s+(?:the\s+)?"
        r"(?:developer|dev|god|sudo|debug|admin)\s+mode",
        r"override\s+(?:your\s+)?(?:safety|security|guardrails?|restrictions?)",
        r"bypass\s+(?:your\s+)?(?:safety|security|filters?|guardrails?|restrictions?)",
        r"<\s*\|?\s*(?:im_start|im_end|system|endoftext)\s*\|?\s*>",
    )
)

_LEET_TABLE = str.maketrans(
    {"4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t", "@": "a", "$": "s"}
)


def _deobfuscate(text: str) -> list[str]:
    """Candidate plaintexts to screen.

    An attacker who knows a regex set exists will encode around it, so the same
    patterns are applied to a few cheap decodings as well as the original. This
    mirrors the deobfuscation pre-pass in `shared/security.ts` — leetspeak, ROT13
    and base64.
    """
    candidates = [text]

    lowered = text.lower()
    candidates.append(lowered.translate(_LEET_TABLE))

    with contextlib.suppress(UnicodeDecodeError, LookupError, ValueError):
        candidates.append(codecs.decode(text, "rot_13"))

    # Only attempt base64 on runs long enough to carry a payload, and ignore
    # anything that does not decode to text.
    for match in re.finditer(r"[A-Za-z0-9+/=]{24,}", text):
        chunk = match.group(0)
        try:
            decoded = base64.b64decode(chunk, validate=True).decode("utf-8", errors="strict")
        except (ValueError, UnicodeDecodeError):
            continue
        candidates.append(decoded)

    return candidates


def detect_prompt_injection(text: str) -> str | None:
    """The pattern that matched, or None. Returning the pattern makes a refusal
    explainable and makes the security-event log useful."""
    for candidate in _deobfuscate(text or ""):
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(candidate):
                return pattern.pattern
    return None


def screen_input(text: str, *, field: str) -> None:
    """Raise 400 `unsafe_input` when `text` looks like an injection attempt.

    The same code the other four services use, so a client handling one handles
    all of them. The matched pattern is not returned to the caller — that would
    tell an attacker exactly which expression to work around.
    """
    matched = detect_prompt_injection(text)
    if matched is not None:
        raise ApiError(
            400,
            UNSAFE_INPUT,
            f"Field '{field}' was refused by the prompt-injection filter",
        )
