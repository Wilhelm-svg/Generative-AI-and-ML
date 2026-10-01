"""Shared Groq client construction, usage extraction and error taxonomy.

WHY THIS EXISTS

`summarizer.py` and `qa.py` each built their own client, each hardcoded the same
retired model id, and neither looked at `response.usage` — so no caller could know
what a request cost. Both also wrapped every failure in a single
`RuntimeError(f"... failed: {exc}")`, which erases the distinction between "the
provider is briefly unavailable" and "the model id does not exist".

That distinction is the one that matters operationally. The automation system was
pinned to a decommissioned model and retried the resulting 404 three times per job
before failing, which delayed the only useful signal — an operator needs to be told
to fix `GROQ_MODEL`, not to wait.
"""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from app.config import GROQ_BASE_URL, compute_cost_usd, model_id
from app.models import Usage


class ModelUnavailableError(RuntimeError):
    """Transient: the provider is rate limiting or briefly down. Worth retrying."""


class ModelConfigurationError(RuntimeError):
    """Permanent: the model id or the API key is wrong. Retrying cannot help.

    Raised for 401, 403 and 404. A retired model id returns 404
    `model_not_found`, and the message names `GROQ_MODEL` so the reader knows
    which knob to turn.
    """


def client(api_key: str | None = None) -> OpenAI:
    import os

    return OpenAI(
        api_key=api_key if api_key is not None else os.environ.get("GROQ_API_KEY", ""),
        base_url=GROQ_BASE_URL,
    )


def usage_from(response: Any, model: str) -> Usage:
    """Read token counts off a completion, defaulting to 0 when absent.

    Zero here is honest: it means the provider reported no usage for this call.
    It is written to the request log as zero and `/telemetry` shows it as zero,
    which is different from the previous behaviour of showing zero unconditionally.
    """
    raw = getattr(response, "usage", None)
    tokens_in = int(getattr(raw, "prompt_tokens", 0) or 0)
    tokens_out = int(getattr(raw, "completion_tokens", 0) or 0)
    return Usage(
        model=model,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=compute_cost_usd(model, tokens_in, tokens_out),
    )


def classify_error(exc: Exception) -> RuntimeError:
    """Map a provider exception onto the retryable/permanent split."""
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)

    if status in (401, 403):
        return ModelConfigurationError("Groq rejected the API key. Check GROQ_API_KEY.")
    if status == 404:
        return ModelConfigurationError(
            f"Groq does not recognise model '{model_id()}'. It may have been "
            f"decommissioned — check GROQ_MODEL against GET /openai/v1/models."
        )
    if status == 429:
        return ModelUnavailableError("Groq rate limit reached; retry shortly.")
    return ModelUnavailableError("The language model is temporarily unavailable.")
