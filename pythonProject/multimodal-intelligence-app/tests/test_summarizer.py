"""Summariser contract: what it accepts, what it refuses, and what it reports.

WHAT THESE REPLACE

The previous file had two hypothesis property tests that could not fail. Each
generated a summary of ≤200 words, fed it to a mocked client, and asserted the
result had ≤200 words — a property guaranteed by the generator, not by the code.
The same shape as asserting the length of an array literal declared two lines
above, which is one of the things the cross-service contract suite was rewritten
to remove.

What is actually worth asserting is the opposite: that `summarize` *refuses* model
output which violates the contract. A model that returns eight highlights, or
prose instead of JSON, must fail loudly rather than pass something malformed to a
caller.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from app.llm import ModelConfigurationError, ModelUnavailableError


def _completion(
    payload: object,
    *,
    tokens_in: int = 120,
    tokens_out: int = 60,
    finish_reason: str = "stop",
) -> MagicMock:
    message = MagicMock()
    message.content = payload if isinstance(payload, str) else json.dumps(payload)
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason
    response = MagicMock()
    response.choices = [choice]
    response.usage = MagicMock(prompt_tokens=tokens_in, completion_tokens=tokens_out)
    return response


@contextlib.contextmanager
def _patched(response: MagicMock | Exception) -> Iterator[MagicMock]:
    """Patch the Groq client that summarizer holds in its own namespace.

    A generator context manager rather than a bare `return patch(...)` so the
    helper is fully typed under `mypy --strict` — `patch()` returns
    `_patch[MagicMock | AsyncMock]`, which is awkward to annotate and was simply
    left unannotated before. Yielding the client also lets a caller assert on how
    it was called instead of rebuilding the patch by hand.
    """
    client = MagicMock()
    if isinstance(response, Exception):
        client.chat.completions.create.side_effect = response
    else:
        client.chat.completions.create.return_value = response
    with patch("app.summarizer.client", return_value=client):
        yield client


class TestAccepts:
    def test_returns_summary_highlights_and_measured_usage(self) -> None:
        from app.summarizer import summarize

        with _patched(_completion({"summary": "A talk.", "highlights": ["a", "b", "c"]})):
            result = summarize("a transcript")

        assert result.summary == "A talk."
        assert result.highlights == ["a", "b", "c"]
        assert result.usage is not None
        assert result.usage.tokens_in == 120
        assert result.usage.tokens_out == 60
        # Measured, not a literal. /telemetry used to hardcode zeros.
        assert result.usage.cost_usd is not None
        assert result.usage.cost_usd > 0

    def test_asks_for_the_configured_model_not_a_hardcoded_one(self) -> None:
        from app.summarizer import summarize

        client = MagicMock()
        client.chat.completions.create.return_value = _completion(
            {"summary": "s", "highlights": ["a", "b", "c"]}
        )
        with (
            patch("app.summarizer.client", return_value=client),
            patch.dict("os.environ", {"GROQ_MODEL": "openai/gpt-oss-20b"}),
        ):
            summarize("a transcript")

        requested = client.chat.completions.create.call_args.kwargs["model"]
        assert requested == "openai/gpt-oss-20b"
        assert "llama-3" not in requested

    def test_is_deterministic_by_configuration(self) -> None:
        """The same transcript should summarise the same way twice."""
        from app.summarizer import summarize

        client = MagicMock()
        client.chat.completions.create.return_value = _completion(
            {"summary": "s", "highlights": ["a", "b", "c"]}
        )
        with patch("app.summarizer.client", return_value=client):
            summarize("a transcript")

        assert client.chat.completions.create.call_args.kwargs["temperature"] == 0

    def test_bounds_the_completion_and_pins_reasoning_effort_on_gpt_oss(self) -> None:
        from app.config import SUMMARY_MAX_COMPLETION_TOKENS
        from app.summarizer import summarize

        payload = {"summary": "s", "highlights": ["a", "b", "c"]}
        with (
            _patched(_completion(payload)) as client,
            patch.dict("os.environ", {"GROQ_MODEL": "openai/gpt-oss-20b"}),
        ):
            summarize("a transcript")

        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["max_completion_tokens"] == SUMMARY_MAX_COMPLETION_TOKENS
        assert kwargs["extra_body"] == {"reasoning_effort": "medium"}

    def test_does_not_send_reasoning_effort_to_a_model_without_it(self) -> None:
        from app.summarizer import summarize

        payload = {"summary": "s", "highlights": ["a", "b", "c"]}
        with (
            _patched(_completion(payload)) as client,
            patch.dict("os.environ", {"GROQ_MODEL": "llama-3.1-8b-instant"}),
        ):
            summarize("a transcript")

        assert client.chat.completions.create.call_args.kwargs["extra_body"] is None


class TestRefuses:
    @pytest.mark.parametrize("highlight_count", [0, 1, 2, 8, 20])
    def test_rejects_highlight_counts_outside_three_to_seven(self, highlight_count: int) -> None:
        """The contract is 3–7. A model that breaks it must not slip through."""
        from app.summarizer import summarize

        payload = {"summary": "s", "highlights": ["h"] * highlight_count}
        with _patched(_completion(payload)), pytest.raises(RuntimeError, match="highlights"):
            summarize("a transcript")

    def test_rejects_non_json(self) -> None:
        from app.summarizer import summarize

        with (
            _patched(_completion("I'm afraid I can't do that.")),
            pytest.raises(RuntimeError, match="invalid JSON"),
        ):
            summarize("a transcript")

    def test_a_length_finish_is_reported_as_truncation_not_bad_json(self) -> None:
        """JSON cut off mid-string used to read "invalid JSON", blaming the
        model's formatting for what was the token limit."""
        from app.llm import ModelIncompleteError
        from app.summarizer import summarize

        truncated = '{"summary": "The talk covers", "highl'
        with (
            _patched(_completion(truncated, finish_reason="length")),
            pytest.raises(ModelIncompleteError, match="tokens"),
        ):
            summarize("a transcript")

    def test_a_length_finish_is_refused_even_when_the_json_parses(self) -> None:
        from app.llm import ModelIncompleteError
        from app.summarizer import summarize

        payload = {"summary": "s", "highlights": ["a", "b", "c"]}
        with (
            _patched(_completion(payload, finish_reason="length")),
            pytest.raises(ModelIncompleteError),
        ):
            summarize("a transcript")

    def test_empty_content_is_reported_as_empty(self) -> None:
        from app.llm import ModelIncompleteError
        from app.summarizer import summarize

        with _patched(_completion("")), pytest.raises(ModelIncompleteError, match="empty"):
            summarize("a transcript")

    def test_rejects_empty_summary(self) -> None:
        from app.summarizer import summarize

        with (
            _patched(_completion({"summary": "   ", "highlights": ["a", "b", "c"]})),
            pytest.raises(RuntimeError, match="empty summary"),
        ):
            summarize("a transcript")

    def test_rejects_highlights_that_are_not_a_list(self) -> None:
        from app.summarizer import summarize

        with (
            _patched(_completion({"summary": "s", "highlights": "a, b, c"})),
            pytest.raises(RuntimeError),
        ):
            summarize("a transcript")

    @pytest.mark.parametrize("transcript", ["", "   ", "\n\t"])
    def test_rejects_empty_transcript_without_calling_the_model(self, transcript: str) -> None:
        from app.summarizer import summarize

        client = MagicMock()
        with patch("app.summarizer.client", return_value=client), pytest.raises(RuntimeError):
            summarize(transcript)
        client.chat.completions.create.assert_not_called()

    @given(
        highlights=st.lists(st.text(min_size=1, max_size=20), min_size=8, max_size=30),
    )
    @settings(max_examples=25, suppress_health_check=[HealthCheck.too_slow])
    def test_property_any_overlong_highlight_list_is_refused(self, highlights: list[str]) -> None:
        """The property worth generating: too many highlights always raises.

        Contrast with what this file used to do, which generated a valid list and
        asserted it was valid.
        """
        from app.summarizer import summarize

        payload = {"summary": "s", "highlights": highlights}
        with _patched(_completion(payload)), pytest.raises(RuntimeError):
            summarize("a transcript")


class TestErrorTaxonomy:
    def test_404_is_a_configuration_error_naming_the_env_var(self) -> None:
        """A retired model id must not be reported as a transient outage.

        The automation system was pinned to a decommissioned model and retried the
        resulting 404 three times per job, which delayed the only useful signal.
        """
        from app.summarizer import summarize

        failure = Exception("model_not_found")
        failure.status_code = 404  # type: ignore[attr-defined]
        with _patched(failure), pytest.raises(ModelConfigurationError, match="GROQ_MODEL"):
            summarize("a transcript")

    def test_429_is_transient(self) -> None:
        from app.summarizer import summarize

        failure = Exception("slow down")
        failure.status_code = 429  # type: ignore[attr-defined]
        with _patched(failure), pytest.raises(ModelUnavailableError):
            summarize("a transcript")

    def test_401_is_a_configuration_error(self) -> None:
        from app.summarizer import summarize

        failure = Exception("bad key")
        failure.status_code = 401  # type: ignore[attr-defined]
        with _patched(failure), pytest.raises(ModelConfigurationError, match="GROQ_API_KEY"):
            summarize("a transcript")
