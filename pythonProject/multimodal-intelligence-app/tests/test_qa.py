"""Q&A engine: chunking, retrieval, the NOT_FOUND contract and usage reporting."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.config import (
    DEFAULT_CONTEXT_WINDOW_TOKENS,
    QA_MAX_COMPLETION_TOKENS,
    QA_PROMPT_ALLOWANCE_TOKENS,
)
from app.llm import ModelIncompleteError
from app.models import QAResponse, Usage
from app.qa import _chunk_text, _vector_search, answer, transcript_budget_tokens

_USAGE = Usage(model="openai/gpt-oss-120b", tokens_in=90, tokens_out=30, cost_usd=0.00004)


def _completion(
    text: str | None, *, tokens_in: int = 90, tokens_out: int = 30, finish_reason: str = "stop"
) -> MagicMock:
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message = message
    choice.finish_reason = finish_reason
    response = MagicMock()
    response.choices = [choice]
    response.usage = MagicMock(prompt_tokens=tokens_in, completion_tokens=tokens_out)
    return response


@contextlib.contextmanager
def _patched(text: str | None, *, finish_reason: str = "stop") -> Iterator[MagicMock]:
    """Patch the Groq client with one that answers `text`.

    A generator context manager so it types under `mypy --strict`; `patch()`
    returns `_patch[MagicMock | AsyncMock]`, which is why this was unannotated.
    """
    client = MagicMock()
    client.chat.completions.create.return_value = _completion(text, finish_reason=finish_reason)
    with patch("app.qa.client", return_value=client):
        yield client


def _prompt(client: MagicMock) -> str:
    """The user message the model was actually sent."""
    return str(client.chat.completions.create.call_args.kwargs["messages"][1]["content"])


class TestChunking:
    def test_short_text_is_one_chunk(self) -> None:
        text = "a short transcript"
        assert _chunk_text(text, chunk_size=500) == [text]

    def test_long_text_splits_on_the_word_boundary(self) -> None:
        words = ["word"] * 1_200
        chunks = _chunk_text(" ".join(words), chunk_size=500)
        assert len(chunks) == 3
        assert all(len(chunk.split()) <= 500 for chunk in chunks)
        # No words lost or duplicated.
        assert sum(len(chunk.split()) for chunk in chunks) == 1_200

    def test_empty_text_is_no_chunks(self) -> None:
        assert _chunk_text("") == []
        assert _chunk_text("   ") == []


class TestVectorSearch:
    def test_top_k_is_a_parameter(self) -> None:
        """It used to be a module constant while the suite passed `top_k=2`.

        That call raised TypeError on every run, so the test never failed — it
        errored, which is a test nobody reads.
        """
        chunks = ["python was created by guido", "the eiffel tower is in paris"]
        assert len(_vector_search("who made python?", chunks, top_k=1)) == 1

    def test_returns_at_most_top_k(self) -> None:
        chunks = [f"chunk number {i}" for i in range(10)]
        assert len(_vector_search("chunk", chunks, top_k=3)) == 3

    def test_empty_chunks_returns_empty(self) -> None:
        assert _vector_search("anything", []) == []

    def test_does_not_lose_chunks_it_returns(self) -> None:
        chunks = ["alpha text", "beta text", "gamma text"]
        for chunk in _vector_search("text", chunks, top_k=2):
            assert chunk in chunks


class TestAnswer:
    def test_returns_answer_and_measured_usage(self) -> None:
        with _patched("It is about Python."):
            result = answer("what is it about?", "a transcript about python")
        assert result.found is True
        assert result.answer == "It is about Python."
        assert result.usage is not None
        assert result.usage.tokens_in == 90
        assert result.usage.cost_usd is not None

    def test_not_found_sentinel_becomes_found_false(self) -> None:
        """The model is instructed to answer NOT_FOUND when the transcript lacks it.

        Reporting that as a normal answer would be the service inventing content.
        """
        with _patched("NOT_FOUND"):
            result = answer("what is the stock price?", "a cooking video transcript")
        assert result.found is False
        assert "not available" in result.answer

    @pytest.mark.parametrize(
        "reply",
        [
            "NOT_FOUND",
            "NOT_FOUND.",
            "**NOT_FOUND**",
            "not_found",
            "  `NOT_FOUND`\n",
            '"NOT_FOUND"',
            "NOT_FOUND!!",
        ],
    )
    def test_not_found_is_matched_after_normalising_punctuation_and_case(self, reply: str) -> None:
        """The exact-match version reported each of these as a found answer whose
        text was the sentinel itself."""
        with _patched(reply):
            result = answer("what is the stock price?", "a cooking video transcript")
        assert result.found is False
        assert "not available" in result.answer

    @pytest.mark.parametrize(
        "reply",
        [
            "NOT_FOUND is what the speaker never says, but the price is 5 dollars.",
            "The transcript never uses the word NOT_FOUND.",
            "It cost 5. NOT_FOUND",
        ],
    )
    def test_a_sentence_that_mentions_the_sentinel_is_still_an_answer(self, reply: str) -> None:
        """Whole-answer match only: mentioning the sentinel is not refusing."""
        with _patched(reply):
            result = answer("how much?", "a transcript")
        assert result.found is True
        assert result.answer == reply

    @pytest.mark.parametrize("reply", ["   ", "", None])
    def test_empty_model_output_is_an_upstream_failure_not_a_refusal(
        self, reply: str | None
    ) -> None:
        """A reasoning model that spends its allowance thinking returns empty
        content. That used to read as a correct NOT_FOUND."""
        with _patched(reply), pytest.raises(ModelIncompleteError, match="empty"):
            answer("anything?", "a transcript")

    @pytest.mark.parametrize("reply", ["half an ans", "", "NOT_FOUND"])
    def test_a_length_finish_is_an_upstream_failure_whatever_the_text(self, reply: str) -> None:
        """Truncated text is not an answer, and truncated "NOT_FOUND" is not a
        refusal: the model may have been about to say something else."""
        with (
            _patched(reply, finish_reason="length"),
            pytest.raises(ModelIncompleteError, match="tokens"),
        ):
            answer("anything?", "a transcript")

    def test_a_stop_finish_with_text_is_unaffected(self) -> None:
        with _patched("Forty-seven minutes.", finish_reason="stop"):
            result = answer("how long?", "a transcript")
        assert result.found is True

    @pytest.mark.parametrize(
        ("question", "transcript"),
        [("", "t"), ("   ", "t"), ("q", ""), ("q", "   ")],
    )
    def test_empty_input_short_circuits_without_calling_the_model(
        self, question: str, transcript: str
    ) -> None:
        client = MagicMock()
        with patch("app.qa.client", return_value=client):
            result = answer(question, transcript)
        assert result.found is False
        client.chat.completions.create.assert_not_called()

    def test_reports_the_retrieval_path_it_used(self) -> None:
        with _patched("yes"):
            full = answer("q", "a transcript", use_embeddings=False)
            vector = answer("q", "a transcript", use_embeddings=True)
        assert full.retrieval == "full-transcript"
        # A caller who asked for semantic retrieval can confirm they got it.
        assert vector.retrieval == "vector-search"

    def test_asks_for_the_configured_model_with_headroom_for_reasoning(self) -> None:
        with _patched("ok") as client:
            answer("q", "a transcript")
        kwargs = client.chat.completions.create.call_args.kwargs
        # 512 was small enough for a reasoning model to spend all of it thinking.
        assert kwargs["max_completion_tokens"] == QA_MAX_COMPLETION_TOKENS >= 2_048
        assert "max_tokens" not in kwargs

    def test_reasoning_effort_is_sent_for_gpt_oss(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
        with _patched("ok") as client:
            answer("q", "a transcript")
        # Groq documents low/medium/high for gpt-oss; medium is its default.
        assert client.chat.completions.create.call_args.kwargs["extra_body"] == {
            "reasoning_effort": "medium"
        }

    def test_reasoning_effort_is_not_sent_to_a_model_that_would_reject_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Groq answers 400 for a value outside the model's supported set."""
        monkeypatch.setenv("GROQ_MODEL", "some/other-model")
        with _patched("ok") as client:
            answer("q", "a transcript")
        assert client.chat.completions.create.call_args.kwargs["extra_body"] is None


def _words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


class TestContextBudget:
    def test_the_budget_is_window_minus_prompt_and_answer(self) -> None:
        # 131,072 is the context window on Groq's page for both gpt-oss models.
        assert transcript_budget_tokens("openai/gpt-oss-120b") == (
            131_072 - QA_PROMPT_ALLOWANCE_TOKENS - QA_MAX_COMPLETION_TOKENS
        )

    def test_an_unlisted_model_gets_the_small_default(self) -> None:
        assert transcript_budget_tokens("some/other-model") == (
            DEFAULT_CONTEXT_WINDOW_TOKENS - QA_PROMPT_ALLOWANCE_TOKENS - QA_MAX_COMPLETION_TOKENS
        )

    def test_the_window_can_be_overridden_for_a_lower_tier_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QA_CONTEXT_WINDOW_TOKENS", "20000")
        assert transcript_budget_tokens("openai/gpt-oss-120b") == (
            20_000 - QA_PROMPT_ALLOWANCE_TOKENS - QA_MAX_COMPLETION_TOKENS
        )

    def test_the_budget_never_goes_negative(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("QA_CONTEXT_WINDOW_TOKENS", "100")
        assert transcript_budget_tokens("openai/gpt-oss-120b") == 0

    def test_a_transcript_longer_than_4000_words_is_sent_whole(self) -> None:
        """The defect: everything past word 4,000 was silently dropped, so a
        question about the end of a 45-minute video got NOT_FOUND."""
        transcript = _words(9_000) + " the closing figure is ninety-one"
        with _patched("ninety-one") as client:
            result = answer("what is the closing figure?", transcript)

        prompt = _prompt(client)
        assert "the closing figure is ninety-one" in prompt
        assert "w8999" in prompt
        assert "w0 " in prompt
        assert result.context_mode == "full"
        assert result.retrieval == "full-transcript"

    def test_a_transcript_over_budget_is_retrieved_from_not_head_truncated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Budget = 6,000 - 1,500 - 4,096 = 404 tokens, about 1,200 characters.
        monkeypatch.setenv("QA_CONTEXT_WINDOW_TOKENS", "6000")
        head = _words(500, "head")
        tail = _words(500, "tail")
        transcript = f"{head} {tail}"

        with (
            patch("app.qa._vector_search", return_value=[tail]) as search,
            _patched("tail answer") as client,
        ):
            result = answer("what is in the tail?", transcript)

        search.assert_called_once()
        chunks = search.call_args.args[1]
        assert " ".join(chunks) == transcript, "retrieval must see the whole transcript"
        prompt = _prompt(client)
        assert "tail499" in prompt
        assert "head0 " not in prompt, "the head must not be sent just because it comes first"
        assert result.context_mode == "retrieval"
        assert result.retrieval == "vector-search"

    def test_a_transcript_exactly_at_the_budget_is_sent_whole(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("QA_CONTEXT_WINDOW_TOKENS", "6000")
        budget_chars = transcript_budget_tokens("openai/gpt-oss-120b") * 3
        transcript = "a" * budget_chars
        with _patched("ok") as client:
            result = answer("q", transcript)
        assert result.context_mode == "full"
        assert transcript in _prompt(client)

    def test_asking_for_embeddings_is_honoured_even_when_the_transcript_fits(self) -> None:
        with _patched("ok"):
            result = answer("q", "a short transcript", use_embeddings=True)
        assert result.context_mode == "retrieval"
        assert result.retrieval == "vector-search"

    def test_asks_for_the_configured_model(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _completion("ok")
        with patch("app.qa.client", return_value=client):
            answer("q", "a transcript")
        assert "llama-3" not in client.chat.completions.create.call_args.kwargs["model"]


class TestQAEndpoint:
    """How the route reports what `answer` did."""

    @staticmethod
    def _ask(client: Any, token: str) -> Any:
        return client.post(
            "/qa",
            json={"session_id": "s", "question": "what is at the end?"},
            headers={"Authorization": f"Bearer {token}"},
        )

    def test_the_response_says_what_the_model_was_shown(self, client: Any, user_token: str) -> None:
        reply = QAResponse(
            answer="ninety-one",
            found=True,
            usage=_USAGE,
            retrieval="full-transcript",
            context_mode="full",
        )
        with (
            patch("app.main.db.load_session", return_value="transcript"),
            patch("app.main.db.log_request", return_value=None),
            patch("app.main.answer", return_value=reply),
        ):
            body = self._ask(client, user_token).json()

        assert body["contextMode"] == "full"
        assert body["retrieval"] == "full-transcript"

    def test_a_truncated_answer_is_502_upstream_incomplete_not_found_false(
        self, client: Any, user_token: str
    ) -> None:
        with (
            patch("app.main.db.load_session", return_value="transcript"),
            patch("app.main.db.log_request", return_value=None),
            _patched("half an ans", finish_reason="length"),
        ):
            response = self._ask(client, user_token)

        assert response.status_code == 502
        body = response.json()
        assert body["code"] == "upstream_incomplete"
        assert "found" not in body

    def test_an_empty_answer_is_502_upstream_incomplete(self, client: Any, user_token: str) -> None:
        with (
            patch("app.main.db.load_session", return_value="transcript"),
            patch("app.main.db.log_request", return_value=None),
            _patched(""),
        ):
            response = self._ask(client, user_token)

        assert response.status_code == 502
        assert response.json()["code"] == "upstream_incomplete"

    def test_process_reports_a_truncated_summary_as_502_upstream_incomplete(
        self, client: Any, user_token: str
    ) -> None:
        from app.llm import ModelIncompleteError

        with (
            patch("app.main.extract_audio", return_value=b"audio"),
            patch("app.main.transcribe", return_value="a transcript"),
            patch("app.main.summarize", side_effect=ModelIncompleteError("ran out of tokens")),
        ):
            response = client.post(
                "/process",
                json={"url": "https://www.youtube.com/watch?v=x"},
                headers={"Authorization": f"Bearer {user_token}"},
            )

        assert response.status_code == 502
        assert response.json()["code"] == "upstream_incomplete"
