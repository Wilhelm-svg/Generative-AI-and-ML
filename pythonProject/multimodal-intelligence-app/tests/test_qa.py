"""Q&A engine: chunking, retrieval, the NOT_FOUND contract and usage reporting."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

from app.qa import _chunk_text, _vector_search, answer


def _completion(text: str, *, tokens_in: int = 90, tokens_out: int = 30) -> MagicMock:
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    response.usage = MagicMock(prompt_tokens=tokens_in, completion_tokens=tokens_out)
    return response


@contextlib.contextmanager
def _patched(text: str) -> Iterator[MagicMock]:
    """Patch the Groq client with one that answers `text`.

    A generator context manager so it types under `mypy --strict`; `patch()`
    returns `_patch[MagicMock | AsyncMock]`, which is why this was unannotated.
    """
    client = MagicMock()
    client.chat.completions.create.return_value = _completion(text)
    with patch("app.qa.client", return_value=client):
        yield client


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

    def test_empty_model_output_is_found_false(self) -> None:
        with _patched("   "):
            result = answer("anything?", "a transcript")
        assert result.found is False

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

    def test_asks_for_the_configured_model(self) -> None:
        client = MagicMock()
        client.chat.completions.create.return_value = _completion("ok")
        with patch("app.qa.client", return_value=client):
            answer("q", "a transcript")
        assert "llama-3" not in client.chat.completions.create.call_args.kwargs["model"]
