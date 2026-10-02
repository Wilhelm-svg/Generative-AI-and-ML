"""Tests for the WER metric itself.

Worth being explicit about what these do and do not establish. They verify the
*metric* is correct — that it counts edits the way the ASR literature defines
them, and that its normaliser does not quietly flatter the model. They say
nothing about Whisper's accuracy; that is measured in `scripts/smoke.py`, which
needs real audio.

That separation is the point. A metric used to gate a number should itself be
checked against cases where the right answer is known by hand, otherwise the
gate is only as trustworthy as the implementation nobody tested.
"""

from __future__ import annotations

import pytest

from app.wer import WordErrorRate, normalise_for_wer, word_error_rate


class TestNormalisation:
    def test_casing_and_punctuation_are_not_errors(self) -> None:
        assert normalise_for_wer("All right, so here we are!") == [
            "all",
            "right",
            "so",
            "here",
            "we",
            "are",
        ]

    def test_whitespace_collapses(self) -> None:
        assert normalise_for_wer("  the   elephants \n\t are  ") == ["the", "elephants", "are"]

    def test_curly_and_straight_apostrophes_agree(self) -> None:
        # A reference typed in a word processor against a model that emits ASCII
        # would otherwise score every contraction as a substitution.
        assert normalise_for_wer("that\u2019s cool") == normalise_for_wer("that's cool")

    def test_intra_word_apostrophes_survive(self) -> None:
        # "thats" and "that's" should not be treated as the same token: the
        # normaliser's job is to remove convention, not to remove content.
        assert normalise_for_wer("that's") == ["that's"]
        assert normalise_for_wer("that's") != normalise_for_wer("thats")

    def test_accents_fold(self) -> None:
        assert normalise_for_wer("café") == normalise_for_wer("cafe")

    def test_hyphens_split_rather_than_join(self) -> None:
        assert normalise_for_wer("really-really long") == ["really", "really", "long"]

    def test_contractions_are_not_expanded(self) -> None:
        # Expanding them would decide an error in the model's favour. Asserted
        # so that "improving" the normaliser later is a visible decision.
        assert normalise_for_wer("it's") != normalise_for_wer("it is")

    def test_numerals_are_not_spelled_out(self) -> None:
        # Same reasoning as contractions.
        assert normalise_for_wer("3") != normalise_for_wer("three")


class TestWordErrorRate:
    def test_identical_transcripts_score_zero(self) -> None:
        measured = word_error_rate(
            "the cool thing about these guys", "the cool thing about these guys"
        )
        assert measured.rate == 0.0
        assert measured.errors == 0

    def test_normalisation_applies_to_the_rate(self) -> None:
        assert word_error_rate("All right, so here we are.", "all right so here we are").rate == 0.0

    def test_one_substitution_in_four_words(self) -> None:
        measured = word_error_rate("they have really long trunks", "they have very long trunks")
        assert measured.substitutions == 1
        assert measured.deletions == 0
        assert measured.insertions == 0
        assert measured.rate == pytest.approx(1 / 5)

    def test_one_deletion(self) -> None:
        measured = word_error_rate("they have really long trunks", "they have long trunks")
        assert measured.deletions == 1
        assert measured.substitutions == 0
        assert measured.rate == pytest.approx(1 / 5)

    def test_one_insertion(self) -> None:
        measured = word_error_rate("they have long trunks", "they have really long trunks")
        assert measured.insertions == 1
        assert measured.substitutions == 0
        assert measured.rate == pytest.approx(1 / 4)

    def test_rate_can_exceed_one(self) -> None:
        # Documented in the module docstring and asserted here, because a reader
        # who assumes WER is a percentage bounded by 100 will misread a bad run.
        measured = word_error_rate("elephants", "the cool thing about these guys is trunks")
        assert measured.rate > 1.0

    def test_completely_wrong_transcript(self) -> None:
        measured = word_error_rate("one two three", "alpha beta gamma")
        assert measured.rate == pytest.approx(1.0)
        assert measured.substitutions == 3

    def test_empty_hypothesis_is_all_deletions(self) -> None:
        # The realistic catastrophic failure: Whisper returns nothing because
        # the audio never arrived. This must score 1.0, not crash.
        measured = word_error_rate("one two three", "")
        assert measured.rate == pytest.approx(1.0)
        assert measured.deletions == 3

    def test_empty_reference_raises(self) -> None:
        # Not 0.0, not NaN. A missing fixture is a broken fixture.
        with pytest.raises(ValueError, match="empty reference"):
            word_error_rate("", "anything at all")

    def test_whitespace_only_reference_raises(self) -> None:
        with pytest.raises(ValueError, match="empty reference"):
            word_error_rate("   \n\t ", "anything at all")

    def test_counts_reconcile_with_the_rate(self) -> None:
        measured = word_error_rate(
            "all right so here we are in front of the elephants",
            "alright so here we are in front of these elephant",
        )
        expected = measured.errors / measured.reference_words
        assert measured.rate == pytest.approx(expected)

    def test_edit_types_are_broken_out_not_just_totalled(self) -> None:
        # The breakdown is why the full DP table is kept. Insertions mean the
        # model invented speech; deletions mean it dropped it. Those have
        # different causes and the aggregate hides which happened.
        measured = word_error_rate("a b c d", "a x c d e")
        assert measured.substitutions == 1
        assert measured.insertions == 1
        assert measured.deletions == 0


class TestSummary:
    def test_summary_names_the_counts(self) -> None:
        measured = word_error_rate("they have really long trunks", "they have very long trunks")
        text = measured.summary()
        assert "WER 0.2000" in text
        assert "1S" in text
        assert "5 reference words" in text

    def test_errors_property_totals_the_three_types(self) -> None:
        measured = WordErrorRate(
            rate=0.5,
            substitutions=1,
            deletions=2,
            insertions=3,
            reference_words=12,
            hypothesis_words=13,
        )
        assert measured.errors == 6
