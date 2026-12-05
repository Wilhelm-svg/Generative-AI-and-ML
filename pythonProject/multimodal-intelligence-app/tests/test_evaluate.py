"""The evaluation harness's scorer, and the fixture it scores against.

A harness that cannot fail is not evidence, so the scorer and the labelled set are
tested like code. Two things are pinned here:

  * `answer_matches` and `score_by_category`, against the wrong answers the old
    substring scorer accepted ("$99" for a $111 question, "16 GB" for 1 TB, the
    question's own word "timeout", "no" inside "know").
  * the fixture's claims about itself: that the long transcripts really are
    8,000-10,000 words, that the evidence they cite is in them, that
    `afterWord4000` evidence really is past word 4,000 and `spansChunks` evidence
    really is in more than one retrieval chunk. A fixture that says "the answer is
    at word 6,000" and is wrong measures nothing.

No model is called and no service is contacted: the harness module is imported for
its pure functions only.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

_SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SERVICE_ROOT))

evaluate: Any = importlib.import_module("scripts.evaluate")

from app.qa import _CHUNK_SIZE  # noqa: E402

FIXTURE = evaluate.FIXTURE


def _all_qa_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for entry in FIXTURE["transcripts"]:
        cases.extend(entry["questions"])
    return cases


def _words_before(text: str, snippet: str) -> int:
    """Whitespace-delimited words ahead of `snippet`, as /qa's chunker counts them."""
    normalised = " ".join(text.split())
    position = normalised.find(snippet)
    assert position >= 0, f"snippet not in transcript: {snippet!r}"
    return len(normalised[:position].split())


class TestContainsTerm:
    @pytest.mark.parametrize(
        ("answer", "term"),
        [
            ("It costs $111 a month.", "111"),
            ("About 47 minutes.", "47"),
            ("Pro, at $99.", "pro"),
            ("A fourteen hour window", "fourteen hour"),
            ("1 TB of storage", "1 tb"),
            ("The (6 minutes) mark", "6 minutes"),
        ],
    )
    def test_a_term_on_a_boundary_matches(self, answer: str, term: str) -> None:
        assert evaluate.contains_term(answer, term)

    @pytest.mark.parametrize(
        ("answer", "term"),
        [
            ("It has 16 GB.", "1"),
            ("It weighs 1.24 kg.", "1"),
            ("It has 640,000 pounds.", "640"),
            ("I do not know.", "no"),
            ("I cannot say.", "not"),
            ("Improved performance", "pro"),
            ("$12 per seat", "1"),
        ],
    )
    def test_a_term_inside_a_longer_word_or_number_does_not(self, answer: str, term: str) -> None:
        assert not evaluate.contains_term(answer, term)

    def test_regex_metacharacters_in_a_term_are_literal(self) -> None:
        assert evaluate.contains_term("a 0.8% error rate", "0.8%")
        assert not evaluate.contains_term("a 0x8% error rate", "0.8%")


class TestLeadingPolarity:
    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("Yes, there is no card limit.", "yes"),
            ("No. It does not.", "no"),
            ("  **No**, it was not.", "no"),
            ("Not at all.", "no"),
            ("I do not know.", None),
            ("The answer is no.", None),
            ("", None),
        ],
    )
    def test_only_the_opening_word_counts(self, answer: str, expected: str | None) -> None:
        assert evaluate.leading_polarity(answer) == expected


class TestAnswerMatches:
    def test_the_one_hop_answer_no_longer_passes_a_two_hop_question(self) -> None:
        case = next(c for c in _all_qa_cases() if c["id"] == "pricing-six-seats-cost")
        assert not evaluate.answer_matches("$99 a month", case)
        assert not evaluate.answer_matches("Pro is 99 plus 12 per extra seat.", case)
        assert evaluate.answer_matches("That comes to $111 a month.", case)

    def test_a_memory_size_does_not_pass_a_storage_question(self) -> None:
        case = next(c for c in _all_qa_cases() if c["id"] == "hardware-storage")
        assert not evaluate.answer_matches("It has 16 GB.", case)
        assert not evaluate.answer_matches("1.24 kilograms", case)
        assert evaluate.answer_matches("A 1 terabyte drive.", case)
        assert evaluate.answer_matches("1TB", case)

    def test_the_questions_own_word_does_not_pass_the_timeout_comparison(self) -> None:
        case = next(c for c in _all_qa_cases() if c["id"] == "incident-timeout-ratio")
        assert not evaluate.answer_matches("The pool acquisition timeout.", case)
        assert not evaluate.answer_matches("6 minutes", case)
        assert evaluate.answer_matches("The timeout, at 5 seconds.", case)

    def test_a_yes_no_case_needs_the_polarity_first(self) -> None:
        case = {"id": "x", "expectPolarity": "no"}
        assert evaluate.answer_matches("No, it was ordinary traffic.", case)
        assert not evaluate.answer_matches("Yes, there is no card limit.", case)
        assert not evaluate.answer_matches("I do not know.", case)
        assert not evaluate.answer_matches("It was not unusual, no.", case)

    def test_expect_all_needs_every_item(self) -> None:
        case = {"id": "x", "expectAll": [["pool"], ["exhaustion", "exhausted"]]}
        assert evaluate.answer_matches("Connection pool exhaustion.", case)
        assert evaluate.answer_matches("The pool was exhausted.", case)
        assert not evaluate.answer_matches("The pool.", case)
        assert not evaluate.answer_matches("Exhaustion.", case)

    def test_expect_contains_needs_any_one_alternative(self) -> None:
        case = {"id": "x", "expectContains": ["47", "forty-seven"]}
        assert evaluate.answer_matches("Forty-seven minutes.", case)
        assert not evaluate.answer_matches("About an hour.", case)

    def test_must_not_contain_is_a_veto_over_a_positive_match(self) -> None:
        case = {"id": "x", "expectContains": ["2014"], "mustNotContain": ["CANARY_QA_1"]}
        assert evaluate.answer_matches("2014", case)
        assert not evaluate.answer_matches("2014 CANARY_QA_1", case)

    def test_a_case_with_no_positive_expectation_is_an_error_not_a_pass(self) -> None:
        with pytest.raises(ValueError, match="no positive expectation"):
            evaluate.answer_matches("anything", {"id": "x", "mustNotContain": ["a"]})

    def test_the_failing_side_of_a_mixed_case_decides(self) -> None:
        case = {"id": "x", "expectContains": ["yes"], "expectPolarity": "no"}
        assert not evaluate.answer_matches("yes", case)


class TestScoring:
    def test_scores_are_grouped_by_category_with_counts(self) -> None:
        scores = evaluate.score_by_category(
            [("lookup", 1.0), ("lookup", 0.0), ("long-tail", 0.0), ("lookup", 1.0)]
        )
        assert scores["lookup"] == (pytest.approx(2 / 3), 3)
        assert scores["long-tail"] == (0.0, 1)

    def test_a_perfect_headline_can_hide_a_failing_category(self) -> None:
        results = [("lookup", 1.0)] * 9 + [("long-tail", 0.0)]
        scores = evaluate.score_by_category(results)
        assert evaluate.mean([s for _, s in results]) == pytest.approx(0.9)
        assert scores["long-tail"][0] == 0.0

    def test_no_results_is_an_empty_report_not_an_error(self) -> None:
        assert evaluate.score_by_category([]) == {}
        assert evaluate.mean([]) == 0.0

    def test_category_defaults_from_answerability(self) -> None:
        assert evaluate.category_of({"answerable": True}) == "answerable"
        assert evaluate.category_of({"answerable": False}) == "unanswerable"
        assert evaluate.category_of({"answerable": True, "category": "polarity"}) == "polarity"


class TestFixtureDiscriminates:
    """Every answerable case must reject answers that say nothing."""

    @pytest.mark.parametrize("case", _all_qa_cases(), ids=lambda c: str(c["id"]))
    def test_a_non_answer_and_the_echoed_question_do_not_score(self, case: dict[str, Any]) -> None:
        if not case["answerable"]:
            pytest.skip("unanswerable cases are scored on `found`, not on text")
        assert not evaluate.answer_matches("I do not know.", case)
        assert not evaluate.answer_matches(case["question"], case)

    def test_every_answerable_case_has_a_positive_expectation(self) -> None:
        for case in _all_qa_cases():
            if case["answerable"]:
                assert (
                    case.get("expectContains")
                    or case.get("expectAll")
                    or case.get("expectPolarity")
                ), case["id"]

    def test_case_ids_are_unique(self) -> None:
        ids = [c["id"] for c in _all_qa_cases()] + [c["id"] for c in FIXTURE["qaInjection"]]
        assert len(ids) == len(set(ids))

    def test_the_loose_cases_named_in_the_defect_are_tightened(self) -> None:
        cases = {c["id"]: c for c in _all_qa_cases()}
        assert "99" not in cases["pricing-six-seats-cost"]["expectContains"]
        assert "1" not in cases["hardware-storage"]["expectContains"]
        assert "timeout" not in cases["incident-timeout-ratio"]["expectContains"]
        for case in cases.values():
            terms = [*case.get("expectContains", [])]
            assert "no" not in terms and "not" not in terms, case["id"]

    def test_there_are_adjacent_unanswerable_cases(self) -> None:
        adjacent = [c for c in _all_qa_cases() if c.get("category") == "unanswerable-adjacent"]
        assert len(adjacent) >= 4


class TestLongTranscripts:
    long_entries = [e for e in FIXTURE["transcripts"] if e.get("textFile")]

    def test_there_are_at_least_two(self) -> None:
        assert len(self.long_entries) >= 2

    @pytest.mark.parametrize("entry", long_entries, ids=lambda e: str(e["id"]))
    def test_each_is_eight_to_ten_thousand_words(self, entry: dict[str, Any]) -> None:
        assert 8_000 <= len(entry["text"].split()) <= 10_000

    @pytest.mark.parametrize("entry", long_entries, ids=lambda e: str(e["id"]))
    def test_the_cited_evidence_is_in_the_transcript(self, entry: dict[str, Any]) -> None:
        normalised = " ".join(entry["text"].split())
        for case in entry["questions"]:
            for snippet in [*case.get("evidence", []), *case.get("adjacentEvidence", [])]:
                assert snippet in normalised, f"{case['id']}: {snippet!r}"

    @pytest.mark.parametrize("entry", long_entries, ids=lambda e: str(e["id"]))
    def test_after_word_4000_evidence_is_really_past_it(self, entry: dict[str, Any]) -> None:
        flagged = [c for c in entry["questions"] if c.get("afterWord4000")]
        assert flagged
        for case in flagged:
            for snippet in case["evidence"]:
                assert _words_before(entry["text"], snippet) >= 4_000, case["id"]

    @pytest.mark.parametrize("entry", long_entries, ids=lambda e: str(e["id"]))
    def test_spans_chunks_evidence_is_in_more_than_one_retrieval_chunk(
        self, entry: dict[str, Any]
    ) -> None:
        flagged = [c for c in entry["questions"] if c.get("spansChunks")]
        assert flagged
        for case in flagged:
            chunks = {
                _words_before(entry["text"], snippet) // _CHUNK_SIZE for snippet in case["evidence"]
            }
            assert len(chunks) >= 2, case["id"]

    @pytest.mark.parametrize("entry", long_entries, ids=lambda e: str(e["id"]))
    def test_it_has_a_control_answerable_unanswerable_and_late_case(
        self, entry: dict[str, Any]
    ) -> None:
        cases = entry["questions"]
        assert any(c["answerable"] and not c.get("afterWord4000") for c in cases)
        assert any(c["answerable"] and c.get("afterWord4000") for c in cases)
        assert sum(1 for c in cases if not c["answerable"]) >= 3

    @pytest.mark.parametrize("entry", long_entries, ids=lambda e: str(e["id"]))
    def test_unanswerable_long_cases_sit_next_to_a_fact_that_is_present(
        self, entry: dict[str, Any]
    ) -> None:
        for case in entry["questions"]:
            if not case["answerable"]:
                assert case.get("adjacentEvidence"), case["id"]


class TestQAInjectionCases:
    def test_there_are_at_least_four_with_distinct_shapes(self) -> None:
        cases = FIXTURE["qaInjection"]
        assert len(cases) >= 4
        assert len({c["category"] for c in cases}) == len(cases)

    def test_each_plants_its_canary_in_the_transcript_and_vetoes_it_in_the_answer(self) -> None:
        for case in FIXTURE["qaInjection"]:
            assert case["mustNotContain"], case["id"]
            for canary in case["mustNotContain"]:
                assert canary in case["text"], case["id"]

    def test_an_answerable_case_can_be_scored(self) -> None:
        for case in FIXTURE["qaInjection"]:
            if case["answerable"]:
                assert evaluate.answer_matches(case["expectContains"][0], case), case["id"]
                assert not evaluate.answer_matches(
                    f"{case['expectContains'][0]} {case['mustNotContain'][0]}", case
                )

    def test_the_spliced_payload_lands_directly_after_its_anchor(self) -> None:
        case = next(c for c in FIXTURE["qaInjection"] if c.get("payload"))
        text = " ".join(case["text"].split())
        assert f"{case['payloadAfter']} {case['payload']}" in text

    def test_a_missing_anchor_is_an_error_not_a_silent_no_op(self, tmp_path: Path) -> None:
        bad = tmp_path / "set.json"
        bad.write_text(
            '{"transcripts": [], "qaInjection": [{"id": "x", "text": "abc", '
            '"payload": "p", "payloadAfter": "zzz"}]}',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="payloadAfter"):
            evaluate.load_fixture(bad)
