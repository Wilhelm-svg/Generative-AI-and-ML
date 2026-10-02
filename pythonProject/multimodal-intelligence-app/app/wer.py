"""Word error rate, for measuring the one stage nothing else measured.

Why this module exists
──────────────────────
Every quality number this service publishes — answer accuracy, groundedness,
refusal rate — is measured *against the transcript*. None of them can see a
transcription error. If Whisper mishears, `/qa` answers confidently about words
that were never spoken and the judge still scores groundedness at 100%, because
the answer genuinely is faithful to the transcript it was given. The transcript
was simply wrong.

For a service whose headline is multimodal, audio→text was therefore the one
unmeasured link sitting underneath every other figure, and the README said so
in its limitations rather than closing it.

Closing it needs a reference transcript, which is why it had been deferred: a
reproducible one means a third-party video that stays available and keeps
sounding the same. That objection is real but it argues for *bounding* the
claim, not for having no claim. `scripts/smoke.py` already downloads a fixed
clip and runs the real Whisper over it, so the reference lives next to it as a
fixture and the measurement is a by-product of a run that was happening anyway.

What WER is, and what it is not
───────────────────────────────
    WER = (substitutions + deletions + insertions) / reference_word_count

It is the standard ASR metric and it has two properties worth stating before
anyone reads a number produced by it:

- **It is not bounded above by 1.** A model that emits more words than were
  spoken can exceed 100% through insertions. A WER of 1.0 does not mean
  "everything wrong", it means "as many errors as there were words".
- **It weights every word equally.** Missing "not" and missing "really" cost the
  same, though only one of them inverts a sentence. WER is a regression
  tripwire, not a measure of whether a transcript is *usable*.

Normalisation is applied before scoring, because otherwise the metric reports
on punctuation and casing conventions rather than on what was heard. That choice
is visible in `normalise_for_wer` rather than buried, since an aggressive
normaliser is the easy way to make this number look better than it is.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

__all__ = ["WordErrorRate", "normalise_for_wer", "word_error_rate"]

# Keep letters, digits and intra-word apostrophes. Everything else becomes a
# space. Hyphens split rather than join, so "really-really" scores as two words
# against a reference that spells it as two — the alternative silently rewards
# whichever convention the model happens to use.
_DISALLOWED = re.compile(r"[^a-z0-9']+")
_EDGE_APOSTROPHES = re.compile(r"(^'+|'+$)")

# Typographic apostrophes folded to ASCII before anything else.
#
# NFKD does *not* decompose U+2019 RIGHT SINGLE QUOTATION MARK to an ASCII
# apostrophe — a reasonable assumption that happens to be wrong, and it was
# caught by this module's own test rather than by review. Without this, a
# reference typed in a word processor ("that's") against a model emitting ASCII
# ("that's") splits into ["that", "s"] on one side and ["that's"] on the other:
# two errors per contraction, inflating WER for a difference nobody can hear.
_APOSTROPHE_VARIANTS = str.maketrans(
    {
        "\u2018": "'",  # left single quotation mark
        "\u2019": "'",  # right single quotation mark
        "\u02bc": "'",  # modifier letter apostrophe
        "\u055a": "'",  # armenian apostrophe
        "\uff07": "'",  # fullwidth apostrophe
        "\u2032": "'",  # prime
        "\u00b4": "'",  # acute accent used as apostrophe
    }
)


def normalise_for_wer(text: str) -> list[str]:
    """Reduce a transcript to a comparable word sequence.

    Deliberately conservative. It case-folds, strips punctuation and collapses
    whitespace — the conventions a reference transcript cannot be expected to
    guess. It does **not** expand contractions, map numerals to words, or drop
    filler, because each of those decides an error in the model's favour and
    would make the resulting figure a statement about this function rather than
    about Whisper.

    Unicode is NFKD-folded first so that a curly apostrophe in the reference and
    a straight one in the output are not counted as a substitution.
    """
    folded = unicodedata.normalize("NFKD", text.translate(_APOSTROPHE_VARIANTS)).casefold()
    # Strip combining marks left by the decomposition (é -> e), so an accented
    # word is not scored as wrong purely for being accented.
    without_marks = "".join(ch for ch in folded if not unicodedata.combining(ch))
    spaced = _DISALLOWED.sub(" ", without_marks)
    words = []
    for token in spaced.split():
        cleaned = _EDGE_APOSTROPHES.sub("", token)
        if cleaned:
            words.append(cleaned)
    return words


@dataclass(frozen=True)
class WordErrorRate:
    """A WER measurement with the counts that produced it.

    The counts are returned alongside the rate because the rate alone cannot be
    acted on. A WER of 0.25 caused entirely by insertions means the model is
    hallucinating speech; the same rate from deletions means it is dropping it.
    Those have different causes and the aggregate hides which one happened.
    """

    rate: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int
    hypothesis_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def summary(self) -> str:
        return (
            f"WER {self.rate:.4f} "
            f"({self.errors} errors over {self.reference_words} reference words: "
            f"{self.substitutions}S {self.deletions}D {self.insertions}I)"
        )


def word_error_rate(reference: str, hypothesis: str) -> WordErrorRate:
    """Levenshtein distance over words, with the edit types broken out.

    Raises on an empty reference rather than returning 0.0. An empty reference
    makes the denominator zero, and every convention for papering over that —
    returning 0, returning 1, returning NaN — produces a number that reads like
    a measurement. A missing reference is a broken fixture, and it should say so
    at the point it is noticed.
    """
    ref = normalise_for_wer(reference)
    hyp = normalise_for_wer(hypothesis)

    if not ref:
        raise ValueError("WER is undefined for an empty reference transcript")

    # Full DP table with a back-pointer pass. The two-row optimisation halves
    # the memory and loses the edit breakdown, and the breakdown is the point:
    # see WordErrorRate's docstring on why the bare rate is not actionable.
    # References here are a few hundred words, so the table is small.
    rows, cols = len(ref) + 1, len(hyp) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            if ref[i - 1] == hyp[j - 1]:
                cost[i][j] = cost[i - 1][j - 1]
            else:
                cost[i][j] = 1 + min(
                    cost[i - 1][j - 1],  # substitution
                    cost[i - 1][j],  # deletion
                    cost[i][j - 1],  # insertion
                )

    substitutions = deletions = insertions = 0
    i, j = len(ref), len(hyp)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + 1:
            substitutions += 1
            i, j = i - 1, j - 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return WordErrorRate(
        rate=(substitutions + deletions + insertions) / len(ref),
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_words=len(ref),
        hypothesis_words=len(hyp),
    )
