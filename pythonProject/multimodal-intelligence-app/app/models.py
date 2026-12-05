"""Result types carried between the pipeline stages.

Request and response *bodies* are the pydantic models in `main.py`; these are the
internal values the stages hand each other.

Three declarations were removed from this file rather than left in place:
`ProcessResponse` and `QARequest`, which nothing had ever constructed, and
`EmbedderInfo.fields`, which nothing had ever populated or read. They were
leftovers from a design where the routes returned dataclasses instead of dicts.
An unused type is a question a reader has to answer — "where does this get
built?" — and the answer was nowhere.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Usage:
    """What a model call actually consumed.

    Carried out of every LLM call so the request log and `/telemetry` report
    measured figures. Before this existed, `/telemetry` filled these in with
    literals — a hardcoded model name and zeros for tokens and cost.

    `cost_usd` is None when the model's price is not known, which is a different
    statement from 0.0. See `config.compute_cost_usd`.
    """

    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float | None


@dataclass
class SummaryResult:
    summary: str  # ≤200 words
    highlights: list[str]  # 3–7 items
    usage: Usage | None = None


@dataclass
class QAResponse:
    answer: str  # empty string signals "not found"
    found: bool
    usage: Usage | None = None
    # Which retrieval path answered: "full-transcript" or "vector-search". Reported
    # so a caller can tell whether semantic retrieval actually ran, rather than
    # assuming it did because they asked for it.
    retrieval: str = "full-transcript"
    # What the model was actually shown: "full" is the whole transcript, and
    # "retrieval" is the top-ranked chunks only. Separate from `retrieval` because
    # that field names the mechanism and this one names the consequence: a caller
    # who sees "retrieval" knows an answer about a passage that was not retrieved
    # would have come back as not found. Selected automatically when the
    # transcript exceeds the token budget, or when the caller asked for embeddings.
    context_mode: str = "full"


@dataclass
class EmbedderInfo:
    """Which embedding implementation is live.

    Exists because `embeddings.py` silently degrades to a hash-based vector when
    sentence-transformers is unavailable. A hash embedding carries no semantic
    meaning, so "semantic search" over it is a false claim — `/status` reports
    which one is loaded so the claim is checkable instead of assumed.
    """

    provider: str
    dimensions: int
    semantic: bool
