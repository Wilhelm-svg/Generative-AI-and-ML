import { describe, expect, it, vi } from "vitest";
import {
  chunkPrecision,
  citationScore,
  classifyUnanswerable,
  coverageGateFailure,
  isCorrectOutcome,
  judgeCoverage,
  mean,
  pollForJudgedRows,
  retrievalScore,
  scoreDocuments,
  topKDocuments,
} from "../scripts/evalMetrics.mjs";

/**
 * The harness needs a live model and a database, so its metric definitions are
 * checked here on synthetic inputs whose right answer is obvious by hand.
 */

const chunk = (documentId: string | null): { documentId: string | null } => ({ documentId });

describe("scoreDocuments", () => {
  it("counts a document once however many chunks or citations it arrives as", () => {
    // The old harness divided distinct hits by the number of chunks returned, so
    // this case scored 1/3. One relevant document, returned three times, is
    // perfectly precise.
    expect(scoreDocuments(["a", "a", "a"], ["a"])).toEqual({ hits: 1, precision: 1, recall: 1 });
  });

  it("scores partial overlap", () => {
    // Returned {a, b, c}; relevant {a, d}: 1 of 3 returned is relevant, 1 of 2 found.
    expect(scoreDocuments(["a", "b", "c"], ["a", "d"])).toEqual({
      hits: 1,
      precision: 1 / 3,
      recall: 1 / 2,
    });
  });

  it("scores 0 precision, not NaN, when nothing was returned", () => {
    expect(scoreDocuments([], ["a"])).toEqual({ hits: 0, precision: 0, recall: 0 });
  });

  it("scores 0 recall when there is nothing relevant to find", () => {
    expect(scoreDocuments(["a"], [])).toEqual({ hits: 0, precision: 0, recall: 0 });
  });

  it("ignores duplicates in the relevant set", () => {
    expect(scoreDocuments(["a"], ["a", "a"]).recall).toBe(1);
  });

  it("stays within [0, 1] for arbitrary inputs", () => {
    for (const [returned, relevant] of [
      [["a", "b"], ["b"]],
      [["x"], ["a", "b", "c"]],
      [
        ["a", "a", "b", "b"],
        ["a", "b"],
      ],
    ] as [string[], string[]][]) {
      const { precision, recall } = scoreDocuments(returned, relevant);
      expect(precision).toBeGreaterThanOrEqual(0);
      expect(precision).toBeLessThanOrEqual(1);
      expect(recall).toBeGreaterThanOrEqual(0);
      expect(recall).toBeLessThanOrEqual(1);
    }
  });
});

describe("retrieval metrics are taken from what was retrieved", () => {
  // Five chunks, three from the one relevant long document and two from others.
  const retrieved = [chunk("long"), chunk("long"), chunk("other"), chunk("long"), chunk("noise")];

  it("collapses chunks to distinct documents in rank order, limited to the first k", () => {
    expect(topKDocuments(retrieved, 5)).toEqual(["long", "other", "noise"]);
    expect(topKDocuments(retrieved, 2)).toEqual(["long"]);
  });

  it("scores precision per document, so three chunks of one document do not penalise it", () => {
    // Distinct documents {long, other, noise}; relevant {long}: precision 1/3.
    // Under the old chunk-count denominator the same retrieval scored 1/5.
    expect(retrievalScore(retrieved, ["long"], 5)).toEqual({
      hits: 1,
      precision: 1 / 3,
      recall: 1,
    });
  });

  it("measures recall over everything retrieved, not over what the model cited", () => {
    // The model cites nothing; retrieval still found both relevant documents.
    const found = [chunk("a"), chunk("b"), chunk("c")];
    expect(retrievalScore(found, ["a", "b"], 5).recall).toBe(1);
    expect(citationScore([], ["a-name", "b-name"]).recall).toBe(0);
  });

  it("does not credit a relevant document that ranked beyond k", () => {
    const deep = [chunk("x"), chunk("y"), chunk("z"), chunk("w"), chunk("v"), chunk("target")];
    expect(retrievalScore(deep, ["target"], 5).recall).toBe(0);
    expect(retrievalScore(deep, ["target"], 6).recall).toBe(1);
  });

  it("reports chunk-level precision separately", () => {
    // 3 of the 5 chunks come from the relevant document.
    expect(chunkPrecision(retrieved, ["long"], 5)).toBeCloseTo(0.6);
    expect(chunkPrecision([], ["long"], 5)).toBe(0);
    expect(chunkPrecision(retrieved, ["long"], 1)).toBe(1);
  });

  it("never credits a chunk without a document id", () => {
    expect(retrievalScore([chunk(null)], ["a"], 5)).toEqual({ hits: 0, precision: 0, recall: 0 });
  });
});

describe("citation metrics are named and computed on their own", () => {
  it("scores distinct cited documents by name, not per cited chunk", () => {
    const citations = [
      { documentName: "policy.txt" },
      { documentName: "policy.txt" },
      { documentName: "policy.txt" },
    ];
    expect(citationScore(citations, ["policy.txt"])).toEqual({
      hits: 1,
      precision: 1,
      recall: 1,
    });
  });

  it("scores a wrong citation as a miss", () => {
    expect(citationScore([{ documentName: "wrong.txt" }], ["policy.txt"])).toEqual({
      hits: 0,
      precision: 0,
      recall: 0,
    });
  });
});

describe("classifyUnanswerable", () => {
  const verdict = (
    hallucinated: boolean | null,
    judged = hallucinated !== null,
  ): { judged: boolean; hallucinated: boolean | null } => ({ judged, hallucinated });

  it("calls only an explicit service refusal a refusal", () => {
    expect(classifyUnanswerable({ refused: true, citations: [] }, undefined)).toBe("refused");
  });

  it("does not score a confident uncited hallucination as a refusal", () => {
    // The bug: zero citations was taken to mean "declined".
    const outcome = classifyUnanswerable({ refused: false, citations: [] }, verdict(true));
    expect(outcome).toBe("hallucinated");
    expect(isCorrectOutcome(outcome)).toBe(false);
  });

  it("accepts an uncited answer that the judge found consistent with the evidence", () => {
    const outcome = classifyUnanswerable({ refused: false, citations: [] }, verdict(false));
    expect(outcome).toBe("declined");
    expect(isCorrectOutcome(outcome)).toBe(true);
  });

  it("does not accept an answer that nobody judged", () => {
    expect(classifyUnanswerable({ refused: false, citations: [] }, undefined)).toBe("unjudged");
    expect(classifyUnanswerable({ refused: false, citations: [] }, verdict(null, false))).toBe(
      "unjudged",
    );
    expect(isCorrectOutcome("unjudged")).toBe(false);
  });

  it("does not accept a cited answer to a question the corpus cannot answer", () => {
    const outcome = classifyUnanswerable({ refused: false, citations: [{}] }, verdict(false));
    expect(outcome).toBe("answered");
    expect(isCorrectOutcome(outcome)).toBe(false);
    expect(classifyUnanswerable({ refused: false, citations: [{}] }, verdict(true))).toBe(
      "hallucinated",
    );
  });

  it("treats a missing `refused` field (an older container) as not refused", () => {
    expect(classifyUnanswerable({ citations: [] }, undefined)).toBe("unjudged");
  });
});

describe("judgeCoverage", () => {
  it("is judged over expected, capped at 1", () => {
    expect(judgeCoverage(30, 40)).toBe(0.75);
    expect(judgeCoverage(40, 40)).toBe(1);
    expect(judgeCoverage(45, 40)).toBe(1);
    expect(judgeCoverage(0, 40)).toBe(0);
  });

  it("is full when nothing was expected", () => {
    expect(judgeCoverage(0, 0)).toBe(1);
  });
});

describe("coverageGateFailure", () => {
  it("passes at or above the floor", () => {
    expect(coverageGateFailure(0.9, 0.9, 36, 40)).toBeNull();
    expect(coverageGateFailure(1, 0.9, 40, 40)).toBeNull();
  });

  it("fails below the floor and says by how much", () => {
    const failure = coverageGateFailure(0.5, 0.9, 20, 40);
    expect(failure).toMatch(/50\.0% \(20\/40\) < 90\.0%/);
  });
});

describe("mean", () => {
  it("averages, and is 0 for an empty list", () => {
    expect(mean([1, 2, 3])).toBe(2);
    expect(mean([])).toBe(0);
  });
});

describe("pollForJudgedRows", () => {
  /** A fake clock so the polling loop is tested without waiting. */
  function clock(): { now: () => number; sleep: (ms: number) => Promise<void> } {
    let time = 0;
    return {
      now: () => time,
      sleep: (ms) => {
        time += ms;
        return Promise.resolve();
      },
    };
  }

  it("returns as soon as the expected number of rows exists", async () => {
    const { now, sleep } = clock();
    const counts = [0, 3, 7, 10, 10];
    const fetchEval = vi.fn(() =>
      Promise.resolve({ evaluation: { total_evals: counts.shift() ?? 10 } }),
    );

    const result = await pollForJudgedRows({
      fetchEval,
      expected: 10,
      timeoutMs: 60_000,
      intervalMs: 1_000,
      sleep,
      now,
    });

    expect(result.timedOut).toBe(false);
    expect(result.polls).toBe(4);
    expect(fetchEval).toHaveBeenCalledTimes(4);
  });

  it("reads once and returns at once when the rows are already there", async () => {
    const { now, sleep } = clock();
    const sleeper = vi.fn(sleep);
    const result = await pollForJudgedRows({
      fetchEval: () => Promise.resolve({ evaluation: { total_evals: "5" } }),
      expected: 5,
      timeoutMs: 1_000,
      intervalMs: 100,
      sleep: sleeper,
      now,
    });

    expect(result).toMatchObject({ polls: 1, timedOut: false });
    expect(sleeper).not.toHaveBeenCalled();
  });

  it("gives up at the deadline and reports that it timed out", async () => {
    const { now, sleep } = clock();
    const result = await pollForJudgedRows({
      fetchEval: () => Promise.resolve({ evaluation: { total_evals: 2 } }),
      expected: 10,
      timeoutMs: 5_000,
      intervalMs: 1_000,
      sleep,
      now,
    });

    expect(result.timedOut).toBe(true);
    // The last reading is returned, so partial figures can still be reported.
    expect(result.latest.evaluation?.total_evals).toBe(2);
    expect(result.polls).toBe(6);
  });

  it("treats an absent evaluation as zero rows", async () => {
    const { now, sleep } = clock();
    const result = await pollForJudgedRows({
      fetchEval: () => Promise.resolve({}),
      expected: 1,
      timeoutMs: 10,
      intervalMs: 5,
      sleep,
      now,
    });
    expect(result.timedOut).toBe(true);
  });

  it("works with the real timers when none are injected", async () => {
    const result = await pollForJudgedRows({
      fetchEval: () => Promise.resolve({ evaluation: { total_evals: 0 } }),
      expected: 1,
      timeoutMs: 20,
      intervalMs: 5,
    });
    expect(result.timedOut).toBe(true);
  });
});
