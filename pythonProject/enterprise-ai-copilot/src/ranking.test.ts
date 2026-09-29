import { describe, expect, it } from "vitest";
import * as fc from "fast-check";
import { bm25Score, cosineSimilarity, reciprocalRankFusion } from "./ranking.js";

describe("cosineSimilarity", () => {
  it("scores identical, orthogonal and opposing vectors correctly", () => {
    expect(cosineSimilarity([1, 0, 0], [1, 0, 0])).toBeCloseTo(1);
    expect(cosineSimilarity([1, 0, 0], [0, 1, 0])).toBeCloseTo(0);
    expect(cosineSimilarity([1, 0, 0], [-1, 0, 0])).toBeCloseTo(-1);
    // A zero vector has no direction, so similarity is defined as 0.
    expect(cosineSimilarity([0, 0, 0], [1, 1, 1])).toBe(0);
  });

  it("refuses to compare vectors of different lengths", () => {
    // Silently scoring mismatched dimensions would hide an embedding-model swap.
    expect(() => cosineSimilarity([1, 2], [1, 2, 3])).toThrow(/different lengths/);
  });
});

describe("bm25Score", () => {
  it("ranks the document containing the query terms highest", () => {
    const corpus = [
      "machine learning is a subset of artificial intelligence",
      "deep learning uses neural networks",
      "the office expense policy requires receipts",
    ];
    const scores = corpus.map((document) => bm25Score("machine learning", document, corpus));

    expect(scores[0]).toBeGreaterThan(scores[1]);
    expect(scores[1]).toBeGreaterThan(scores[2]);
    expect(scores[2]).toBe(0);
  });

  it("matches whole tokens rather than substrings", () => {
    // Regression: substring matching counted "concatenate" as containing "cat",
    // which inflates document frequency and flattens idf.
    const corpus = ["the cat sat on the mat", "concatenate the strings together"];
    expect(bm25Score("cat", corpus[0], corpus)).toBeGreaterThan(0);
    expect(bm25Score("cat", corpus[1], corpus)).toBe(0);
  });
});

describe("ranking invariants", () => {
  /**
   * Components are kept to magnitudes an embedding actually produces. Allowing
   * denormals (around 1e-320) makes the squaring in the norm underflow, and the
   * identities below stop holding for reasons that have nothing to do with
   * retrieval — a scaled denormal simply flushes to zero. The degenerate cases
   * are pinned by explicit tests instead.
   */
  const component = fc.oneof(
    fc.constant(0),
    fc.double({ min: 1e-6, max: 1e3, noNaN: true }),
    fc.double({ min: -1e3, max: -1e-6, noNaN: true }),
  );
  const vector = fc.array(component, { minLength: 1, maxLength: 32 });

  it("keeps cosine similarity inside [-1, 1] and symmetric", () => {
    fc.assert(
      fc.property(vector, vector, (a, b) => {
        const length = Math.min(a.length, b.length);
        const left = a.slice(0, length);
        const right = b.slice(0, length);

        const score = cosineSimilarity(left, right);
        // A score outside this range makes `1 - score` a negative distance,
        // which would sort an unrelated chunk ahead of an exact match.
        return score >= -1 && score <= 1 && Math.abs(score - cosineSimilarity(right, left)) < 1e-9;
      }),
      { numRuns: 300 },
    );
  });

  it("scores a vector against itself as 1, at any scale", () => {
    fc.assert(
      fc.property(vector, fc.double({ min: 0.01, max: 1000, noNaN: true }), (a, scale) => {
        const scaled = a.map((value) => value * scale);
        // Skip vectors with no direction: similarity is defined as 0 there.
        if (a.every((value) => value === 0) || scaled.every((value) => value === 0)) return true;
        // Cosine ignores magnitude, which is what lets chunks of different
        // lengths be compared at all.
        return Math.abs(cosineSimilarity(a, scaled) - 1) < 1e-9;
      }),
      { numRuns: 200 },
    );
  });

  it("clamps rather than exceeding 1 when components are near the float floor", () => {
    // Regression: the squaring underflows for denormals and the raw ratio came
    // out above 1, which inverted the sign of the derived distance.
    const score = cosineSimilarity([-2.222758971760904e-162, 0], [-9.464773358618228e-149, 0]);
    expect(score).toBeLessThanOrEqual(1);
    expect(score).toBeGreaterThanOrEqual(-1);
  });

  it("never scores BM25 negatively", () => {
    fc.assert(
      fc.property(
        fc.string({ maxLength: 60 }),
        fc.array(fc.string({ maxLength: 120 }), { minLength: 1, maxLength: 8 }),
        (query, corpus) => {
          return corpus.every((document) => bm25Score(query, document, corpus) >= 0);
        },
      ),
      { numRuns: 200 },
    );
  });

  it("fuses to exactly the union of input ids, ordered by descending score", () => {
    const ids = fc.array(fc.string({ minLength: 1, maxLength: 6 }), {
      minLength: 1,
      maxLength: 10,
    });

    fc.assert(
      fc.property(ids, ids, (first, second) => {
        const toRanking = (list: string[]): { id: string; score: number }[] =>
          [...new Set(list)].map((id, index) => ({ id, score: index }));

        const fused = reciprocalRankFusion([toRanking(first), toRanking(second)]);
        const union = new Set([...first, ...second]);

        const sorted = fused.every(
          (item, index) => index === 0 || fused[index - 1].score >= item.score,
        );
        // Fusion must neither drop a candidate nor invent one.
        return fused.length === union.size && fused.every((item) => union.has(item.id)) && sorted;
      }),
      { numRuns: 200 },
    );
  });
});

describe("reciprocalRankFusion", () => {
  it("promotes items appearing in both rankings above single-list items", () => {
    const vectorRanking = [
      { id: "a", score: 0.91 },
      { id: "b", score: 0.72 },
      { id: "c", score: 0.55 },
    ];
    const keywordRanking = [
      { id: "b", score: 12.5 },
      { id: "a", score: 9.1 },
      { id: "d", score: 4.0 },
    ];

    const fused = reciprocalRankFusion([vectorRanking, keywordRanking]);
    const order = fused.map((item) => item.id);

    // a and b appear in both lists and must outrank c and d.
    expect(order.slice(0, 2).sort()).toEqual(["a", "b"]);
    expect(fused).toHaveLength(4);
    // Scores are positional, so they never inherit either input scale.
    expect(fused[0].score).toBeLessThan(1);
  });
});
