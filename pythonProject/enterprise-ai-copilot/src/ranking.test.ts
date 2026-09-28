import { describe, expect, it } from "vitest";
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
