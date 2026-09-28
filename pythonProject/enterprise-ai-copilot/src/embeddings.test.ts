import { describe, expect, it } from "vitest";
import { createEmbedder, EMBEDDING_DIMENSIONS, localEmbedding } from "./embeddings.js";
import { cosineSimilarity } from "./ranking.js";

describe("local embedder", () => {
  it("produces deterministic unit vectors of the column's dimension", async () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    expect(embedder.name).toBe("local-lexical");

    const first = await embedder.embed("quarterly expense policy");
    const second = await embedder.embed("quarterly expense policy");

    // The vector column is vector(768); a mismatch fails at insert time.
    expect(first).toHaveLength(EMBEDDING_DIMENSIONS);
    expect(first).toEqual(second);

    const magnitude = Math.sqrt(first.reduce((total, value) => total + value * value, 0));
    expect(magnitude).toBeCloseTo(1, 5);
  });

  it("separates related from unrelated text across the relevance threshold", () => {
    const embedder = createEmbedder({} as NodeJS.ProcessEnv);
    const query = localEmbedding("what is the expense report deadline");
    const related = localEmbedding("expense reports must be submitted by the 5th of each month");
    const unrelated = localEmbedding("zzzz qqqq unmatchable gibberish token");

    const relatedDistance = 1 - cosineSimilarity(query, related);
    const unrelatedDistance = 1 - cosineSimilarity(query, unrelated);

    expect(relatedDistance).toBeLessThan(unrelatedDistance);

    // Retrieval filters on this ceiling, so the threshold has to fall between
    // the two. Otherwise the service either never finds anything or never
    // admits that it found nothing.
    expect(relatedDistance).toBeLessThan(embedder.maxCosineDistance);
    expect(unrelatedDistance).toBeGreaterThan(embedder.maxCosineDistance);
  });
});
