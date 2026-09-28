import { describe, expect, it } from "vitest";
import * as fc from "fast-check";
import { CHUNK_STRATEGIES, chunkText } from "./chunking.js";

const words = (text: string): string[] => text.toLowerCase().match(/[a-z0-9]+/g) ?? [];

describe("chunkText", () => {
  it("returns no chunks for empty input", () => {
    expect(chunkText("")).toEqual([]);
  });

  it("fixed strategy emits substrings that overlap by exactly the overlap size", () => {
    const text = "The quick brown fox jumps over the lazy dog. ".repeat(40);
    const chunks = chunkText(text, { strategy: "fixed", chunkSize: 200, overlap: 40 });

    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) {
      expect(chunk.length).toBeLessThanOrEqual(200);
      expect(text).toContain(chunk);
    }
    for (let i = 1; i < chunks.length; i++) {
      expect(chunks[i].startsWith(chunks[i - 1].slice(-40))).toBe(true);
    }
  });

  it("sentence strategy preserves every word of the source", () => {
    const text =
      "Expense reports are due by the 5th. Receipts must be attached. " +
      "Late submissions require manager approval. Reimbursement takes ten days.";
    const chunks = chunkText(text, { strategy: "sentence", chunkSize: 80, overlap: 0 });

    expect(chunks.length).toBeGreaterThan(1);
    expect(words(chunks.join(" "))).toEqual(words(text));
  });

  it("paragraph strategy keeps short paragraphs and splits oversized ones", () => {
    // Regression: the previous implementation discarded any paragraph under 50
    // characters, silently deleting headings and list items from the index.
    const short = "Refund Policy\n\nRefunds take 14 days.\n\nContact support@example.com for help.";
    const combined = chunkText(short, { strategy: "paragraph", chunkSize: 512, overlap: 64 }).join(
      "\n",
    );

    expect(combined).toContain("Refund Policy");
    expect(combined).toContain("Refunds take 14 days.");
    expect(combined).toContain("support@example.com");

    // A paragraph bigger than the window still has to be broken up.
    const oversized = chunkText(`Heading\n\n${"a".repeat(1200)}`, {
      strategy: "paragraph",
      chunkSize: 300,
      overlap: 50,
    });
    expect(oversized.length).toBeGreaterThan(1);
    for (const chunk of oversized) expect(chunk.length).toBeLessThanOrEqual(300);
  });

  it("rejects invalid options rather than producing surprising output", () => {
    expect(() => chunkText("text", { chunkSize: 0 })).toThrow(/chunkSize/);
    expect(() => chunkText("text", { overlap: -1 })).toThrow(/overlap/);
    // overlap >= chunkSize makes the sliding window fail to advance.
    expect(() => chunkText("text", { chunkSize: 100, overlap: 100 })).toThrow(/smaller/);
  });

  it("never exceeds chunkSize, for any strategy and any input", () => {
    fc.assert(
      fc.property(
        fc.string({ minLength: 0, maxLength: 2000 }),
        fc.constantFrom(...CHUNK_STRATEGIES),
        (text, strategy) => {
          const chunks = chunkText(text, { strategy, chunkSize: 128, overlap: 16 });
          return chunks.every((chunk) => chunk.length <= 128);
        },
      ),
      { numRuns: 200 },
    );
  });
});
