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

describe("option validation", () => {
  // These are programmer errors, not user input, so they throw rather than
  // silently substituting a default that would quietly change retrieval.
  it("rejects a non-positive or non-integer chunk size", () => {
    expect(() => chunkText("text", { chunkSize: 0 })).toThrow(/positive integer/);
    expect(() => chunkText("text", { chunkSize: -10 })).toThrow(/positive integer/);
    expect(() => chunkText("text", { chunkSize: 12.5 })).toThrow(/positive integer/);
  });

  it("rejects a negative or non-integer overlap", () => {
    expect(() => chunkText("text", { overlap: -1 })).toThrow(/non-negative integer/);
    expect(() => chunkText("text", { overlap: 1.5 })).toThrow(/non-negative integer/);
  });

  it("rejects an overlap that is not smaller than the chunk size", () => {
    // Equal values would advance the window by zero and loop forever.
    expect(() => chunkText("text", { chunkSize: 50, overlap: 50 })).toThrow(/must be smaller/);
    expect(() => chunkText("text", { chunkSize: 50, overlap: 80 })).toThrow(/must be smaller/);
  });

  it("rejects an unknown strategy", () => {
    expect(() => chunkText("text", { strategy: "semantic" as unknown as "fixed" })).toThrow(
      /Unknown chunk strategy/,
    );
  });

  it("returns nothing for empty input under every strategy", () => {
    for (const strategy of ["fixed", "sentence", "paragraph"] as const) {
      expect(chunkText("", { strategy })).toEqual([]);
    }
  });
});

describe("paragraph strategy", () => {
  it("packs several short paragraphs into one chunk", () => {
    const text = ["First para.", "Second para.", "Third para."].join("\n\n");
    const chunks = chunkText(text, { strategy: "paragraph", chunkSize: 200, overlap: 0 });

    expect(chunks).toHaveLength(1);
    expect(chunks[0]).toContain("First para.");
    expect(chunks[0]).toContain("Third para.");
  });

  it("starts a new chunk once the budget would be exceeded", () => {
    const paragraph = "x".repeat(40);
    const text = [paragraph, paragraph, paragraph].join("\n\n");
    const chunks = chunkText(text, { strategy: "paragraph", chunkSize: 100, overlap: 0 });

    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) expect(chunk.length).toBeLessThanOrEqual(100);
  });

  it("falls back to fixed splitting for a single oversized paragraph", () => {
    // A paragraph longer than the whole budget cannot be packed, and dropping it
    // would silently lose content.
    const huge = "y".repeat(500);
    const chunks = chunkText(huge, { strategy: "paragraph", chunkSize: 100, overlap: 10 });

    expect(chunks.length).toBeGreaterThan(1);
    expect(chunks.join("").includes("y".repeat(100))).toBe(true);
    for (const chunk of chunks) expect(chunk.length).toBeLessThanOrEqual(100);
  });

  it("ignores blank paragraphs produced by runs of newlines", () => {
    const chunks = chunkText("One.\n\n\n\n\nTwo.", {
      strategy: "paragraph",
      chunkSize: 200,
      overlap: 0,
    });
    expect(chunks).toEqual(["One.\n\nTwo."]);
  });
});

describe("sentence strategy", () => {
  it("keeps sentence boundaries intact when they fit", () => {
    const chunks = chunkText("One. Two! Three?", {
      strategy: "sentence",
      chunkSize: 200,
      overlap: 0,
    });
    expect(chunks).toEqual(["One. Two! Three?"]);
  });

  it("handles text with no terminal punctuation at all", () => {
    // The sentence regex finds no match here; the text must still be chunked
    // rather than discarded.
    const chunks = chunkText("no punctuation anywhere in this text", {
      strategy: "sentence",
      chunkSize: 200,
      overlap: 0,
    });
    expect(chunks).toEqual(["no punctuation anywhere in this text"]);
  });

  it("splits an oversized single sentence rather than emitting it whole", () => {
    const sentence = `${"z".repeat(300)}.`;
    const chunks = chunkText(sentence, { strategy: "sentence", chunkSize: 100, overlap: 0 });

    expect(chunks.length).toBeGreaterThan(1);
    for (const chunk of chunks) expect(chunk.length).toBeLessThanOrEqual(100);
  });

  it("does not emit the same chunk twice when the overlap is large", () => {
    // A generous overlap can re-emit an identical window; duplicates would be
    // indexed twice and double-count in retrieval.
    const chunks = chunkText("Short one. Short two.", {
      strategy: "sentence",
      chunkSize: 12,
      overlap: 11,
    });
    const unique = new Set(chunks);
    expect(unique.size).toBe(chunks.length);
  });
});

describe("sentence chunking around an oversized sentence", () => {
  /**
   * An oversized sentence arriving while the overlap buffer still holds carried
   * sentences is the one ordering the greedy packer has to handle explicitly.
   *
   * Without flushing the carry first, those carried sentences stay in the buffer
   * and get emitted *after* the long sentence's chunks — so the index would hold
   * the document's content out of order, and a citation would point at text that
   * reads as though it came later than it did.
   */
  const chunkSize = 60;
  const overlap = 25;
  const short = "Alpha beta gamma delta.";
  const carried = "Short one.";
  const long = `${"Long ".repeat(30)}sentence.`;
  const text = `${short} ${carried} ${long}`;

  it("keeps chunks in document order", () => {
    const chunks = chunkText(text, { strategy: "sentence", chunkSize, overlap });

    const firstShort = chunks.findIndex((chunk) => chunk.includes("Alpha beta"));
    const firstLong = chunks.findIndex((chunk) => chunk.includes("Long"));
    expect(firstShort).toBeGreaterThanOrEqual(0);
    expect(firstLong).toBeGreaterThan(firstShort);
    // The carried sentence must not surface only after the long sentence.
    expect(chunks.findIndex((chunk) => chunk.includes(carried))).toBeLessThan(firstLong);
  });

  it("respects the window and loses no words", () => {
    const chunks = chunkText(text, { strategy: "sentence", chunkSize, overlap });

    for (const chunk of chunks) expect(chunk.length).toBeLessThanOrEqual(chunkSize);

    const emitted = new Set(words(chunks.join(" ")));
    for (const word of words(text)) expect(emitted.has(word)).toBe(true);
  });
});
