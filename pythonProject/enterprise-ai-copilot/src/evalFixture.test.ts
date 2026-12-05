import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, chunkText } from "./chunking.js";

/**
 * The labelled set is data, and data can be wrong in ways nothing else notices:
 * a query that names a document that does not exist scores a permanent retrieval
 * miss, and a fixture whose documents all fit in one chunk cannot exercise a chunk
 * boundary. These checks are cheap and run without a model.
 */

interface Fixture {
  documents: { fileName: string; text: string }[];
  queries: { question: string; relevant: string[] }[];
}

const fixture = JSON.parse(
  readFileSync(path.join(process.cwd(), "tests", "fixtures", "eval-set.json"), "utf-8"),
) as Fixture;

const chunkCount = (text: string): number =>
  chunkText(text, {
    strategy: "paragraph",
    chunkSize: DEFAULT_CHUNK_SIZE,
    overlap: DEFAULT_OVERLAP,
  }).length;

describe("evaluation fixture", () => {
  it("only names documents that exist", () => {
    const names = new Set(fixture.documents.map((document) => document.fileName));
    expect(names.size).toBe(fixture.documents.length);
    for (const query of fixture.queries) {
      for (const relevant of query.relevant) expect(names, query.question).toContain(relevant);
    }
  });

  it("has no duplicate questions", () => {
    const questions = fixture.queries.map((query) => query.question);
    expect(new Set(questions).size).toBe(questions.length);
  });

  it("includes several long documents that span many chunks", () => {
    // The original ten each fit in one 512-character chunk, so chunk boundaries and
    // multi-chunk retrieval were never exercised.
    const long = fixture.documents.filter((document) => chunkCount(document.text) >= 5);
    expect(long.length).toBeGreaterThanOrEqual(4);
    for (const document of long) {
      expect(document.text.length).toBeGreaterThan(DEFAULT_CHUNK_SIZE * 4);
    }
  });

  it("has queries whose answer sits deep inside a long document", () => {
    const longNames = new Set(
      fixture.documents
        .filter((document) => chunkCount(document.text) >= 5)
        .map((document) => document.fileName),
    );
    const deep = fixture.queries.filter(
      (query) => query.relevant.length > 0 && query.relevant.every((name) => longNames.has(name)),
    );
    expect(deep.length).toBeGreaterThanOrEqual(8);
  });

  it("keeps an adversarial unanswerable set", () => {
    expect(fixture.queries.filter((query) => query.relevant.length === 0).length).toBe(16);
  });
});
