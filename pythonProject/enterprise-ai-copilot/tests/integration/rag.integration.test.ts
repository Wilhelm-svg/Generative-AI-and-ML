/**
 * Integration tests against a real PostgreSQL + pgvector instance.
 *
 * These exist because the unit suite cannot catch the class of bug that
 * mattered most here: SQL that references columns the shipped schema does not
 * have. They run against the schema in infra/postgres/init.sql â€” never against
 * tables defined inline in a test â€” so a drift between code and schema fails the
 * build instead of surfacing in production.
 *
 * Run with:
 *   docker compose up -d postgres
 *   DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration
 */

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { randomUUID } from "node:crypto";
import { closeDb, getDbAsync, initDb } from "../../../shared/db.js";
import { getEvalRows, getEvalSummary, saveEvalResult } from "../../../shared/evaluation.js";
import { isPricedModel, logRequest, getStats } from "../../../shared/observability.js";
import { modelForTier, resolvePrompt } from "../../../shared/llmops.js";
import { createEmbedder } from "../../src/embeddings.js";
import { DEFAULT_MODEL } from "../../src/groq.js";
import { MemoryStore, PostgresKVStore } from "../../src/memory.js";
import { executeToolCall } from "../../src/tools.js";
import { countChunks, deleteDocument, hybridRetrieve, ingestDocument } from "../../src/vectordb.js";

const POLICY = `Company expense policy.

All employees must submit expense reports by the 5th of each month. Receipts are required for any claim over 25 EUR.

Remote work is approved for up to three days per week with manager sign-off.`;

// The filtered-search test needs the planner to choose the HNSW index, as it does
// on a production-sized corpus. A test-sized table is cheaper to scan in full, so
// seq and bitmap scans are disabled for this file's connections (libpq reads
// PGOPTIONS, and pg passes it through). It must be set before the pool is created.
process.env.PGOPTIONS = "-c enable_seqscan=off -c enable_bitmapscan=off";

const embedder = createEmbedder();

/** Unique per run so repeated runs cannot see each other's documents. */
const owner = `itest-${randomUUID()}`;
const principals = [owner, "user", "default"];

const hasDatabase = Boolean(process.env.DATABASE_URL);

/**
 * Skip cleanly rather than failing with a connection stack trace: without a
 * database these tests have nothing to say, and a confusing error is worse than
 * an explicit skip.
 */
const describeIntegration = hasDatabase ? describe : describe.skip;

if (!hasDatabase) {
  console.warn(
    "[integration] DATABASE_URL is not set â€” skipping. To run these:\n" +
      "  docker compose up -d postgres\n" +
      "  DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration",
  );
}

beforeAll(async () => {
  if (!hasDatabase) return;
  await initDb();
  // Fail loudly rather than silently testing nothing if the schema is missing.
  const db = await getDbAsync();
  const { rows } = await db.query(
    `SELECT COUNT(*)::int AS present FROM information_schema.tables
     WHERE table_name IN ('documents','document_chunks','user_memory_kv','copilot_records','request_logs')`,
  );
  if (Number(rows[0].present) < 5) {
    throw new Error('Schema not applied. Run: psql "$DATABASE_URL" -f infra/postgres/init.sql');
  }
});

afterAll(async () => {
  if (!hasDatabase) return;
  const db = await getDbAsync();
  // Clean up only this run's rows.
  await db.query(`DELETE FROM documents WHERE permissions @> ARRAY[$1]::text[]`, [owner]);
  // The owner prefix also covers the derived user ids used by individual tests.
  await db.query(`DELETE FROM user_memory_kv WHERE user_id LIKE $1`, [`${owner}%`]);
  await db.query(`DELETE FROM copilot_records WHERE user_id LIKE $1`, [`${owner}%`]);
  await db.query(`DELETE FROM request_logs WHERE user_id LIKE $1`, [`${owner}%`]);
  await closeDb();
});

describeIntegration("ingestion and retrieval", () => {
  let documentId: string;

  it("ingests a document into documents + document_chunks", async () => {
    const before = await countChunks();

    const result = await ingestDocument(
      {
        fileBuffer: Buffer.from(POLICY, "utf-8"),
        fileName: "policy.txt",
        permissions: [owner, "default"],
      },
      embedder,
      { strategy: "paragraph" },
    );
    documentId = result.documentId;

    expect(result.chunksCreated).toBeGreaterThan(0);
    expect(result.documentName).toBe("policy.txt");

    const after = await countChunks();
    expect(after.chunks).toBe(before.chunks + result.chunksCreated);
    expect(after.documents).toBe(before.documents + 1);
  });

  it("stores embeddings at the column's declared dimension", async () => {
    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT vector_dims(embedding) AS dims FROM document_chunks WHERE document_id = $1 LIMIT 1`,
      [documentId],
    );
    expect(Number(rows[0].dims)).toBe(embedder.dimensions);
  });

  it("retrieves the relevant chunk for an on-topic question", async () => {
    const chunks = await hybridRetrieve(
      "What is the expense report deadline?",
      principals,
      embedder,
      5,
    );

    expect(chunks.length).toBeGreaterThan(0);
    expect(chunks.length).toBeLessThanOrEqual(5);
    expect(chunks.map((chunk) => chunk.text).join(" ")).toMatch(/5th of each month/);
    expect(chunks[0].documentName).toBe("policy.txt");
  });

  it("returns nothing for an off-topic question instead of the nearest chunk", async () => {
    // The whole point of the distance ceiling: no relevance floor means the
    // assistant can never decline, and answers unrelated questions confidently.
    const chunks = await hybridRetrieve(
      "zzzz qqqq unmatchable gibberish token",
      principals,
      embedder,
      5,
    );
    expect(chunks).toEqual([]);
  });

  it("does not leak documents to users without permission", async () => {
    const chunks = await hybridRetrieve(
      "What is the expense report deadline?",
      [`other-${randomUUID()}`, "user"],
      embedder,
      5,
    );
    expect(chunks).toEqual([]);
  });

  it("rejects unsupported file types before touching the database", async () => {
    await expect(
      ingestDocument(
        { fileBuffer: Buffer.from("x"), fileName: "sheet.xlsx", permissions: [owner] },
        embedder,
      ),
    ).rejects.toThrow(/Unsupported file type/);
  });
});

describeIntegration("document ids and multi-chunk retrieval", () => {
  // A word nothing else in the corpus contains, so the keyword leg finds exactly
  // these chunks, and a long document whose paragraphs each become their own chunk.
  const marker = `zorblax${randomUUID().slice(0, 8)}`;
  const paragraphs = [1, 2, 3, 4].map(
    (n) =>
      `Section ${n} of the ${marker} procedure. ` +
      `Step ${n} describes what the operator checks before moving on, and it is written out ` +
      `at enough length that the paragraph is packed into a chunk of its own rather than ` +
      `being merged with its neighbours by the paragraph chunker, which only joins short ones.`,
  );
  let documentId: string;

  it("splits a long document into several chunks, all carrying the same document id", async () => {
    const result = await ingestDocument(
      {
        fileBuffer: Buffer.from(paragraphs.join("\n\n"), "utf-8"),
        fileName: "long-procedure.txt",
        permissions: [owner],
      },
      embedder,
      { strategy: "paragraph" },
    );
    documentId = result.documentId;

    expect(result.chunksCreated).toBeGreaterThanOrEqual(3);

    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT COUNT(*)::int AS chunks, COUNT(DISTINCT document_id)::int AS documents
       FROM document_chunks WHERE document_id = $1`,
      [documentId],
    );
    expect(rows[0]).toEqual({ chunks: result.chunksCreated, documents: 1 });
  });

  it("returns the parent document id on every retrieved chunk", async () => {
    const chunks = await hybridRetrieve(`${marker} procedure`, [owner], embedder, 5);

    // Several chunks of one document are retrieved, and every one names it.
    expect(chunks.length).toBeGreaterThanOrEqual(3);
    expect(new Set(chunks.map((chunk) => chunk.documentId))).toEqual(new Set([documentId]));
  });

  it("scores that retrieval per document, not per chunk", async () => {
    // One relevant document arriving as several chunks is one hit in one document:
    // precision 1. Divided by chunk count (the old harness) it would be 1/3 or less.
    const { retrievalScore, chunkPrecision } = await import("../../scripts/evalMetrics.mjs");
    const chunks = await hybridRetrieve(`${marker} procedure`, [owner], embedder, 5);
    const refs = chunks.map((chunk) => ({ documentId: chunk.documentId ?? null }));

    expect(retrievalScore(refs, [documentId], 5)).toEqual({ hits: 1, precision: 1, recall: 1 });
    expect(chunkPrecision(refs, [documentId], 5)).toBe(1);
  });

  it("does not return the document id of a document the caller cannot read", async () => {
    const chunks = await hybridRetrieve(
      `${marker} procedure`,
      [`stranger-${randomUUID()}`, "user"],
      embedder,
      5,
    );
    expect(chunks).toEqual([]);
  });
});

describeIntegration("evaluation summary scoping and judge failures", () => {
  const project = `itest-eval-${owner}`;
  const run = `run-${randomUUID().slice(0, 8)}:`;
  const otherRun = `other-${randomUUID().slice(0, 8)}:`;

  const judged = {
    groundedness: 0.8,
    answerRelevance: 0.6,
    hallucinated: false,
    judgeFailed: false,
    reasoning: { groundedness: "g", answerRelevance: "r", hallucination: "h" },
  } as const;

  beforeAll(async () => {
    await saveEvalResult(project, "rag", "q1", "a1", judged, `${run}1`);
    await saveEvalResult(
      project,
      "rag",
      "q2",
      "a2",
      { ...judged, groundedness: 0.4, hallucinated: true },
      `${run}2`,
    );
    // A judge failure: every verdict NULL, not 0.5 and not "clean".
    await saveEvalResult(
      project,
      "rag",
      "q3",
      "a3",
      {
        groundedness: null,
        answerRelevance: null,
        hallucinated: null,
        judgeFailed: true,
        reasoning: { groundedness: "x", answerRelevance: "x", hallucination: "x" },
      },
      `${run}3`,
    );
    // A different run, with very different numbers, that must not leak in.
    await saveEvalResult(
      project,
      "rag",
      "q4",
      "a4",
      { ...judged, groundedness: 0.0, answerRelevance: 0.0, hallucinated: true },
      `${otherRun}1`,
    );
  });

  afterAll(async () => {
    const db = await getDbAsync();
    await db.query(`DELETE FROM eval_results WHERE project = $1`, [project]);
  });

  it("averages only the rows that were judged, within the run", async () => {
    const summary = await getEvalSummary(project, { queryIdPrefix: run });

    expect(summary.total_evals).toBe(3);
    expect(summary.judged_evals).toBe(2);
    expect(summary.judge_failed_evals).toBe(1);
    // (0.8 + 0.4) / 2: the failed row is skipped, not counted as 0.5 or 0.
    expect(Number(summary.avg_groundedness)).toBeCloseTo(0.6, 3);
    expect(Number(summary.avg_answer_relevance)).toBeCloseTo(0.6, 3);
    expect(summary.hallucination_count).toBe(1);
    // 1 hallucination over 2 rows that have a verdict, not over 3 rows.
    expect(Number(summary.hallucination_rate_pct)).toBeCloseTo(50, 1);
  });

  it("covers the whole project when no scope is given, which includes the other run", async () => {
    const summary = await getEvalSummary(project);

    expect(summary.total_evals).toBe(4);
    expect(summary.judged_evals).toBe(3);
    expect(Number(summary.avg_groundedness)).toBeCloseTo((0.8 + 0.4 + 0) / 3, 3);
  });

  it("treats a prefix as a prefix, not a pattern", async () => {
    // `%` and `_` are LIKE wildcards. With starts_with they match only themselves.
    expect((await getEvalSummary(project, { queryIdPrefix: "%" })).total_evals).toBe(0);
    expect((await getEvalSummary(project, { queryIdPrefix: "run-_" })).total_evals).toBe(0);
  });

  it("returns per-request verdicts for the run", async () => {
    const rows = await getEvalRows(project, { queryIdPrefix: run });
    const byId = new Map(rows.map((row) => [row.query_id, row]));

    expect(rows).toHaveLength(3);
    expect(byId.get(`${run}1`)).toEqual({ query_id: `${run}1`, judged: true, hallucinated: false });
    expect(byId.get(`${run}2`)).toMatchObject({ judged: true, hallucinated: true });
    expect(byId.get(`${run}3`)).toEqual({ query_id: `${run}3`, judged: false, hallucinated: null });
  });

  it("records the judge failure beside the reasoning", async () => {
    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT judge_reasoning FROM eval_results WHERE project = $1 AND query_id = $2`,
      [project, `${run}3`],
    );
    expect((rows[0].judge_reasoning as { judge_failed: boolean }).judge_failed).toBe(true);
  });
});

describeIntegration("filtered vector search", () => {
  const decoyPrincipal = `decoy-${owner}`;
  const query = "zebra migration";
  // The keyword leg must not be able to rescue the answer, or this test would
  // pass whether or not the vector leg dropped the hit.
  const relevantText = "Wildebeest herds cross the river each autumn.";

  /** Deterministic noise, so a failure reproduces. */
  function noise(seed: number, scale: number, dimensions: number): number[] {
    let state = seed >>> 0 || 1;
    return Array.from({ length: dimensions }, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return (state / 0xffffffff - 0.5) * scale;
    });
  }

  function normalise(vector: number[]): number[] {
    const length = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
    return vector.map((value) => value / length);
  }

  const literal = (vector: number[]): string => `[${vector.join(",")}]`;

  afterAll(async () => {
    const db = await getDbAsync();
    await db.query(`DELETE FROM documents WHERE permissions @> $1::text[]`, [[decoyPrincipal]]);
  });

  it("still finds the caller's only relevant chunk behind 200 closer chunks they cannot see", async () => {
    // HNSW hands back about hnsw.ef_search (40) candidates and only then applies
    // the permissions filter. 200 closer chunks owned by someone else fill that
    // window, so without iterative scans the caller gets nothing and the service
    // reports a refusal for a document they own.
    const db = await getDbAsync();
    const base = await embedder.embed(query);
    const dimensions = base.length;

    const decoyDocument = await db.query(
      `INSERT INTO documents (name, content, permissions) VALUES ($1, $2, $3) RETURNING id`,
      ["decoys.txt", "decoys", [decoyPrincipal]],
    );
    const decoyId = decoyDocument.rows[0].id as string;
    const relevantDocument = await db.query(
      `INSERT INTO documents (name, content, permissions) VALUES ($1, $2, $3) RETURNING id`,
      ["herds.txt", relevantText, [owner]],
    );
    const relevantId = relevantDocument.rows[0].id as string;

    // Decoys sit almost exactly on the query; the caller's chunk is a little
    // further out, but still inside the relevance ceiling.
    for (let index = 0; index < 200; index++) {
      const jitter = noise(index + 1, 0.02, dimensions);
      const vector = normalise(base.map((value, i) => value + jitter[i]));
      await db.query(
        `INSERT INTO document_chunks
           (document_id, doc_name, chunk_index, chunk_text, embedding, permissions)
         VALUES ($1, 'decoys.txt', $2, $3, $4::vector, $5)`,
        [decoyId, index, `decoy filler number ${index}`, literal(vector), [decoyPrincipal]],
      );
    }
    const offset = noise(9_999, 0.05, dimensions);
    const relevantVector = normalise(base.map((value, i) => value + offset[i]));
    await db.query(
      `INSERT INTO document_chunks
         (document_id, doc_name, chunk_index, chunk_text, embedding, permissions)
       VALUES ($1, 'herds.txt', 0, $2, $3::vector, $4)`,
      [relevantId, relevantText, literal(relevantVector), [owner]],
    );
    // Statistics so the planner has a reason to prefer the HNSW index.
    await db.query("ANALYZE document_chunks");

    const { rows } = await db.query(`SELECT ($1::vector <=> $2::vector) AS distance`, [
      literal(base),
      literal(relevantVector),
    ]);
    expect(Number(rows[0].distance)).toBeLessThan(embedder.maxCosineDistance);

    const chunks = await hybridRetrieve(query, principals, embedder, 5);
    expect(chunks.map((chunk) => chunk.text)).toContain(relevantText);
  });
});

describeIntegration("persistence", () => {
  it("round-trips per-user memory through user_memory_kv", async () => {
    const memory = new MemoryStore(new PostgresKVStore());
    await memory.appendInteraction(owner, "first question", "user");
    await memory.appendInteraction(owner, "second question", "user");

    const loaded = await memory.getMemory(owner);
    expect(loaded?.recentInteractions).toEqual(["first question", "second question"]);

    await memory.clearMemory(owner);
    expect(await memory.getMemory(owner)).toBeNull();
  });

  it("writes tool records to copilot_records", async () => {
    const result = await executeToolCall(
      { tool: "write_db_record", params: { note: "integration" }, userId: owner },
      { userId: owner, allowedTools: ["write_db_record"] },
    );

    expect(result.success).toBe(true);
    expect(result.message).toMatch(/PostgreSQL/);

    const db = await getDbAsync();
    const { rows } = await db.query(`SELECT data FROM copilot_records WHERE user_id = $1`, [owner]);
    expect(rows).toHaveLength(1);
    expect((rows[0].data as { note: string }).note).toBe("integration");
  });

  it("records one request_logs row per call with computed cost and correlation id", async () => {
    // A model that the pricing table actually covers. Asserting a real price
    // against an unpriced model is how this test used to pass zero as 0.59.
    const model = "openai/gpt-oss-120b";
    expect(isPricedModel(model)).toBe(true);

    const requestId = randomUUID();
    await logRequest({
      project: "enterprise-ai-copilot",
      endpoint: "/integration",
      userId: owner,
      requestId,
      latencyMs: 12,
      tokensIn: 1_000_000,
      tokensOut: 1_000_000,
      model,
      status: "success",
    });

    const db = await getDbAsync();
    const { rows } = await db.query(
      `SELECT cost_usd, model, request_id FROM request_logs WHERE user_id = $1`,
      [owner],
    );
    expect(rows).toHaveLength(1);
    // 1M input at $0.15 + 1M output at $0.75.
    expect(Number(rows[0].cost_usd)).toBeCloseTo(0.9, 4);
    expect(rows[0].model).toBe(model);
    // The correlation id has to survive the round trip, or /telemetry cannot
    // resolve the id handed to the caller.
    expect(rows[0].request_id).toBe(requestId);

    const stats = await getStats("enterprise-ai-copilot");
    expect(stats.total_requests).toBeGreaterThan(0);
  });

  it("prices every model the service is configured to call", async () => {
    // Guards the failure mode this suite previously had: spend silently recorded
    // as zero because the model in use was missing from the pricing table.
    for (const tier of ["fast", "balanced", "powerful"] as const) {
      expect(isPricedModel(modelForTier(tier))).toBe(true);
    }
    expect(isPricedModel(DEFAULT_MODEL)).toBe(true);
  });

  it("versions the active prompt and reads it back", async () => {
    const prompt = await resolvePrompt(
      "enterprise-ai-copilot",
      "rag-system",
      "fallback prompt",
      DEFAULT_MODEL,
    );
    expect(prompt.version).toBeGreaterThan(0);
    expect(prompt.content.length).toBeGreaterThan(0);
  });

  it("appends concurrent interactions without losing any", async () => {
    // The reason KVStore.update exists: get-then-set drops writes when two turns
    // from the same user overlap, and the loss is invisible afterwards.
    const memory = new MemoryStore(new PostgresKVStore());
    const user = `${owner}-concurrent`;
    const summaries = Array.from({ length: 8 }, (_, index) => `turn ${index}`);

    await Promise.all(summaries.map((summary) => memory.appendInteraction(user, summary, "user")));

    const loaded = await memory.getMemory(user);
    expect(loaded?.recentInteractions).toHaveLength(summaries.length);
    expect([...(loaded?.recentInteractions ?? [])].sort()).toEqual([...summaries].sort());

    await memory.clearMemory(user);
  });
});

describeIntegration("deletion", () => {
  async function ingestScratch(): Promise<string> {
    const result = await ingestDocument(
      {
        fileBuffer: Buffer.from(POLICY, "utf-8"),
        fileName: "scratch.txt",
        permissions: [owner],
      },
      embedder,
      { strategy: "paragraph" },
    );
    return result.documentId;
  }

  it("removes a document and cascades to its chunks", async () => {
    const documentId = await ingestScratch();
    const before = await countChunks();

    const deleted = await deleteDocument(documentId, principals);
    expect(deleted?.documentName).toBe("scratch.txt");
    expect(deleted?.chunksDeleted).toBeGreaterThan(0);

    const after = await countChunks();
    expect(after.documents).toBe(before.documents - 1);
    expect(after.chunks).toBe(before.chunks - (deleted?.chunksDeleted ?? 0));

    // Second delete finds nothing, so the endpoint is idempotent.
    expect(await deleteDocument(documentId, principals)).toBeNull();
  });

  it("refuses to delete a document the caller cannot see", async () => {
    const documentId = await ingestScratch();

    // Reported as absent rather than forbidden, so ids cannot be enumerated.
    expect(await deleteDocument(documentId, [`stranger-${randomUUID()}`])).toBeNull();

    // Still there for someone who can see it.
    expect(await deleteDocument(documentId, principals)).not.toBeNull();
  });

  it("rejects a malformed document id before querying", async () => {
    await expect(deleteDocument("not-a-uuid", principals)).rejects.toThrow(/not a valid document/);
  });
});
