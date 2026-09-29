/**
 * Integration tests against a real PostgreSQL + pgvector instance.
 *
 * These exist because the unit suite cannot catch the class of bug that
 * mattered most here: SQL that references columns the shipped schema does not
 * have. They run against the schema in infra/postgres/init.sql — never against
 * tables defined inline in a test — so a drift between code and schema fails the
 * build instead of surfacing in production.
 *
 * Run with:
 *   docker compose up -d postgres
 *   DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform npm run test:integration
 */

import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { randomUUID } from "node:crypto";
import { closeDb, getDbAsync, initDb } from "../../../shared/db.js";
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
    "[integration] DATABASE_URL is not set — skipping. To run these:\n" +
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
