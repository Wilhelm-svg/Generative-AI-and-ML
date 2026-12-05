/**
 * Integration tests against a real PostgreSQL instance and the shipped schema.
 *
 * ── WHY THIS FILE IS NOT OPTIONAL ───────────────────────────────────────────
 *
 * Every statement in `pgStore.ts` was written against columns that do not
 * exist. `predictions` declares `input_features`, `prediction` and
 * `top_features`; the INSERT wrote `input_fields`, `label` and `explanation`.
 * It put a `randomUUID()` into `id`, which is `SERIAL` — an integer — and never
 * supplied `prediction_id`, which is `UNIQUE NOT NULL`. Four independent
 * reasons for the same statement to fail.
 *
 * Since `index.ts` requires `DATABASE_URL` and the store selector prefers
 * Postgres whenever it is set, `POST /predict` answered 500 on every request in
 * the deployed configuration. The service was non-functional for its entire
 * existence.
 *
 * The previous suite could not have noticed. `src/integration.test.ts`
 * constructed an `InMemoryPredictionStore` and never opened a connection — a
 * file named for the one thing it did not do. No amount of in-memory testing
 * catches SQL that does not match a schema; only running it against
 * `infra/postgres/init.sql` does.
 *
 * This is the third time this exact defect has appeared on this platform. The
 * automation system and the multimodal service both shipped broken SQL for the
 * same reason, and both grew an integration suite as the fix.
 *
 *   docker compose up -d postgres            # from pythonProject/
 *   DATABASE_URL=postgresql://ai:ai_secret@localhost:5432/ai_platform \
 *     npm run test:integration --workspace=ai-decision-system
 *
 * Skipped, loudly, when DATABASE_URL is absent — rather than silently passing,
 * which would recreate the problem it exists to catch.
 */

import { randomUUID } from "node:crypto";
import { afterAll, describe, expect, it } from "vitest";
import { PgPredictionStore } from "./pgStore";
import { recentRequests } from "./requestLog";
import { CHURN, MODEL_VERSION, NO_CHURN } from "./engine";
import { getDbAsync } from "../../shared/db.js";
import { InMemoryPredictionStore, type OwnerScope } from "./store";
import type { StoredPrediction } from "./types";

const DSN = process.env.DATABASE_URL;
const ENABLED = Boolean(DSN) && !DSN?.includes("127.0.0.1:1");

const describeIntegration = ENABLED ? describe : describe.skip;

if (!ENABLED) {
  console.warn(
    "[integration] DATABASE_URL is not set to a real instance — skipping. " +
      "These are the only tests that can catch SQL which does not match the schema.",
  );
}

const ALL: OwnerScope = { kind: "all" };

/** A unique owner per run, so repeated runs do not interfere. */
const OWNER = `it-${randomUUID()}`;
const OTHER_OWNER = `it-other-${randomUUID()}`;

function makePrediction(overrides: Partial<StoredPrediction> = {}): StoredPrediction {
  return {
    id: `it-${randomUUID()}`,
    userId: OWNER,
    timestamp: new Date().toISOString(),
    input: { tenure: 24, MonthlyCharges: 70.35, Contract: "Month-to-month" },
    label: CHURN,
    confidence: 0.8123,
    explanation: [
      { feature: "contract_risk", impact: "positive", magnitude: 0.4213 },
      { feature: "log_tenure", impact: "negative", magnitude: 0.2011 },
    ],
    recommendation: "Offer a discounted annual contract.",
    // From the engine, not a literal: the version string encodes the threshold,
    // so a retrain changes it and a hardcoded copy here would have to be
    // hand-edited to keep passing.
    modelVersion: MODEL_VERSION,
    ...overrides,
  };
}

describeIntegration("PgPredictionStore against the shipped schema", () => {
  const store = new PgPredictionStore();

  afterAll(async () => {
    if (!ENABLED) return;
    // Leave the table as we found it, so repeated runs do not accumulate rows
    // and skew the aggregate assertions.
    const { getDbAsync, closeDb } = await import("../../shared/db.js");
    const db = await getDbAsync();
    await db.query(`DELETE FROM predictions WHERE user_id = ANY($1::text[])`, [
      [OWNER, OTHER_OWNER],
    ]);
    if (typeof closeDb === "function") await closeDb();
  });

  describe("the write that could never have worked", () => {
    it("persists a prediction and reads it back", async () => {
      // The assertion the original code could not have passed.
      const prediction = makePrediction();
      await store.add(prediction);

      const found = await store.getById(prediction.id, ALL);
      expect(found).toBeDefined();
      expect(found?.id).toBe(prediction.id);
      expect(found?.label).toBe(CHURN);
      expect(found?.recommendation).toBe(prediction.recommendation);
    });

    it("round-trips input_features as JSONB", async () => {
      // The column the INSERT called `input_fields`. Asserted by reading the
      // values back, because "it went somewhere" is not the same as "it can be
      // read".
      const prediction = makePrediction();
      await store.add(prediction);

      const found = await store.getById(prediction.id, ALL);
      expect(found?.input).toEqual({
        tenure: 24,
        MonthlyCharges: 70.35,
        Contract: "Month-to-month",
      });
    });

    it("round-trips top_features as JSONB", async () => {
      // The column the INSERT called `explanation`.
      const prediction = makePrediction();
      await store.add(prediction);

      const found = await store.getById(prediction.id, ALL);
      expect(found?.explanation).toHaveLength(2);
      expect(found?.explanation[0]).toEqual({
        feature: "contract_risk",
        impact: "positive",
        magnitude: 0.4213,
      });
    });

    it("persists model_version", async () => {
      // The column nothing ever wrote, leaving every stored decision
      // unattributable to a model.
      const prediction = makePrediction();
      await store.add(prediction);

      const found = await store.getById(prediction.id, ALL);
      expect(found?.modelVersion).toBe(MODEL_VERSION);
    });

    it("keeps confidence exact within the column's NUMERIC(5,4) precision", async () => {
      const prediction = makePrediction({ confidence: 0.5432 });
      await store.add(prediction);

      const found = await store.getById(prediction.id, ALL);
      expect(found?.confidence).toBeCloseTo(0.5432, 4);
    });

    it("lets the database own the surrogate key", async () => {
      // The original put a UUID into `id SERIAL`, which is an integer column.
      // Two rows must receive distinct generated ids without the service
      // supplying either.
      const first = makePrediction();
      const second = makePrediction();
      await store.add(first);
      await store.add(second);

      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      const result = await db.query(
        `SELECT id FROM predictions WHERE prediction_id = ANY($1::text[])`,
        [[first.id, second.id]],
      );
      const ids = result.rows.map((row: { id: number }) => row.id);
      expect(ids).toHaveLength(2);
      expect(new Set(ids).size).toBe(2);
      expect(ids.every((id: number) => Number.isInteger(id))).toBe(true);
    });

    it("is idempotent on prediction_id", async () => {
      // ON CONFLICT (prediction_id) DO NOTHING, against the real unique
      // constraint — the one the original INSERT never populated.
      const prediction = makePrediction({ confidence: 0.1111 });
      await store.add(prediction);
      await store.add({ ...prediction, confidence: 0.9999 });

      const found = await store.getById(prediction.id, ALL);
      expect(found?.confidence).toBeCloseTo(0.1111, 4);
    });
  });

  describe("reads", () => {
    it("returns undefined for an unknown id", async () => {
      expect(await store.getById(`absent-${randomUUID()}`, ALL)).toBeUndefined();
    });

    it("filters by the labels the engine emits", async () => {
      const churn = makePrediction({ label: CHURN });
      const noChurn = makePrediction({ label: NO_CHURN });
      await store.add(churn);
      await store.add(noChurn);

      const scope: OwnerScope = { kind: "own", userId: OWNER };
      const churnRows = await store.getByLabel(CHURN, scope);
      expect(churnRows.some((row) => row.id === churn.id)).toBe(true);
      expect(churnRows.some((row) => row.id === noChurn.id)).toBe(false);
    });

    it("aggregates on the real label vocabulary", async () => {
      // `getStats` filtered on 'churn'/'no-churn', which the engine never
      // emits, so every count it returned would have been zero even after the
      // column name was corrected.
      const scope: OwnerScope = { kind: "own", userId: `stats-${randomUUID()}` };
      const owner = scope.kind === "own" ? scope.userId : "";
      await store.add(makePrediction({ userId: owner, label: CHURN, confidence: 0.9 }));
      await store.add(makePrediction({ userId: owner, label: CHURN, confidence: 0.8 }));
      await store.add(makePrediction({ userId: owner, label: NO_CHURN, confidence: 0.2 }));

      const stats = await store.getStats(scope);
      expect(stats.total).toBe(3);
      expect(stats.churn).toBe(2);
      expect(stats.noChurn).toBe(1);
      expect(stats.avgConfidence).toBeCloseTo(0.6333, 3);

      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      await db.query(`DELETE FROM predictions WHERE user_id = $1`, [owner]);
    });

    it("returns newest first", async () => {
      const scope: OwnerScope = { kind: "own", userId: `order-${randomUUID()}` };
      const owner = scope.kind === "own" ? scope.userId : "";
      const older = makePrediction({
        userId: owner,
        timestamp: new Date(Date.now() - 60_000).toISOString(),
      });
      const newer = makePrediction({ userId: owner, timestamp: new Date().toISOString() });
      await store.add(older);
      await store.add(newer);

      const rows = await store.getAll(scope);
      expect(rows[0].id).toBe(newer.id);

      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      await db.query(`DELETE FROM predictions WHERE user_id = $1`, [owner]);
    });
  });

  describe("keyset pagination", () => {
    /** Walk every page of `limit` rows, the way the route does. */
    async function walk(scope: OwnerScope, limit: number, label?: string): Promise<string[]> {
      const ids: string[] = [];
      let after: { timestamp: string; id: string } | undefined;
      for (let guard = 0; guard < 100; guard += 1) {
        const page = await store.getPage(scope, limit, after, label);
        expect(page.length).toBeLessThanOrEqual(limit);
        ids.push(...page.map((row) => row.id));
        const last = page[page.length - 1];
        if (page.length < limit || !last) return ids;
        after = { timestamp: last.timestamp, id: last.id };
      }
      throw new Error("cursor never ended");
    }

    it("walks every row once, in a stable order, across identical created_at", async () => {
      const owner = `page-${randomUUID()}`;
      const stamps = [1000, 2000, 3000].map((ms) => new Date(ms).toISOString());
      const ids: string[] = [];
      for (let index = 0; index < 8; index += 1) {
        const row = makePrediction({ userId: owner, timestamp: stamps[index % 3] });
        ids.push(row.id);
        await store.add(row);
      }
      const scope: OwnerScope = { kind: "own", userId: owner };
      const reference = await walk(scope, 100);
      expect(reference).toHaveLength(8);
      for (const limit of [1, 2, 3, 5]) {
        const walked = await walk(scope, limit);
        expect(new Set(walked).size).toBe(8);
        expect(walked).toEqual(reference);
      }
      expect([...reference].sort()).toEqual([...ids].sort());
      // Same order as the in-memory store, so a cursor means the same in both.
      const memory = new InMemoryPredictionStore();
      for (const id of ids) {
        const row = await store.getById(id, ALL);
        if (row) await memory.add(row);
      }
      expect((await memory.getPage(scope, 100)).map((row) => row.id)).toEqual(reference);

      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      await db.query(`DELETE FROM predictions WHERE user_id = $1`, [owner]);
    });

    it("keeps owner and label filters on every page", async () => {
      const owner = `page-${randomUUID()}`;
      const other = `page-${randomUUID()}`;
      for (let index = 0; index < 4; index += 1) {
        const at = new Date(index * 1000).toISOString();
        await store.add(makePrediction({ userId: owner, timestamp: at, label: NO_CHURN }));
        await store.add(makePrediction({ userId: owner, timestamp: at, label: CHURN }));
        await store.add(makePrediction({ userId: other, timestamp: at, label: NO_CHURN }));
      }
      const walked = await walk({ kind: "own", userId: owner }, 3, NO_CHURN);
      expect(walked).toHaveLength(4);
      for (const id of walked) {
        const row = await store.getById(id, ALL);
        expect(row?.userId).toBe(owner);
        expect(row?.label).toBe(NO_CHURN);
      }

      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      await db.query(`DELETE FROM predictions WHERE user_id = ANY($1::text[])`, [[owner, other]]);
    });
  });

  describe("tenant scoping, enforced in SQL", () => {
    it("a caller does not see another caller's rows", async () => {
      const mine = makePrediction({ userId: OWNER });
      const theirs = makePrediction({ userId: OTHER_OWNER });
      await store.add(mine);
      await store.add(theirs);

      const rows = await store.getAll({ kind: "own", userId: OWNER });
      expect(rows.some((row) => row.id === mine.id)).toBe(true);
      expect(rows.some((row) => row.id === theirs.id)).toBe(false);
    });

    it("another caller's row reads as absent", async () => {
      const theirs = makePrediction({ userId: OTHER_OWNER });
      await store.add(theirs);

      expect(await store.getById(theirs.id, { kind: "own", userId: OWNER })).toBeUndefined();
      expect(await store.getById(theirs.id, { kind: "own", userId: OTHER_OWNER })).toBeDefined();
    });

    it("an admin scope sees both", async () => {
      const mine = makePrediction({ userId: OWNER });
      const theirs = makePrediction({ userId: OTHER_OWNER });
      await store.add(mine);
      await store.add(theirs);

      expect(await store.getById(mine.id, ALL)).toBeDefined();
      expect(await store.getById(theirs.id, ALL)).toBeDefined();
    });
  });

  describe("the schema's own constraints are real", () => {
    it("rejects a confidence outside NUMERIC(5,4)", async () => {
      // If the column accepted anything, the precision assertion above would
      // prove less than it appears to.
      await expect(store.add(makePrediction({ confidence: 12.5 }))).rejects.toThrow();
    });

    it("rejects a null prediction, which is NOT NULL", async () => {
      await expect(
        store.add(makePrediction({ label: null as unknown as typeof CHURN })),
      ).rejects.toThrow();
    });
  });
});

// ── The request ledger ─────────────────────────────────────────────────────

describeIntegration("recentRequests against the shipped request_logs schema", () => {
  /**
   * `GET /telemetry` is the other place this service issues raw SQL, and it is
   * the same class of risk that made `pgStore.ts` non-functional: a SELECT
   * naming eleven columns against a table defined in `init.sql`. Get one name
   * wrong and the endpoint answers 500 — and no unit test can tell, because a
   * mocked pool returns whatever you hand it.
   *
   * It also had 0% coverage until this file reached it, which is worth stating
   * plainly rather than excluding from the report: `/telemetry` is the endpoint
   * that used to return fabricated figures, so it is the last one that should
   * go unverified.
   */
  const LEDGER_OWNER = `it-ledger-${randomUUID()}`;
  const REQUEST_ID = randomUUID();

  it("reads back a row it wrote, with every column mapped", async () => {
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO request_logs
         (request_id, project, endpoint, user_id, latency_ms,
          tokens_in, tokens_out, cost_usd, model, status)
       VALUES ($1, 'ai-decision-system', '/predict', $2, 7, 0, 0, 0, $3, 'success')`,
      [REQUEST_ID, LEDGER_OWNER, MODEL_VERSION],
    );

    const rows = await recentRequests(200, { kind: "own", userId: LEDGER_OWNER });
    const mine = rows.find((row) => row.requestId === REQUEST_ID);

    expect(mine).toBeDefined();
    expect(mine?.endpoint).toBe("/predict");
    expect(mine?.userId).toBe(LEDGER_OWNER);
    expect(mine?.latencyMs).toBe(7);
    expect(mine?.modelId).toBe(MODEL_VERSION);
    expect(mine?.success).toBe(true);
    // A real zero, written because this model is registered in the shared price
    // table at zero cost. Distinct from the NULL case below.
    expect(mine?.costUsd).toBe(0);
    expect(typeof mine?.timestamp).toBe("string");
    expect(typeof mine?.queryId).toBe("string");
  });

  it("keeps an unpriced request null rather than reporting it as free", async () => {
    /**
     * The distinction the mapper exists to preserve.
     *
     * A model with no entry in the price table has an *unknown* cost, and
     * collapsing that to 0 would make an unmeasured request indistinguishable
     * from a genuinely free one — which is exactly the confusion the old
     * hardcoded `costUsd: 0` created. `/status` counts these separately as
     * `unpriced_requests`.
     */
    const db = await getDbAsync();
    const unpricedRequestId = randomUUID();
    await db.query(
      `INSERT INTO request_logs
         (request_id, project, endpoint, user_id, latency_ms,
          tokens_in, tokens_out, cost_usd, model, status)
       VALUES ($1, 'ai-decision-system', '/predict', $2, 5, 0, 0, NULL, 'mystery-model', 'error')`,
      [unpricedRequestId, LEDGER_OWNER],
    );

    const rows = await recentRequests(200, { kind: "own", userId: LEDGER_OWNER });
    const unpriced = rows.find((row) => row.requestId === unpricedRequestId);

    expect(unpriced).toBeDefined();
    expect(unpriced?.costUsd).toBeNull();
    // And a failure is representable, which it was not when `success` was a
    // hardcoded literal.
    expect(unpriced?.success).toBe(false);
  });

  it("scopes to the subject, so the ledger does not leak who scored whom", async () => {
    const rows = await recentRequests(200, { kind: "own", userId: `nobody-${randomUUID()}` });
    expect(rows.every((row) => row.requestId !== REQUEST_ID)).toBe(true);

    const asAdmin = await recentRequests(200, ALL);
    expect(asAdmin.some((row) => row.requestId === REQUEST_ID)).toBe(true);
  });

  it("returns newest first, so a limit keeps the most recent rows", async () => {
    const rows = await recentRequests(200, ALL);
    const times = rows.map((row) => new Date(row.timestamp).getTime());
    expect(times).toEqual([...times].sort((a, b) => b - a));
  });

  afterAll(async () => {
    const db = await getDbAsync();
    await db.query(`DELETE FROM request_logs WHERE user_id = $1`, [LEDGER_OWNER]);
  });
});
