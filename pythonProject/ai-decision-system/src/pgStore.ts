/**
 * PostgreSQL-backed prediction store.
 *
 * ── WHY THIS FILE IS ALMOST ENTIRELY REWRITTEN ──────────────────────────────
 *
 * Every statement in it named columns that do not exist. The `predictions`
 * table in `infra/postgres/init.sql` declares:
 *
 *   id SERIAL PRIMARY KEY, prediction_id TEXT UNIQUE NOT NULL,
 *   input_features JSONB NOT NULL, prediction TEXT NOT NULL,
 *   confidence NUMERIC(5,4) NOT NULL, top_features JSONB,
 *   recommendation TEXT, model_version TEXT, created_at TIMESTAMPTZ
 *
 * The INSERT wrote `input_fields`, `label` and `explanation` — none of which
 * are columns — put a `randomUUID()` into `id`, which is an INTEGER, and never
 * supplied `prediction_id`, which is `UNIQUE NOT NULL`. Four independent
 * reasons for the same statement to fail. Every read was broken the same way:
 * `SELECT *` succeeded and `mapRow` then read `row.input_fields`, `row.label`
 * and `row.explanation`, all of which were `undefined` — producing a
 * well-formed object full of empty values rather than an error.
 *
 * `getStats` additionally filtered on `label = 'churn'` / `'no-churn'`, which
 * are not the labels the engine emits even once the column name is corrected,
 * so every count it returned would have been zero.
 *
 * The consequence was not subtle. `index.ts` requires `DATABASE_URL`, and
 * `createStore()` selects this store whenever it is set — so in the deployed
 * configuration `POST /predict` answered 500 on every request. The service was
 * non-functional, and had been for its whole existence.
 *
 * Nothing caught it because the only suite that claimed to be integration
 * testing (`src/integration.test.ts`) constructed an `InMemoryPredictionStore`
 * and never opened a connection. This is the third time this exact defect has
 * appeared on this platform — the automation system and the multimodal service
 * both shipped SQL that did not match the schema, both because their tests
 * mocked the database — and it is why `pgStore.integration.test.ts` runs
 * against the real `init.sql`.
 *
 * ── THREE DELIBERATE CHOICES ────────────────────────────────────────────────
 *
 * Columns are listed explicitly in every SELECT rather than using `SELECT *`.
 * A dropped or renamed column then fails loudly at the query instead of
 * arriving as `undefined` — which is precisely how the previous version hid its
 * own breakage for so long.
 *
 * `id` is never written. It is a SERIAL surrogate key owned by the database;
 * the service's identifier is `prediction_id`, and conflating the two is what
 * put a UUID into an integer column.
 *
 * Reads take an owner filter rather than offering an unscoped variant, so
 * forgetting to scope is a type error rather than a data leak.
 */

import { getDbAsync } from "../../shared/db.js";
import { CHURN, NO_CHURN, type ChurnLabel } from "./engine.js";
import type { FeatureContribution, PredictionStats, StoredPrediction } from "./types.js";
import type { OwnerScope, PageCursor, PredictionStore } from "./store.js";

/** The columns every read selects. */
const COLUMNS = `prediction_id, user_id, input_features, prediction, confidence,
                 top_features, recommendation, model_version, created_at`;

/**
 * Turn an owner scope into a SQL predicate and its parameters.
 *
 * `admin` sees every row; everyone else sees only their own. Returned as a
 * fragment plus params so that each query builds exactly one parameter list and
 * nothing is interpolated into SQL.
 */
function ownerClause(scope: OwnerScope, firstParam: number): { sql: string; params: string[] } {
  if (scope.kind === "all") return { sql: "", params: [] };
  return { sql: `WHERE user_id = $${firstParam}`, params: [scope.userId] };
}

export class PgPredictionStore implements PredictionStore {
  async add(prediction: StoredPrediction): Promise<void> {
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO predictions
         (prediction_id, user_id, input_features, prediction, confidence,
          top_features, recommendation, model_version, created_at)
       VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
       ON CONFLICT (prediction_id) DO NOTHING`,
      [
        prediction.id,
        prediction.userId,
        JSON.stringify(prediction.input),
        prediction.label,
        prediction.confidence,
        JSON.stringify(prediction.explanation),
        prediction.recommendation,
        prediction.modelVersion,
        prediction.timestamp,
      ],
    );
  }

  /**
   * One keyset page, newest first.
   *
   * The row comparison `(created_at, prediction_id) < ($n, $m)` is what makes
   * this index-friendly: the planner walks `idx_predictions_keyset` (or the
   * per-owner one) from the cursor instead of reading and discarding every
   * earlier row, which is what `OFFSET` does. `prediction_id` is the tie-break
   * because it is UNIQUE; it is compared `COLLATE "C"` so the order is the same
   * in every database locale and in the in-memory store.
   *
   * The cursor carries `created_at` at millisecond precision, which is all the
   * service ever writes. A row inserted by other means with sub-millisecond
   * precision could be skipped at a page boundary.
   */
  async getPage(
    scope: OwnerScope,
    limit: number,
    after?: PageCursor,
    label?: string,
  ): Promise<StoredPrediction[]> {
    const db = await getDbAsync();
    const params: (string | number)[] = [];
    const conditions: string[] = [];
    if (scope.kind === "own") {
      params.push(scope.userId);
      conditions.push(`user_id = $${params.length}`);
    }
    if (label !== undefined) {
      params.push(label);
      conditions.push(`prediction = $${params.length}`);
    }
    if (after) {
      params.push(after.timestamp, after.id);
      conditions.push(
        `(created_at, prediction_id COLLATE "C") < ($${params.length - 1}::timestamptz, $${params.length}::text COLLATE "C")`,
      );
    }
    params.push(limit);
    const where = conditions.length > 0 ? `WHERE ${conditions.join(" AND ")}` : "";
    const result = await db.query(
      `SELECT ${COLUMNS} FROM predictions ${where}
        ORDER BY created_at DESC, prediction_id COLLATE "C" DESC
        LIMIT $${params.length}`,
      params,
    );
    return toPredictions(result.rows);
  }

  async getAll(scope: OwnerScope): Promise<StoredPrediction[]> {
    const db = await getDbAsync();
    const owner = ownerClause(scope, 1);
    const result = await db.query(
      `SELECT ${COLUMNS} FROM predictions ${owner.sql} ORDER BY created_at DESC`,
      owner.params,
    );
    return toPredictions(result.rows);
  }

  /**
   * One prediction, or undefined.
   *
   * A row belonging to someone else reads as absent rather than forbidden, so
   * the endpoint cannot be used to discover which ids exist — the same choice
   * the automation system makes for `/jobs/{id}`.
   */
  async getById(id: string, scope: OwnerScope): Promise<StoredPrediction | undefined> {
    const db = await getDbAsync();
    const params: string[] = [id];
    let sql = `SELECT ${COLUMNS} FROM predictions WHERE prediction_id = $1`;
    if (scope.kind === "own") {
      params.push(scope.userId);
      sql += ` AND user_id = $2`;
    }
    const result = await db.query(sql, params);
    const row = result.rows[0] as Record<string, unknown> | undefined;
    return row ? mapRow(row) : undefined;
  }

  async getByLabel(label: string, scope: OwnerScope): Promise<StoredPrediction[]> {
    const db = await getDbAsync();
    const params: string[] = [label];
    let sql = `SELECT ${COLUMNS} FROM predictions WHERE prediction = $1`;
    if (scope.kind === "own") {
      params.push(scope.userId);
      sql += ` AND user_id = $2`;
    }
    const result = await db.query(`${sql} ORDER BY created_at DESC`, params);
    return toPredictions(result.rows);
  }

  async getLabelDistribution(scope: OwnerScope): Promise<Record<string, number>> {
    const db = await getDbAsync();
    const owner = ownerClause(scope, 1);
    const result = await db.query(
      `SELECT prediction, COUNT(*)::int AS count
         FROM predictions ${owner.sql}
        GROUP BY prediction`,
      owner.params,
    );
    // `pg` types `rows` as `any[]`, so the shape is asserted once rather than
    // smuggled in through an annotated callback parameter.
    const rows = result.rows as { prediction: string; count: number }[];
    return Object.fromEntries(rows.map((row) => [row.prediction, row.count]));
  }

  /**
   * Aggregates for `/status`.
   *
   * The label literals come from `engine.ts` rather than being typed out here,
   * so a change to the vocabulary cannot leave this query silently counting
   * nothing — which is exactly what the previous `FILTER (WHERE label =
   * 'churn')` did.
   */
  async getStats(scope: OwnerScope): Promise<PredictionStats> {
    const db = await getDbAsync();
    const params: string[] = [CHURN, NO_CHURN];
    let sql = `SELECT
                 COUNT(*)::int                                 AS total,
                 COUNT(*) FILTER (WHERE prediction = $1)::int   AS churn,
                 COUNT(*) FILTER (WHERE prediction = $2)::int   AS no_churn,
                 AVG(confidence)::float                         AS avg_confidence
               FROM predictions`;
    if (scope.kind === "own") {
      params.push(scope.userId);
      sql += ` WHERE user_id = $3`;
    }
    const result = await db.query(sql, params);
    const row = result.rows[0] as {
      total: number;
      churn: number;
      no_churn: number;
      avg_confidence: number | null;
    };
    return {
      total: row.total,
      churn: row.churn,
      noChurn: row.no_churn,
      avgConfidence: row.avg_confidence,
    };
  }
}

/**
 * Map a result set.
 *
 * `pg` types `rows` as `any[]`, so the cast happens once here rather than at
 * every call site — where `rows.map(mapRow)` would pass `any` into a typed
 * parameter and lint would (correctly) object at each one.
 */
function toPredictions(rows: unknown[]): StoredPrediction[] {
  return rows.map((row) => mapRow(row as Record<string, unknown>));
}

/**
 * Map one row to a `StoredPrediction`.
 *
 * A free function, not a method: the previous version passed `this.mapRow`
 * straight into `result.rows.map(...)`, which detaches it from its receiver. It
 * happened to work only because the body never used `this` — a latent bug one
 * refactor away from a runtime error.
 */
function mapRow(row: Record<string, unknown>): StoredPrediction {
  const createdAt = row.created_at;
  return {
    id: row.prediction_id as string,
    userId: (row.user_id ?? null) as string | null,
    // `created_at` is NOT NULL in the schema, so an unparseable value means the
    // row did not come from this table, and coercing it would hide that.
    timestamp:
      createdAt instanceof Date
        ? createdAt.toISOString()
        : new Date(String(createdAt)).toISOString(),
    input: row.input_features as Record<string, unknown>,
    label: row.prediction as ChurnLabel,
    // NUMERIC arrives from node-postgres as a string, to avoid float precision
    // loss, so it has to be parsed rather than cast.
    confidence: parseFloat(String(row.confidence)),
    // `top_features` is nullable; an absent explanation is an empty list, not
    // `undefined` leaking into a `.map()` on the caller's side.
    explanation: (row.top_features ?? []) as FeatureContribution[],
    recommendation: (row.recommendation ?? "") as string,
    modelVersion: (row.model_version ?? "unknown") as string,
  };
}
