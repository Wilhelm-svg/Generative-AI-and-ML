/**
 * Reads of the shared `request_logs` ledger, for `GET /telemetry`.
 *
 * ── WHAT THIS REPLACES ──────────────────────────────────────────────────────
 *
 * `/telemetry` did not read the ledger at all. It listed the stored predictions
 * and attached literals to each one:
 *
 *   latencyMs: 0,
 *   success: true,
 *   modelId: "stacked-ensemble-xgb-lgbm-rf",
 *   tokensIn: 0, tokensOut: 0, costUsd: 0,
 *
 * Every field was fabricated. The latency was never measured, `success: true`
 * was hardcoded so a failed request could not appear as one, and the model id
 * named an architecture that does not run at inference: `train_model.py` trains
 * that stack, then exports a separate standalone logistic regression to
 * `engine.ts` because the stack cannot be expressed as a dot product. The
 * ledger now records `MODEL_VERSION`, which names the model that answered.
 *
 * This is the same defect the automation system shipped, and the cross-service
 * contract suite carries an assertion written specifically to prevent it:
 * "Cost attribution is real, not the hardcoded zero this service used to
 * report." Project 5 was not in that suite, so nothing checked.
 *
 * Every figure here now comes from a row that `withObservability` wrote.
 */

import { getDbAsync } from "../../shared/db.js";

export interface RequestLogRecord {
  requestId: string | null;
  queryId: string;
  endpoint: string;
  userId: string | null;
  latencyMs: number;
  tokensIn: number;
  tokensOut: number;
  /** Null when the model is absent from the price table — "unknown", not "free". */
  costUsd: number | null;
  modelId: string | null;
  success: boolean;
  timestamp: string;
}

/**
 * The most recent requests this service recorded.
 *
 * Scoped by subject unless the caller is an admin, matching every other read on
 * this service: the ledger carries `user_id`, and an endpoint that returns all
 * of it to any authenticated caller leaks who has been scoring whom.
 */
export async function recentRequests(
  limit = 50,
  scope: { kind: "all" } | { kind: "own"; userId: string } = { kind: "all" },
): Promise<RequestLogRecord[]> {
  const db = await getDbAsync();
  const params: (string | number)[] = ["ai-decision-system"];
  let where = `WHERE project = $1`;
  if (scope.kind === "own") {
    params.push(scope.userId);
    where += ` AND user_id = $${params.length}`;
  }
  params.push(limit);

  const result = await db.query(
    `SELECT request_id, id, endpoint, user_id, latency_ms,
            tokens_in, tokens_out, cost_usd, model, status, created_at
       FROM request_logs
       ${where}
      ORDER BY created_at DESC
      LIMIT $${params.length}`,
    params,
  );

  return result.rows.map((row: Record<string, unknown>) => ({
    requestId: (row.request_id ?? null) as string | null,
    queryId: String(row.id),
    endpoint: row.endpoint as string,
    userId: (row.user_id ?? null) as string | null,
    latencyMs: Number(row.latency_ms),
    tokensIn: Number(row.tokens_in),
    tokensOut: Number(row.tokens_out),
    // NULL and 0 are different claims and the mapper must not conflate them.
    costUsd: row.cost_usd === null ? null : Number(row.cost_usd),
    modelId: (row.model ?? null) as string | null,
    success: row.status === "success",
    timestamp: (row.created_at as Date).toISOString(),
  }));
}
