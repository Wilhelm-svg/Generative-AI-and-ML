/**
 * Shared observability — latency, token usage and cost per request.
 *
 * Every wrapped handler writes exactly one row to `request_logs`, so the table
 * can be treated as a request ledger: counting rows counts requests. Handlers
 * that call an LLM report their token usage through the context object rather
 * than logging a second row of their own.
 */

import { getDbAsync } from "./db.js";

/** Groq list prices in USD per 1M tokens. */
const COST_PER_1M_TOKENS: Record<string, { input: number; output: number }> = {
  "llama-3.3-70b-versatile": { input: 0.59, output: 0.79 },
  "llama-3.1-8b-instant": { input: 0.05, output: 0.08 },
  "mixtral-8x7b-32768": { input: 0.24, output: 0.24 },
};

export interface RequestMetrics {
  project: string;
  endpoint: string;
  userId?: string;
  latencyMs: number;
  tokensIn?: number;
  tokensOut?: number;
  model?: string;
  status: "success" | "error";
  errorMsg?: string;
}

export function computeCost(model?: string, tokensIn = 0, tokensOut = 0): number {
  if (!model) return 0;
  const pricing = COST_PER_1M_TOKENS[model];
  if (!pricing) return 0;
  return (tokensIn / 1_000_000) * pricing.input + (tokensOut / 1_000_000) * pricing.output;
}

export async function logRequest(metrics: RequestMetrics): Promise<void> {
  const cost = computeCost(metrics.model, metrics.tokensIn, metrics.tokensOut);
  try {
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO request_logs
         (project, endpoint, user_id, latency_ms, tokens_in, tokens_out, cost_usd, model, status, error_msg)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)`,
      [
        metrics.project,
        metrics.endpoint,
        metrics.userId ?? null,
        metrics.latencyMs,
        metrics.tokensIn ?? 0,
        metrics.tokensOut ?? 0,
        cost,
        metrics.model ?? null,
        metrics.status,
        metrics.errorMsg ?? null,
      ],
    );
  } catch (error) {
    // Telemetry must never break the request path, but a silent drop would
    // make the ledger quietly incomplete, so it is always reported.
    console.error("[observability] Failed to write request_logs row:", (error as Error).message);
  }
}

/**
 * Usage reporter handed to wrapped handlers. Calling `setUsage` more than once
 * accumulates, so a handler making several model calls still produces a single
 * row with the totals.
 */
export interface ObservabilityContext {
  setUsage(usage: { tokensIn?: number; tokensOut?: number; model?: string }): void;
}

/** Wrap an async handler so that its latency, usage and outcome are recorded. */
export async function withObservability<T>(
  metrics: Omit<RequestMetrics, "latencyMs" | "status" | "errorMsg">,
  fn: (context: ObservabilityContext) => Promise<T>,
): Promise<T> {
  const start = Date.now();
  let tokensIn = metrics.tokensIn ?? 0;
  let tokensOut = metrics.tokensOut ?? 0;
  let model = metrics.model;

  const context: ObservabilityContext = {
    setUsage(usage) {
      tokensIn += usage.tokensIn ?? 0;
      tokensOut += usage.tokensOut ?? 0;
      if (usage.model) model = usage.model;
    },
  };

  try {
    const result = await fn(context);
    await logRequest({
      ...metrics,
      tokensIn,
      tokensOut,
      model,
      latencyMs: Date.now() - start,
      status: "success",
    });
    return result;
  } catch (error) {
    await logRequest({
      ...metrics,
      tokensIn,
      tokensOut,
      model,
      latencyMs: Date.now() - start,
      status: "error",
      errorMsg: (error as Error).message,
    });
    throw error;
  }
}

export interface ProjectStats {
  total_requests: number;
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
  total_tokens: number | null;
  total_cost_usd: string | null;
  error_count: number;
  error_rate_pct: string | null;
}

/** Rolling dashboard statistics for a project. */
export async function getStats(project: string, hours = 24): Promise<ProjectStats> {
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT
       COUNT(*)::int                                                  AS total_requests,
       AVG(latency_ms)::int                                           AS avg_latency_ms,
       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms)::int  AS p95_latency_ms,
       SUM(tokens_in + tokens_out)::int                               AS total_tokens,
       SUM(cost_usd)::numeric(10,6)                                   AS total_cost_usd,
       COUNT(*) FILTER (WHERE status = 'error')::int                  AS error_count,
       ROUND(100.0 * COUNT(*) FILTER (WHERE status = 'error') / NULLIF(COUNT(*), 0), 2) AS error_rate_pct
     FROM request_logs
     WHERE project = $1 AND created_at > NOW() - (INTERVAL '1 hour' * $2)`,
    [project, hours],
  );
  return result.rows[0] as ProjectStats;
}
