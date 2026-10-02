/**
 * Shared observability — latency, token usage and cost per request.
 *
 * Every wrapped handler writes exactly one row to `request_logs`, so the table
 * can be treated as a request ledger: counting rows counts requests. Handlers
 * that call an LLM report their token usage through the context object rather
 * than logging a second row of their own.
 */

import { getDbAsync } from "./db.js";

/**
 * Groq list prices in USD per 1M tokens.
 *
 * An unpriced model yields a cost of 0, which would quietly under-report spend,
 * so `logRequest` warns once per unknown model rather than staying silent.
 */
export const COST_PER_1M_TOKENS: Readonly<Record<string, { input: number; output: number }>> = {
  "openai/gpt-oss-120b": { input: 0.15, output: 0.75 },
  "openai/gpt-oss-20b": { input: 0.1, output: 0.5 },
  "qwen/qwen3.8-27b": { input: 0.29, output: 0.59 },
  // Injection classifier. Priced despite being almost free to run — an unpriced
  // model records 0 spend, which is indistinguishable from not being called, and
  // "is the security layer actually running?" is a question the ledger should be
  // able to answer. It emits no completion tokens, so only the input rate bites.
  "meta-llama/llama-prompt-guard-2-86m": { input: 0.04, output: 0.04 },

  // ── Local models ──────────────────────────────────────────────────────────
  //
  // The decision system's churn model is a logistic regression that runs
  // in-process. It consumes no tokens and generates no provider invoice, so its
  // marginal cost is zero — and that zero is a *measurement*, not a gap.
  //
  // It is listed here rather than left absent precisely because of the
  // distinction the `request_logs.cost_usd` comment draws. An absent model
  // yields a cost of 0 plus a "no price for model" warning, which says "we do
  // not know what this cost". For a model with no provider on the other end,
  // we do know: nothing. Listing it at zero records the known figure and keeps
  // the model id in the ledger, so `/telemetry` can still answer "which model
  // served this request" instead of reporting NULL.
  //
  // Priced by family rather than by exact id — see LOCAL_ZERO_COST_PREFIXES.
};

/**
 * In-process models, priced at zero by family prefix.
 *
 * This table used to pin the exact string `churn-logreg-55f-thr0.5400`, and
 * that was a latent bug rather than a stylistic choice. The decision system's
 * `MODEL_VERSION` encodes its decision threshold, so retuning the threshold
 * renames the model — and retuning is a routine, expected operation. When the
 * threshold moved from 0.5400 to 0.3300 the served model fell out of the
 * pricing table, which meant every prediction logged
 * `No price for model 'churn-logreg-55f-thr0.3300'` and recorded a cost of 0
 * for the "we do not know" reason instead of the "it is genuinely free" reason.
 *
 * The two zeros are numerically identical and semantically opposite, which is
 * the exact confusion the comment above exists to prevent. Keying on the family
 * fixes it at the cause: a local model's cost does not depend on its threshold,
 * so the price should not be looked up by a string that contains one.
 */
export const LOCAL_ZERO_COST_PREFIXES: readonly string[] = ["churn-logreg-"];

function isLocalZeroCostModel(model: string): boolean {
  return LOCAL_ZERO_COST_PREFIXES.some((prefix) => model.startsWith(prefix));
}

/**
 * Whether spend for `model` can be attributed at all.
 *
 * Exposed so that callers and tests can assert the pricing table covers the
 * models actually in use. A model missing from the table costs 0, which looks
 * like a correct number rather than an absent one — so it is worth checking
 * deliberately instead of discovering it from a suspiciously cheap invoice.
 */
export function isPricedModel(model: string): boolean {
  return (
    Object.prototype.hasOwnProperty.call(COST_PER_1M_TOKENS, model) ||
    isLocalZeroCostModel(model)
  );
}

const unpricedModels = new Set<string>();

export interface RequestMetrics {
  project: string;
  endpoint: string;
  userId?: string;
  /** Correlation id echoed to the caller as X-Request-Id. */
  requestId?: string;
  latencyMs: number;
  tokensIn?: number;
  tokensOut?: number;
  model?: string;
  status: "success" | "error";
  errorMsg?: string;
}

export function computeCost(model?: string, tokensIn = 0, tokensOut = 0): number {
  if (!model) return 0;
  // Guarded lookup: a plain `table[model]` also answers for inherited property
  // names such as "constructor", which would yield a NaN cost rather than 0.
  // A local model costs nothing and is known to cost nothing, so it returns
  // before the warning below. Without this it would be indistinguishable from a
  // model nobody priced.
  if (isLocalZeroCostModel(model)) return 0;

  const pricing = Object.prototype.hasOwnProperty.call(COST_PER_1M_TOKENS, model)
    ? COST_PER_1M_TOKENS[model]
    : undefined;
  if (!pricing) {
    // Report an unpriced model once: silently costing it at zero would make the
    // spend figures look correct while being wrong.
    if (!unpricedModels.has(model)) {
      unpricedModels.add(model);
      console.warn(`[observability] No price for model '${model}' — cost will be recorded as 0.`);
    }
    return 0;
  }
  return (tokensIn / 1_000_000) * pricing.input + (tokensOut / 1_000_000) * pricing.output;
}

export async function logRequest(metrics: RequestMetrics): Promise<void> {
  const cost = computeCost(metrics.model, metrics.tokensIn, metrics.tokensOut);
  try {
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO request_logs
         (request_id, project, endpoint, user_id, latency_ms, tokens_in, tokens_out, cost_usd, model, status, error_msg)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)`,
      [
        metrics.requestId ?? null,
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
