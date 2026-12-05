/**
 * HTTP surface of the AI Decision System.
 *
 * ── WHAT CHANGED, AND WHY ───────────────────────────────────────────────────
 *
 * This module previously had no authentication of any kind. `POST /predict` ran
 * the model and wrote a row for any caller who could reach the port, and
 * `GET /predictions` returned every prediction in the table to the same
 * anonymous caller — including each one's `input_features`, which for this
 * dataset is a named customer's contract, tenure, payment method and monthly
 * charges. `GET /telemetry` served the request ledger on the same terms.
 *
 * It also reported figures nobody had measured. `/telemetry` attached
 * `latencyMs: 0, tokensIn: 0, tokensOut: 0, costUsd: 0, success: true` and
 * `modelId: "stacked-ensemble-xgb-lgbm-rf"` to every record — a hardcoded model
 * name that misdescribes what actually runs, next to a hardcoded success flag
 * that made failure unrepresentable.
 *
 * Errors were `{ error: string }`, which is not the envelope the other four
 * services answer, so no shared client and no contract test could treat this
 * service like its siblings. On the `/telemetry` path it was
 * `{ error: (err as Error).message }` — the raw driver message, which names the
 * database host, port and name.
 *
 * Validation checked that eighteen keys were present and nothing about their
 * values, so `{"tenure": "banana"}` scored as a zero-tenure customer and came
 * back with a confident recommendation attached.
 *
 * The structure now matches the other four services: one `authorize` call per
 * protected route, one `{error, code, requestId}` envelope, `X-Request-Id` on
 * every response, `/health` for liveness and `/status` for readiness.
 */

import http from "node:http";
import { randomUUID } from "node:crypto";

import { withObservability } from "../../shared/observability.js";
import { checkRateLimit } from "../../shared/security.js";
import { hasPermission, type Role } from "../../shared/security.js";
import { authenticate, generateToken, tokenEndpointEnabled, type TokenPayload } from "./auth.js";
import { HttpError, toErrorResponse } from "./errors.js";
import {
  ATTRIBUTION_BASELINE,
  CHURN,
  MODEL_HASH,
  MODEL_VERSION,
  NO_CHURN,
  decisionThreshold,
  estimateTimeToChurn,
  explain,
  predict,
  recommend,
} from "./engine.js";
import { generateInsights, INSIGHTS_WINDOW } from "./insights.js";
import { recentRequests } from "./requestLog.js";
import {
  InMemoryPredictionStore,
  type OwnerScope,
  type PageCursor,
  type PredictionStore,
} from "./store.js";
import { PgPredictionStore } from "./pgStore.js";
import { assertValidInput, REQUIRED_INPUT_FIELDS } from "./validation.js";
import type { InputRecord, StoredPrediction } from "./types.js";

const SERVICE = "ai-decision-system";

/**
 * Request body ceiling.
 *
 * A prediction payload is eighteen fields. The body was read with an unbounded
 * `req.on("data", chunk => data += chunk)`, so a single request could buffer
 * arbitrary memory before anything looked at it.
 */
const MAX_BODY_BYTES = Number(process.env.MAX_BODY_BYTES ?? 16 * 1024);

/**
 * `/predictions` page size. Each row carries the full `input_features` JSONB,
 * so the cap bounds both memory and response size.
 */
const DEFAULT_PAGE_SIZE = 100;
const MAX_PAGE_SIZE = 1000;

/** Routes that exist, used to answer 405 rather than 404 for a wrong verb. */
const ROUTES: Readonly<Record<string, readonly string[]>> = {
  "/": ["GET"],
  "/health": ["GET"],
  "/status": ["GET"],
  "/token": ["POST"],
  "/predict": ["POST"],
  "/predictions": ["GET"],
  "/insights": ["GET"],
  "/telemetry": ["GET"],
};

export function createStore(): PredictionStore {
  if (process.env.DATABASE_URL) return new PgPredictionStore();
  console.warn("[store] DATABASE_URL not set — using the in-memory store");
  return new InMemoryPredictionStore();
}

// ── Response helpers ───────────────────────────────────────────────────────

function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": process.env.CORS_ORIGIN ?? "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    // `Authorization` was missing, so a browser could not have sent a bearer
    // token even once the routes started requiring one.
    "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Request-Id",
  };
}

function sendJson(
  res: http.ServerResponse,
  status: number,
  body: unknown,
  requestId: string,
  extraHeaders: Record<string, string> = {},
): void {
  res.writeHead(status, {
    "Content-Type": "application/json",
    "X-Request-Id": requestId,
    ...corsHeaders(),
    ...extraHeaders,
  });
  res.end(JSON.stringify(body));
}

/**
 * Send a failure in the shared envelope.
 *
 * The cause is logged against the correlation id and never forwarded, so an
 * operator can find it and the caller cannot read the connection string out of
 * it.
 */
function sendError(
  res: http.ServerResponse,
  requestId: string,
  error: unknown,
  context: { method: string; path: string },
  extraHeaders: Record<string, string> = {},
): void {
  const { status, body } = toErrorResponse(error);
  if (status >= 500) {
    console.error(
      `[${SERVICE}] ${context.method} ${context.path} -> ${body.code} (${requestId}):`,
      error,
    );
  }
  sendJson(res, status, { ...body, requestId }, requestId, extraHeaders);
}

/**
 * Read and parse a JSON body, refusing anything over the ceiling.
 *
 * The limit is enforced while reading rather than after buffering: checking
 * afterwards means the memory has already been spent by the time the request is
 * rejected.
 */
async function readBody(req: http.IncomingMessage): Promise<unknown> {
  const declared = req.headers["content-length"];
  if (declared !== undefined) {
    const length = Number(declared);
    if (!Number.isFinite(length)) {
      throw new HttpError(400, "invalid_field", "Invalid Content-Length header");
    }
    if (length > MAX_BODY_BYTES) {
      throw new HttpError(
        413,
        "payload_too_large",
        `Request body must be at most ${MAX_BODY_BYTES} bytes`,
      );
    }
  }

  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buffer = chunk as Buffer;
    total += buffer.length;
    if (total > MAX_BODY_BYTES) {
      throw new HttpError(
        413,
        "payload_too_large",
        `Request body must be at most ${MAX_BODY_BYTES} bytes`,
      );
    }
    chunks.push(buffer);
  }

  const raw = Buffer.concat(chunks).toString("utf-8");
  if (raw.trim().length === 0) return {};
  try {
    return JSON.parse(raw);
  } catch {
    throw new HttpError(400, "invalid_json", "Request body is not valid JSON");
  }
}

// ── Authorisation ──────────────────────────────────────────────────────────

function bearer(req: http.IncomingMessage): string | undefined {
  const header = req.headers.authorization;
  if (!header) return undefined;
  const [scheme, token] = header.split(" ");
  return scheme?.toLowerCase() === "bearer" ? token : undefined;
}

/**
 * Authenticate, then check the role may perform `action`.
 *
 * `/predict` requires `execute`, not `chat`. Scoring a customer looks like a
 * read, but it runs a model and writes a durable, auditable row that a
 * retention team may act on — so `readonly` must not reach it, for the same
 * reason it cannot reach the planning agent's `/run` or the automation system's
 * `/jobs`. Reads require `chat`, which `readonly` does hold.
 */
function authorize(req: http.IncomingMessage, action: string): TokenPayload {
  const payload = authenticate(bearer(req));
  if (!hasPermission(payload.role, action)) {
    throw new HttpError(
      403,
      "forbidden",
      `Role '${payload.role}' is not permitted to perform '${action}'`,
    );
  }
  return payload;
}

/** Admins read everything; everyone else reads only their own rows. */
function scopeFor(payload: TokenPayload): OwnerScope {
  return payload.role === "admin" ? { kind: "all" } : { kind: "own", userId: payload.userId };
}

/**
 * Per-subject rate limit.
 *
 * Inference is cheap but not free, and each call writes two rows. The shared
 * limiter fails closed, so an unreachable Redis rejects rather than silently
 * becoming unlimited.
 *
 * Note what is deliberately *not* run here: prompt-injection screening. The
 * other four services pass caller text to a language model, so a crafted string
 * is an attack surface. This service has no prompt and no free-text field — the
 * inputs are four bounded numbers and fourteen closed enumerations, validated
 * against the model's own categories in `validation.ts`, and the model is a dot
 * product. Scanning an enum for "ignore all previous instructions" would be
 * ceremony, and ceremony in a security layer is how the parts that matter stop
 * being read.
 */
async function enforceRateLimit(payload: TokenPayload): Promise<void> {
  const decision = await checkRateLimit(payload.userId, SERVICE);
  if (decision.allowed) return;
  if (decision.degraded) {
    throw new HttpError(
      503,
      "rate_limiter_unavailable",
      "The rate limiter is unavailable and this service is configured to fail closed",
    );
  }
  throw new HttpError(
    429,
    "rate_limited",
    `Rate limit exceeded. Try again in ${decision.resetInSeconds}s`,
  );
}

// ── Server ─────────────────────────────────────────────────────────────────

export function createServer(store: PredictionStore = createStore()): http.Server {
  return http.createServer((req, res) => {
    void handle(req, res, store);
  });
}

async function handle(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  store: PredictionStore,
): Promise<void> {
  const method = req.method ?? "GET";
  const url = new URL(req.url ?? "/", "http://localhost");
  const path = url.pathname;

  // An inbound correlation id is adopted so a trace can span services, which is
  // what makes the id useful across this platform rather than only within one
  // hop. Nothing here emitted or read one before.
  const requestId = (req.headers["x-request-id"] as string | undefined) || randomUUID();

  try {
    if (method === "OPTIONS") {
      res.writeHead(204, corsHeaders());
      res.end();
      return;
    }

    if (method === "GET" && path === "/health") {
      // Liveness, and it touches no dependencies on purpose: a database outage
      // must not fail this check, because restarting the container would not fix
      // the database. Readiness lives on /status.
      sendJson(
        res,
        200,
        { status: "healthy", service: SERVICE, timestamp: new Date().toISOString() },
        requestId,
      );
      return;
    }

    if (method === "GET" && path === "/status") {
      await handleStatus(req, res, store, requestId);
      return;
    }

    if (method === "POST" && path === "/token") {
      await handleToken(req, res, requestId);
      return;
    }

    if (method === "POST" && path === "/predict") {
      await handlePredict(req, res, store, requestId);
      return;
    }

    const byId = /^\/predictions\/(.+)$/.exec(path);
    if (method === "GET" && byId) {
      // Decoded before authorize(), so a malformed escape such as `%E0%A4%A`
      // threw URIError and surfaced as a 500 with a stack trace.
      let id: string;
      try {
        id = decodeURIComponent(byId[1]);
      } catch {
        throw new HttpError(400, "invalid_path", "Malformed percent-encoding in path");
      }
      await handlePredictionById(req, res, store, requestId, id);
      return;
    }

    if (method === "GET" && path === "/predictions") {
      await handlePredictions(req, res, store, requestId, url);
      return;
    }

    if (method === "GET" && path === "/insights") {
      await handleInsights(req, res, store, requestId);
      return;
    }

    if (method === "GET" && path === "/telemetry") {
      await handleTelemetry(req, res, requestId);
      return;
    }

    if (method === "GET" && path === "/") {
      sendJson(
        res,
        200,
        {
          service: SERVICE,
          modelVersion: MODEL_VERSION,
          endpoints: Object.entries(ROUTES).map(
            ([route, methods]) => `${methods.join("|")} ${route}`,
          ),
        },
        requestId,
      );
      return;
    }

    // A known path with the wrong verb is a different mistake from an unknown
    // path, and all five services are expected to say so the same way: 405 with
    // an Allow header rather than a bare 404.
    const allowed = ROUTES[path] ?? (/^\/predictions\/.+$/.test(path) ? ["GET"] : undefined);
    if (allowed) {
      throw new HttpError(405, "method_not_allowed", `${method} is not allowed on ${path}`);
    }
    throw new HttpError(404, "not_found", "No such route");
  } catch (error) {
    const extra: Record<string, string> = {};
    if (error instanceof HttpError && error.status === 405) {
      const allowed = ROUTES[path] ?? ["GET"];
      extra.Allow = allowed.join(", ");
    }
    if (error instanceof HttpError && error.status === 404) {
      sendJson(
        res,
        404,
        {
          error: "No such route",
          code: "not_found",
          requestId,
          endpoints: Object.keys(ROUTES),
        },
        requestId,
      );
      return;
    }
    sendError(res, requestId, error, { method, path }, extra);
  }
}

// ── Route handlers ─────────────────────────────────────────────────────────

async function handleToken(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  requestId: string,
): Promise<void> {
  if (!tokenEndpointEnabled()) {
    throw new HttpError(404, "not_found", "No such route");
  }
  const body = (await readBody(req)) as { userId?: unknown; role?: unknown };
  const userId = typeof body.userId === "string" ? body.userId.trim() : "";
  if (userId.length === 0) {
    throw new HttpError(400, "invalid_field", "Field 'userId' is required");
  }
  const role = (typeof body.role === "string" ? body.role : "user") as Role;
  let token: string;
  try {
    token = generateToken({ userId, role });
  } catch {
    throw new HttpError(400, "invalid_field", `Field 'role' must be admin, user or readonly`);
  }
  sendJson(res, 200, { token, tokenType: "Bearer", expiresIn: 3600, role }, requestId);
}

async function handlePredict(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  store: PredictionStore,
  requestId: string,
): Promise<void> {
  const principal = authorize(req, "execute");
  await enforceRateLimit(principal);

  const body = await readBody(req);
  assertValidInput(body);

  // The submitted id is ignored rather than trusted: it becomes
  // `predictions.prediction_id`, which is UNIQUE, so letting a caller choose it
  // would let one caller block another's writes — or collide with their rows.
  const record: InputRecord = {
    id: randomUUID(),
    fields: (body as { fields: Record<string, number | string> }).fields,
  };

  const result = await withObservability(
    {
      project: SERVICE,
      endpoint: "/predict",
      userId: principal.userId,
      requestId,
      // Recorded so the ledger can answer "which model served this request".
      // It is priced at zero in shared/observability.ts because it runs
      // in-process: that zero is a measurement, not a missing price.
      model: MODEL_VERSION,
    },
    async () => {
      // `confidence` is P(churn) for both labels — the same value as
      // `churnProbability`, kept for backward compatibility. See engine.ts.
      const { label, churnProbability, confidence } = predict(record);
      const explanation = explain(record, label);
      const recommendation = recommend(label, explanation, record.fields);
      // The survival estimate was computed by code that no route called, while
      // the root README advertised "WHEN they churn" as a feature.
      const timeToChurn = estimateTimeToChurn(record, churnProbability);

      const stored: StoredPrediction = {
        id: record.id,
        userId: principal.userId,
        timestamp: new Date().toISOString(),
        input: record.fields,
        label,
        confidence,
        explanation,
        recommendation,
        modelVersion: MODEL_VERSION,
      };

      // Not swallowed. A prediction that was not stored cannot be retrieved or
      // audited, so reporting success for it is the failure that made the
      // schema mismatch invisible: /predict answered 200 and /predictions/:id
      // then 404'd forever.
      await store.add(stored);

      return { stored, timeToChurn };
    },
  );

  sendJson(
    res,
    201,
    {
      id: result.stored.id,
      label: result.stored.label,
      churnProbability: result.stored.confidence,
      confidence: result.stored.confidence,
      explanation: result.stored.explanation,
      recommendation: result.stored.recommendation,
      timeToChurn: result.timeToChurn,
      modelVersion: MODEL_VERSION,
    },
    requestId,
  );
}

async function handlePredictionById(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  store: PredictionStore,
  requestId: string,
  id: string,
): Promise<void> {
  const principal = authorize(req, "chat");
  const prediction = await store.getById(id, scopeFor(principal));
  if (!prediction) {
    // 404 rather than a distinguishable "exists but not yours": prediction ids
    // are unguessable UUIDs and should not be enumerable.
    throw new HttpError(404, "not_found", `No prediction '${id}'`);
  }
  sendJson(res, 200, prediction, requestId);
}

async function handlePredictions(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  store: PredictionStore,
  requestId: string,
  url: URL,
): Promise<void> {
  const principal = authorize(req, "chat");
  const scope = scopeFor(principal);
  const label = url.searchParams.get("label");

  if (label !== null && label !== CHURN && label !== NO_CHURN) {
    throw new HttpError(
      400,
      "invalid_field",
      `Query parameter 'label' must be ${JSON.stringify(CHURN)} or ${JSON.stringify(NO_CHURN)}`,
    );
  }

  const limit = parseLimit(url.searchParams.get("limit"));
  const after = decodeCursor(url.searchParams.get("cursor"));
  // One extra row says whether another page exists, without a COUNT.
  const rows = await store.getPage(scope, limit + 1, after, label ?? undefined);
  const predictions = rows.slice(0, limit);
  const last = predictions[predictions.length - 1];
  sendJson(
    res,
    200,
    {
      userId: principal.userId,
      count: predictions.length,
      predictions,
      limit,
      nextCursor:
        rows.length > limit && last
          ? encodeCursor({ timestamp: last.timestamp, id: last.id })
          : null,
    },
    requestId,
  );
}

/** `limit` for `/predictions`: a whole number from 1 to MAX_PAGE_SIZE. */
function parseLimit(raw: string | null): number {
  if (raw === null) return DEFAULT_PAGE_SIZE;
  if (!/^\d+$/.test(raw) || Number(raw) < 1 || Number(raw) > MAX_PAGE_SIZE) {
    throw new HttpError(
      400,
      "invalid_field",
      `Query parameter 'limit' must be a whole number from 1 to ${MAX_PAGE_SIZE}`,
    );
  }
  return Number(raw);
}

/** Opaque to callers: base64url of the last row's `(timestamp, id)`. */
function encodeCursor(cursor: PageCursor): string {
  return Buffer.from(JSON.stringify([cursor.timestamp, cursor.id])).toString("base64url");
}

function decodeCursor(raw: string | null): PageCursor | undefined {
  if (raw === null) return undefined;
  try {
    const [timestamp, id] = JSON.parse(
      Buffer.from(raw, "base64url").toString("utf-8"),
    ) as unknown[];
    if (
      typeof timestamp === "string" &&
      typeof id === "string" &&
      !Number.isNaN(Date.parse(timestamp))
    ) {
      return { timestamp: new Date(timestamp).toISOString(), id };
    }
  } catch {
    // Falls through to the same 400 as a well-formed but wrong cursor.
  }
  throw new HttpError(400, "invalid_field", "Query parameter 'cursor' is not a valid cursor");
}

async function handleInsights(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  store: PredictionStore,
  requestId: string,
): Promise<void> {
  const principal = authorize(req, "chat");
  // Only the most recent INSIGHTS_WINDOW rows, not the whole table.
  const predictions = await store.getPage(scopeFor(principal), INSIGHTS_WINDOW);
  const insights = generateInsights(predictions);
  sendJson(
    res,
    200,
    {
      insights,
      // Reported rather than implied, so a caller seeing an empty list knows
      // whether the answer is "no patterns" or "not enough data yet".
      recordsConsidered: predictions.length,
      recordsRequired: 10,
      // The most recent rows read, so `recordsConsidered` is capped here.
      recordsWindow: INSIGHTS_WINDOW,
    },
    requestId,
  );
}

async function handleTelemetry(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  requestId: string,
): Promise<void> {
  // Admin-only, matching the other four services.
  const principal = authorize(req, "admin");
  if (!process.env.DATABASE_URL) {
    throw new HttpError(503, "database_unavailable", "Telemetry requires DATABASE_URL");
  }
  const requests = await recentRequests(50, scopeFor(principal));
  // An object, not a bare array — the other services answer an object here and
  // the contract suite asserts it.
  sendJson(res, 200, { project: SERVICE, requests }, requestId);
}

async function handleStatus(
  req: http.IncomingMessage,
  res: http.ServerResponse,
  store: PredictionStore,
  requestId: string,
): Promise<void> {
  const databaseConfigured = Boolean(process.env.DATABASE_URL);
  let databaseReachable = false;
  if (databaseConfigured) {
    try {
      const { getDbAsync } = await import("../../shared/db.js");
      const db = await getDbAsync();
      await db.query("SELECT 1");
      databaseReachable = true;
    } catch {
      databaseReachable = false;
    }
  }

  const body: Record<string, unknown> = {
    status: databaseReachable ? "ok" : "degraded",
    service: SERVICE,
    // The served architecture, not the training pipeline.
    model: MODEL_VERSION,
    // SHA-256 of the served weights, scaler and threshold: the model's
    // identity, where `model` is a readable label.
    modelHash: MODEL_HASH,
    modelKind: "logistic-regression",
    decisionThreshold: decisionThreshold(),
    attributionBaseline: ATTRIBUTION_BASELINE,
    labels: [CHURN, NO_CHURN],
    requiredFields: REQUIRED_INPUT_FIELDS.length,
    database: databaseReachable
      ? "connected"
      : databaseConfigured
        ? "unavailable"
        : "not-configured",
    pipelines: ["predict", "insights"],
  };

  // Operational detail is admin-only, matching the other four services.
  let principal: TokenPayload | null = null;
  try {
    principal = authorize(req, "admin");
  } catch {
    sendJson(res, 200, body, requestId);
    return;
  }

  if (!databaseReachable) {
    // The key is present for an admin even when the figures are not. Omitting
    // it is indistinguishable from "nothing has happened yet", and zeros would
    // claim the wrong one of those.
    body.observability = { available: false, reason: "the request ledger is unreachable" };
    sendJson(res, 200, body, requestId);
    return;
  }

  const [stats, ledger] = await Promise.all([
    store.getStats(scopeFor(principal)),
    recentRequests(200, { kind: "all" }),
  ]);
  const priced = ledger.filter((row) => row.costUsd !== null);
  body.predictions = stats;
  body.observability = {
    available: true,
    requests: ledger.length,
    total_cost_usd: Number(priced.reduce((sum, row) => sum + (row.costUsd ?? 0), 0).toFixed(10)),
    // Distinguishable from "cost nothing": a request against a model with no
    // entry in the price table has an unknown cost, not a zero one.
    unpriced_requests: ledger.length - priced.length,
  };
  sendJson(res, 200, body, requestId);
}

export { MAX_BODY_BYTES };
