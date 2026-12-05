/**
 * HTTP API.
 *
 * | Method | Path       | Auth | Permission | Purpose                          |
 * |--------|------------|------|------------|----------------------------------|
 * | POST   | /token     | –    | –          | issue a demo JWT (see handleToken)|
 * | POST   | /run       | JWT  | execute    | plan and execute a task          |
 * | GET    | /runs      | JWT  | chat       | the caller's own recent runs      |
 * | GET    | /health    | –    | –          | liveness, touches no dependencies |
 * | GET    | /status    | opt. | admin      | readiness; detail for admins      |
 * | GET    | /telemetry | JWT  | admin      | recent run ledger, all users      |
 *
 * Two conventions hold for every response:
 *
 *   - errors are JSON of the shape `{ error, code, requestId }`;
 *   - every response carries an `X-Request-Id` header, and that same id is
 *     written to `request_logs.request_id` and `agent_runs.request_id`.
 *
 * Authentication is not optional here. The previous version identified every
 * caller as the literal string "anonymous", which made the sliding-window rate
 * limiter a single shared bucket — one client could exhaust the quota for
 * everyone — and made `/runs` return every user's task text to any caller.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomUUID } from "node:crypto";
import { authenticate, generateToken, type TokenPayload } from "./auth.js";
import { HttpError, toErrorResponse } from "./errors.js";
import { hasPermission, ROLES, securityCheck, type Role } from "../../shared/security.js";
import { getStats, withObservability } from "../../shared/observability.js";
import { circuitState, selectModel } from "../../shared/llmops.js";
import { getDbAsync } from "../../shared/db.js";
import type { AgentResult } from "./types.js";

const PROJECT = "ai-planning-agent";

/** Task text is the only body field; a generous ceiling is still a ceiling. */
const MAX_BODY_BYTES = 64 * 1024;

const MAX_TASK_LENGTH = 4_000;

const REQUEST_ID_HEADER = "x-request-id";

export type Complexity = "low" | "medium" | "high";

const COMPLEXITIES: readonly Complexity[] = ["low", "medium", "high"];

export interface AgentServerDeps {
  /** Plan and execute a task with the chosen model. */
  runAgent(task: string, model: string): Promise<AgentResult>;
  /** Tool names, reported by /status so a misconfigured registry is visible. */
  toolNames(): string[];
}

interface RequestContext {
  requestId: string;
}

/** Shape of a joined /telemetry row; `pg` hands back untyped rows. */
interface TelemetryRow {
  request_id: string | null;
  user_id: string | null;
  task: string;
  success: boolean;
  latency_ms: number | null;
  model_used: string | null;
  created_at: Date;
  tokens_in: number | null;
  tokens_out: number | null;
  cost_usd: string | number | null;
}

/**
 * CORS.
 *
 * Permissive origin is safe for this auth model: credentials travel in an
 * `Authorization` header that client JavaScript must set explicitly, never in a
 * cookie, so there is no ambient-credential risk and
 * `Access-Control-Allow-Credentials` is never sent.
 */
function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": process.env.CORS_ORIGIN ?? "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
    "Access-Control-Expose-Headers": "X-Request-Id",
    Vary: "Origin",
  };
}

// ── Helpers ───────────────────────────────────────────────────────────────

function sendJSON(
  response: ServerResponse,
  context: RequestContext,
  status: number,
  body: unknown,
): void {
  const payload = JSON.stringify(body);
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(payload),
    "X-Request-Id": context.requestId,
    ...corsHeaders(),
  });
  response.end(payload);
}

function sendError(
  response: ServerResponse,
  context: RequestContext,
  error: unknown,
  extra: Record<string, unknown> = {},
): void {
  const { status, body } = toErrorResponse(error);
  if (status >= 500) {
    console.error(`[server] ${context.requestId} ${body.code}: ${body.error}`);
  }
  sendJSON(response, context, status, { ...body, ...extra, requestId: context.requestId });
}

/**
 * Read the body, refusing anything over the ceiling.
 *
 * On overflow the rest of the upload is drained rather than the socket being
 * destroyed, so the client receives the 413 instead of a connection reset and
 * learns why the call failed.
 */
function readBody(request: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    let rejected = false;

    request.on("data", (chunk: Buffer) => {
      if (rejected) return;
      total += chunk.length;
      if (total > MAX_BODY_BYTES) {
        rejected = true;
        chunks.length = 0;
        request.resume();
        reject(
          new HttpError(
            413,
            "payload_too_large",
            `Request body exceeds the ${MAX_BODY_BYTES} byte limit`,
          ),
        );
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      if (!rejected) resolve(Buffer.concat(chunks).toString("utf-8"));
    });
    request.on("error", (error) => {
      if (!rejected) reject(error);
    });
  });
}

async function readJsonBody(request: IncomingMessage): Promise<Record<string, unknown>> {
  const raw = await readBody(request);
  if (raw.trim().length === 0) {
    throw new HttpError(400, "empty_body", "Request body is required");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new HttpError(400, "invalid_json", "Request body is not valid JSON");
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new HttpError(400, "invalid_body", "Request body must be a JSON object");
  }
  return parsed as Record<string, unknown>;
}

function bearerToken(request: IncomingMessage): string | undefined {
  const header = request.headers.authorization;
  if (typeof header !== "string") return undefined;
  const [scheme, token] = header.split(" ");
  return scheme?.toLowerCase() === "bearer" ? token : undefined;
}

/**
 * Authenticate, then check the role may perform `action`.
 *
 * One step, so no endpoint can authenticate without authorising — the failure
 * mode where any valid token reaches an admin route.
 */
function authorize(request: IncomingMessage, action: string): TokenPayload {
  const token = authenticate(bearerToken(request));
  if (!hasPermission(token.role, action)) {
    throw new HttpError(
      403,
      "forbidden",
      `Role '${token.role}' is not permitted to perform '${action}'`,
    );
  }
  return token;
}

function isAdmin(request: IncomingMessage): boolean {
  try {
    return hasPermission(authenticate(bearerToken(request)).role, "admin");
  } catch {
    return false;
  }
}

// ── Handlers ──────────────────────────────────────────────────────────────

/**
 * Whether the demo token issuer is reachable.
 *
 * The issuer mints a signed token for **any** identity presented to it, so
 * reaching it in a real deployment is a complete authentication bypass: ask for
 * `{"userId":"anyone","role":"admin"}` and you are an admin with `execute`.
 *
 * It is therefore off by default under `NODE_ENV=production`, which is what the
 * Dockerfile sets. Previously it was on unless someone had read a README line and
 * set `DISABLE_TOKEN_ENDPOINT` — that makes the safe state the one you have to
 * opt into, which is the wrong way round for an auth bypass.
 *
 * Precedence, most specific first:
 *   DISABLE_TOKEN_ENDPOINT=true      always off, including in development
 *   ENABLE_DEMO_TOKEN_ENDPOINT=true  on even in production (the compose stack
 *                                    sets this so the documented walkthrough,
 *                                    the smoke script and the evaluation
 *                                    harness keep working against a container)
 *   otherwise                        on everywhere except production
 */
export function isTokenEndpointEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  if (env.DISABLE_TOKEN_ENDPOINT === "true") return false;
  if (env.ENABLE_DEMO_TOKEN_ENDPOINT === "true") return true;
  return env.NODE_ENV !== "production";
}

/**
 * Demo token issuer.
 *
 * A genuine system issues tokens from its identity provider. This exists so the
 * documented curl walkthrough works out of the box.
 */
async function handleToken(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
): Promise<void> {
  if (!isTokenEndpointEnabled()) {
    throw new HttpError(404, "not_found", "The demo token endpoint is disabled");
  }

  const body = await readJsonBody(request);
  const userId = body.userId;
  if (typeof userId !== "string" || userId.trim().length === 0) {
    throw new HttpError(400, "invalid_field", "Field 'userId' must be a non-empty string");
  }

  const role = (body.role ?? "user") as Role;
  if (!(ROLES as readonly string[]).includes(role)) {
    throw new HttpError(400, "invalid_field", `Field 'role' must be one of: ${ROLES.join(", ")}`);
  }

  const expiresInSeconds = 3600;
  sendJSON(response, context, 200, {
    token: generateToken({ userId, role }, expiresInSeconds),
    tokenType: "Bearer",
    expiresIn: expiresInSeconds,
    role,
  });
}

async function handleRun(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: AgentServerDeps,
  tracker: RunTracker,
): Promise<void> {
  // `execute`, not `chat`: a run invokes external tools and can issue HTTP
  // writes to third-party systems, which is not something a read-only role
  // should be able to trigger.
  const token = authorize(request, "execute");
  if (tracker.isDraining) {
    throw new HttpError(503, "shutting_down", "The service is shutting down; retry shortly");
  }
  const body = await readJsonBody(request);

  const task = body.task;
  if (typeof task !== "string" || task.trim().length === 0) {
    throw new HttpError(400, "invalid_field", "Field 'task' must be a non-empty string");
  }
  if (task.length > MAX_TASK_LENGTH) {
    throw new HttpError(400, "invalid_field", `Field 'task' exceeds ${MAX_TASK_LENGTH} characters`);
  }

  const complexity = (body.complexity ?? "medium") as Complexity;
  if (!COMPLEXITIES.includes(complexity)) {
    throw new HttpError(
      400,
      "invalid_field",
      `Field 'complexity' must be one of: ${COMPLEXITIES.join(", ")}`,
    );
  }

  // Scoped to the authenticated subject, so one caller's traffic cannot consume
  // another's quota, and an injection attempt is attributed to whoever sent it.
  const security = await securityCheck(task, token.userId, PROJECT, token.role, "chat");
  if (!security.passed) {
    throw new HttpError(
      security.statusCode ?? 400,
      security.code ?? "request_blocked",
      security.reason ?? "Request blocked",
    );
  }

  const model = selectModel(complexity);
  // The run_id is minted here, never taken from the caller: it is UNIQUE, so a
  // reused or pre-claimed X-Request-Id would otherwise make the audit insert fail.
  const runId = randomUUID();

  // Registered before its first await, so a drain that starts while the audit
  // row is being created still waits for this run.
  const outcome = await tracker.track(
    runId,
    performRun(runId, context.requestId, token.userId, task, model, deps),
  );

  if (outcome.refused) {
    throw new HttpError(
      503,
      "audit_unavailable",
      "The run was refused because its audit record could not be created; nothing was executed",
    );
  }

  // A false `auditRecorded` is stated rather than hidden: the run happened, but
  // its row may still read 'running' or be missing, and the caller should know.
  const audit = outcome.auditRecorded
    ? { auditRecorded: true }
    : {
        auditRecorded: false,
        auditWarning:
          "The run's final audit record could not be written; its row may be missing or " +
          "still show 'running'",
      };

  if (outcome.failure !== undefined) {
    sendError(response, context, outcome.failure, { runId, ...audit });
    return;
  }

  const result = outcome.result!;
  sendJSON(response, context, 200, {
    runId,
    success: result.success,
    summary: result.summary,
    ...(result.error ? { error: result.error } : {}),
    ...(result.failedStep === undefined ? {} : { failedStep: result.failedStep }),
    plannedSteps: result.plannedSteps,
    logs: result.logs,
    model,
    latencyMs: outcome.latencyMs,
    ...audit,
  });
}

// ── Run lifecycle ─────────────────────────────────────────────────────────

export interface RunOutcome {
  /** True when the 'running' row could not be created, so nothing was executed. */
  refused: boolean;
  result?: AgentResult;
  /** What runAgent threw, if it did. */
  failure?: unknown;
  latencyMs: number;
  /** Whether the final row update landed. */
  auditRecorded: boolean;
}

/**
 * Tracks runs between audit-row creation and the final update.
 *
 * Shutdown drains it before closing the pool: a detached write racing
 * `closeDb()` was how the last runs before a deploy lost their audit rows.
 */
export class RunTracker {
  private readonly runs = new Map<string, Promise<RunOutcome>>();
  private draining = false;

  get isDraining(): boolean {
    return this.draining;
  }

  get inFlight(): number {
    return this.runs.size;
  }

  /** Register a run and return it, forgetting it once it settles. */
  track(runId: string, run: Promise<RunOutcome>): Promise<RunOutcome> {
    this.runs.set(runId, run);
    return run.finally(() => this.runs.delete(runId));
  }

  /**
   * Refuse new runs, then wait up to `timeoutMs` for the running ones.
   *
   * A run still going at the deadline is marked failed ("interrupted") rather
   * than left as 'running' forever. That is the one case where a run's side
   * effects outlive its record, so it is reported by the count returned.
   */
  async drain(timeoutMs: number): Promise<{ abandoned: number }> {
    this.draining = true;
    const pending = [...this.runs.entries()];
    if (pending.length === 0) return { abandoned: 0 };

    let timer: NodeJS.Timeout | undefined;
    const deadline = new Promise<"timeout">((resolve) => {
      timer = setTimeout(() => resolve("timeout"), timeoutMs);
    });
    const finished = Promise.allSettled(pending.map(([, run]) => run)).then(() => "done" as const);
    const winner = await Promise.race([finished, deadline]);
    clearTimeout(timer);
    if (winner === "done") return { abandoned: 0 };

    const abandoned = pending.filter(([runId]) => this.runs.has(runId));
    for (const [runId] of abandoned) {
      try {
        const db = await getDbAsync();
        await db.query(
          `UPDATE agent_runs
           SET status = 'failed', success = FALSE, error_msg = $2, completed_at = NOW()
           WHERE run_id = $1 AND status = 'running'`,
          [runId, "Interrupted: the service shut down before the run finished"],
        );
      } catch (error) {
        console.error(`[agent] could not mark run ${runId} interrupted:`, (error as Error).message);
      }
    }
    return { abandoned: abandoned.length };
  }
}

/**
 * Create the audit row, run the agent, finalise the row. Never rejects.
 *
 * The 'running' row is written before the first step executes, so a step with
 * side effects cannot happen without a record that it was attempted. If that
 * insert fails the run is refused and nothing executes. The final update runs on
 * every path, including when runAgent throws.
 */
async function performRun(
  runId: string,
  requestId: string,
  userId: string,
  task: string,
  model: string,
  deps: AgentServerDeps,
): Promise<RunOutcome> {
  try {
    const db = await getDbAsync();
    await db.query(
      `INSERT INTO agent_runs (run_id, request_id, user_id, task, status, model_used)
       VALUES ($1,$2,$3,$4,'running',$5)`,
      // The caller's correlation id goes in request_id only, so the row is
      // still findable from it.
      [runId, requestId, userId, task, model],
    );
  } catch (error) {
    console.error(
      `[agent] ${requestId} could not create audit row for run ${runId}:`,
      (error as Error).message,
    );
    return { refused: true, latencyMs: 0, auditRecorded: false };
  }

  const startedAt = Date.now();
  let result: AgentResult | undefined;
  let failure: unknown;
  try {
    result = await withObservability(
      { project: PROJECT, endpoint: "/run", userId, requestId },
      async (observability) => {
        const agentResult = await deps.runAgent(task, model);
        // Reported through the span so request_logs carries the planner's real
        // token usage. Previously the planner logged its own row with a hardcoded
        // latency of 0, and the /run row recorded no tokens at all — so every
        // cost figure for this service was zero.
        if (agentResult.usage) {
          observability.setUsage({
            tokensIn: agentResult.usage.tokensIn,
            tokensOut: agentResult.usage.tokensOut,
            model: agentResult.usage.model,
          });
        }
        return agentResult;
      },
    );
  } catch (error) {
    failure = error;
  }

  const latencyMs = Date.now() - startedAt;
  const auditRecorded = await finaliseRun(runId, requestId, result, failure, latencyMs, model);
  return { refused: false, result, failure, latencyMs, auditRecorded };
}

/** Write the run's final status and steps. Returns whether the row was updated. */
async function finaliseRun(
  runId: string,
  requestId: string,
  result: AgentResult | undefined,
  failure: unknown,
  latencyMs: number,
  model: string,
): Promise<boolean> {
  const success = result?.success === true;
  const error =
    result === undefined
      ? failure instanceof Error
        ? failure.message
        : String(failure)
      : (result.error ?? null);
  try {
    const db = await getDbAsync();
    const updated = await db.query(
      `UPDATE agent_runs
       SET status = $2, success = $3, steps = $4, summary = $5, error_msg = $6,
           latency_ms = $7, model_used = $8, completed_at = NOW()
       WHERE run_id = $1`,
      [
        runId,
        success ? "completed" : "failed",
        success,
        JSON.stringify(result?.logs ?? []),
        result?.summary ?? null,
        error,
        latencyMs,
        model,
      ],
    );
    // No row means the audit trail for this run does not exist.
    return (updated.rowCount ?? 1) > 0;
  } catch (cause) {
    console.error(
      `[agent] ${requestId} failed to finalise run ${runId}:`,
      (cause as Error).message,
    );
    return false;
  }
}

/** The caller's own runs. Scoped by user_id so runs are not readable across tenants. */
async function handleRuns(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  url: URL,
): Promise<void> {
  const token = authorize(request, "chat");

  const requested = Number(url.searchParams.get("limit") ?? 20);
  const limit = Number.isInteger(requested) && requested > 0 ? Math.min(requested, 100) : 20;

  const db = await getDbAsync();
  // `error_msg` is the schema's column name; it is aliased so the JSON contract
  // stays `error`, matching the field name used on POST /run.
  const result = await db.query(
    `SELECT request_id, task, success, summary, error_msg AS error, latency_ms, model_used,
            created_at
     FROM agent_runs
     WHERE user_id = $1
     ORDER BY created_at DESC
     LIMIT $2`,
    [token.userId, limit],
  );

  sendJSON(response, context, 200, { userId: token.userId, runs: result.rows });
}

/**
 * Cross-tenant run ledger.
 *
 * Admin-only: task text is user input and the timing and model columns describe
 * how the service is being used and by whom.
 */
async function handleTelemetry(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  url: URL,
): Promise<void> {
  authorize(request, "admin");

  const requested = Number(url.searchParams.get("limit") ?? 50);
  const limit = Number.isInteger(requested) && requested > 0 ? Math.min(requested, 500) : 50;

  const db = await getDbAsync();
  // Joined to request_logs on the correlation id, because that is where token
  // usage and computed cost live. Reporting zeros here, as this endpoint used
  // to, made every run look free.
  const result = await db.query(
    `SELECT a.request_id, a.user_id, a.task, a.success, a.latency_ms, a.model_used, a.created_at,
            r.tokens_in, r.tokens_out, r.cost_usd
     FROM agent_runs a
     LEFT JOIN request_logs r ON r.request_id = a.request_id
     ORDER BY a.created_at DESC
     LIMIT $1`,
    [limit],
  );

  const runs = (result.rows as TelemetryRow[]).map((row) => ({
    requestId: row.request_id ?? null,
    userId: row.user_id ?? null,
    timestamp: row.created_at.toISOString(),
    task: row.task,
    success: row.success,
    latencyMs: Number(row.latency_ms ?? 0),
    modelId: row.model_used ?? null,
    tokensIn: Number(row.tokens_in ?? 0),
    tokensOut: Number(row.tokens_out ?? 0),
    costUsd: Number(row.cost_usd ?? 0),
  }));

  const stats = await getStats(PROJECT).catch(() => null);
  sendJSON(response, context, 200, { project: PROJECT, observability: stats, runs });
}

/**
 * Readiness probe.
 *
 * Touches the database and answers 503 when it is unreachable. A readiness
 * endpoint that reports healthy while its datastore is down tells the load
 * balancer to keep sending traffic to an instance that cannot persist anything.
 *
 * The base payload is unauthenticated because a Kubernetes probe cannot hold a
 * token; spend and latency are included only for an admin.
 */
async function handleStatus(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: AgentServerDeps,
): Promise<void> {
  const database = await getDbAsync()
    .then(async (db) => {
      await db.query("SELECT 1");
      return { ok: true as const };
    })
    .catch((error: Error) => ({ ok: false as const, error: error.message }));

  const body: Record<string, unknown> = {
    status: database.ok ? "ok" : "degraded",
    service: PROJECT,
    database: database.ok ? "connected" : "unavailable",
    tools: deps.toolNames(),
    models: {
      low: selectModel("low"),
      medium: selectModel("medium"),
      high: selectModel("high"),
    },
    plannerCircuit: circuitState("groq-planner"),
    ...(database.ok ? {} : { error: database.error, code: "database_unavailable" }),
  };

  if (isAdmin(request)) {
    body.observability = await getStats(PROJECT).catch(() => null);
  }

  sendJSON(response, context, database.ok ? 200 : 503, body);
}

// ── Router ────────────────────────────────────────────────────────────────

const ROUTE_TABLE: { method: string; path: string; label: string }[] = [
  { method: "POST", path: "/token", label: "POST /token" },
  { method: "POST", path: "/run", label: "POST /run" },
  { method: "GET", path: "/runs", label: "GET /runs" },
  { method: "GET", path: "/health", label: "GET /health" },
  { method: "GET", path: "/status", label: "GET /status" },
  { method: "GET", path: "/telemetry", label: "GET /telemetry" },
];

const ROUTES = ROUTE_TABLE.map((route) => route.label);

/**
 * @param tracker Supplied by the entry point so shutdown can drain it; a server
 *   built without one (tests) gets its own.
 */
export function createAgentServer(
  deps: AgentServerDeps,
  tracker: RunTracker = new RunTracker(),
): Server {
  return createServer((request: IncomingMessage, response: ServerResponse) => {
    void handle(request, response, deps, tracker);
  });
}

async function handle(
  request: IncomingMessage,
  response: ServerResponse,
  deps: AgentServerDeps,
  tracker: RunTracker,
): Promise<void> {
  // Honour a caller-supplied id so a trace can span services, but bound its
  // length: it is echoed in a response header.
  const inbound = request.headers[REQUEST_ID_HEADER];
  const context: RequestContext = {
    requestId:
      typeof inbound === "string" && inbound.length > 0 && inbound.length <= 200
        ? inbound
        : randomUUID(),
  };

  const method = request.method ?? "GET";
  const url = new URL(request.url ?? "/", "http://localhost");
  const path = url.pathname.replace(/\/+$/, "") || "/";

  if (method === "OPTIONS") {
    response.writeHead(204, { "X-Request-Id": context.requestId, ...corsHeaders() });
    response.end();
    return;
  }

  try {
    if (method === "POST" && path === "/token") {
      return await handleToken(request, response, context);
    }
    if (method === "POST" && path === "/run") {
      return await handleRun(request, response, context, deps, tracker);
    }
    if (method === "GET" && path === "/runs") {
      return await handleRuns(request, response, context, url);
    }
    if (method === "GET" && path === "/health") {
      return sendJSON(response, context, 200, {
        status: "healthy",
        service: PROJECT,
        timestamp: new Date().toISOString(),
      });
    }
    if (method === "GET" && path === "/status") {
      return await handleStatus(request, response, context, deps);
    }
    if (method === "GET" && path === "/telemetry") {
      return await handleTelemetry(request, response, context, url);
    }

    // A known path with the wrong verb is a client mistake worth naming
    // precisely; 404 would send the caller looking for a route that does exist.
    const allowed = ROUTE_TABLE.filter((route) => route.path === path).map((route) => route.method);
    if (allowed.length > 0) {
      response.setHeader("Allow", [...new Set([...allowed, "OPTIONS"])].join(", "));
      throw new HttpError(
        405,
        "method_not_allowed",
        `${method} is not supported for ${path}; allowed: ${allowed.join(", ")}`,
      );
    }

    sendJSON(response, context, 404, {
      error: `No route for ${method} ${path}`,
      code: "not_found",
      requestId: context.requestId,
      endpoints: ROUTES,
    });
  } catch (error) {
    sendError(response, context, error);
  }
}
