/**
 * HTTP surface.
 *
 * Deliberately `node:http` with an explicit router rather than a framework. One
 * `sendJSON`/`sendError` pair means the `{error, code, requestId}` envelope and the
 * `X-Request-Id` header are structurally impossible to omit, and one
 * `authorize(request, action)` call means no route can authenticate without also
 * checking a permission. For a service whose production dependency tree is two
 * packages and whose entire input is untrusted documents, that is worth sixty lines
 * of routing.
 *
 * WHAT CHANGED, AND WHY IT MATTERED
 *
 * Every endpoint here used to be unauthenticated. `POST /jobs` spent model tokens
 * for anonymous callers with no rate limit — a free, unbounded bill. `GET /jobs`
 * returned the twenty most recent jobs *in the table*, and `GET /jobs/{id}` did no
 * ownership check, so any caller could read every invoice total and email body
 * submitted by anyone. `GET /telemetry` was open too. `Access-Control-Allow-Origin`
 * was `*` on all of it, so any web page could drive it from a visitor's browser.
 *
 * The body was also read to completion before its size was checked, so the
 * documented "size ≤ 100KB" limit was enforced only after an arbitrarily large
 * upload had already been buffered in memory. That is an out-of-memory kill from a
 * single unauthenticated request.
 */

import {
  createServer as createHttpServer,
  type IncomingMessage,
  type Server,
  type ServerResponse,
} from "node:http";
import { randomUUID } from "node:crypto";

import { hasPermission, ROLES, securityCheck, type Role } from "../../shared/security.js";
import { getStats } from "../../shared/observability.js";
import { authenticate, generateToken, type TokenPayload } from "./auth.js";
import { HttpError, toErrorResponse } from "./errors.js";
import type { PgJobStore } from "./pgJobStore.js";
import type { JobQueue } from "./redisQueue.js";
import { isPipelineType, PIPELINE_TYPES, type Job } from "./types.js";

const PROJECT = "ai-automation-system";
const REQUEST_ID_HEADER = "x-request-id";

/** Documented ceiling on a submitted document, now enforced while reading. */
const MAX_BODY_BYTES = Number(process.env.MAX_BODY_BYTES ?? 100 * 1024);

export interface ServerDeps {
  store: PgJobStore;
  queue: JobQueue;
  /** Reported by /status; the queue itself does not know which kind it is. */
  queueKind: "redis" | "in-memory";
  model: string;
}

interface RequestContext {
  requestId: string;
}

// ── Response helpers ──────────────────────────────────────────────────────

function corsHeaders(): Record<string, string> {
  // Defaults to same-origin-only rather than `*`. A wildcard on endpoints that
  // spend money and return other people's documents lets any page a user visits
  // drive this API with their browser.
  const origin = process.env.CORS_ORIGIN?.trim();
  return {
    ...(origin ? { "Access-Control-Allow-Origin": origin } : {}),
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Request-Id",
    Vary: "Origin",
  };
}

function sendJSON(
  response: ServerResponse,
  context: RequestContext,
  status: number,
  body: unknown,
  extraHeaders: Record<string, string> = {},
): void {
  const payload = JSON.stringify(body);
  response.writeHead(status, {
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(payload),
    "X-Request-Id": context.requestId,
    ...corsHeaders(),
    ...extraHeaders,
  });
  response.end(payload);
}

function sendError(response: ServerResponse, context: RequestContext, error: unknown): void {
  const { status, body } = toErrorResponse(error);
  // A 5xx is a bug or an outage. The detail goes to stderr next to the correlation
  // id rather than to the caller, so the id in the client's hand resolves to a log
  // line without the response naming the database host.
  if (status >= 500) {
    const detail = error instanceof Error ? error.message : String(error);
    console.error(`[server] ${context.requestId} ${body.code}: ${detail}`);
  }
  sendJSON(response, context, status, { ...body, requestId: context.requestId });
}

// ── Request parsing ───────────────────────────────────────────────────────

/**
 * Read the body, refusing anything over the ceiling *while* reading.
 *
 * On overflow the rest of the upload is drained rather than the socket destroyed,
 * so the client sees the 413 and learns why instead of a connection reset.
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

/** Authenticate, then check the role may perform `action`. One step, by design. */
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

// ── /token ────────────────────────────────────────────────────────────────

/**
 * Whether the demo token issuer is reachable.
 *
 * It mints a token for any identity asked of it, including `role: "admin"`, so
 * reaching it in production is a full authentication bypass. Off by default under
 * `NODE_ENV=production`; the compose stack opts back in explicitly so the
 * documented walkthrough, the smoke script and the evaluation harness still work.
 */
export function isTokenEndpointEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  if (env.DISABLE_TOKEN_ENDPOINT === "true") return false;
  if (env.ENABLE_DEMO_TOKEN_ENDPOINT === "true") return true;
  return env.NODE_ENV !== "production";
}

async function handleToken(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
): Promise<void> {
  if (!isTokenEndpointEnabled()) {
    // 404 rather than 403: a 403 would confirm the route exists.
    throw new HttpError(404, "not_found", "The demo token endpoint is disabled");
  }

  const body = await readJsonBody(request);
  const userId = requireString(body, "userId", 200);
  const role = (body.role ?? "user") as Role;
  if (!(ROLES as readonly string[]).includes(role)) {
    throw new HttpError(400, "invalid_field", `Field 'role' must be one of: ${ROLES.join(", ")}`);
  }

  const expiresIn = 3600;
  sendJSON(response, context, 200, {
    token: generateToken({ userId, role }),
    tokenType: "Bearer",
    expiresIn,
    role,
  });
}

function requireString(body: Record<string, unknown>, field: string, maxLength: number): string {
  const value = body[field];
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new HttpError(400, "invalid_field", `Field '${field}' must be a non-empty string`);
  }
  if (value.length > maxLength) {
    throw new HttpError(400, "invalid_field", `Field '${field}' exceeds ${maxLength} characters`);
  }
  return value;
}

// ── POST /jobs ────────────────────────────────────────────────────────────

/** The client-facing shape of a job. Internal columns stay internal. */
function jobView(job: Job): Record<string, unknown> {
  return {
    jobId: job.job_id,
    pipelineType: job.pipeline_type,
    status: job.status,
    attempts: job.attempts,
    createdAt: job.created_at,
    ...(job.completed_at === undefined ? {} : { completedAt: job.completed_at }),
    ...(job.result === undefined ? {} : { result: job.result }),
    ...(job.error === undefined ? {} : { error: job.error }),
  };
}

async function handleCreateJob(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
): Promise<void> {
  const token = authorize(request, "execute");
  const body = await readJsonBody(request);

  const pipeline = body.pipeline_type;
  if (!isPipelineType(pipeline)) {
    throw new HttpError(
      400,
      "invalid_field",
      `Field 'pipeline_type' must be one of: ${PIPELINE_TYPES.join(", ")} — received ` +
        `'${describeField(pipeline)}'`,
    );
  }

  const hasText = typeof body.input_text === "string";
  const hasJson = body.input_json !== undefined;
  if (!hasText && !hasJson) {
    throw new HttpError(400, "invalid_field", "Provide either 'input_text' or 'input_json'");
  }
  const inputText = hasText ? requireString(body, "input_text", MAX_BODY_BYTES) : undefined;

  // The document is untrusted text that will be placed in a model prompt, so it
  // goes through the same gate as every other model input on this platform: rate
  // limit, RBAC, regex injection scan, moderation, then the classifier.
  const gate = await securityCheck(
    inputText ?? JSON.stringify(body.input_json),
    token.userId,
    PROJECT,
    token.role,
    "execute",
  );
  if (!gate.passed) {
    throw new HttpError(
      gate.statusCode ?? 400,
      gate.code ?? "request_blocked",
      gate.reason ?? "Request blocked",
    );
  }

  const job = await deps.store.createJob({
    userId: token.userId,
    pipeline,
    ...(inputText === undefined ? {} : { inputText }),
    ...(hasJson ? { inputJson: body.input_json } : {}),
  });

  /**
   * Enqueue failure is reported, not swallowed.
   *
   * The row is already `pending`, so the stalled-job sweep will pick it up even if
   * the queue is unavailable — but the caller is told the submission is degraded
   * rather than being handed a 202 that implies prompt processing.
   */
  try {
    await deps.queue.enqueue(job.job_id);
  } catch (error) {
    console.error(
      `[server] ${context.requestId} job ${job.job_id} stored but not enqueued: ` +
        `${(error as Error).message}`,
    );
    sendJSON(response, context, 202, {
      ...jobView(job),
      warning: "Queued for recovery: the job is stored but the queue was unavailable.",
    });
    return;
  }

  sendJSON(response, context, 202, jobView(job), { Location: `/jobs/${job.job_id}` });
}

/** Render a rejected value for an error message without collapsing to [object Object]. */
function describeField(value: unknown): string {
  if (typeof value === "string") return value;
  if (value === null || typeof value !== "object") return String(value);
  return JSON.stringify(value) ?? "[unserializable]";
}

// ── Reads ─────────────────────────────────────────────────────────────────

async function handleGetJob(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
  jobId: string,
): Promise<void> {
  const token = authorize(request, "execute");

  // Admins may read any job; everyone else only their own. A job belonging to
  // another caller is reported as absent rather than forbidden, so the endpoint
  // cannot be used to enumerate which job ids exist.
  const job = hasPermission(token.role, "admin")
    ? await deps.store.getJob(jobId)
    : await deps.store.getJob(jobId, token.userId);

  if (!job) throw new HttpError(404, "not_found", `No job '${jobId}' visible to this caller`);
  sendJSON(response, context, 200, jobView(job));
}

async function handleListJobs(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
  url: URL,
): Promise<void> {
  const token = authorize(request, "execute");
  const requested = Number(url.searchParams.get("limit") ?? 20);
  const limit = Number.isInteger(requested) && requested > 0 ? Math.min(requested, 200) : 20;

  const jobs = await deps.store.listJobs(token.userId, limit);
  sendJSON(response, context, 200, { userId: token.userId, jobs: jobs.map(jobView) });
}

async function handleStatus(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
): Promise<void> {
  // Reported from the live objects rather than hardcoded. The previous /status
  // answered `{ status: "ok", model: "llama-3.3-70b-versatile", queue: "Redis" }`
  // as string literals — naming a model that had been retired and claiming Redis
  // even when the in-memory fallback was in use.
  const counts = await deps.store.countByStatus().then(
    (value) => ({ ok: true as const, value }),
    (error: Error) => ({ ok: false as const, error: error.message }),
  );
  const depth = await deps.queue.depth().then(
    (value) => value,
    () => null,
  );

  const body: Record<string, unknown> = {
    status: counts.ok ? "ok" : "degraded",
    service: PROJECT,
    model: deps.model,
    queue: { kind: deps.queueKind, depth, reachable: depth !== null },
    database: counts.ok ? "connected" : "unavailable",
    pipelines: PIPELINE_TYPES,
    ...(counts.ok ? { jobs: counts.value } : { error: counts.error, code: "database_unavailable" }),
  };

  if (isAdmin(request)) {
    body.observability = await getStats(PROJECT).catch(() => null);
  }

  sendJSON(response, context, counts.ok ? 200 : 503, body);
}

/** Whether the request carries a valid admin token. Never throws. */
function isAdmin(request: IncomingMessage): boolean {
  try {
    const token = authenticate(bearerToken(request));
    return hasPermission(token.role, "admin");
  } catch {
    return false;
  }
}

async function handleTelemetry(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
  url: URL,
): Promise<void> {
  authorize(request, "admin");

  const requested = Number(url.searchParams.get("limit") ?? 50);
  const limit = Number.isInteger(requested) && requested > 0 ? Math.min(requested, 200) : 50;

  const jobs = await deps.store.listAllJobs(limit);
  const stats = await getStats(PROJECT).catch(() => null);

  /**
   * Cost and token usage come from the job's own result, not from a literal zero.
   *
   * The previous version mapped every record to `latencyMs: 0, tokensIn: 0,
   * tokensOut: 0, costUsd: 0`, which made the whole pipeline look free. The same
   * defect existed in the planning agent, where it "made every run look free" —
   * and a spend report that always reads zero is worse than no spend report,
   * because it gets believed.
   */
  const records = jobs.map((job) => {
    const usage = job.result?.usage;
    const latencyMs =
      job.started_at !== undefined && job.completed_at !== undefined
        ? new Date(job.completed_at).getTime() - new Date(job.started_at).getTime()
        : null;
    return {
      jobId: job.job_id,
      userId: job.user_id,
      pipelineType: job.pipeline_type,
      status: job.status,
      attempts: job.attempts,
      createdAt: job.created_at,
      latencyMs,
      success: job.status === "completed",
      modelId: usage?.model ?? null,
      tokensIn: usage?.tokensIn ?? 0,
      tokensOut: usage?.tokensOut ?? 0,
      costUsd: usage?.costUsd ?? 0,
      verified: job.result?.verification?.passed ?? null,
    };
  });

  sendJSON(response, context, 200, { project: PROJECT, observability: stats, jobs: records });
}

// ── Router ────────────────────────────────────────────────────────────────

const ROUTE_TABLE: { method: string; path: string | RegExp; label: string }[] = [
  { method: "POST", path: "/token", label: "POST /token" },
  { method: "POST", path: "/jobs", label: "POST /jobs" },
  { method: "GET", path: "/jobs", label: "GET /jobs" },
  { method: "GET", path: /^\/jobs\/[^/]+$/, label: "GET /jobs/{id}" },
  { method: "GET", path: "/health", label: "GET /health" },
  { method: "GET", path: "/status", label: "GET /status" },
  { method: "GET", path: "/telemetry", label: "GET /telemetry" },
];

const ROUTES = ROUTE_TABLE.map((route) => route.label);

function pathMatches(pattern: string | RegExp, path: string): boolean {
  return typeof pattern === "string" ? pattern === path : pattern.test(path);
}

export function createAutomationServer(deps: ServerDeps): Server {
  return createHttpServer((request: IncomingMessage, response: ServerResponse) => {
    void handle(request, response, deps);
  });
}

async function handle(
  request: IncomingMessage,
  response: ServerResponse,
  deps: ServerDeps,
): Promise<void> {
  // Honour a caller-supplied id so a correlation id can span services, but bound
  // its length: it is echoed in a response header.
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
    if (method === "POST" && path === "/jobs") {
      return await handleCreateJob(request, response, context, deps);
    }
    if (method === "GET" && path === "/jobs") {
      return await handleListJobs(request, response, context, deps, url);
    }
    if (method === "GET" && path.startsWith("/jobs/")) {
      return await handleGetJob(
        request,
        response,
        context,
        deps,
        decodeURIComponent(path.slice("/jobs/".length)),
      );
    }
    if (method === "GET" && path === "/health") {
      // Dependency-free on purpose: a database outage must surface through
      // /status, not kill a container that is itself running correctly.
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
      return await handleTelemetry(request, response, context, deps, url);
    }

    // A known path reached with the wrong verb is 405 with an Allow header. A 404
    // would send the caller looking for a route that does exist.
    const allowed = ROUTE_TABLE.filter((route) => pathMatches(route.path, path)).map(
      (route) => route.method,
    );
    if (allowed.length > 0) {
      throw new HttpError(
        405,
        "method_not_allowed",
        `${method} is not supported for ${path}; allowed: ${[...new Set(allowed)].join(", ")}`,
      );
    }
    throw new HttpError(404, "not_found", `No such route. Available: ${ROUTES.join(", ")}`);
  } catch (error) {
    if (error instanceof HttpError && error.status === 405) {
      const allowed = ROUTE_TABLE.filter((route) => pathMatches(route.path, path)).map(
        (route) => route.method,
      );
      const { body } = toErrorResponse(error);
      sendJSON(
        response,
        context,
        405,
        { ...body, requestId: context.requestId },
        { Allow: [...new Set([...allowed, "OPTIONS"])].join(", ") },
      );
      return;
    }
    sendError(response, context, error);
  }
}
