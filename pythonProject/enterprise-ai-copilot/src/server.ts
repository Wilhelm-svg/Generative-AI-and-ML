/**
 * HTTP API.
 *
 * Endpoints:
 *   POST /token     issue a demo JWT (see note below)
 *   POST /chat      RAG answer or tool action            [auth, rbac: chat]
 *   POST /ingest    chunk, embed and index a document    [auth, rbac: ingest]
 *   GET  /health    liveness, no dependencies touched
 *   GET  /status    readiness plus observability and evaluation summaries
 *   GET  /eval      evaluation summary
 *   GET  /telemetry recent request ledger rows
 *
 * Errors are always JSON of the shape `{ error, code }`.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { authenticate, generateToken } from "./auth.js";
import { handleChat, type OrchestratorDeps } from "./orchestrator.js";
import { ingestDocument, countChunks } from "./vectordb.js";
import { isChunkStrategy, DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP } from "./chunking.js";
import { HttpError, toErrorResponse } from "./errors.js";
import { ROLES, securityCheck, type Role } from "../../shared/security.js";
import { withObservability, getStats } from "../../shared/observability.js";
import { getEvalSummary } from "../../shared/evaluation.js";
import { circuitState } from "../../shared/llmops.js";
import type { ChatResponse } from "./types.js";

const PROJECT = "enterprise-ai-copilot";

const DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024;

/** Request body ceiling. Documents are the largest legitimate payload. */
function maxBodyBytes(): number {
  const configured = Number(process.env.MAX_BODY_BYTES);
  return Number.isFinite(configured) && configured > 0 ? configured : DEFAULT_MAX_BODY_BYTES;
}

/**
 * CORS.
 *
 * The permissive default is deliberate and safe *for this auth model*:
 * credentials are carried in an `Authorization` header that client JavaScript
 * must set explicitly, not in cookies. There is therefore no ambient-credential
 * risk — a hostile page cannot make the browser attach a token it does not
 * already hold, and with a stolen token it could call this API from a server
 * anyway. `Access-Control-Allow-Credentials` is never sent, so cookie-based
 * requests stay blocked.
 *
 * Set CORS_ORIGIN to pin the API to a single origin in deployments where the
 * browser origin is known.
 */
const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": process.env.CORS_ORIGIN ?? "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization",
  Vary: "Origin",
};

export interface ServerDeps extends OrchestratorDeps {
  /** Generation model name, reported by /status. */
  model: string;
  /**
   * Called after a successful RAG answer so quality can be scored out of band.
   * Fire-and-forget: evaluation must never delay or fail the response.
   */
  evaluateResponse?(input: { question: string; answer: string; contexts: string[] }): void;
}

// ── Helpers ───────────────────────────────────────────────────────────────

function sendJSON(response: ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body);
  response.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(payload),
    ...CORS_HEADERS,
  });
  response.end(payload);
}

function sendError(response: ServerResponse, error: unknown): void {
  const { status, body } = toErrorResponse(error);
  if (status >= 500) console.error(`[server] ${body.code}: ${body.error}`);
  sendJSON(response, status, body);
}

/** Read the body, refusing anything over the size ceiling. */
function readBody(request: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    const limit = maxBodyBytes();
    let total = 0;

    request.on("data", (chunk: Buffer) => {
      total += chunk.length;
      if (total > limit) {
        reject(
          new HttpError(413, "payload_too_large", `Request body exceeds the ${limit} byte limit`),
        );
        request.destroy();
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => resolve(Buffer.concat(chunks).toString("utf-8")));
    request.on("error", reject);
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

function optionalStringArray(body: Record<string, unknown>, field: string): string[] | undefined {
  const value = body[field];
  if (value === undefined) return undefined;
  if (!Array.isArray(value) || value.some((entry) => typeof entry !== "string")) {
    throw new HttpError(400, "invalid_field", `Field '${field}' must be an array of strings`);
  }
  return value as string[];
}

// ── Handlers ──────────────────────────────────────────────────────────────

/**
 * Demo token issuer.
 *
 * This mints a signed token for any requested identity and therefore must not
 * be reachable in a real deployment — a genuine system issues tokens from its
 * identity provider. It exists so the documented curl walkthrough works out of
 * the box; set DISABLE_TOKEN_ENDPOINT=true to remove it.
 */
async function handleToken(request: IncomingMessage, response: ServerResponse): Promise<void> {
  if (process.env.DISABLE_TOKEN_ENDPOINT === "true") {
    throw new HttpError(404, "not_found", "The demo token endpoint is disabled");
  }

  const body = await readJsonBody(request);
  const userId = requireString(body, "userId", 200);
  const role = (body.role ?? "user") as Role;

  if (!(ROLES as readonly string[]).includes(role)) {
    throw new HttpError(400, "invalid_field", `Field 'role' must be one of: ${ROLES.join(", ")}`);
  }

  const expiresInSeconds = 3600;
  sendJSON(response, 200, {
    token: generateToken({ userId, role }, expiresInSeconds),
    tokenType: "Bearer",
    expiresIn: expiresInSeconds,
    role,
  });
}

async function handleChatRequest(
  request: IncomingMessage,
  response: ServerResponse,
  deps: ServerDeps,
): Promise<void> {
  const body = await readJsonBody(request);
  const message = requireString(body, "message", 10_000);
  const token = authenticate(bearerToken(request));

  const security = await securityCheck(message, token.userId, PROJECT, token.role, "chat");
  if (!security.passed) {
    throw new HttpError(
      security.statusCode ?? 400,
      security.code ?? "request_blocked",
      security.reason ?? "Request blocked",
    );
  }

  const result = await withObservability(
    { project: PROJECT, endpoint: "/chat", userId: token.userId },
    (observability) => handleChat({ message }, deps, token, observability),
  );

  if (result.contexts && result.contexts.length > 0 && deps.evaluateResponse) {
    deps.evaluateResponse({ question: message, answer: result.answer, contexts: result.contexts });
  }

  // `contexts` is internal plumbing for evaluation; the client contract is
  // answer + citations (+ toolResult when an action ran).
  const clientResponse: Omit<ChatResponse, "contexts"> = {
    answer: result.answer,
    citations: result.citations,
    ...(result.toolResult ? { toolResult: result.toolResult } : {}),
  };
  sendJSON(response, 200, clientResponse);
}

async function handleIngest(
  request: IncomingMessage,
  response: ServerResponse,
  deps: ServerDeps,
): Promise<void> {
  const body = await readJsonBody(request);
  const token = authenticate(bearerToken(request));

  const security = await securityCheck("", token.userId, PROJECT, token.role, "ingest");
  if (!security.passed) {
    throw new HttpError(
      security.statusCode ?? 403,
      security.code ?? "forbidden",
      security.reason ?? "Ingestion not permitted",
    );
  }

  const text = requireString(body, "text", maxBodyBytes());
  const fileName =
    typeof body.fileName === "string" && body.fileName.trim().length > 0
      ? body.fileName.trim()
      : "document.txt";

  const strategy = body.chunkStrategy ?? "fixed";
  if (!isChunkStrategy(strategy)) {
    throw new HttpError(
      400,
      "invalid_field",
      "Field 'chunkStrategy' must be one of: fixed, sentence, paragraph",
    );
  }

  // The uploader is always granted access; extra principals may be added.
  const requested = optionalStringArray(body, "permissions") ?? [];
  const permissions = [...new Set([token.userId, ...requested])];

  const result = await withObservability(
    { project: PROJECT, endpoint: "/ingest", userId: token.userId },
    () =>
      ingestDocument(
        { fileBuffer: Buffer.from(text, "utf-8"), fileName, permissions },
        deps.embedder,
        {
          strategy,
          chunkSize: DEFAULT_CHUNK_SIZE,
          overlap: DEFAULT_OVERLAP,
        },
      ),
  );

  sendJSON(response, 201, { message: "Document ingested", ...result, permissions });
}

/**
 * Readiness probe.
 *
 * Unlike /health this touches the database, and it answers 503 when the
 * database is unreachable. A readiness endpoint that returns 200 while its
 * datastore is down is worse than having none: it tells a load balancer to keep
 * sending traffic to an instance that cannot serve it.
 */
async function handleStatus(response: ServerResponse, deps: ServerDeps): Promise<void> {
  const [corpus, stats, evaluation] = await Promise.all([
    countChunks().then(
      (value) => ({ ok: true as const, value }),
      (error: Error) => ({ ok: false as const, error: error.message }),
    ),
    getStats(PROJECT).catch(() => null),
    getEvalSummary(PROJECT).catch(() => null),
  ]);

  const body = {
    status: corpus.ok ? "ok" : "degraded",
    service: PROJECT,
    model: deps.model,
    embeddingProvider: deps.embedder.name,
    embeddingDimensions: deps.embedder.dimensions,
    llmCircuit: circuitState("groq-chat"),
    database: corpus.ok ? "connected" : "unavailable",
    ...(corpus.ok
      ? { corpus: corpus.value }
      : { error: corpus.error, code: "database_unavailable" }),
    observability: stats,
    evaluation,
  };

  sendJSON(response, corpus.ok ? 200 : 503, body);
}

async function handleTelemetry(response: ServerResponse): Promise<void> {
  const { getDbAsync } = await import("../../shared/db.js");
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT id, endpoint, latency_ms, tokens_in, tokens_out, cost_usd, model, status, created_at
     FROM request_logs
     WHERE project = $1
     ORDER BY created_at DESC
     LIMIT 50`,
    [PROJECT],
  );

  sendJSON(
    response,
    200,
    result.rows.map((row) => ({
      queryId: String(row.id),
      timestamp: (row.created_at as Date).toISOString(),
      endpoint: row.endpoint as string,
      latencyMs: Number(row.latency_ms ?? 0),
      success: row.status === "success",
      modelId: (row.model as string | null) ?? null,
      tokensIn: Number(row.tokens_in ?? 0),
      tokensOut: Number(row.tokens_out ?? 0),
      costUsd: Number(row.cost_usd ?? 0),
    })),
  );
}

// ── Router ────────────────────────────────────────────────────────────────

const ROUTES = [
  "POST /token",
  "POST /chat",
  "POST /ingest",
  "GET /health",
  "GET /status",
  "GET /eval",
  "GET /telemetry",
] as const;

export function createCopilotServer(deps: ServerDeps): Server {
  return createServer((request: IncomingMessage, response: ServerResponse) => {
    void handle(request, response, deps);
  });
}

async function handle(
  request: IncomingMessage,
  response: ServerResponse,
  deps: ServerDeps,
): Promise<void> {
  const method = request.method ?? "GET";
  // Ignore the query string when routing.
  const path = (request.url ?? "/").split("?")[0].replace(/\/+$/, "") || "/";

  if (method === "OPTIONS") {
    response.writeHead(204, CORS_HEADERS);
    response.end();
    return;
  }

  try {
    if (method === "POST" && path === "/token") return await handleToken(request, response);
    if (method === "POST" && path === "/chat")
      return await handleChatRequest(request, response, deps);
    if (method === "POST" && path === "/ingest") return await handleIngest(request, response, deps);

    if (method === "GET" && path === "/health") {
      return sendJSON(response, 200, {
        status: "healthy",
        service: PROJECT,
        timestamp: new Date().toISOString(),
      });
    }
    if (method === "GET" && path === "/status") return await handleStatus(response, deps);
    if (method === "GET" && path === "/eval") {
      const evaluation = await getEvalSummary(PROJECT).catch((error: Error) => ({
        error: error.message,
      }));
      return sendJSON(response, 200, { project: PROJECT, evaluation });
    }
    if (method === "GET" && path === "/telemetry") return await handleTelemetry(response);

    sendJSON(response, 404, {
      error: `No route for ${method} ${path}`,
      code: "not_found",
      endpoints: ROUTES,
    });
  } catch (error) {
    sendError(response, error);
  }
}
