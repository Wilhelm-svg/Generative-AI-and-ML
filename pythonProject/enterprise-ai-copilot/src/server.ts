/**
 * HTTP API.
 *
 * | Method | Path            | Auth  | Permission | Purpose                            |
 * |--------|-----------------|-------|------------|------------------------------------|
 * | POST   | /token          | –     | –          | issue a demo JWT (see handleToken) |
 * | POST   | /chat           | JWT   | chat       | RAG answer or tool action          |
 * | POST   | /ingest         | JWT   | ingest     | chunk, embed and index a document  |
 * | DELETE | /documents/{id} | JWT   | delete     | remove a document and its chunks   |
 * | DELETE | /memory         | JWT   | chat       | erase the caller's own memory      |
 * | GET    | /health         | –     | –          | liveness, touches no dependencies  |
 * | GET    | /status         | opt.  | admin      | readiness; detail for admins       |
 * | GET    | /eval           | JWT   | admin      | evaluation summary                 |
 * | GET    | /telemetry      | JWT   | admin      | recent request ledger rows         |
 *
 * Two conventions hold for every response:
 *
 *   - errors are JSON of the shape `{ error, code, requestId }`;
 *   - every response carries an `X-Request-Id` header, and that same id is
 *     written to `request_logs.request_id`, so a caller reporting a failure
 *     hands over the one value needed to find the server-side record.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomUUID } from "node:crypto";
import { authenticate, generateToken, type TokenPayload } from "./auth.js";
import { handleChat, type OrchestratorDeps } from "./orchestrator.js";
import { countChunks, deleteDocument, ingestDocument } from "./vectordb.js";
import {
  CHUNK_STRATEGIES,
  isChunkStrategy,
  DEFAULT_CHUNK_SIZE,
  DEFAULT_OVERLAP,
} from "./chunking.js";
import { HttpError, toErrorResponse } from "./errors.js";
import { hasPermission, ROLES, securityCheck, type Role } from "../../shared/security.js";
import { withObservability, getStats } from "../../shared/observability.js";
import { getEvalRows, getEvalSummary } from "../../shared/evaluation.js";
import { circuitState } from "../../shared/llmops.js";
import type { ChatResponse } from "./types.js";

const PROJECT = "enterprise-ai-copilot";

const DEFAULT_MAX_BODY_BYTES = 2 * 1024 * 1024;

const REQUEST_ID_HEADER = "x-request-id";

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
 * Read per-response rather than captured at import time, so that configuration
 * does not depend on module load order.
 */
function corsHeaders(): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": process.env.CORS_ORIGIN ?? "*",
    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, X-File-Name",
    // Lets a browser read the correlation id, which is the point of returning it.
    "Access-Control-Expose-Headers": "X-Request-Id",
    Vary: "Origin",
  };
}

export interface ServerDeps extends OrchestratorDeps {
  /** Generation model name, reported by /status. */
  model: string;
  /**
   * Called after a successful RAG answer so quality can be scored out of band.
   * Fire-and-forget: evaluation must never delay or fail the response.
   *
   * `requestId` ties the resulting eval_results row back to the request_logs row
   * for the same call.
   */
  evaluateResponse?(input: {
    question: string;
    answer: string;
    contexts: string[];
    requestId: string;
  }): void;
}

/** Per-request state threaded through the handlers. */
interface RequestContext {
  requestId: string;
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

function sendError(response: ServerResponse, context: RequestContext, error: unknown): void {
  const { status, body } = toErrorResponse(error);
  // Correlation is only useful if the id appears on both sides of the call.
  if (status >= 500) {
    console.error(`[server] ${context.requestId} ${body.code}: ${body.error}`);
  }
  sendJSON(response, context, status, { ...body, requestId: context.requestId });
}

/**
 * Read the body, refusing anything over the size ceiling.
 *
 * On overflow the remaining upload is drained and discarded rather than the
 * socket being destroyed. Destroying it mid-upload means the client sees a
 * connection reset instead of the 413 — it never learns *why* the call failed,
 * which turns a clear "your document is too big" into an apparent network fault.
 * Draining costs the remaining bandwidth of a request the client is already
 * sending, and buys a response the client can act on.
 */
function readBodyBuffer(request: IncomingMessage): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    const limit = maxBodyBytes();
    let total = 0;
    let rejected = false;

    request.on("data", (chunk: Buffer) => {
      if (rejected) return;
      total += chunk.length;
      if (total > limit) {
        rejected = true;
        // Release what was buffered; it is never going to be used.
        chunks.length = 0;
        // Keep consuming without buffering so the request completes and the
        // response can be written on the same connection.
        request.resume();
        reject(
          new HttpError(413, "payload_too_large", `Request body exceeds the ${limit} byte limit`),
        );
        return;
      }
      chunks.push(chunk);
    });
    request.on("end", () => {
      if (!rejected) resolve(Buffer.concat(chunks));
    });
    request.on("error", (error) => {
      if (!rejected) reject(error);
    });
  });
}

async function readJsonBody(request: IncomingMessage): Promise<Record<string, unknown>> {
  const raw = (await readBodyBuffer(request)).toString("utf-8");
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
 * Kept as one step so that no endpoint can accidentally authenticate without
 * authorising — the failure mode where any valid token reaches an admin route.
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

/**
 * Render an arbitrary JSON value as a string for echoing back in a validation
 * error. Objects and arrays are serialised rather than allowed to collapse to
 * "[object Object]", which tells the caller nothing about what they sent.
 */
function describeField(value: unknown): string {
  if (typeof value === "string") return value;
  if (value === null || typeof value !== "object") return String(value);
  return JSON.stringify(value) ?? "[unserializable]";
}

/** Reject a file name that could escape the name it claims to be. */
function sanitizeFileName(value: string | undefined, fallback: string): string {
  const trimmed = (value ?? "").trim();
  if (trimmed.length === 0) return fallback;
  // The NUL byte is the point: a name like "safe.txt\u0000.exe" is truncated by
  // some filesystem APIs, so matching the control character is deliberate.
  // eslint-disable-next-line no-control-regex
  if (trimmed.length > 255 || /[/\\\u0000]/.test(trimmed)) {
    throw new HttpError(
      400,
      "invalid_field",
      "File name must be at most 255 characters and contain no path separators",
    );
  }
  return trimmed;
}

// ── Handlers ──────────────────────────────────────────────────────────────

/**
 * Whether the demo token issuer is reachable.
 *
 * The issuer mints a signed token for **any** identity presented to it, so
 * reaching it in a real deployment is a complete authentication bypass: ask for
 * `{"userId":"anyone","role":"admin"}` and you are an admin.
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
  const userId = requireString(body, "userId", 200);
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

async function handleChatRequest(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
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
    {
      project: PROJECT,
      endpoint: "/chat",
      userId: token.userId,
      requestId: context.requestId,
    },
    (observability) => handleChat({ message }, deps, token, observability, context.requestId),
  );

  // Judge every answer the model wrote, cited or not. A refusal wrote nothing, so
  // there is nothing to judge; a tool call has no contexts.
  if (
    result.refused !== true &&
    result.contexts &&
    result.contexts.length > 0 &&
    deps.evaluateResponse
  ) {
    deps.evaluateResponse({
      question: message,
      answer: result.answer,
      contexts: result.contexts,
      requestId: context.requestId,
    });
  }

  // `contexts` is internal plumbing for evaluation; the client contract is
  // answer + citations + refused (+ toolResult when an action ran). `retrieved`
  // names every chunk the retriever returned, which describes the corpus rather
  // than the answer, so only an admin (which the evaluation harness is) sees it.
  const clientResponse: Omit<ChatResponse, "contexts"> = {
    answer: result.answer,
    citations: result.citations,
    ...(result.refused === undefined ? {} : { refused: result.refused }),
    ...(result.toolResult ? { toolResult: result.toolResult } : {}),
    ...(token.role === "admin" && result.retrieved ? { retrieved: result.retrieved } : {}),
  };
  sendJSON(response, context, 200, clientResponse);
}

/**
 * Decode the document bytes from the request.
 *
 * Three encodings are accepted, because a JSON string cannot carry a PDF:
 * `Buffer.from(jsonString, "utf-8")` re-encodes every byte above 0x7F, so binary
 * uploads have to arrive either raw or base64-encoded. Offering only the JSON
 * `text` field is what made the documented PDF support unreachable.
 */
async function readDocument(
  request: IncomingMessage,
  url: URL,
): Promise<{
  fileBuffer: Buffer;
  fileName: string;
  chunkStrategy: string;
  requestedPermissions: string[];
}> {
  const contentType = (request.headers["content-type"] ?? "").split(";")[0].trim().toLowerCase();

  if (contentType === "application/pdf" || contentType === "application/octet-stream") {
    const fileBuffer = await readBodyBuffer(request);
    if (fileBuffer.length === 0) {
      throw new HttpError(400, "empty_body", "Request body is required");
    }
    const header = request.headers["x-file-name"];
    return {
      fileBuffer,
      fileName: sanitizeFileName(
        typeof header === "string" ? header : (url.searchParams.get("fileName") ?? undefined),
        "document.pdf",
      ),
      chunkStrategy: url.searchParams.get("chunkStrategy") ?? "fixed",
      requestedPermissions: url.searchParams.getAll("permissions"),
    };
  }

  const body = await readJsonBody(request);
  const hasText = typeof body.text === "string";
  const hasBase64 = typeof body.fileBase64 === "string";

  if (hasText === hasBase64) {
    throw new HttpError(
      400,
      "invalid_field",
      "Provide exactly one of 'text' (plain text) or 'fileBase64' (base64-encoded file bytes), " +
        "or POST the raw bytes with Content-Type: application/pdf",
    );
  }

  let fileBuffer: Buffer;
  let defaultName: string;

  if (hasText) {
    fileBuffer = Buffer.from(requireString(body, "text", maxBodyBytes()), "utf-8");
    defaultName = "document.txt";
  } else {
    const encoded = requireString(body, "fileBase64", maxBodyBytes());
    fileBuffer = Buffer.from(encoded, "base64");
    // Buffer.from silently discards non-base64 characters, so a typo would
    // otherwise be indexed as truncated garbage rather than reported.
    if (fileBuffer.length === 0 || fileBuffer.toString("base64").replace(/=+$/, "").length === 0) {
      throw new HttpError(400, "invalid_field", "Field 'fileBase64' is not valid base64");
    }
    defaultName = "document.pdf";
  }

  return {
    fileBuffer,
    fileName: sanitizeFileName(
      typeof body.fileName === "string" ? body.fileName : undefined,
      defaultName,
    ),
    // A non-string value is passed through verbatim so the caller is told the
    // field is wrong, rather than having a default silently substituted.
    chunkStrategy: body.chunkStrategy === undefined ? "fixed" : describeField(body.chunkStrategy),
    requestedPermissions: optionalStringArray(body, "permissions") ?? [],
  };
}

async function handleIngest(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  url: URL,
  deps: ServerDeps,
): Promise<void> {
  const token = authorize(request, "ingest");

  const security = await securityCheck("", token.userId, PROJECT, token.role, "ingest");
  if (!security.passed) {
    throw new HttpError(
      security.statusCode ?? 403,
      security.code ?? "forbidden",
      security.reason ?? "Ingestion not permitted",
    );
  }

  const { fileBuffer, fileName, chunkStrategy, requestedPermissions } = await readDocument(
    request,
    url,
  );

  if (!isChunkStrategy(chunkStrategy)) {
    // Echo what arrived. `readDocument` deliberately passes a non-string value
    // through verbatim (rather than substituting the default) so that this
    // message can name it — otherwise the caller is told the field is wrong but
    // not which of their values was the wrong one.
    throw new HttpError(
      400,
      "invalid_field",
      `Field 'chunkStrategy' must be one of: ${CHUNK_STRATEGIES.join(", ")} ` +
        `— received '${chunkStrategy}'`,
    );
  }

  // `principalsFor` grants a reader access through their user id, their role and
  // "default", so any shared principal other than the caller's own id puts the
  // document in other users' RAG context. Only an admin may share that widely.
  // A non-admin's own role is refused too: it names every user holding that role.
  if (token.role !== "admin") {
    const denied = requestedPermissions.filter((principal) => principal !== token.userId);
    if (denied.length > 0) {
      throw new HttpError(
        403,
        "forbidden",
        `Role '${token.role}' may only share a document with its own user id; ` +
          `not permitted: ${denied.join(", ")}`,
      );
    }
  }
  // The uploader is always granted access; extra principals may be added.
  const permissions = [...new Set([token.userId, ...requestedPermissions])];

  const result = await withObservability(
    {
      project: PROJECT,
      endpoint: "/ingest",
      userId: token.userId,
      requestId: context.requestId,
    },
    () =>
      ingestDocument({ fileBuffer, fileName, permissions }, deps.embedder, {
        strategy: chunkStrategy,
        chunkSize: DEFAULT_CHUNK_SIZE,
        overlap: DEFAULT_OVERLAP,
      }),
  );

  sendJSON(response, context, 201, { message: "Document ingested", ...result, permissions });
}

/**
 * Delete a document.
 *
 * Returns 404 for a document the caller cannot see, rather than 403, so the
 * endpoint cannot be used to enumerate which document ids exist.
 */
async function handleDeleteDocument(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  documentId: string,
): Promise<void> {
  const token = authorize(request, "delete");

  const result = await withObservability(
    {
      project: PROJECT,
      endpoint: "/documents/{id}",
      userId: token.userId,
      requestId: context.requestId,
    },
    () => deleteDocument(documentId, [token.userId, token.role, "default"]),
  );

  if (!result) {
    throw new HttpError(404, "not_found", `No document '${documentId}' visible to this caller`);
  }
  sendJSON(response, context, 200, { message: "Document deleted", ...result });
}

/**
 * Erase the caller's own conversational memory.
 *
 * Scoped to the token subject with no way to name another user, so this is
 * self-service erasure rather than an administrative capability. Without it the
 * retention story is only a claim: memory accumulates with no way to withdraw it.
 */
async function handleDeleteMemory(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
): Promise<void> {
  const token = authorize(request, "chat");

  await withObservability(
    {
      project: PROJECT,
      endpoint: "/memory",
      userId: token.userId,
      requestId: context.requestId,
    },
    () => deps.memoryStore.clearMemory(token.userId),
  );

  sendJSON(response, context, 200, { message: "Memory erased", userId: token.userId });
}

/**
 * Readiness probe.
 *
 * Unlike /health this touches the database, and it answers 503 when the
 * database is unreachable. A readiness endpoint that returns 200 while its
 * datastore is down is worse than having none: it tells a load balancer to keep
 * sending traffic to an instance that cannot serve it.
 *
 * The base payload stays unauthenticated because a Kubernetes probe cannot hold
 * a token. Spend and latency figures are operational data and are only included
 * for an authenticated admin.
 */
async function handleStatus(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  deps: ServerDeps,
): Promise<void> {
  const corpus = await countChunks().then(
    (value) => ({ ok: true as const, value }),
    (error: Error) => {
      // The driver message names host, port and user: log it, never return it.
      console.error(`[server] ${context.requestId} database_unavailable: ${error.message}`);
      return { ok: false as const };
    },
  );

  const body: Record<string, unknown> = {
    status: corpus.ok ? "ok" : "degraded",
    service: PROJECT,
    model: deps.model,
    embeddingProvider: deps.embedder.name,
    /**
     * Published so the claim is checkable rather than inferred from the name.
     *
     * Every retrieval figure depends on which provider was live, and the
     * evaluation harness previously decided that by regex-matching
     * `embeddingProvider` for "lexical" — making a published metric's
     * correctness depend on a string that exists for logging. The harness now
     * reads this flag.
     */
    embeddingSemantic: deps.embedder.semantic,
    embeddingDimensions: deps.embedder.dimensions,
    llmCircuit: circuitState("groq-chat"),
    database: corpus.ok ? "connected" : "unavailable",
    ...(corpus.ok ? { corpus: corpus.value } : { code: "database_unavailable" }),
  };

  if (isAdmin(request)) {
    const [stats, evaluation] = await Promise.all([
      getStats(PROJECT).catch(() => null),
      getEvalSummary(PROJECT).catch(() => null),
    ]);
    body.observability = stats;
    body.evaluation = evaluation;
  }

  sendJSON(response, context, corpus.ok ? 200 : 503, body);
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

/**
 * Evaluation summary.
 *
 * With no query string this is every judged row ever written. `?requestIdPrefix=`
 * narrows it to the requests whose id starts with the prefix and adds the
 * per-request verdicts, so the evaluation harness (which chooses its own request
 * ids) can read exactly its own run rather than the all-time average.
 */
async function handleEval(
  request: IncomingMessage,
  response: ServerResponse,
  context: RequestContext,
  url: URL,
): Promise<void> {
  authorize(request, "admin");

  const prefix = url.searchParams.get("requestIdPrefix") ?? undefined;
  if (prefix !== undefined && (prefix.length === 0 || prefix.length > 200)) {
    throw new HttpError(
      400,
      "invalid_field",
      "Query parameter 'requestIdPrefix' must be 1 to 200 characters",
    );
  }
  const scope = prefix === undefined ? {} : { queryIdPrefix: prefix };

  try {
    const [evaluation, rows] = await Promise.all([
      getEvalSummary(PROJECT, scope),
      prefix === undefined ? Promise.resolve(undefined) : getEvalRows(PROJECT, scope),
    ]);
    sendJSON(response, context, 200, {
      project: PROJECT,
      evaluation,
      ...(rows ? { rows } : {}),
    });
  } catch (error) {
    // The driver's message names the host and the SQL. It goes to the log with
    // the correlation id; the caller gets the condition.
    console.error(`[server] ${context.requestId} eval_unavailable: ${(error as Error).message}`);
    sendJSON(response, context, 200, {
      project: PROJECT,
      evaluation: { error: "Evaluation summary is unavailable", code: "eval_unavailable" },
    });
  }
}

/**
 * Shape of a `request_logs` row as selected below. `pg` hands back `any`, so the
 * column names and nullability are asserted once here rather than at each field.
 */
interface RequestLogRow {
  id: string | number;
  request_id: string | null;
  endpoint: string;
  latency_ms: number | null;
  tokens_in: number | null;
  tokens_out: number | null;
  cost_usd: string | number | null;
  model: string | null;
  status: string;
  created_at: Date;
}

/**
 * Recent request ledger.
 *
 * Admin-only: latency, spend and per-endpoint volume describe how the service is
 * being used and by whom, which is not something to hand to an anonymous caller.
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

  const { getDbAsync } = await import("../../shared/db.js");
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT id, request_id, endpoint, latency_ms, tokens_in, tokens_out, cost_usd, model,
            status, created_at
     FROM request_logs
     WHERE project = $1
     ORDER BY created_at DESC
     LIMIT $2`,
    [PROJECT, limit],
  );

  const stats = await getStats(PROJECT).catch(() => null);
  const requests = (result.rows as RequestLogRow[]).map((row) => ({
    queryId: String(row.id),
    requestId: row.request_id ?? null,
    timestamp: row.created_at.toISOString(),
    endpoint: row.endpoint,
    latencyMs: Number(row.latency_ms ?? 0),
    success: row.status === "success",
    modelId: row.model ?? null,
    tokensIn: Number(row.tokens_in ?? 0),
    tokensOut: Number(row.tokens_out ?? 0),
    costUsd: Number(row.cost_usd ?? 0),
  }));

  sendJSON(response, context, 200, { project: PROJECT, observability: stats, requests });
}

// ── Router ────────────────────────────────────────────────────────────────

/** Path patterns, used to distinguish "no such route" from "wrong method". */
const ROUTE_TABLE: { method: string; path: string | RegExp; label: string }[] = [
  { method: "POST", path: "/token", label: "POST /token" },
  { method: "POST", path: "/chat", label: "POST /chat" },
  { method: "POST", path: "/ingest", label: "POST /ingest" },
  { method: "DELETE", path: /^\/documents\/[^/]+$/, label: "DELETE /documents/{id}" },
  { method: "DELETE", path: "/memory", label: "DELETE /memory" },
  { method: "GET", path: "/health", label: "GET /health" },
  { method: "GET", path: "/status", label: "GET /status" },
  { method: "GET", path: "/eval", label: "GET /eval" },
  { method: "GET", path: "/telemetry", label: "GET /telemetry" },
];

const ROUTES = ROUTE_TABLE.map((route) => route.label);

function pathMatches(pattern: string | RegExp, path: string): boolean {
  return typeof pattern === "string" ? pattern === path : pattern.test(path);
}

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
  // Honour a caller-supplied id so a correlation id can span services, but
  // bound its length: it is echoed in a response header.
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
    if (method === "POST" && path === "/chat") {
      return await handleChatRequest(request, response, context, deps);
    }
    if (method === "POST" && path === "/ingest") {
      return await handleIngest(request, response, context, url, deps);
    }
    if (method === "DELETE" && path.startsWith("/documents/")) {
      return await handleDeleteDocument(
        request,
        response,
        context,
        decodeURIComponent(path.slice("/documents/".length)),
      );
    }
    if (method === "DELETE" && path === "/memory") {
      return await handleDeleteMemory(request, response, context, deps);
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
    if (method === "GET" && path === "/eval") {
      return await handleEval(request, response, context, url);
    }
    if (method === "GET" && path === "/telemetry") {
      return await handleTelemetry(request, response, context, url);
    }

    // A known path reached with the wrong verb is a client mistake worth naming
    // precisely; 404 would send the caller looking for a route that does exist.
    const allowed = ROUTE_TABLE.filter((route) => pathMatches(route.path, path)).map(
      (route) => route.method,
    );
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
