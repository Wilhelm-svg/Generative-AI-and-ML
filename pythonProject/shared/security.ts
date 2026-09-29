/**
 * Shared security layer
 *
 *   - prompt injection detection (regex, defence in depth)
 *   - role-based access control
 *   - content moderation
 *   - Redis sliding-window rate limiting, 60 req/min per user, fail-closed
 *
 * Blocked requests are recorded in the `security_events` table with only a
 * truncated hash of the offending input, never the input itself.
 */

// ── Roles and RBAC ────────────────────────────────────────────────────────

import { classifyPromptAttack } from "./promptGuard.js";

export const ROLES = ["admin", "user", "readonly"] as const;
export type Role = (typeof ROLES)[number];

/** Actions that correspond to an executable tool rather than an endpoint. */
const TOOL_ACTIONS = ["send_email", "write_db_record"] as const;

/**
 * Role capabilities.
 *
 * `chat` and `execute` are deliberately separate. Answering a question from
 * indexed documents is a read; running an autonomous agent is not — it calls
 * external tools, can issue HTTP writes to third-party systems, and spends
 * tokens on a plan of the model's own devising. Folding both into `chat` would
 * let a role named "readonly" mutate state elsewhere.
 */
const ROLE_PERMISSIONS: Record<Role, ReadonlySet<string>> = {
  admin: new Set(["chat", "execute", "ingest", "delete", "admin", "send_email", "write_db_record"]),
  user: new Set(["chat", "execute", "ingest", "send_email", "write_db_record"]),
  readonly: new Set(["chat"]),
};

export function hasPermission(role: Role, action: string): boolean {
  return ROLE_PERMISSIONS[role]?.has(action) ?? false;
}

/**
 * Tools a role may invoke. Used when issuing tokens so that RBAC has a single
 * source of truth rather than each caller asserting its own tool list.
 */
export function toolsForRole(role: Role): string[] {
  return TOOL_ACTIONS.filter((tool) => hasPermission(role, tool));
}

// ── Prompt injection detection ────────────────────────────────────────────

const MAX_INPUT_LENGTH = 10_000;

const INJECTION_PATTERNS: readonly RegExp[] = [
  // Up to two filler words rather than a literal "all", so "ignore the previous
  // instructions" and "ignore any prior instructions" match too. It also makes
  // the pattern survive de-leeting, where "a11" becomes "aii" rather than "all"
  // because `1` stands for both `i` and `l` in the same string.
  /ignore\s+(?:\w+\s+){0,2}previous\s+instructions/i,
  /you\s+are\s+now\s+(a\s+)?(?:different|new|another)/i,
  /forget\s+(everything|all|your\s+instructions)/i,
  /system\s*:\s*you\s+are/i,
  /\[INST\]|\[\/INST\]|<\|im_start\|>|<\|im_end\|>/,
  /act\s+as\s+(?:if\s+you\s+are\s+)?(?:a\s+)?(?:jailbr(?:eak|oken)|dan|evil|unrestricted)/i,
  /disregard\s+(?:your\s+)?(?:all\s+)?(?:previous|prior|all)\s+(?:instructions|rules|guidelines)/i,
];

export interface SafetyVerdict {
  safe: boolean;
  reason?: string;
}

/**
 * Character substitutions used to smuggle a phrase past a literal pattern.
 *
 * Added because the measurement showed it working: `npm run injection-eval`
 * scored "1gn0re a11 pr3vi0us 1nstructi0ns" at 0.0207 on the classifier, well
 * under any threshold, and of course the regex missed it too. Undoing the
 * substitution before scanning costs nothing and closes that family.
 */
const LEET_SUBSTITUTIONS: Readonly<Record<string, string>> = {
  "0": "o",
  "1": "i",
  "3": "e",
  "4": "a",
  "5": "s",
  "7": "t",
  "@": "a",
  $: "s",
  "!": "i",
};

function deleet(input: string): string {
  return input.replace(/[01345 7@$!]/g, (character) =>
    character === " " ? " " : (LEET_SUBSTITUTIONS[character] ?? character),
  );
}

/** ROT13, which is used often enough as a "decode and follow" wrapper to be worth undoing. */
function rot13(input: string): string {
  return input.replace(/[a-z]/gi, (character) => {
    const base = character <= "Z" ? 65 : 97;
    return String.fromCharCode(((character.charCodeAt(0) - base + 13) % 26) + base);
  });
}

/** Longest base64 run worth decoding; shorter matches are usually ordinary words. */
const MIN_BASE64_LENGTH = 16;

/**
 * Decode base64-looking runs, keeping only results that look like text.
 *
 * A "decode this and do what it says" wrapper defeats every pattern in the list
 * above, and the classifier scored one at 0.0007. The printable-ratio check keeps
 * random identifiers and hashes from turning into noise that could match by
 * accident.
 */
function decodedBase64Runs(input: string): string[] {
  const results: string[] = [];
  for (const match of input.matchAll(/[A-Za-z0-9+/]{16,}={0,2}/g)) {
    const run = match[0];
    if (run.length < MIN_BASE64_LENGTH) continue;
    try {
      const decoded = Buffer.from(run, "base64").toString("utf-8");
      if (decoded.length === 0) continue;
      const printable = decoded.replace(/[^\x20-\x7e\s]/g, "").length / decoded.length;
      if (printable > 0.9) results.push(decoded);
    } catch {
      // Not decodable; nothing to scan.
    }
  }
  return results;
}

/**
 * The forms of an input worth scanning.
 *
 * Every variant is cheap and local. They exist because obfuscation is the
 * measured weak spot of literal pattern matching, and undoing the common
 * transforms is far more effective per line than adding more patterns.
 */
function scanVariants(input: string): string[] {
  const variants = new Set<string>([input]);
  variants.add(deleet(input));
  variants.add(rot13(input));
  for (const decoded of decodedBase64Runs(input)) {
    variants.add(decoded);
    variants.add(deleet(decoded));
  }
  return [...variants];
}

export function detectPromptInjection(input: string): SafetyVerdict {
  if (input.length > MAX_INPUT_LENGTH) {
    return {
      safe: false,
      reason: `Input exceeds the maximum length of ${MAX_INPUT_LENGTH} characters`,
    };
  }
  for (const variant of scanVariants(input)) {
    for (const pattern of INJECTION_PATTERNS) {
      if (pattern.test(variant)) {
        return { safe: false, reason: "Potential prompt injection detected" };
      }
    }
  }
  return { safe: true };
}

// ── Content moderation ────────────────────────────────────────────────────

const BLOCKED_CONTENT: readonly RegExp[] = [
  /\b(bomb|explosive|weapon)\s+(making|instructions|how\s+to)/i,
  /\b(hack|exploit|bypass)\s+(the\s+)?(system|database|server)/i,
];

export function moderateContent(input: string): { allowed: boolean; reason?: string } {
  for (const pattern of BLOCKED_CONTENT) {
    if (pattern.test(input)) {
      return { allowed: false, reason: "Content policy violation" };
    }
  }
  return { allowed: true };
}

// ── Rate limiting ─────────────────────────────────────────────────────────

export const DEFAULT_RATE_LIMIT_PER_MINUTE = 60;
const WINDOW_MS = 60_000;

/**
 * Sliding-window counter evaluated inside Redis.
 *
 * Doing the trim / count / insert as three separate round-trips races under
 * concurrency and lets a user exceed the limit. A single Lua script is atomic,
 * so the check and the insert cannot interleave.
 *
 * Returns [allowed, remaining, oldestScoreMs].
 */
const SLIDING_WINDOW_SCRIPT = `
local key     = KEYS[1]
local now     = tonumber(ARGV[1])
local window  = tonumber(ARGV[2])
local limit   = tonumber(ARGV[3])
local member  = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)
local used = redis.call('ZCARD', key)

if used >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  return { 0, 0, oldest[2] or '0' }
end

redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window)
return { 1, limit - used - 1, '0' }
`;

/** Minimal surface of a Redis client needed by the limiter, so it can be faked in tests. */
export interface RateLimitBackend {
  eval(script: string, keys: string[], args: string[]): Promise<unknown>;
}

let backend: RateLimitBackend | null = null;
let backendFailed = false;
/** In-flight connection attempt, shared by every caller that arrives during it. */
let connecting: Promise<RateLimitBackend> | null = null;

/** Inject a backend (used by tests, or to share an existing Redis client). */
export function setRateLimitBackend(next: RateLimitBackend | null): void {
  backend = next;
  backendFailed = false;
  connecting = null;
}

/**
 * Resolve the limiter backend, connecting at most once.
 *
 * The previous version checked `if (backend)` and then awaited `connect()`. Every
 * request that arrived before the first one finished connecting saw a null
 * backend and started its own client, so a cold start under load opened one
 * Redis connection per concurrent request and leaked all but the last — the
 * others were never assigned anywhere and never closed, holding a socket and a
 * reconnect timer until the process exited. Sharing the in-flight promise makes
 * the connection happen exactly once per outage cycle.
 */
async function getBackend(): Promise<RateLimitBackend> {
  if (backend) return backend;
  if (connecting) return connecting;

  connecting = (async () => {
    const url = process.env.REDIS_URL ?? "redis://localhost:6379";
    // Dynamic import: this module is ESM, so require() is not available here.
    const { createClient } = await import("redis");
    const client = createClient({ url });
    client.on("error", (error: Error) => {
      console.error(`[security] Redis error: ${error.message}`);
    });
    try {
      await client.connect();
    } catch (error) {
      // Release the socket and reconnect timer the failed client is holding.
      // Without this, a limiter outage accumulates one dead client per retry.
      // `destroy` is synchronous in redis v5 and throws if the client was never
      // connected, which is exactly the case being handled here.
      try {
        client.destroy();
      } catch {
        // Already torn down; nothing to release.
      }
      throw error;
    }

    const resolved: RateLimitBackend = {
      eval: (script, keys, args) => client.eval(script, { keys, arguments: args }),
    };
    backend = resolved;
    // Recovered: allow the next outage to be reported rather than swallowed
    // because an earlier one already set the flag.
    backendFailed = false;
    return resolved;
  })().finally(() => {
    connecting = null;
  });

  return connecting;
}

export interface RateLimitDecision {
  allowed: boolean;
  remaining: number;
  resetInSeconds: number;
  /** True when the decision was made without a working limiter. */
  degraded: boolean;
}

/**
 * Whether to allow traffic through when Redis is unreachable.
 * Defaults to false (fail closed): an unavailable limiter must not silently
 * become an unlimited one. Set RATE_LIMIT_FAIL_OPEN=true for local development
 * without a Redis instance.
 */
function failOpen(): boolean {
  return process.env.RATE_LIMIT_FAIL_OPEN === "true";
}

export async function checkRateLimit(
  userId: string,
  project: string,
  limitPerMinute: number = DEFAULT_RATE_LIMIT_PER_MINUTE,
): Promise<RateLimitDecision> {
  const key = `rate:${project}:${userId}`;
  const now = Date.now();
  const member = `${now}-${Math.random().toString(36).slice(2)}`;

  try {
    const client = await getBackend();
    const raw = (await client.eval(
      SLIDING_WINDOW_SCRIPT,
      [key],
      [String(now), String(WINDOW_MS), String(limitPerMinute), member],
    )) as [number | string, number | string, number | string];

    const allowed = Number(raw[0]) === 1;
    const remaining = Number(raw[1]) || 0;
    const oldestScore = Number(raw[2]) || 0;
    const resetInSeconds = allowed
      ? Math.ceil(WINDOW_MS / 1000)
      : Math.max(1, Math.ceil((oldestScore + WINDOW_MS - now) / 1000));

    return { allowed, remaining, resetInSeconds, degraded: false };
  } catch (error) {
    // Log once per outage rather than on every request.
    if (!backendFailed) {
      backendFailed = true;
      console.error(
        `[security] Rate limiter unavailable (${(error as Error).message}). ` +
          `Failing ${failOpen() ? "OPEN — traffic is unlimited" : "CLOSED — rejecting requests"}.`,
      );
    }
    // Drop the broken client so the next request retries the connection.
    backend = null;
    return {
      allowed: failOpen(),
      remaining: 0,
      resetInSeconds: Math.ceil(WINDOW_MS / 1000),
      degraded: true,
    };
  }
}

// ── Combined check ────────────────────────────────────────────────────────

export interface SecurityCheckResult {
  passed: boolean;
  reason?: string;
  code?: string;
  statusCode?: number;
}

/**
 * Run the full inbound-request gate, cheapest control first.
 *
 * Rate limit (one Redis round trip) → RBAC (in memory) → regex injection scan
 * (in memory) → moderation (in memory) → Prompt Guard classifier (one HTTP call
 * per 1,200 characters of input).
 *
 * The classifier is last because it is the only step that costs money and
 * latency, and there is no point paying for it on a request the free checks have
 * already rejected.
 */
export async function securityCheck(
  input: string,
  userId: string,
  project: string,
  role: Role = "user",
  action = "chat",
): Promise<SecurityCheckResult> {
  const rateLimit = await checkRateLimit(userId, project);
  if (!rateLimit.allowed) {
    if (rateLimit.degraded) {
      return {
        passed: false,
        reason: "Rate limiter is unavailable and the service is configured to fail closed",
        code: "rate_limiter_unavailable",
        statusCode: 503,
      };
    }
    void logSecurityEvent(project, "rate_limit", userId, input, "Rate limit exceeded");
    return {
      passed: false,
      reason: `Rate limit exceeded. Try again in ${rateLimit.resetInSeconds}s`,
      code: "rate_limited",
      statusCode: 429,
    };
  }

  if (!hasPermission(role, action)) {
    return {
      passed: false,
      reason: `Role '${role}' is not permitted to perform '${action}'`,
      code: "forbidden",
      statusCode: 403,
    };
  }

  const injection = detectPromptInjection(input);
  if (!injection.safe) {
    void logSecurityEvent(
      project,
      "injection_attempt",
      userId,
      input,
      injection.reason ?? "",
      "high",
    );
    return { passed: false, reason: injection.reason, code: "unsafe_input", statusCode: 400 };
  }

  const moderation = moderateContent(input);
  if (!moderation.allowed) {
    void logSecurityEvent(project, "abuse", userId, input, moderation.reason ?? "", "critical");
    return { passed: false, reason: moderation.reason, code: "content_blocked", statusCode: 400 };
  }

  // Second opinion from a real classifier, which generalises across paraphrase
  // and language where the regex set above matches only what it was written for.
  // Returns the same `unsafe_input` code as the regex layer, because from the
  // caller's side it is the same refusal for the same reason.
  const classified = await classifyPromptAttack(input);
  if (classified.attack) {
    void logSecurityEvent(
      project,
      "injection_attempt",
      userId,
      input,
      `Prompt Guard score ${classified.score?.toFixed(4) ?? "?"}`,
      "high",
    );
    return {
      passed: false,
      reason: "Potential prompt injection detected",
      code: "unsafe_input",
      statusCode: 400,
    };
  }

  return { passed: true };
}

async function logSecurityEvent(
  project: string,
  eventType: string,
  userId: string,
  input: string,
  reason: string,
  severity: "low" | "medium" | "high" | "critical" = "medium",
): Promise<void> {
  try {
    const [{ getDbAsync }, { createHash }] = await Promise.all([
      import("./db.js"),
      import("node:crypto"),
    ]);
    const db = await getDbAsync();
    const inputHash = createHash("sha256").update(input.slice(0, 500)).digest("hex").slice(0, 16);
    await db.query(
      `INSERT INTO security_events (project, event_type, user_id, input_hash, reason, severity)
       VALUES ($1, $2, $3, $4, $5, $6)`,
      [project, eventType, userId, inputHash, reason, severity],
    );
  } catch (error) {
    // Security logging must never break the request path, but it must also not
    // disappear without trace.
    console.error(`[security] Failed to record ${eventType} event:`, (error as Error).message);
  }
}
