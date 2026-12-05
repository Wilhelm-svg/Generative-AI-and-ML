/**
 * LLMOps — prompt versioning, cost-aware model routing, retry and circuit breaking.
 */

import { getDbAsync, transaction, type Row } from "./db.js";

// ── Prompt versioning ─────────────────────────────────────────────────────

/**
 * Store a new version of a named prompt and mark it active, superseding the
 * previous active version. Returns the new version number.
 */
export async function savePromptVersion(
  project: string,
  name: string,
  content: string,
  model: string,
): Promise<number> {
  /**
   * One transaction, and the version number is allocated under a lock.
   *
   * As three separate statements this was a read-modify-write race:
   * `SELECT MAX(version) + 1` followed by an INSERT means two callers that
   * interleave both compute the same next version. Both services call
   * `resolvePrompt` during startup, so the realistic trigger is not exotic load —
   * it is two replicas booting together, or a restart racing a rolling deploy.
   * The outcome is either a duplicate-key error on a required startup path or two
   * rows claiming the same version, which makes the audit trail wrong in the one
   * place it exists to be right.
   *
   * The advisory lock is keyed on (project, name) so unrelated prompts do not
   * serialise against each other, and it is released automatically when the
   * transaction ends, including on rollback.
   */
  return transaction(async (client) => {
    await client.query(`SELECT pg_advisory_xact_lock(hashtext($1))`, [`prompt:${project}:${name}`]);

    await client.query(
      `UPDATE prompt_versions SET is_active = FALSE WHERE project = $1 AND name = $2`,
      [project, name],
    );

    const versionResult = await client.query(
      `SELECT COALESCE(MAX(version), 0) + 1 AS next_version
       FROM prompt_versions WHERE project = $1 AND name = $2`,
      [project, name],
    );
    const version = Number((versionResult.rows[0] as Row).next_version);

    await client.query(
      `INSERT INTO prompt_versions (project, name, version, content, model, is_active)
       VALUES ($1,$2,$3,$4,$5,TRUE)`,
      [project, name, version, content, model],
    );
    return version;
  });
}

export interface PromptVersion {
  content: string;
  model: string;
  version: number;
}

export async function getActivePrompt(
  project: string,
  name: string,
): Promise<PromptVersion | null> {
  const db = await getDbAsync();
  const result = await db.query(
    `SELECT content, model, version FROM prompt_versions
     WHERE project = $1 AND name = $2 AND is_active = TRUE
     ORDER BY version DESC LIMIT 1`,
    [project, name],
  );
  const row = result.rows[0] as Row | undefined;
  if (!row) return null;
  return {
    content: String(row.content),
    model: String(row.model),
    version: Number(row.version),
  };
}

/**
 * Resolve the prompt to use: the active version from the database, or the
 * supplied default (which is then registered as version 1 so that the prompt
 * in use is always recorded).
 */
export async function resolvePrompt(
  project: string,
  name: string,
  defaultContent: string,
  model: string,
): Promise<PromptVersion> {
  const active = await getActivePrompt(project, name);
  if (active) return active;
  const version = await savePromptVersion(project, name, defaultContent, model);
  return { content: defaultContent, model, version };
}

// ── Cost-aware model routing ──────────────────────────────────────────────

export type ModelTier = "fast" | "balanced" | "powerful";

/**
 * Model tiers, verified against Groq's live model list. Retired models return
 * 404, so these are checked rather than assumed — the Llama models this project
 * originally used have both been decommissioned.
 */
const MODEL_TIERS: Record<ModelTier, string> = {
  fast: "openai/gpt-oss-20b", // evaluation, classification: cheap and quick
  balanced: "openai/gpt-oss-120b", // default for user-facing generation
  powerful: "openai/gpt-oss-120b", // headroom for a larger model
};

export function modelForTier(tier: ModelTier): string {
  return MODEL_TIERS[tier];
}

export function selectModel(
  taskComplexity: "low" | "medium" | "high",
  budgetConstraint: "tight" | "normal" | "unlimited" = "normal",
): string {
  if (budgetConstraint === "tight" || taskComplexity === "low") return MODEL_TIERS.fast;
  if (taskComplexity === "high" && budgetConstraint === "unlimited") return MODEL_TIERS.powerful;
  return MODEL_TIERS.balanced;
}

// ── Retry with exponential backoff and jitter ─────────────────────────────

export interface RetryOptions {
  maxAttempts?: number;
  baseDelayMs?: number;
  /** Upper bound on any single backoff delay. Defaults to 30 seconds. */
  maxDelayMs?: number;
  label?: string;
  /**
   * Decide whether an error is worth retrying. Defaults to retrying everything.
   * Supply this to avoid burning attempts on permanent failures such as 401.
   */
  shouldRetry?: (error: unknown) => boolean;
  /** Injected for tests so backoff does not consume real time. */
  sleep?: (ms: number) => Promise<void>;
}

const defaultSleep = (ms: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, ms));

export async function withRetry<T>(fn: () => Promise<T>, options: RetryOptions = {}): Promise<T> {
  const {
    maxAttempts = 3,
    baseDelayMs = 500,
    maxDelayMs = 30_000,
    label = "operation",
    shouldRetry = () => true,
    sleep = defaultSleep,
  } = options;

  // Guard the loop bound rather than trusting it. With maxAttempts <= 0 the loop
  // body never runs, so `fn` is never called and the function falls through to
  // `throw lastError` — throwing `undefined`, which produces an unhandled
  // rejection with no message, no stack and no indication that the operation was
  // silently skipped. A bad budget is a programming error and should say so.
  if (!Number.isInteger(maxAttempts) || maxAttempts < 1) {
    throw new RangeError(
      `withRetry: maxAttempts must be a positive integer, received ${String(maxAttempts)}`,
    );
  }

  let lastError: unknown;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (error) {
      lastError = error;

      if (!shouldRetry(error)) {
        throw error;
      }
      if (attempt === maxAttempts) {
        console.error(
          `[retry] ${label} failed after ${maxAttempts} attempts: ${(error as Error).message}`,
        );
        throw error;
      }

      // Exponential backoff with equal jitter: half of the (capped) backoff is
      // fixed and half is random, so the delay lies in [backoff/2, backoff].
      // The jitter avoids synchronised retries across concurrent callers
      // hitting the same upstream; the cap keeps the delay bounded however
      // large maxAttempts is.
      const backoff = Math.min(maxDelayMs, baseDelayMs * 2 ** (attempt - 1));
      const delay = Math.round(backoff / 2 + Math.random() * (backoff / 2));
      console.warn(
        `[retry] ${label} attempt ${attempt}/${maxAttempts} failed, retrying in ${delay}ms`,
      );
      await sleep(delay);
    }
  }

  throw lastError;
}

// ── Circuit breaker ───────────────────────────────────────────────────────

export type CircuitState = "closed" | "open" | "half-open";

/** Thrown when a breaker rejects a call without attempting it. */
export class CircuitOpenError extends Error {
  constructor(
    readonly circuit: string,
    readonly retryInSeconds: number,
  ) {
    super(
      `Circuit breaker '${circuit}' is open — upstream unavailable, retry in ~${retryInSeconds}s`,
    );
    this.name = "CircuitOpenError";
  }
}

interface Circuit {
  consecutiveFailures: number;
  openedAt: number;
  state: CircuitState;
  /**
   * Whether a half-open trial request is currently in flight.
   *
   * Without this the breaker only *looks* like a breaker. Every caller that
   * arrives after the reset timeout sees `state === "open"`, flips it to
   * half-open and proceeds, so the entire backlog that accumulated during the
   * outage is released at the recovering upstream simultaneously — which is a
   * good way to knock it straight back down. One trial at a time is the whole
   * point of the half-open state.
   */
  trialInFlight: boolean;
}

const circuits = new Map<string, Circuit>();

export interface CircuitBreakerOptions {
  /** Consecutive failures required to open the circuit. */
  failureThreshold?: number;
  /** How long to stay open before allowing a trial request. */
  resetTimeoutMs?: number;
  /**
   * Whether a thrown error says the dependency is unhealthy. Defaults to
   * counting everything. An error for which this returns false is rethrown
   * without touching the failure count, so a caller's bad input cannot open a
   * breaker that other callers share.
   */
  isFailure?: (error: unknown) => boolean;
}

/**
 * Stop hammering a failing dependency.
 *
 * The counter tracks *consecutive* failures — any success resets it — so a
 * handful of unrelated errors spread over a long period will not trip the
 * breaker. Once open, calls fail immediately until the reset timeout elapses,
 * at which point a single trial request decides whether to close again.
 */
export async function circuitBreaker<T>(
  name: string,
  fn: () => Promise<T>,
  options: CircuitBreakerOptions = {},
): Promise<T> {
  const { failureThreshold = 5, resetTimeoutMs = 30_000, isFailure = () => true } = options;
  const circuit: Circuit = circuits.get(name) ?? {
    consecutiveFailures: 0,
    openedAt: 0,
    state: "closed",
    trialInFlight: false,
  };
  circuits.set(name, circuit);

  /** Seconds until the breaker will consider another trial. */
  const retryIn = (): number =>
    Math.max(1, Math.ceil((resetTimeoutMs - (Date.now() - circuit.openedAt)) / 1000));

  let isTrial = false;

  if (circuit.state === "open") {
    if (Date.now() - circuit.openedAt < resetTimeoutMs) {
      throw new CircuitOpenError(name, retryIn());
    }
    circuit.state = "half-open";
    circuit.trialInFlight = true;
    isTrial = true;
    console.warn(`[circuit-breaker] '${name}' half-open — allowing a single trial request`);
  } else if (circuit.state === "half-open") {
    // A trial is already deciding whether the upstream is back. Everyone else
    // waits rather than joining in; `await fn()` never runs on this path.
    if (circuit.trialInFlight) throw new CircuitOpenError(name, retryIn());
    circuit.trialInFlight = true;
    isTrial = true;
  }

  try {
    const result = await fn();
    if (isTrial) {
      console.info(`[circuit-breaker] '${name}' closed — upstream recovered`);
      circuit.state = "closed";
      circuit.consecutiveFailures = 0;
    } else if (circuit.state === "closed") {
      circuit.consecutiveFailures = 0;
    }
    // Otherwise this is a non-trial call that started before the circuit
    // opened and finished while it is open or half-open. Its success is stale
    // evidence and must not close the breaker; only the trial decides that.
    return result;
  } catch (error) {
    // Says nothing about the dependency, so neither count it nor close a trial
    // on it; the `finally` frees the trial slot for the next caller.
    if (!isFailure(error)) throw error;
    circuit.consecutiveFailures += 1;
    // A failed trial reopens the breaker immediately — one confirmation that the
    // upstream is still down is enough, and it restarts the cooldown clock.
    if (isTrial || circuit.consecutiveFailures >= failureThreshold) {
      circuit.state = "open";
      circuit.openedAt = Date.now();
      console.error(
        `[circuit-breaker] '${name}' opened after ${circuit.consecutiveFailures} consecutive failures`,
      );
    }
    throw error;
  } finally {
    if (isTrial) circuit.trialInFlight = false;
  }
}

/** Current breaker state, for health endpoints and tests. */
export function circuitState(name: string): CircuitState {
  return circuits.get(name)?.state ?? "closed";
}

/** Reset one breaker, or all of them when no name is given. */
export function resetCircuit(name?: string): void {
  if (name === undefined) circuits.clear();
  else circuits.delete(name);
}
