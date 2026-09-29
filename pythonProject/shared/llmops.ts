/**
 * LLMOps — prompt versioning, cost-aware model routing, retry and circuit breaking.
 */

import { getDbAsync, type Row } from "./db.js";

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
  const db = await getDbAsync();
  await db.query(`UPDATE prompt_versions SET is_active = FALSE WHERE project = $1 AND name = $2`, [
    project,
    name,
  ]);
  const versionResult = await db.query(
    `SELECT COALESCE(MAX(version), 0) + 1 AS next_version
     FROM prompt_versions WHERE project = $1 AND name = $2`,
    [project, name],
  );
  const version = Number((versionResult.rows[0] as Row).next_version);
  await db.query(
    `INSERT INTO prompt_versions (project, name, version, content, model, is_active)
     VALUES ($1,$2,$3,$4,$5,TRUE)`,
    [project, name, version, content, model],
  );
  return version;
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
    label = "operation",
    shouldRetry = () => true,
    sleep = defaultSleep,
  } = options;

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

      // Exponential backoff with full jitter, which avoids synchronised
      // retries across concurrent callers hitting the same upstream.
      const backoff = baseDelayMs * 2 ** (attempt - 1);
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
}

const circuits = new Map<string, Circuit>();

export interface CircuitBreakerOptions {
  /** Consecutive failures required to open the circuit. */
  failureThreshold?: number;
  /** How long to stay open before allowing a trial request. */
  resetTimeoutMs?: number;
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
  const { failureThreshold = 5, resetTimeoutMs = 30_000 } = options;
  const circuit: Circuit = circuits.get(name) ?? {
    consecutiveFailures: 0,
    openedAt: 0,
    state: "closed",
  };
  circuits.set(name, circuit);

  if (circuit.state === "open") {
    if (Date.now() - circuit.openedAt < resetTimeoutMs) {
      throw new CircuitOpenError(
        name,
        Math.ceil((resetTimeoutMs - (Date.now() - circuit.openedAt)) / 1000),
      );
    }
    circuit.state = "half-open";
    console.warn(`[circuit-breaker] '${name}' half-open — allowing a trial request`);
  }

  try {
    const result = await fn();
    if (circuit.state === "half-open") {
      console.info(`[circuit-breaker] '${name}' closed — upstream recovered`);
    }
    circuit.state = "closed";
    circuit.consecutiveFailures = 0;
    return result;
  } catch (error) {
    circuit.consecutiveFailures += 1;
    if (circuit.state === "half-open" || circuit.consecutiveFailures >= failureThreshold) {
      circuit.state = "open";
      circuit.openedAt = Date.now();
      console.error(
        `[circuit-breaker] '${name}' opened after ${circuit.consecutiveFailures} consecutive failures`,
      );
    }
    throw error;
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
