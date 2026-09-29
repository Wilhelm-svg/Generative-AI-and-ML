/**
 * Groq chat client.
 *
 * Wraps the raw HTTP call with the three things that decide how the service
 * behaves when the provider misbehaves: a bounded timeout, retries for the
 * failures that can succeed on a second attempt, and a circuit breaker so a
 * sustained outage stops generating traffic instead of amplifying it.
 */

import { circuitBreaker, withRetry } from "../../shared/llmops.js";

const GROQ_BASE = "https://api.groq.com/openai/v1";

/**
 * Planning model, overridable with GROQ_MODEL.
 *
 * Groq retires models aggressively. This service previously defaulted to
 * `llama-3.3-70b-versatile`, which now returns 404 `model_not_found` — the
 * planner could not produce a plan at all. Model ids are configuration, not
 * constants: verify against `GET /openai/v1/models` before pinning one, and
 * make sure it is priced in `shared/observability.ts` or its spend is silently
 * recorded as zero.
 */
// `||` rather than `??`: docker compose passes through `GROQ_MODEL=` as an empty
// string for variables absent from .env, and `??` treats "" as a real value —
// which silently made the model name blank.
export const DEFAULT_MODEL = process.env.GROQ_MODEL?.trim() || "openai/gpt-oss-120b";

const REQUEST_TIMEOUT_MS = 30_000;
const CIRCUIT_NAME = "groq-planner";

export class GroqApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "GroqApiError";
  }
}

export interface GroqChatResult {
  content: string;
  tokensIn: number;
  tokensOut: number;
  model: string;
}

export interface ChatOptions {
  model?: string;
  temperature?: number;
  maxTokens?: number;
  /**
   * Ask the provider to guarantee syntactically valid JSON.
   *
   * This replaces the previous approach of coaxing JSON out of prose with a
   * cascade of regexes. The provider enforcing the format is both more reliable
   * and far less code.
   */
  json?: boolean;
  /**
   * Retry budget for this call. Exposed because the right budget is a
   * deployment decision: a user-facing request should fail fast, a batch job
   * can afford to wait out a rate limit.
   */
  maxAttempts?: number;
  baseDelayMs?: number;
}

interface CompletionResponse {
  choices?: { message?: { content?: string } }[];
  usage?: { prompt_tokens?: number; completion_tokens?: number };
  model?: string;
}

/**
 * Which failures are worth a second attempt.
 *
 * 429 and 5xx are transient. A 401 is a bad credential and a 404 is a retired
 * model — retrying either burns the budget three times over and cannot succeed,
 * so they surface immediately with a message that names the cause.
 */
function isRetryable(error: unknown): boolean {
  if (error instanceof GroqApiError) {
    return error.status === 429 || error.status >= 500;
  }
  // Network-level faults and timeouts arrive as plain Errors.
  return true;
}

async function postChatCompletion(
  systemPrompt: string,
  userMessage: string,
  apiKey: string,
  options: ChatOptions,
): Promise<GroqChatResult> {
  const model = options.model ?? DEFAULT_MODEL;

  const response = await fetch(`${GROQ_BASE}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userMessage },
      ],
      temperature: options.temperature ?? 0.2,
      max_tokens: options.maxTokens ?? 1024,
      ...(options.json ? { response_format: { type: "json_object" } } : {}),
    }),
    // Without a deadline a hung upstream connection holds the request open
    // until the client gives up, and the agent's own timeout never fires.
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new GroqApiError(
      response.status,
      `Groq API error ${response.status}: ${detail.slice(0, 300)}`,
    );
  }

  const payload = (await response.json()) as CompletionResponse;
  const content = payload.choices?.[0]?.message?.content;
  if (typeof content !== "string" || content.trim().length === 0) {
    // A 200 with no content is an upstream fault, not a client error.
    throw new GroqApiError(502, "Groq API returned a response with no message content");
  }

  return {
    content: content.trim(),
    // Absent usage must not become NaN, which would poison the cost column.
    tokensIn: payload.usage?.prompt_tokens ?? 0,
    tokensOut: payload.usage?.completion_tokens ?? 0,
    model: payload.model ?? model,
  };
}

export async function groqChatWithUsage(
  systemPrompt: string,
  userMessage: string,
  apiKey: string,
  options: ChatOptions = {},
): Promise<GroqChatResult> {
  if (!apiKey) {
    throw new GroqApiError(500, "GROQ_API_KEY is not configured");
  }

  return circuitBreaker(CIRCUIT_NAME, () =>
    withRetry(() => postChatCompletion(systemPrompt, userMessage, apiKey, options), {
      label: CIRCUIT_NAME,
      shouldRetry: isRetryable,
      ...(options.maxAttempts === undefined ? {} : { maxAttempts: options.maxAttempts }),
      ...(options.baseDelayMs === undefined ? {} : { baseDelayMs: options.baseDelayMs }),
    }),
  );
}
