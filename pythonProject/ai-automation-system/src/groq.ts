/**
 * Groq chat-completions client for structured extraction.
 *
 * Every call is wrapped in the shared retry and circuit-breaker helpers, so a
 * provider outage fails fast instead of queueing doomed jobs behind timeouts, and
 * a transient 429 does not destroy a job that would have succeeded a second later.
 * The previous version had none of this: one bare `fetch`, no timeout, no retry,
 * no breaker, and an unguarded `JSON.parse(data.choices[0].message.content)` that
 * threw a `TypeError` on an empty `choices` array.
 */

import { circuitBreaker, withRetry } from "../../shared/llmops.js";

const GROQ_BASE_URL = process.env.GROQ_BASE_URL ?? "https://api.groq.com/openai/v1";

/**
 * Extraction model, overridable with GROQ_MODEL.
 *
 * This was `llama-3.3-70b-versatile`, which Groq has retired: it returns 404
 * `model_not_found`. Every extraction in this service was therefore failing
 * against the live API — and failing invisibly, because the caller caught the
 * error and substituted a regex guess. Verify against `GET /openai/v1/models`
 * before changing it; Groq retires models on its own schedule.
 */
// `||` rather than `??`: docker compose passes through `GROQ_MODEL=` as an empty
// string for variables absent from .env, and `??` treats "" as a real value.
export const DEFAULT_MODEL = process.env.GROQ_MODEL?.trim() || "openai/gpt-oss-120b";

const REQUEST_TIMEOUT_MS = 30_000;
const CIRCUIT_NAME = "groq-extraction";

export class GroqApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    /** The provider's `Retry-After`, in ms, when it sent one. */
    readonly retryAfterMs?: number,
  ) {
    super(message);
    this.name = "GroqApiError";
  }
}

/**
 * Parse a `Retry-After` header: delta-seconds or an HTTP date (RFC 9110 10.2.3).
 * Anything unparseable is `undefined`, so the caller falls back to its own backoff.
 */
export function parseRetryAfter(value: string | null, now = Date.now()): number | undefined {
  if (value === null) return undefined;
  const text = value.trim();
  if (/^\d+(\.\d+)?$/.test(text)) return Math.round(Number(text) * 1000);
  const date = Date.parse(text);
  return Number.isNaN(date) ? undefined : Math.max(0, date - now);
}

export interface ExtractionUsage {
  tokensIn: number;
  tokensOut: number;
  model: string;
}

export interface ExtractionResult extends ExtractionUsage {
  /** Parsed JSON object returned by the model. */
  data: Record<string, unknown>;
}

export interface ExtractOptions {
  model?: string;
  maxAttempts?: number;
  baseDelayMs?: number;
  maxTokens?: number;
  /** Aborts the in-flight request and stops further retries. */
  signal?: AbortSignal;
}

interface ChatCompletionResponse {
  choices?: { message?: { content?: string } }[];
  usage?: { prompt_tokens?: number; completion_tokens?: number };
  model?: string;
}

/** Retry transient upstream problems only. */
function isRetryable(error: unknown): boolean {
  if (error instanceof GroqApiError) {
    // 404 is a retired model: an operator problem that will fail identically on
    // every attempt, so it surfaces immediately rather than burning the budget.
    return error.status === 429 || error.status >= 500;
  }
  // Network errors, aborts and timeouts have no status and are worth retrying.
  return true;
}

async function postExtraction(
  systemPrompt: string,
  input: string,
  apiKey: string,
  options: ExtractOptions,
): Promise<ExtractionResult> {
  const model = options.model ?? DEFAULT_MODEL;

  const response = await fetch(`${GROQ_BASE_URL}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: input },
      ],
      // Extraction wants the same answer every time for the same document, so
      // temperature is 0 rather than the 0.1 it used to be. There is no upside to
      // sampling variation when the task is "read this number off the page".
      temperature: 0,
      max_tokens: options.maxTokens ?? 1024,
      response_format: { type: "json_object" },
    }),
    // The caller's signal is combined with the per-request timeout, so either one
    // cancels the request. Without it a job timeout left this call running, and
    // billed, after the worker had already given up on it.
    signal: options.signal
      ? AbortSignal.any([options.signal, AbortSignal.timeout(REQUEST_TIMEOUT_MS)])
      : AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!response.ok) {
    // The status is the actionable part. The body is read only to length-bound it
    // into the message; the previous version interpolated the whole upstream
    // response, which ends up in a job's `error_msg` and then in an API response.
    const detail = await response.text().catch(() => "");
    throw new GroqApiError(
      response.status,
      response.status === 404
        ? `Groq rejected model '${model}' (404 model_not_found). The model has probably been ` +
            `retired; check GET /openai/v1/models and set GROQ_MODEL.`
        : `Groq API error ${response.status}: ${detail.slice(0, 300)}`,
      parseRetryAfter(response.headers.get("retry-after")),
    );
  }

  const payload = (await response.json()) as ChatCompletionResponse;
  const content = payload.choices?.[0]?.message?.content;
  if (typeof content !== "string" || content.trim().length === 0) {
    throw new GroqApiError(502, "Groq returned a response with no message content");
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(content);
  } catch {
    // `response_format: json_object` makes this unlikely rather than impossible,
    // and an unguarded parse turns a provider hiccup into an unhandled SyntaxError
    // with the model's prose in the stack trace.
    throw new GroqApiError(
      502,
      `Groq returned content that is not valid JSON despite response_format=json_object: ` +
        `${content.slice(0, 200)}`,
    );
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new GroqApiError(502, "Groq returned JSON that is not an object");
  }

  return {
    data: parsed as Record<string, unknown>,
    tokensIn: payload.usage?.prompt_tokens ?? 0,
    tokensOut: payload.usage?.completion_tokens ?? 0,
    model: payload.model ?? model,
  };
}

/**
 * The extraction call, injected into the pipelines so they can be tested without
 * a network. Named rather than inlined so a test double has a type to satisfy.
 */
export type ExtractFn = (
  systemPrompt: string,
  input: string,
  options?: ExtractOptions,
) => Promise<ExtractionResult>;

/** Structured extraction with retries and circuit breaking. */
export function createExtractor(apiKey: string): ExtractFn {
  return (systemPrompt, input, options = {}) => {
    // Rejected, not thrown. The signature promises a Promise, and a synchronous
    // throw from a function declared to return one bypasses every `.catch` and
    // `try`/`await` the caller wrote — it surfaces as an uncaught exception in the
    // worker loop instead of a failed job.
    if (!apiKey) {
      return Promise.reject(new GroqApiError(401, "GROQ_API_KEY is not configured"));
    }

    return circuitBreaker(CIRCUIT_NAME, () =>
      withRetry(() => postExtraction(systemPrompt, input, apiKey, options), {
        label: "groq-extraction",
        // An aborted job is not retried here: the worker has already given up on it.
        shouldRetry: (error) => !options.signal?.aborted && isRetryable(error),
        ...(options.maxAttempts === undefined ? {} : { maxAttempts: options.maxAttempts }),
        ...(options.baseDelayMs === undefined ? {} : { baseDelayMs: options.baseDelayMs }),
      }),
    );
  };
}

export { CIRCUIT_NAME as EXTRACTION_CIRCUIT };
