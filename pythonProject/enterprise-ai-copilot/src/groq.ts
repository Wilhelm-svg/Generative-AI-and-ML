/**
 * Groq chat-completions client.
 *
 * Every call is wrapped in the shared retry and circuit-breaker helpers:
 * transient failures (429 / 5xx / network) are retried with exponential
 * backoff and jitter, and five consecutive failures open the breaker so that a
 * Groq outage fails fast instead of queueing doomed requests behind timeouts.
 * Permanent failures such as 401 are surfaced immediately without retrying.
 */

import { CircuitOpenError, circuitBreaker, withRetry } from "../../shared/llmops.js";
import { HttpError } from "./errors.js";

const GROQ_BASE_URL = process.env.GROQ_BASE_URL ?? "https://api.groq.com/openai/v1";

/**
 * Generation model, overridable with GROQ_MODEL.
 *
 * Groq retires models fairly aggressively — this project originally targeted
 * `llama-3.3-70b-versatile`, which now returns 404 `model_not_found`. Verify
 * against `GET /openai/v1/models` before changing it, and note that a retired
 * model surfaces as a 503 `llm_unavailable` rather than a crash.
 */
// `||` rather than `??`: docker compose passes through `GROQ_MODEL=` as an empty
// string for variables absent from .env, and `??` treats "" as a real value —
// which silently made the model name blank.
export const DEFAULT_MODEL = process.env.GROQ_MODEL?.trim() || "openai/gpt-oss-120b";

const REQUEST_TIMEOUT_MS = 30_000;
const CIRCUIT_NAME = "groq-chat";

/**
 * Completion budget when the caller names none.
 *
 * gpt-oss is a reasoning model and Groq counts reasoning tokens as output
 * (https://console.groq.com/docs/reasoning), so the old 1024 could be spent on
 * reasoning before the answer started. 4096 is a small fraction of the 65,536
 * the model allows (https://console.groq.com/docs/model/openai/gpt-oss-120b) and
 * only bills for what is generated. Sent as `max_completion_tokens`: `max_tokens`
 * is deprecated in its favour (https://console.groq.com/docs/api-reference#chat-create).
 */
export const DEFAULT_MAX_TOKENS = 4096;

export class GroqApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    /** Set for a response that arrived but cannot be used; absent for HTTP failures. */
    readonly code?: "llm_truncated" | "llm_empty_response",
  ) {
    super(message);
    this.name = "GroqApiError";
  }
}

export interface ChatUsage {
  tokensIn: number;
  tokensOut: number;
  model: string;
}

export interface ChatResult extends ChatUsage {
  content: string;
}

export interface ChatOptions {
  model?: string;
  temperature?: number;
  maxTokens?: number;
  /**
   * Retry budget for this call.
   *
   * Exposed because the right budget is a deployment decision, not a constant: a
   * user-facing request wants to fail quickly, while a batch job can afford to
   * wait out a rate limit. Defaults to 3 attempts with 500 ms exponential
   * backoff and full jitter.
   */
  maxAttempts?: number;
  baseDelayMs?: number;
}

interface ChatCompletionResponse {
  choices?: { message?: { content?: string }; finish_reason?: string }[];
  usage?: { prompt_tokens?: number; completion_tokens?: number };
  model?: string;
}

/** Retry transient upstream problems only. */
function isRetryable(error: unknown): boolean {
  if (error instanceof GroqApiError) {
    // A truncated generation is a property of the prompt and the budget; asking
    // again spends the same tokens to get the same cut-off.
    if (error.code === "llm_truncated") return false;
    return error.status === 429 || error.status >= 500;
  }
  // Network errors, aborts and timeouts have no status and are worth retrying.
  return true;
}

async function postChatCompletion(
  systemPrompt: string,
  userMessage: string,
  apiKey: string,
  options: ChatOptions,
): Promise<ChatResult> {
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
        { role: "user", content: userMessage },
      ],
      temperature: options.temperature ?? 0.3,
      max_completion_tokens: options.maxTokens ?? DEFAULT_MAX_TOKENS,
    }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });

  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new GroqApiError(
      response.status,
      `Groq API error ${response.status}: ${detail.slice(0, 300)}`,
    );
  }

  const payload = (await response.json()) as ChatCompletionResponse;
  const choice = payload.choices?.[0];
  const content = choice?.message?.content;
  if (typeof content !== "string") {
    throw new GroqApiError(502, "Groq API returned a response with no message content");
  }

  // `length` means the requested token limit was reached
  // (https://github.com/groq/groq-python/blob/main/src/groq/types/chat/chat_completion.py).
  // The text is a prefix of an answer: presented as complete it can drop the
  // qualification or the citation that came last.
  if (choice?.finish_reason === "length") {
    throw new GroqApiError(
      502,
      `Groq generation was cut off at max_completion_tokens (${options.maxTokens ?? DEFAULT_MAX_TOKENS})`,
      "llm_truncated",
    );
  }
  if (content.trim().length === 0) {
    throw new GroqApiError(502, "Groq API returned empty message content", "llm_empty_response");
  }

  return {
    content: content.trim(),
    tokensIn: payload.usage?.prompt_tokens ?? 0,
    tokensOut: payload.usage?.completion_tokens ?? 0,
    model: payload.model ?? model,
  };
}

/** Chat completion with token usage, retries and circuit breaking. */
export async function groqChat(
  systemPrompt: string,
  userMessage: string,
  apiKey: string,
  options: ChatOptions = {},
): Promise<ChatResult> {
  if (!apiKey) throw new GroqApiError(401, "GROQ_API_KEY is not configured");

  return circuitBreaker(
    CIRCUIT_NAME,
    () =>
      withRetry(() => postChatCompletion(systemPrompt, userMessage, apiKey, options), {
        label: "groq-chat",
        shouldRetry: isRetryable,
        ...(options.maxAttempts === undefined ? {} : { maxAttempts: options.maxAttempts }),
        ...(options.baseDelayMs === undefined ? {} : { baseDelayMs: options.baseDelayMs }),
      }),
    {
      // Groq answered, and answered consistently: the prompt outgrew the token
      // budget. Five long prompts in a row must not take the whole service offline
      // for 30 seconds as though Groq were down.
      isFailure: (error) => !(error instanceof GroqApiError && error.code === "llm_truncated"),
    },
  );
}

/**
 * Translate a model-provider failure into an honest HTTP status with a fixed
 * message.
 *
 * A generic 500 hides whether the caller should retry, back off, or whether an
 * operator needs to fix a credential, so each case gets its own status and code.
 * The upstream message is never returned: for an HTTP failure it carries the
 * provider's response body, which is not the client's to read. It goes to the log
 * with the request id instead, so the two can be joined.
 *
 * Anything unrecognised is returned unchanged for the server's own 500 handler.
 */
export function toLlmHttpError(error: unknown, requestId?: string): unknown {
  if (error instanceof CircuitOpenError) {
    return new HttpError(
      503,
      "llm_circuit_open",
      `Language model temporarily unavailable; retry in ~${error.retryInSeconds}s`,
    );
  }
  if (!(error instanceof GroqApiError)) return error;

  console.error(`[groq] ${requestId ?? "-"} upstream failure (${error.status}): ${error.message}`);

  if (error.code === "llm_truncated") {
    return new HttpError(
      502,
      "llm_truncated",
      "The language model's answer was cut off before it finished, so it was not returned.",
    );
  }
  if (error.code === "llm_empty_response") {
    return new HttpError(502, "llm_empty_response", "The language model returned no answer.");
  }
  if (error.status === 401 || error.status === 403) {
    // A rejected key is an operator problem, not a client one.
    return new HttpError(500, "llm_misconfigured", "Language model credentials are not valid");
  }
  if (error.status === 429) {
    return new HttpError(
      429,
      "llm_rate_limited",
      "Language model rate limit reached; retry shortly",
    );
  }
  return new HttpError(503, "llm_unavailable", "The language model request failed.");
}
