/**
 * Groq chat-completions client.
 *
 * Every call is wrapped in the shared retry and circuit-breaker helpers:
 * transient failures (429 / 5xx / network) are retried with exponential
 * backoff and jitter, and five consecutive failures open the breaker so that a
 * Groq outage fails fast instead of queueing doomed requests behind timeouts.
 * Permanent failures such as 401 are surfaced immediately without retrying.
 */

import { circuitBreaker, withRetry } from "../../shared/llmops.js";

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

export class GroqApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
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
  choices?: { message?: { content?: string } }[];
  usage?: { prompt_tokens?: number; completion_tokens?: number };
  model?: string;
}

/** Retry transient upstream problems only. */
function isRetryable(error: unknown): boolean {
  if (error instanceof GroqApiError) {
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
      max_tokens: options.maxTokens ?? 1024,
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
  const content = payload.choices?.[0]?.message?.content;
  if (typeof content !== "string") {
    throw new GroqApiError(502, "Groq API returned a response with no message content");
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

  return circuitBreaker(CIRCUIT_NAME, () =>
    withRetry(() => postChatCompletion(systemPrompt, userMessage, apiKey, options), {
      label: "groq-chat",
      shouldRetry: isRetryable,
      ...(options.maxAttempts === undefined ? {} : { maxAttempts: options.maxAttempts }),
      ...(options.baseDelayMs === undefined ? {} : { baseDelayMs: options.baseDelayMs }),
    }),
  );
}
