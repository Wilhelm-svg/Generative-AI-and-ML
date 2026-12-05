import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_MAX_TOKENS,
  DEFAULT_MODEL,
  GroqApiError,
  groqChat,
  toLlmHttpError,
  type ChatOptions,
} from "./groq.js";
import { circuitState, CircuitOpenError, resetCircuit } from "../../shared/llmops.js";
import { HttpError } from "./errors.js";

/**
 * The client is exercised against a stubbed `fetch`. These tests are about the
 * failure taxonomy — what is retried, what is not, and when the breaker opens —
 * which is the part that cannot be observed from a successful call and is
 * exactly the part that matters during an outage.
 */

const originalFetch = globalThis.fetch;

/** Keep the backoff out of the test runtime; the delay itself is not under test. */
const fast: ChatOptions = { baseDelayMs: 1 };

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function stubFetch(response: () => Response): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(response()));
  globalThis.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

const completion = {
  choices: [{ message: { content: "  an answer  " } }],
  usage: { prompt_tokens: 42, completion_tokens: 7 },
  model: "openai/gpt-oss-120b",
};

beforeEach(() => {
  resetCircuit();
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  resetCircuit();
});

describe("groqChat", () => {
  it("returns trimmed content with token usage and the model that answered", async () => {
    const fetchMock = stubFetch(() => jsonResponse(completion));

    const result = await groqChat("system", "user", "key", fast);

    expect(result).toEqual({
      content: "an answer",
      tokensIn: 42,
      tokensOut: 7,
      model: "openai/gpt-oss-120b",
    });

    // Usage drives cost attribution, so the request must ask for the priced model.
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const body = JSON.parse(String(init.body)) as { model: string; messages: unknown[] };
    expect(body.model).toBe(DEFAULT_MODEL);
    expect(body.messages).toEqual([
      { role: "system", content: "system" },
      { role: "user", content: "user" },
    ]);
  });

  it("refuses to call the API without a key", async () => {
    const fetchMock = stubFetch(() => jsonResponse(completion));

    await expect(groqChat("s", "u", "", fast)).rejects.toThrow(GroqApiError);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("does not retry a rejected credential", async () => {
    // Retrying a 401 spends the budget three times over and cannot succeed.
    const fetchMock = stubFetch(() => jsonResponse({ error: "bad key" }, 401));

    await expect(groqChat("s", "u", "key", fast)).rejects.toMatchObject({ status: 401 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("retries a rate limit and succeeds on a later attempt", async () => {
    let call = 0;
    const fetchMock = stubFetch(() =>
      ++call === 1 ? jsonResponse({ error: "slow down" }, 429) : jsonResponse(completion),
    );

    const result = await groqChat("s", "u", "key", fast);

    expect(result.content).toBe("an answer");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("retries a server error up to the configured attempt limit, then gives up", async () => {
    const fetchMock = stubFetch(() => jsonResponse({ error: "boom" }, 503));

    await expect(groqChat("s", "u", "key", { ...fast, maxAttempts: 4 })).rejects.toMatchObject({
      status: 503,
    });
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("treats a response with no message content as an upstream fault", async () => {
    stubFetch(() => jsonResponse({ choices: [] }));

    await expect(groqChat("s", "u", "key", fast)).rejects.toMatchObject({ status: 502 });
  });

  it("defaults usage to zero when the provider omits it", async () => {
    // Absent usage must not become NaN, which would poison the cost column.
    stubFetch(() => jsonResponse({ choices: [{ message: { content: "hi" } }] }));

    const result = await groqChat("s", "u", "key", fast);
    expect(result.tokensIn).toBe(0);
    expect(result.tokensOut).toBe(0);
    expect(result.model).toBe(DEFAULT_MODEL);
  });

  it("opens the circuit after repeated failures and then fails fast", async () => {
    const fetchMock = stubFetch(() => jsonResponse({ error: "down" }, 500));
    const single: ChatOptions = { ...fast, maxAttempts: 1 };

    // Each exhausted call counts as one circuit failure; the breaker opens on the fifth.
    for (let attempt = 0; attempt < 5; attempt++) {
      await expect(groqChat("s", "u", "key", single)).rejects.toBeInstanceOf(GroqApiError);
    }
    expect(circuitState("groq-chat")).toBe("open");

    const callsBeforeOpen = fetchMock.mock.calls.length;
    const rejection = await groqChat("s", "u", "key", single).catch((error: unknown) => error);

    expect(rejection).toBeInstanceOf(CircuitOpenError);
    expect((rejection as CircuitOpenError).retryInSeconds).toBeGreaterThan(0);
    // The point of the breaker: no further traffic reaches the failing upstream.
    expect(fetchMock.mock.calls.length).toBe(callsBeforeOpen);
  });

  it("leaves the circuit closed while calls keep succeeding", async () => {
    stubFetch(() => jsonResponse(completion));

    for (let attempt = 0; attempt < 6; attempt++) {
      await groqChat("s", "u", "key", fast);
    }
    expect(circuitState("groq-chat")).toBe("closed");
  });

  it("does not count a non-retryable failure as enough to open the circuit", async () => {
    // A single bad credential is an operator problem, not an upstream outage.
    stubFetch(() => jsonResponse({ error: "bad key" }, 401));

    await expect(groqChat("s", "u", "key", fast)).rejects.toMatchObject({ status: 401 });
    expect(circuitState("groq-chat")).toBe("closed");
  });

  it("retries a transport failure, which carries no status at all", async () => {
    // DNS failures, resets and aborts reject `fetch` rather than returning a
    // response, so they never reach the status check. Treating a statusless
    // error as permanent would make every transient blip a hard failure.
    let call = 0;
    const fetchMock = vi.fn().mockImplementation(() => {
      if (++call === 1) return Promise.reject(new TypeError("fetch failed"));
      return Promise.resolve(jsonResponse(completion));
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = await groqChat("s", "u", "key", fast);

    expect(result.content).toBe("an answer");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("surfaces a persistent transport failure after exhausting the budget", async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValue(new DOMException("The operation was aborted", "TimeoutError"));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(groqChat("s", "u", "key", { ...fast, maxAttempts: 2 })).rejects.toThrow(
      /aborted/i,
    );
    expect(fetchMock).toHaveBeenCalledTimes(2);
    // A transport failure is an upstream fault, so it does count toward the breaker.
    expect(circuitState("groq-chat")).toBe("closed");
  });

  it("still reports the status when the error body cannot be read", async () => {
    // A connection that drops mid-body makes `response.text()` reject. Letting
    // that propagate would replace a clear "Groq returned 500" with an unrelated
    // stream error and lose the status the retry decision depends on.
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 500,
      text: () => Promise.reject(new Error("terminated")),
      json: () => Promise.reject(new Error("terminated")),
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(groqChat("s", "u", "key", { ...fast, maxAttempts: 1 })).rejects.toMatchObject({
      status: 500,
    });
  });

  it("treats finish_reason 'length' as a failure instead of returning half an answer", async () => {
    // https://github.com/groq/groq-python/blob/main/src/groq/types/chat/chat_completion.py:
    // `length` means the max_tokens in the request was reached. With a reasoning
    // model the visible text can stop mid-sentence, with no sign it is incomplete.
    const fetchMock = stubFetch(() =>
      jsonResponse({
        choices: [
          { message: { content: "The deadline is the 5th, unless" }, finish_reason: "length" },
        ],
      }),
    );

    await expect(groqChat("s", "u", "key", fast)).rejects.toMatchObject({
      status: 502,
      code: "llm_truncated",
    });
    // The same prompt and budget would be cut off at the same point again.
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not open the circuit on a run of truncated answers", async () => {
    // Groq is up and answering; the prompt outgrew the budget. That is not an outage.
    stubFetch(() =>
      jsonResponse({ choices: [{ message: { content: "cut" }, finish_reason: "length" }] }),
    );

    for (let attempt = 0; attempt < 6; attempt++) {
      await expect(groqChat("s", "u", "key", fast)).rejects.toMatchObject({
        code: "llm_truncated",
      });
    }
    expect(circuitState("groq-chat")).toBe("closed");
  });

  it("accepts finish_reason 'stop'", async () => {
    stubFetch(() =>
      jsonResponse({ choices: [{ message: { content: "done" }, finish_reason: "stop" }] }),
    );

    expect((await groqChat("s", "u", "key", fast)).content).toBe("done");
  });

  it("treats empty content as an upstream failure", async () => {
    // A reasoning model that spends its whole budget thinking returns "". Showing
    // the user a blank answer, or citing nothing from it, is worse than an error.
    const fetchMock = stubFetch(() =>
      jsonResponse({ choices: [{ message: { content: "  \n" }, finish_reason: "stop" }] }),
    );

    await expect(groqChat("s", "u", "key", { ...fast, maxAttempts: 2 })).rejects.toMatchObject({
      status: 502,
      code: "llm_empty_response",
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("gives a reasoning model room to think and answer by default", async () => {
    // Groq counts reasoning tokens as output (console.groq.com/docs/reasoning), and
    // its documented default of 1024 "may be too low". gpt-oss allows 65,536.
    const fetchMock = stubFetch(() => jsonResponse(completion));

    await groqChat("s", "u", "key", fast);
    await groqChat("s", "u", "key", { ...fast, maxTokens: 200 });

    const bodies = fetchMock.mock.calls.map(
      (entry) =>
        JSON.parse(String((entry as [string, RequestInit])[1].body)) as Record<string, unknown>,
    );
    // max_tokens is deprecated in favour of max_completion_tokens
    // (https://console.groq.com/docs/api-reference#chat-create).
    expect(bodies[0]).not.toHaveProperty("max_tokens");
    const budgets = bodies.map((body) => body.max_completion_tokens);
    expect(budgets[0]).toBe(DEFAULT_MAX_TOKENS);
    expect(DEFAULT_MAX_TOKENS).toBeGreaterThan(1024);
    expect(DEFAULT_MAX_TOKENS).toBeLessThanOrEqual(65_536);
    // An explicit budget still wins.
    expect(budgets[1]).toBe(200);
  });

  it("applies the default retry budget when the caller supplies none", async () => {
    // The defaults are the deployed behaviour; every other test overrides them to
    // keep the backoff out of the runtime, so nothing else exercises this path.
    const fetchMock = stubFetch(() => jsonResponse(completion));

    const result = await groqChat("s", "u", "key");

    expect(result.content).toBe("an answer");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("toLlmHttpError", () => {
  const upstream = new GroqApiError(
    500,
    'Groq API error 500: {"error":{"message":"org_acme exceeded quota on gpt-oss-120b"}}',
  );

  it("returns a fixed message and logs the upstream detail under the request id", () => {
    // The upstream message includes Groq's response body, which names the
    // organisation, the model and the account state. None of it is the client's.
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      const mapped = toLlmHttpError(upstream, "req-77") as HttpError;

      expect(mapped).toBeInstanceOf(HttpError);
      expect(mapped).toMatchObject({ status: 503, code: "llm_unavailable" });
      expect(mapped.message).not.toMatch(/org_acme|quota|gpt-oss|Groq API error/);

      const logged = consoleError.mock.calls.map((entry) => String(entry[0])).join("\n");
      expect(logged).toContain("req-77");
      expect(logged).toContain("org_acme exceeded quota");
    } finally {
      consoleError.mockRestore();
    }
  });

  it("maps a truncated generation to 502 llm_truncated", () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      const mapped = toLlmHttpError(
        new GroqApiError(502, "cut off at max_tokens (4096)", "llm_truncated"),
        "req-1",
      );
      expect(mapped).toMatchObject({ status: 502, code: "llm_truncated" });
      expect((mapped as Error).message).not.toMatch(/4096|max_tokens/);
    } finally {
      consoleError.mockRestore();
    }
  });

  it("maps an empty generation to 502 llm_empty_response", () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      expect(
        toLlmHttpError(new GroqApiError(502, "empty", "llm_empty_response"), "req-2"),
      ).toMatchObject({ status: 502, code: "llm_empty_response" });
    } finally {
      consoleError.mockRestore();
    }
  });

  it("maps credentials, rate limits and an open breaker to their own codes", () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      for (const status of [401, 403]) {
        expect(
          toLlmHttpError(new GroqApiError(status, "bad key sk-secret-123"), "r"),
        ).toMatchObject({ status: 500, code: "llm_misconfigured" });
      }
      expect(toLlmHttpError(new GroqApiError(429, "slow"), "r")).toMatchObject({
        status: 429,
        code: "llm_rate_limited",
      });
      expect(toLlmHttpError(new CircuitOpenError("groq-chat", 12), "r")).toMatchObject({
        status: 503,
        code: "llm_circuit_open",
      });
      // A key echoed in an upstream body must not reach the client either.
      const mapped = toLlmHttpError(new GroqApiError(401, "bad key sk-secret-123"), "r");
      expect((mapped as Error).message).not.toMatch(/sk-secret/);
    } finally {
      consoleError.mockRestore();
    }
  });

  it("passes an unrecognised error through for the server's own 500 handling", () => {
    const bug = new TypeError("cannot read properties of undefined");
    expect(toLlmHttpError(bug, "r")).toBe(bug);
  });

  it("logs a placeholder when no request id is known", () => {
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      toLlmHttpError(upstream);
      expect(String(consoleError.mock.calls[0][0])).toContain("[groq] - upstream failure");
    } finally {
      consoleError.mockRestore();
    }
  });
});
