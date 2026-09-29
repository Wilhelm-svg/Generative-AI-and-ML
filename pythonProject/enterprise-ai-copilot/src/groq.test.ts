import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_MODEL, GroqApiError, groqChat, type ChatOptions } from "./groq.js";
import { circuitState, CircuitOpenError, resetCircuit } from "../../shared/llmops.js";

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

  it("applies the default retry budget when the caller supplies none", async () => {
    // The defaults are the deployed behaviour; every other test overrides them to
    // keep the backoff out of the runtime, so nothing else exercises this path.
    const fetchMock = stubFetch(() => jsonResponse(completion));

    const result = await groqChat("s", "u", "key");

    expect(result.content).toBe("an answer");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
