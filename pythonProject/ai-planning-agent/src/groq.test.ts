import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEFAULT_MODEL, GroqApiError, groqChatWithUsage, type ChatOptions } from "./groq.js";
import { circuitState, CircuitOpenError, resetCircuit } from "../../shared/llmops.js";

/**
 * Exercised against a stubbed `fetch`. These tests are about the failure
 * taxonomy — what is retried, what is not, and when the breaker opens — which is
 * the part a successful call cannot demonstrate and exactly the part that
 * decides how the service behaves during a provider outage.
 */

const originalFetch = globalThis.fetch;

/** Keeps the backoff out of the test runtime; the delay itself is not under test. */
const fast: ChatOptions = { baseDelayMs: 1 };

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function stubFetch(next: () => Response): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(next()));
  globalThis.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

const completion = {
  choices: [{ message: { content: '  {"steps":[]}  ' } }],
  usage: { prompt_tokens: 88, completion_tokens: 14 },
  model: "openai/gpt-oss-120b",
};

beforeEach(() => {
  resetCircuit();
});

afterEach(() => {
  globalThis.fetch = originalFetch;
  resetCircuit();
});

describe("groqChatWithUsage", () => {
  it("returns trimmed content, usage and the model that answered", async () => {
    stubFetch(() => jsonResponse(completion));

    const result = await groqChatWithUsage("system", "user", "key", fast);

    expect(result).toEqual({
      content: '{"steps":[]}',
      tokensIn: 88,
      tokensOut: 14,
      model: "openai/gpt-oss-120b",
    });
  });

  it("asks for the priced default model and both messages", async () => {
    const fetchMock = stubFetch(() => jsonResponse(completion));
    await groqChatWithUsage("system", "user", "key", fast);

    const body = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body)) as {
      model: string;
      messages: unknown[];
      response_format?: unknown;
    };
    expect(body.model).toBe(DEFAULT_MODEL);
    expect(body.messages).toEqual([
      { role: "system", content: "system" },
      { role: "user", content: "user" },
    ]);
    // Not requested unless asked for.
    expect(body.response_format).toBeUndefined();
  });

  it("requests a JSON response format when asked", async () => {
    // This is what replaced the planner's regex cascade for recovering an object
    // out of prose.
    const fetchMock = stubFetch(() => jsonResponse(completion));
    await groqChatWithUsage("system", "user", "key", { ...fast, json: true });

    const body = JSON.parse(String((fetchMock.mock.calls[0][1] as RequestInit).body)) as {
      response_format: { type: string };
    };
    expect(body.response_format).toEqual({ type: "json_object" });
  });

  it("refuses to call the API without a key", async () => {
    const fetchMock = stubFetch(() => jsonResponse(completion));

    await expect(groqChatWithUsage("s", "u", "", fast)).rejects.toThrow(GroqApiError);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("does not retry a rejected credential", async () => {
    // Retrying a 401 spends the budget three times over and cannot succeed.
    const fetchMock = stubFetch(() => jsonResponse({ error: "bad key" }, 401));

    await expect(groqChatWithUsage("s", "u", "key", fast)).rejects.toMatchObject({ status: 401 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not retry a retired model", async () => {
    // A 404 model_not_found is exactly what this service used to return on every
    // request, because it defaulted to a decommissioned model. Retrying it three
    // times only makes the outage slower to diagnose.
    const fetchMock = stubFetch(() => jsonResponse({ error: "model_not_found" }, 404));

    await expect(groqChatWithUsage("s", "u", "key", fast)).rejects.toMatchObject({ status: 404 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("retries a rate limit and succeeds on a later attempt", async () => {
    let call = 0;
    const fetchMock = stubFetch(() =>
      ++call === 1 ? jsonResponse({ error: "slow down" }, 429) : jsonResponse(completion),
    );

    expect((await groqChatWithUsage("s", "u", "key", fast)).tokensIn).toBe(88);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("retries a server error up to the configured limit, then gives up", async () => {
    const fetchMock = stubFetch(() => jsonResponse({ error: "boom" }, 503));

    await expect(
      groqChatWithUsage("s", "u", "key", { ...fast, maxAttempts: 4 }),
    ).rejects.toMatchObject({ status: 503 });
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it("treats a 200 with no content as an upstream fault", async () => {
    stubFetch(() => jsonResponse({ choices: [] }));
    await expect(groqChatWithUsage("s", "u", "key", fast)).rejects.toMatchObject({ status: 502 });

    stubFetch(() => jsonResponse({ choices: [{ message: { content: "   " } }] }));
    await expect(groqChatWithUsage("s", "u", "key", fast)).rejects.toMatchObject({ status: 502 });
  });

  it("defaults absent usage to zero rather than NaN", async () => {
    // NaN in the usage fields poisons the cost column downstream.
    stubFetch(() => jsonResponse({ choices: [{ message: { content: "{}" } }] }));

    const result = await groqChatWithUsage("s", "u", "key", fast);
    expect(result.tokensIn).toBe(0);
    expect(result.tokensOut).toBe(0);
    expect(result.model).toBe(DEFAULT_MODEL);
  });

  it("opens the circuit after repeated failures and then fails fast", async () => {
    const fetchMock = stubFetch(() => jsonResponse({ error: "down" }, 500));
    const single: ChatOptions = { ...fast, maxAttempts: 1 };

    for (let attempt = 0; attempt < 5; attempt++) {
      await expect(groqChatWithUsage("s", "u", "key", single)).rejects.toBeInstanceOf(GroqApiError);
    }
    expect(circuitState("groq-planner")).toBe("open");

    const callsBeforeOpen = fetchMock.mock.calls.length;
    const rejection = await groqChatWithUsage("s", "u", "key", single).catch(
      (error: unknown) => error,
    );

    expect(rejection).toBeInstanceOf(CircuitOpenError);
    // No further traffic reaches the failing upstream.
    expect(fetchMock.mock.calls.length).toBe(callsBeforeOpen);
  });

  it("leaves the circuit closed while calls succeed", async () => {
    stubFetch(() => jsonResponse(completion));
    for (let attempt = 0; attempt < 6; attempt++) {
      await groqChatWithUsage("s", "u", "key", fast);
    }
    expect(circuitState("groq-planner")).toBe("closed");
  });

  it("does not count a bad credential towards opening the circuit", async () => {
    // One wrong key is an operator problem, not an upstream outage.
    stubFetch(() => jsonResponse({ error: "bad key" }, 401));
    await expect(groqChatWithUsage("s", "u", "key", fast)).rejects.toMatchObject({ status: 401 });
    expect(circuitState("groq-planner")).toBe("closed");
  });
});

describe("transport-level failures", () => {
  it("retries a fault that carries no status at all", async () => {
    // DNS failures, connection resets and aborts reject `fetch` rather than
    // returning a response, so they never reach the status check. Treating a
    // statusless error as permanent would make every transient blip fatal.
    let call = 0;
    const fetchMock = vi.fn().mockImplementation(() => {
      if (++call === 1) return Promise.reject(new TypeError("fetch failed"));
      return Promise.resolve(jsonResponse(completion));
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = await groqChatWithUsage("s", "u", "key", fast);

    expect(result.content).toBe('{"steps":[]}');
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("surfaces a persistent transport failure after exhausting the budget", async () => {
    const fetchMock = vi
      .fn()
      .mockRejectedValue(new DOMException("The operation was aborted", "TimeoutError"));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(groqChatWithUsage("s", "u", "key", { ...fast, maxAttempts: 2 })).rejects.toThrow(
      /aborted/i,
    );
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("still reports the status when the error body cannot be read", async () => {
    // A connection dropping mid-body makes `response.text()` reject. Letting that
    // propagate would replace a clear "Groq returned 500" with an unrelated
    // stream error and lose the status the retry decision depends on.
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 500,
      text: () => Promise.reject(new Error("terminated")),
      json: () => Promise.reject(new Error("terminated")),
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(
      groqChatWithUsage("s", "u", "key", { ...fast, maxAttempts: 1 }),
    ).rejects.toMatchObject({ status: 500 });
  });

  it("applies the default retry budget when the caller supplies none", async () => {
    // The defaults are the deployed behaviour; every other test overrides them to
    // keep the backoff out of the runtime, so nothing else covers this path.
    const fetchMock = stubFetch(() => jsonResponse(completion));

    const result = await groqChatWithUsage("s", "u", "key");

    expect(result.content).toBe('{"steps":[]}');
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});
