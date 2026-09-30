import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createExtractor, DEFAULT_MODEL, EXTRACTION_CIRCUIT, GroqApiError } from "./groq.js";
import { circuitState, CircuitOpenError, resetCircuit } from "../../shared/llmops.js";

/**
 * The failure taxonomy — what is retried, what is not, and when the breaker opens.
 * None of this existed: the previous client was a single bare `fetch` with no
 * timeout, no retry and no breaker, and it was pointed at a model Groq had retired,
 * so every extraction failed with a 404 and was then silently replaced by a regex
 * guess. The 404 case is asserted explicitly for that reason.
 */

const originalFetch = globalThis.fetch;
const fast = { baseDelayMs: 1 };

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const completion = {
  choices: [{ message: { content: '{"vendor":"Acme","amount":100}' } }],
  usage: { prompt_tokens: 120, completion_tokens: 30 },
  model: "openai/gpt-oss-120b",
};

function stubFetch(next: () => Response): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn().mockImplementation(() => Promise.resolve(next()));
  globalThis.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

const extract = createExtractor("gsk_test");

beforeEach(() => resetCircuit());
afterEach(() => {
  globalThis.fetch = originalFetch;
  resetCircuit();
});

describe("extraction client", () => {
  it("returns parsed JSON with usage and the model that answered", async () => {
    const fetchMock = stubFetch(() => jsonResponse(completion));

    const result = await extract("system", "invoice text", fast);

    expect(result.data).toEqual({ vendor: "Acme", amount: 100 });
    expect(result.tokensIn).toBe(120);
    expect(result.tokensOut).toBe(30);
    expect(result.model).toBe("openai/gpt-oss-120b");

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;
    expect(body.model).toBe(DEFAULT_MODEL);
    // Extraction wants the same answer for the same document every time. The
    // previous client sampled at 0.1 for no reason.
    expect(body.temperature).toBe(0);
    expect(body.response_format).toEqual({ type: "json_object" });
  });

  it("refuses to call the API without a key", async () => {
    const fetchMock = stubFetch(() => jsonResponse(completion));
    const keyless = createExtractor("");

    await expect(keyless("s", "u", fast)).rejects.toThrow(GroqApiError);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("does not retry a retired model, and says what to do about it", async () => {
    // This is the exact state the service shipped in: pinned to
    // llama-3.3-70b-versatile, which now 404s. Retrying it three times delays the
    // only useful signal — that an operator has to change a model name.
    const fetchMock = stubFetch(() => jsonResponse({ error: "model_not_found" }, 404));

    const rejection = (await extract("s", "u", fast).then(
      () => null,
      (error: unknown) => error,
    )) as GroqApiError;

    expect(rejection.status).toBe(404);
    expect(rejection.message).toMatch(/retired/i);
    expect(rejection.message).toMatch(/GROQ_MODEL/);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does not retry a rejected credential", async () => {
    const fetchMock = stubFetch(() => jsonResponse({ error: "invalid api key" }, 401));

    await expect(extract("s", "u", fast)).rejects.toMatchObject({ status: 401 });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("retries a rate limit and succeeds on a later attempt", async () => {
    let call = 0;
    const fetchMock = stubFetch(() =>
      ++call === 1 ? jsonResponse({ error: "slow down" }, 429) : jsonResponse(completion),
    );

    const result = await extract("s", "u", fast);

    expect(result.data).toEqual({ vendor: "Acme", amount: 100 });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("retries a transport failure, which carries no status at all", async () => {
    // DNS failures and resets reject `fetch` rather than returning a response, so
    // they never reach the status check. Treating a statusless error as permanent
    // would make every transient blip destroy a job.
    let call = 0;
    const fetchMock = vi.fn().mockImplementation(() => {
      if (++call === 1) return Promise.reject(new TypeError("fetch failed"));
      return Promise.resolve(jsonResponse(completion));
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(extract("s", "u", fast)).resolves.toMatchObject({ tokensIn: 120 });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("treats a response with no message content as an upstream fault", async () => {
    stubFetch(() => jsonResponse({ choices: [] }));
    // The previous client did `data.choices[0].message.content` unguarded, which
    // is a TypeError rather than a diagnosable error.
    await expect(extract("s", "u", fast)).rejects.toMatchObject({ status: 502 });
  });

  it("reports non-JSON content instead of throwing a bare SyntaxError", async () => {
    stubFetch(() =>
      jsonResponse({ choices: [{ message: { content: "Sure! Here is the invoice:" } }] }),
    );

    const rejection = (await extract("s", "u", { ...fast, maxAttempts: 1 }).then(
      () => null,
      (error: unknown) => error,
    )) as GroqApiError;
    expect(rejection.status).toBe(502);
    expect(rejection.message).toMatch(/not valid JSON/);
  });

  it("rejects JSON that is not an object", async () => {
    stubFetch(() => jsonResponse({ choices: [{ message: { content: "[1,2,3]" } }] }));
    await expect(extract("s", "u", { ...fast, maxAttempts: 1 })).rejects.toMatchObject({
      status: 502,
    });
  });

  it("still reports the status when the error body cannot be read", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      status: 500,
      text: () => Promise.reject(new Error("terminated")),
      json: () => Promise.reject(new Error("terminated")),
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(extract("s", "u", { ...fast, maxAttempts: 1 })).rejects.toMatchObject({
      status: 500,
    });
  });

  it("opens the circuit after repeated failures and then fails fast", async () => {
    const fetchMock = stubFetch(() => jsonResponse({ error: "down" }, 500));
    const single = { ...fast, maxAttempts: 1 };

    for (let attempt = 0; attempt < 5; attempt++) {
      await expect(extract("s", "u", single)).rejects.toBeInstanceOf(GroqApiError);
    }
    expect(circuitState(EXTRACTION_CIRCUIT)).toBe("open");

    const callsBeforeOpen = fetchMock.mock.calls.length;
    const rejection = await extract("s", "u", single).catch((error: unknown) => error);

    expect(rejection).toBeInstanceOf(CircuitOpenError);
    // The point of the breaker: no further traffic reaches the failing upstream,
    // and queued jobs fail fast instead of each waiting out a timeout.
    expect(fetchMock.mock.calls.length).toBe(callsBeforeOpen);
  });

  it("does not count a bad credential toward opening the breaker", async () => {
    stubFetch(() => jsonResponse({ error: "invalid api key" }, 401));
    await expect(extract("s", "u", fast)).rejects.toMatchObject({ status: 401 });
    expect(circuitState(EXTRACTION_CIRCUIT)).toBe("closed");
  });
});
