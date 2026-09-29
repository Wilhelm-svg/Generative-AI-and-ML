import { afterEach, describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";
import { calculatorTool } from "./tools/calculator.js";
import { assertUrlIsFetchable, httpApiTool, isBlockedAddress } from "./tools/httpApi.js";
import { searchTool } from "./tools/search.js";
import { InMemoryLogger } from "./logger.js";
import { InMemoryToolRegistry } from "./toolRegistry.js";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
  delete process.env.TAVILY_API_KEY;
  delete process.env.HTTP_TOOL_ALLOWED_HOSTS;
});

const calc = (expression: unknown): Promise<{ expression: string; result: number }> =>
  calculatorTool.invoke({ expression }) as Promise<{ expression: string; result: number }>;

describe("calculator", () => {
  it("evaluates arithmetic, including ^ as exponentiation", async () => {
    expect((await calc("2+2")).result).toBe(4);
    expect((await calc("15/100*2500")).result).toBe(375);
    expect((await calc("(5 + 3) * 2")).result).toBe(16);
    expect((await calc("10 % 3")).result).toBe(1);
    // `^` is XOR in JavaScript; a planner writing it means exponentiation.
    expect((await calc("2 ^ 3")).result).toBe(8);
  });

  it("rejects a missing or non-string expression", async () => {
    for (const value of [undefined, null, "", "   ", 42, {}]) {
      await expect(calc(value)).rejects.toThrow(/Missing expression/);
    }
  });

  it("rejects anything containing a letter, so no identifier is reachable", async () => {
    // The guard is an allowlist of characters rather than a blocklist of names:
    // `require`, `process`, `globalThis` and everything else are excluded by
    // construction, not by enumeration.
    for (const expression of [
      "require('fs')",
      "process.exit()",
      "globalThis",
      "__dirname",
      "eval('1')",
      "1e3",
      "0x10",
      "this",
      "(()=>1)()",
    ]) {
      await expect(calc(expression)).rejects.toThrow(/Unsafe expression/);
    }
  });

  it("caps chained exponentiation, which would otherwise block the event loop", async () => {
    // `9^9^9^9` is eleven characters and occupies the CPU indefinitely, stalling
    // every other request in the process.
    await expect(calc("9^9^9^9")).rejects.toThrow(/exponent operators/);
    await expect(calc("2^2^2")).resolves.toMatchObject({ result: 16 });
  });

  it("caps expression length", async () => {
    await expect(calc(`1${"+1".repeat(200)}`)).rejects.toThrow(/exceeds 200 characters/);
  });

  it("rejects a syntactically invalid expression", async () => {
    for (const expression of ["1+", "()", "*", "((1)"]) {
      await expect(calc(expression)).rejects.toThrow(/Failed to evaluate/);
    }
  });

  it("refuses a non-finite result instead of returning it", async () => {
    // Returning Infinity lets a later step treat "1/0" as a successful
    // calculation and build on a meaningless value.
    await expect(calc("1/0")).rejects.toThrow(/not a usable result/);
    await expect(calc("0/0")).rejects.toThrow(/not a usable result/);
  });

  it("only ever resolves with a finite number", async () => {
    // Awaited: `fc.assert` over an async property returns a promise, and dropping
    // it would make every counterexample silently pass.
    await fc.assert(
      fc.asyncProperty(
        fc.array(fc.integer({ min: 0, max: 999 }), { minLength: 1, maxLength: 6 }),
        fc.array(fc.constantFrom("+", "-", "*", "%"), { minLength: 0, maxLength: 5 }),
        async (numbers, operators) => {
          const expression = numbers
            .map((value, index) =>
              index === 0 ? String(value) : `${operators[index - 1] ?? "+"}${value}`,
            )
            .join("");
          try {
            const result = await calc(expression);
            return Number.isFinite(result.result);
          } catch {
            return true; // rejecting is always acceptable
          }
        },
      ),
      { numRuns: 200 },
    );
  });
});

describe("http-api SSRF guard", () => {
  it("classifies loopback, private, link-local and reserved ranges as blocked", () => {
    for (const address of [
      "127.0.0.1",
      "127.1.2.3",
      "0.0.0.0",
      "10.0.0.5",
      "172.16.0.1",
      "172.31.255.255",
      "192.168.1.1",
      "169.254.169.254", // cloud instance metadata
      "100.64.0.1", // carrier-grade NAT
      "224.0.0.1", // multicast
      "::1",
      "fe80::1",
      "fc00::1",
      "fd12:3456::1",
      "::ffff:127.0.0.1", // IPv4-mapped loopback
    ]) {
      expect(isBlockedAddress(address), address).toBe(true);
    }
  });

  it("allows publicly routable addresses", () => {
    for (const address of ["8.8.8.8", "1.1.1.1", "172.32.0.1", "192.167.1.1", "2606:4700::1111"]) {
      expect(isBlockedAddress(address), address).toBe(false);
    }
  });

  it("refuses non-http protocols", async () => {
    for (const url of ["file:///etc/passwd", "gopher://x/", "data:text/plain,hi", "ftp://x/"]) {
      await expect(assertUrlIsFetchable(url)).rejects.toThrow(/Blocked protocol/);
    }
  });

  it("refuses a malformed url", async () => {
    await expect(assertUrlIsFetchable("not a url")).rejects.toThrow(/Invalid url/);
  });

  it("refuses a literal loopback or metadata address", async () => {
    // The task "fetch http://169.254.169.254/latest/meta-data/…" is the whole
    // reason this guard exists: it would hand cloud credentials to the caller.
    await expect(assertUrlIsFetchable("http://127.0.0.1:5432/")).rejects.toThrow(
      /private or loopback/,
    );
    await expect(assertUrlIsFetchable("http://169.254.169.254/latest/meta-data/")).rejects.toThrow(
      /private or loopback/,
    );
    await expect(assertUrlIsFetchable("http://[::1]/")).rejects.toThrow(/private or loopback/);
  });

  it("refuses a public hostname that resolves inward", async () => {
    // Resolving matters: a perfectly ordinary name can point at 127.0.0.1.
    await expect(assertUrlIsFetchable("http://localhost/")).rejects.toThrow(
      /private or loopback|Could not resolve/,
    );
  });

  it("enforces an explicit allowlist when one is configured", async () => {
    process.env.HTTP_TOOL_ALLOWED_HOSTS = "api.example.com, example.org";

    await expect(assertUrlIsFetchable("https://evil.test/")).rejects.toThrow(
      /not in HTTP_TOOL_ALLOWED_HOSTS/,
    );
  });

  it("refuses a blocked method before any network access", async () => {
    const fetchMock = vi.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await expect(
      httpApiTool.invoke({ url: "https://example.com", method: "TRACE" }),
    ).rejects.toThrow(/Blocked method/);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("refuses a missing url", async () => {
    await expect(httpApiTool.invoke({})).rejects.toThrow(/Missing url/);
  });

  it("does not follow redirects, reporting the target instead", async () => {
    // A 302 to 169.254.169.254 would bypass every check above, because the
    // redirect target is never re-validated.
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(null, { status: 302, headers: { location: "http://169.254.169.254/" } }),
      ) as unknown as typeof fetch;

    const result = (await httpApiTool.invoke({ url: "https://example.com" })) as {
      status: number;
      redirectedTo: string;
      ok: boolean;
    };

    expect(result.status).toBe(302);
    expect(result.ok).toBe(false);
    expect(result.redirectedTo).toBe("http://169.254.169.254/");
  });

  it("parses a JSON body and preserves a text body", async () => {
    globalThis.fetch = vi
      .fn()
      .mockResolvedValueOnce(new Response('{"id":1}', { status: 200 }))
      .mockResolvedValueOnce(
        new Response("plain text", { status: 200 }),
      ) as unknown as typeof fetch;

    const asJson = (await httpApiTool.invoke({ url: "https://example.com" })) as { body: unknown };
    expect(asJson.body).toEqual({ id: 1 });

    const asText = (await httpApiTool.invoke({ url: "https://example.com" })) as { body: unknown };
    expect(asText.body).toBe("plain text");
  });

  it("reports a non-2xx status without throwing", async () => {
    // A 404 is information the agent should record, not a tool malfunction.
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(new Response("nope", { status: 404 })) as unknown as typeof fetch;

    const result = (await httpApiTool.invoke({ url: "https://example.com" })) as {
      status: number;
      ok: boolean;
    };
    expect(result).toMatchObject({ status: 404, ok: false });
  });

  it("sends a body only for methods that take one", async () => {
    // A fresh Response per call: the body stream is consumed once, so reusing a
    // single instance fails with "ReadableStream is locked".
    const fetchMock = vi
      .fn()
      .mockImplementation(() => Promise.resolve(new Response("{}", { status: 200 })));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    await httpApiTool.invoke({ url: "https://example.com", method: "POST", body: { a: 1 } });
    expect((fetchMock.mock.calls[0][1] as RequestInit).body).toBe('{"a":1}');

    await httpApiTool.invoke({ url: "https://example.com", method: "GET", body: { a: 1 } });
    expect((fetchMock.mock.calls[1][1] as RequestInit).body).toBeUndefined();
  });
});

describe("search", () => {
  it("rejects a missing query", async () => {
    for (const query of [undefined, "", "   ", 7]) {
      await expect(searchTool.invoke({ query })).rejects.toThrow(/Missing query/);
    }
  });

  it("uses Tavily when a key is configured", async () => {
    process.env.TAVILY_API_KEY = "tvly-test";
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          answer: "42",
          results: [{ title: "T", url: "https://x.test", content: "c".repeat(400) }],
        }),
        { status: 200 },
      ),
    );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "meaning of life" })) as {
      source: string;
      answer: string;
      results: { snippet: string }[];
    };

    expect(fetchMock.mock.calls[0][0]).toBe("https://api.tavily.com/search");
    expect(result.source).toBe("Tavily");
    expect(result.answer).toBe("42");
    // Snippets are capped so one result cannot dominate the step output.
    expect(result.results[0].snippet).toHaveLength(300);
  });

  it("falls back to DuckDuckGo with no key", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          AbstractText: "Node.js is a runtime",
          AbstractURL: "https://nodejs.org",
          RelatedTopics: [{ Text: "npm", FirstURL: "https://npmjs.com" }],
        }),
        { status: 200 },
      ),
    );
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "node" })) as {
      source: string;
      results: unknown[];
    };

    expect(String(fetchMock.mock.calls[0][0])).toContain("api.duckduckgo.com");
    expect(result.source).toBe("DuckDuckGo");
    expect(result.results).toHaveLength(2);
  });

  it("returns an empty result set rather than a fake 'no results' entry", async () => {
    // A placeholder string would make the step look like it produced evidence.
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({}), { status: 200 }),
      ) as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "zzzz" })) as {
      results: unknown[];
      answer: null;
    };
    expect(result.results).toEqual([]);
    expect(result.answer).toBeNull();
  });

  it("surfaces the provider status on failure, without echoing the query", async () => {
    process.env.TAVILY_API_KEY = "tvly-test";
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response("quota exceeded for secret query", { status: 432 }),
      ) as unknown as typeof fetch;

    await expect(searchTool.invoke({ query: "secret query" })).rejects.toThrow(
      /Tavily search failed with status 432/,
    );
    // The query is user input; it must not travel into logs via the error body.
    await expect(searchTool.invoke({ query: "secret query" })).rejects.not.toThrow(/secret query/);
  });
});

describe("tool registry", () => {
  it("resolves a registered tool and reports names sorted", () => {
    const registry = new InMemoryToolRegistry();
    registry.register(searchTool);
    registry.register(calculatorTool);
    registry.register(httpApiTool);

    expect(registry.get("calculator")).toBe(calculatorTool);
    expect(registry.get("missing")).toBeUndefined();
    expect(registry.names()).toEqual(["calculator", "http-api", "search"]);
  });

  it("refuses to shadow an existing tool", () => {
    // A silently replaced tool is nearly impossible to spot: the agent keeps
    // working, just with different behaviour.
    const registry = new InMemoryToolRegistry();
    registry.register(calculatorTool);
    expect(() => registry.register({ name: "calculator", invoke: async () => 0 })).toThrow(
      /already registered/,
    );
  });
});

describe("logger", () => {
  it("stamps entries in order and hands back a copy", () => {
    const logger = new InMemoryLogger();
    logger.log({ event: "plan", message: "first" });
    logger.log({ event: "summary", message: "second" });

    const entries = logger.getEntries();
    expect(entries.map((entry) => entry.event)).toEqual(["plan", "summary"]);
    expect(entries[0].timestamp).toMatch(/^\d{4}-\d{2}-\d{2}T/);

    entries.push({ timestamp: "x", event: "summary" });
    expect(logger.getEntries()).toHaveLength(2);
  });
});
