import { afterEach, describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";
import { createServer, OutgoingMessage, type Server } from "node:http";
import type { AddressInfo, LookupFunction } from "node:net";
import { lookup as dnsLookup } from "node:dns/promises";
import { DestinationError, ToolInputError } from "./errors.js";
import { calculatorTool } from "./tools/calculator.js";
import {
  assertUrlIsFetchable,
  MAX_HEADER_COUNT,
  MAX_REQUEST_BODY_BYTES,
  validateBody,
  validateHeaders,
  createHttpApiTool,
  createPinningLookup,
  httpApiTool,
  isBlockedAddress,
  nodeTransport,
  type HttpRequestOptions,
  type HttpResponse,
  type HttpTransport,
  type Resolver,
} from "./tools/httpApi.js";
import { searchTool } from "./tools/search.js";
import { InMemoryLogger } from "./logger.js";
import { InMemoryToolRegistry } from "./toolRegistry.js";
import type { Tool } from "./types.js";

// Wraps the real lookup so every other test still resolves for real; individual
// tests override one call to simulate a resolver failure.
vi.mock("node:dns/promises", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:dns/promises")>();
  return { ...actual, lookup: vi.fn(actual.lookup) };
});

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

  it("caps chained exponentiation", async () => {
    // A defence-in-depth limit, not a hang preventer: without it `9^9^9^9` would
    // evaluate to Infinity at once and be refused as non-finite instead.
    await expect(calc("9^9^9^9")).rejects.toThrow(/exponent operators/);
    await expect(calc("2^2^2")).resolves.toMatchObject({ result: 16 });
  });

  it("counts ** toward the exponent cap, since * is in the allowlist", async () => {
    await expect(calc("2**2**2**2")).rejects.toThrow(/exponent operators/);
    // Mixed spellings share one budget.
    await expect(calc("2^2**2^2")).rejects.toThrow(/exponent operators/);
    await expect(calc("2**2**2")).resolves.toMatchObject({ result: 16 });
    // Plain multiplication is not exponentiation.
    await expect(calc("2*3*4*5")).resolves.toMatchObject({ result: 120 });
  });

  it("evaluates 9**9**9**9 to Infinity without hanging, which is why the cap is not a hang guard", () => {
    // The README used to claim `9^9^9^9` stalls the event loop "indefinitely".
    // Measured: JavaScript doubles make it instant.
    const started = Date.now();
    expect(9 ** (9 ** (9 ** 9))).toBe(Infinity);
    expect(Date.now() - started).toBeLessThan(100);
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

/** Stands in for DNS, so resolution outcomes are deterministic. */
const publicResolver: Resolver = async () => ["93.184.216.34"];

/** A tool wired to a fixed response, for exercising response handling. */
const toolWith = (response: HttpResponse): Tool =>
  createHttpApiTool({ transport: () => Promise.resolve(response), resolve: publicResolver });

/** Start a throwaway loopback server and return its port. */
async function listenOnLoopback(
  handler: Parameters<typeof createServer>[1],
): Promise<{ server: Server; port: number }> {
  const server = createServer(handler);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, port: (server.address() as AddressInfo).port };
}

const close = (server: Server): Promise<void> =>
  new Promise((resolve) => server.close(() => resolve()));

/** Loopback is the fixture here, so the peer policy has to permit it. */
const allowLoopback = (): boolean => false;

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

  // Bracketed literals are written as a caller would put them in a URL. The URL
  // parser rewrites some of them (`[::ffff:127.0.0.1]` becomes `[::ffff:7f00:1]`),
  // which is exactly the spelling the old dotted-only check missed.
  const blockedIPv6 = [
    ["[::ffff:7f00:1]", "mapped loopback, hex form"],
    ["[::ffff:127.0.0.1]", "mapped loopback, dotted form"],
    ["[::ffff:a9fe:a9fe]", "mapped 169.254.169.254"],
    ["[64:ff9b::7f00:1]", "NAT64 loopback"],
    ["[2002:7f00:1::]", "6to4 loopback"],
    ["[::127.0.0.1]", "IPv4-compatible loopback"],
    ["[fe90::1]", "fe80::/10 link-local, low end past fe80"],
    ["[febf::1]", "fe80::/10 link-local, top end"],
    ["[fc00::1]", "unique-local"],
    ["[::1]", "loopback"],
    ["[::]", "unspecified"],
    ["[ff02::1]", "multicast"],
  ] as const;
  const allowedIPv6 = [
    ["[2606:4700:4700::1111]", "public IPv6"],
    ["[::ffff:8.8.8.8]", "mapped public IPv4"],
    ["[64:ff9b::808:808]", "NAT64 public IPv4"],
    ["[2002:808:808::]", "6to4 public IPv4"],
  ] as const;

  it.each(blockedIPv6)("blocks %s (%s) in the URL pre-check", async (host) => {
    await expect(assertUrlIsFetchable(`http://${host}/`)).rejects.toThrow(/private or loopback/);
  });

  it.each(allowedIPv6)("allows %s (%s) in the URL pre-check", async (host) => {
    await expect(assertUrlIsFetchable(`http://${host}/`)).resolves.toBeInstanceOf(URL);
  });

  it.each(blockedIPv6)("blocks %s (%s) when a resolver returns it", async (host) => {
    // The post-resolution path and the connect-time peer check both go through
    // `isBlockedAddress`, with the unbracketed form Node reports.
    const address = host.slice(1, -1);
    expect(isBlockedAddress(address), address).toBe(true);

    const lookup = createPinningLookup(async () => ["93.184.216.34", address]);
    const error = await new Promise<Error | null>((done) => {
      lookup("rebind.test", {}, (err) => done(err));
    });
    expect(error?.message).toMatch(/private or loopback/);
  });

  it.each(allowedIPv6)("allows %s (%s) when a resolver returns it", async (host) => {
    const address = host.slice(1, -1);
    expect(isBlockedAddress(address), address).toBe(false);

    const lookup = createPinningLookup(async () => [address]);
    const result = await new Promise<{ error: Error | null; address: unknown }>((done) => {
      lookup("public.test", {}, (error, resolved) => done({ error, address: resolved }));
    });
    expect(result).toEqual({ error: null, address });
  });

  it("judges IPv6 by value, not spelling: expanded, zoned and uppercase forms", () => {
    for (const address of [
      "0:0:0:0:0:ffff:7f00:1", // mapped loopback, no compression
      "0000:0000:0000:0000:0000:0000:0000:0001", // ::1
      "FE80::1%eth0", // zone id, uppercase
      "::ffff:A9FE:A9FE",
    ]) {
      expect(isBlockedAddress(address), address).toBe(true);
    }
    for (const address of ["2606:4700:4700:0:0:0:0:1111", "1::", "2001:db8::1"]) {
      expect(isBlockedAddress(address), address).toBe(false);
    }
  });

  it("treats a failing name server as infrastructure, but a missing name as the caller's", async () => {
    vi.mocked(dnsLookup).mockRejectedValueOnce(
      Object.assign(new Error("getaddrinfo EAI_AGAIN flaky.test"), { code: "EAI_AGAIN" }),
    );
    const outage = await assertUrlIsFetchable("https://flaky.test/").catch((e: unknown) => e);
    expect(outage).toBeInstanceOf(Error);
    expect(outage).not.toBeInstanceOf(ToolInputError);
    expect((outage as Error).message).toMatch(/Could not resolve host 'flaky\.test'/);

    vi.mocked(dnsLookup).mockRejectedValueOnce(
      Object.assign(new Error("getaddrinfo ENOTFOUND nope.test"), { code: "ENOTFOUND" }),
    );
    const missing = await assertUrlIsFetchable("https://nope.test/").catch((e: unknown) => e);
    expect(missing).toBeInstanceOf(ToolInputError);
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
    const transport = vi.fn();
    const tool = createHttpApiTool({ transport, resolve: publicResolver });

    await expect(tool.invoke({ url: "https://example.com", method: "TRACE" })).rejects.toThrow(
      /Blocked method/,
    );
    expect(transport).not.toHaveBeenCalled();
  });

  it("refuses a missing url", async () => {
    await expect(httpApiTool.invoke({})).rejects.toThrow(/Missing url/);
  });

  it("does not follow redirects, reporting the target instead", async () => {
    // A 302 to 169.254.169.254 would bypass every check above, because the
    // redirect target is never re-validated.
    const tool = toolWith({
      status: 302,
      headers: { location: "http://169.254.169.254/" },
      body: "",
    });

    const result = (await tool.invoke({ url: "https://example.com" })) as {
      status: number;
      redirectedTo: string;
      ok: boolean;
    };

    expect(result.status).toBe(302);
    expect(result.ok).toBe(false);
    expect(result.redirectedTo).toBe("http://169.254.169.254/");
  });

  it("parses a JSON body and preserves a text body", async () => {
    const asJson = (await toolWith({ status: 200, headers: {}, body: '{"id":1}' }).invoke({
      url: "https://example.com",
    })) as { body: unknown };
    expect(asJson.body).toEqual({ id: 1 });

    const asText = (await toolWith({ status: 200, headers: {}, body: "plain text" }).invoke({
      url: "https://example.com",
    })) as { body: unknown };
    expect(asText.body).toBe("plain text");
  });

  it("reports a non-2xx status without throwing", async () => {
    // A 404 is information the agent should record, not a tool malfunction.
    const result = (await toolWith({ status: 404, headers: {}, body: "nope" }).invoke({
      url: "https://example.com",
    })) as { status: number; ok: boolean };
    expect(result).toMatchObject({ status: 404, ok: false });
  });

  it("sends a body only for methods that take one", async () => {
    const calls: HttpRequestOptions[] = [];
    const transport: HttpTransport = (options) => {
      calls.push(options);
      return Promise.resolve({ status: 200, headers: {}, body: "{}" });
    };
    const tool = createHttpApiTool({ transport, resolve: publicResolver });

    await tool.invoke({ url: "https://example.com", method: "POST", body: { a: 1 } });
    expect(calls[0].body).toBe('{"a":1}');

    await tool.invoke({ url: "https://example.com", method: "GET", body: { a: 1 } });
    expect(calls[1].body).toBeUndefined();
  });

  it("passes validated headers through next to the default content type", async () => {
    const calls: HttpRequestOptions[] = [];
    const transport: HttpTransport = (options) => {
      calls.push(options);
      return Promise.resolve({ status: 200, headers: {}, body: "{}" });
    };
    const tool = createHttpApiTool({ transport, resolve: publicResolver });

    await tool.invoke({ url: "https://example.com", headers: { "X-Probe": "yes" } });

    expect(calls[0].headers).toEqual({ "Content-Type": "application/json", "X-Probe": "yes" });
  });
});

describe("http-api input validation", () => {
  const rejectsWithoutNetwork = async (
    params: Record<string, unknown>,
    message: RegExp,
  ): Promise<void> => {
    const transport = vi.fn();
    const tool = createHttpApiTool({ transport, resolve: async () => ["93.184.216.34"] });
    const error = await tool.invoke({ url: "https://example.com", ...params }).catch((e) => e);
    // A ToolInputError is neither retried nor counted toward the shared breaker.
    expect(error).toBeInstanceOf(ToolInputError);
    expect((error as Error).message).toMatch(message);
    expect(transport).not.toHaveBeenCalled();
  };

  it("rejects headers that are not an object of strings", async () => {
    await rejectsWithoutNetwork({ headers: "X: y" }, /must be an object/);
    await rejectsWithoutNetwork({ headers: ["a", "b"] }, /must be an object/);
    await rejectsWithoutNetwork({ headers: null }, /must be an object/);
    // Node throws a synchronous TypeError for each of these values.
    await rejectsWithoutNetwork({ headers: { "X-Num": 5 } }, /must be a string/);
    await rejectsWithoutNetwork({ headers: { "X-List": ["a"] } }, /must be a string/);
    await rejectsWithoutNetwork({ headers: { "X-Nil": null } }, /must be a string/);
  });

  it("rejects the headers that control framing or the connection, in any case", async () => {
    for (const name of [
      "Host",
      "host",
      "Content-Length",
      "Transfer-Encoding",
      "Connection",
      "KEEP-ALIVE",
      "Upgrade",
      "TE",
    ]) {
      await rejectsWithoutNetwork({ headers: { [name]: "x" } }, /may not be set/);
    }
  });

  it("rejects illegal header names and values", async () => {
    await rejectsWithoutNetwork({ headers: { "bad name": "x" } }, /not valid/);
    await rejectsWithoutNetwork({ headers: { "": "x" } }, /not valid/);
    await rejectsWithoutNetwork(
      { headers: { "X-A": "line1\r\nX-B: injected" } },
      /illegal character/,
    );
    await rejectsWithoutNetwork({ headers: { "X-A": "nul\u0000" } }, /illegal character/);
  });

  it("bounds the number and size of headers", async () => {
    const many = Object.fromEntries(
      Array.from({ length: MAX_HEADER_COUNT + 1 }, (_, i) => [`X-H${i}`, "v"]),
    );
    await rejectsWithoutNetwork({ headers: many }, /limit is 20/);
    await rejectsWithoutNetwork({ headers: { "X-Big": "v".repeat(1025) } }, /exceeds 1024/);
    await rejectsWithoutNetwork({ headers: { ["X".repeat(65)]: "v" } }, /not valid/);
  });

  it("accepts what Node itself accepts", () => {
    // Pins the validator to Node's own rule, so it cannot drift to reject
    // something legitimate or admit what `setHeader` throws on.
    expect(
      validateHeaders({ Authorization: "Bearer abc.def", "X-Tab": "a\tb", Accept: "é" }),
    ).toEqual({
      Authorization: "Bearer abc.def",
      "X-Tab": "a\tb",
      Accept: "é",
    });
    expect(validateHeaders(undefined)).toEqual({});
  });

  it("agrees with Node's own header checks on characters", () => {
    const sink = new OutgoingMessage();
    for (const code of [0, 9, 10, 13, 31, 32, 126, 127, 128, 255, 256]) {
      const value = `a${String.fromCharCode(code)}b`;
      let nodeAccepts = true;
      try {
        sink.setHeader("X-Probe", value);
      } catch {
        nodeAccepts = false;
      }
      let ours = true;
      try {
        validateHeaders({ "X-Probe": value });
      } catch {
        ours = false;
      }
      expect(ours, `char code ${code}`).toBe(nodeAccepts);
    }
  });

  it("validates the body type and size", async () => {
    await rejectsWithoutNetwork({ method: "POST", body: 42 }, /string, object or array/);
    await rejectsWithoutNetwork({ method: "POST", body: true }, /string, object or array/);
    await rejectsWithoutNetwork({ method: "POST", body: null }, /string, object or array/);
    await rejectsWithoutNetwork(
      { method: "POST", body: "x".repeat(MAX_REQUEST_BODY_BYTES + 1) },
      /the limit is 65536/,
    );
    await rejectsWithoutNetwork(
      { method: "POST", body: { blob: "x".repeat(MAX_REQUEST_BODY_BYTES) } },
      /the limit is 65536/,
    );
    // Measured in bytes, not characters.
    expect(() => validateBody("é".repeat(MAX_REQUEST_BODY_BYTES / 2 + 1))).toThrow(/bytes/);
    expect(validateBody({ a: 1 })).toBe('{"a":1}');
    expect(validateBody("raw")).toBe("raw");
    expect(validateBody(undefined)).toBeUndefined();
  });

  it("rejects a body that cannot be serialised", () => {
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    expect(() => validateBody(circular)).toThrow(/could not be serialised/);
  });

  it("validates the body even for a method that will not send it", async () => {
    await rejectsWithoutNetwork({ method: "GET", body: 42 }, /string, object or array/);
  });
});

describe("http-api failures at the destination", () => {
  const params = { url: "https://example.com" };
  const resolve: Resolver = async () => ["93.184.216.34"];

  it("classifies connection, timeout and transport failures as DestinationError", async () => {
    for (const message of [
      "connect ECONNREFUSED 93.184.216.34:81",
      "Request to example.com timed out after 10000ms",
      "socket hang up",
    ]) {
      const tool = createHttpApiTool({
        transport: () => Promise.reject(new Error(message)),
        resolve,
      });
      const error = await tool.invoke(params).catch((e) => e);
      expect(error).toBeInstanceOf(DestinationError);
      expect((error as Error).message).toBe(message);
    }
  });

  it("classifies a resolver outage as DestinationError", async () => {
    const tool = createHttpApiTool({
      transport: vi.fn(),
      resolve: () => Promise.reject(new Error("Could not resolve host 'example.com'")),
    });
    expect(await tool.invoke(params).catch((e) => e)).toBeInstanceOf(DestinationError);
  });

  it("keeps policy refusals as ToolInputError, not DestinationError", async () => {
    const tool = createHttpApiTool({ transport: vi.fn(), resolve });
    const error = await tool.invoke({ url: "http://127.0.0.1/" }).catch((e) => e);
    expect(error).toBeInstanceOf(ToolInputError);
    expect(error).not.toBeInstanceOf(DestinationError);

    const tooBig = createHttpApiTool({
      transport: () => Promise.reject(new ToolInputError("Response exceeds the 10 byte limit")),
      resolve,
    });
    expect(await tooBig.invoke(params).catch((e) => e)).toBeInstanceOf(ToolInputError);
  });

  it("surfaces a real refused connection as DestinationError", async () => {
    // A closed local port, reached through the real transport with the address
    // policy relaxed for the loopback fixture.
    const probe = createServer();
    await new Promise<void>((resolveListen) => probe.listen(0, "127.0.0.1", resolveListen));
    const { port } = probe.address() as AddressInfo;
    await new Promise<void>((resolveClose) => probe.close(() => resolveClose()));

    const error = await nodeTransport({
      url: new URL(`http://127.0.0.1:${port}/`),
      method: "GET",
      headers: {},
      timeoutMs: 2_000,
      maxResponseBytes: 1_000,
      lookup: ((_host, _options, callback) => {
        callback(null, "127.0.0.1", 4);
      }) as LookupFunction,
      isPeerBlocked: () => false,
    }).catch((e) => e);
    expect((error as NodeJS.ErrnoException).code).toBe("ECONNREFUSED");

    // The same failure through the tool is wrapped.
    const tool = createHttpApiTool({
      transport: () => Promise.reject(error),
      resolve,
    });
    expect(await tool.invoke(params).catch((e) => e)).toBeInstanceOf(DestinationError);
  });
});

/**
 * The rebinding window is the interesting part of this guard, so it gets its own
 * block. The property under test is not "we check the address" — the old
 * implementation did that and was still vulnerable — it is "the address we
 * checked is the address we connect to".
 */
describe("http-api address pinning", () => {
  it("installs the pinning lookup on every request", async () => {
    // Without this wiring the guard is decorative: the client would resolve the
    // name a second time and a hostile resolver could answer differently.
    const calls: HttpRequestOptions[] = [];
    const transport: HttpTransport = (options) => {
      calls.push(options);
      return Promise.resolve({ status: 200, headers: {}, body: "{}" });
    };

    await createHttpApiTool({ transport, resolve: publicResolver }).invoke({
      url: "https://example.com",
    });

    expect(typeof calls[0].lookup).toBe("function");
  });

  it("hands the connection only an address it has just approved", async () => {
    const lookup = createPinningLookup(async () => ["93.184.216.34"]);

    const result = await new Promise<{ error: Error | null; address: unknown }>((resolve) => {
      lookup("example.com", {}, (error, address) => resolve({ error, address }));
    });

    expect(result.error).toBeNull();
    expect(result.address).toBe("93.184.216.34");
  });

  it("answers the all-addresses form Node uses when it picks the family itself", async () => {
    const lookup = createPinningLookup(async () => ["93.184.216.34", "2606:2800:220:1::1"]);

    const result = await new Promise<unknown>((resolve) => {
      lookup("example.com", { all: true }, (_error, address) => resolve(address));
    });

    expect(result).toEqual([
      { address: "93.184.216.34", family: 4 },
      { address: "2606:2800:220:1::1", family: 6 },
    ]);
  });

  it("fails the lookup itself when a name resolves inward", async () => {
    // The error surfaces from inside the connection attempt, so the socket is
    // never opened at all.
    const lookup = createPinningLookup(async () => ["169.254.169.254"]);

    const error = await new Promise<Error | null>((resolve) => {
      lookup("metadata.evil.test", {}, (err) => resolve(err));
    });

    expect(error?.message).toMatch(/private or loopback/);
  });

  it("rejects a name returning a mix of public and private addresses", async () => {
    // Filtering the bad one out and connecting to the good one would still be a
    // way in: a rebinding resolver returns both.
    const resolve: Resolver = async () => ["93.184.216.34", "127.0.0.1"];

    await expect(assertUrlIsFetchable("https://split.test/", resolve)).rejects.toThrow(
      /private or loopback address \(127\.0\.0\.1\)/,
    );

    const error = await new Promise<Error | null>((done) => {
      createPinningLookup(resolve)("split.test", {}, (err) => done(err));
    });
    expect(error).not.toBeNull();
  });

  /**
   * The actual DNS-rebinding attack, against a real socket and a real server.
   *
   * The resolver answers with a public address the first time — satisfying the
   * up-front check — and with loopback the second time, when the connection is
   * made. That is precisely the window the previous implementation left open:
   * it validated the first answer and then let the HTTP client resolve again.
   *
   * With resolution and validation fused into the `lookup` hook there is no
   * second answer to poison: the request fails and the server is never reached.
   */
  it("survives a resolver that answers public first and loopback second", async () => {
    let reached = false;
    const { server, port } = await listenOnLoopback((_request, response) => {
      reached = true;
      response.end("secret");
    });

    try {
      let call = 0;
      const rebinding: Resolver = async () => (call++ === 0 ? ["93.184.216.34"] : ["127.0.0.1"]);

      const tool = createHttpApiTool({ resolve: rebinding, timeoutMs: 2_000 });

      // The up-front check passes on the first, honest answer.
      await expect(tool.invoke({ url: `http://rebind.test:${port}/` })).rejects.toThrow(
        /private or loopback/,
      );
      // Two resolutions happened, and the second one is where it was caught.
      expect(call).toBe(2);
      expect(reached).toBe(false);
    } finally {
      await close(server);
    }
  });

  it("refuses immediately when the very first answer is inward", async () => {
    let reached = false;
    const { server, port } = await listenOnLoopback((_request, response) => {
      reached = true;
      response.end("secret");
    });

    try {
      const tool = createHttpApiTool({
        resolve: async () => ["127.0.0.1"],
        timeoutMs: 2_000,
      });

      await expect(tool.invoke({ url: `http://rebind.test:${port}/` })).rejects.toThrow(
        /private or loopback/,
      );
      expect(reached).toBe(false);
    } finally {
      await close(server);
    }
  });

  /**
   * The peer re-check is defence in depth against a future refactor dropping the
   * lookup hook, so it is tested by calling the transport with a pass-through one.
   */
  it("aborts a connection that lands on a blocked address even without the hook", async () => {
    const { server, port } = await listenOnLoopback((_request, response) => response.end("secret"));

    try {
      await expect(
        nodeTransport({
          url: new URL(`http://127.0.0.1:${port}/`),
          method: "GET",
          headers: {},
          timeoutMs: 2_000,
          maxResponseBytes: 1024,
          // Stands in for the hook having been removed: resolves, checks nothing.
          lookup: (hostname, _options, callback) => callback(null, hostname, 4),
        }),
      ).rejects.toThrow(/reached blocked address/);
    } finally {
      await close(server);
    }
  });
});

/**
 * These drive the real `node:http` transport against a loopback fixture, so the
 * peer policy is relaxed for the fixture's sake — the address check itself is
 * covered above, and what is under test here is the transport's own limits.
 */
describe("http-api transport limits", () => {
  const loopbackLookup: LookupFunction = (_hostname, _options, callback) =>
    callback(null, "127.0.0.1", 4);

  const fetchLoopback = (
    port: number,
    overrides: Partial<HttpRequestOptions> = {},
  ): Promise<HttpResponse> =>
    nodeTransport({
      url: new URL(`http://127.0.0.1:${port}/`),
      method: "GET",
      headers: {},
      timeoutMs: 2_000,
      maxResponseBytes: 1024,
      lookup: loopbackLookup,
      isPeerBlocked: allowLoopback,
      ...overrides,
    });

  it("completes an ordinary request, method and headers intact", async () => {
    // Proves the hand-rolled transport actually works, not only that it refuses.
    let seenMethod: string | undefined;
    let seenHeader: string | undefined;
    const { server, port } = await listenOnLoopback((request, response) => {
      seenMethod = request.method;
      seenHeader = request.headers["x-probe"] as string | undefined;
      response.writeHead(200, { "Content-Type": "application/json" });
      response.end('{"ok":true}');
    });

    try {
      const response = await fetchLoopback(port, {
        method: "POST",
        headers: { "X-Probe": "yes", "Content-Type": "application/json" },
        body: '{"a":1}',
      });

      expect(response.status).toBe(200);
      expect(response.body).toBe('{"ok":true}');
      expect(seenMethod).toBe("POST");
      expect(seenHeader).toBe("yes");
      expect(response.remoteAddress).toBe("127.0.0.1");
    } finally {
      await close(server);
    }
  });

  it("stops reading once the response exceeds the ceiling", async () => {
    const { server, port } = await listenOnLoopback((_request, response) => {
      response.writeHead(200, { "Content-Type": "text/plain" });
      // Comfortably past the 1 KiB ceiling.
      response.end("x".repeat(64 * 1024));
    });

    try {
      await expect(fetchLoopback(port)).rejects.toThrow(/exceeds the 1024 byte limit/);
    } finally {
      await close(server);
    }
  });

  it("reports a timeout as a timeout, not an opaque abort", async () => {
    // A bare AbortError tells the agent nothing about which limit it hit.
    const { server, port } = await listenOnLoopback(() => {
      /* never responds */
    });

    try {
      await expect(fetchLoopback(port, { timeoutMs: 150 })).rejects.toThrow(
        /timed out after 150ms/,
      );
    } finally {
      await close(server);
    }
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

  it("reports a DuckDuckGo failure by status, which is the keyless default path", async () => {
    // Without TAVILY_API_KEY this is the only search provider, so its failure
    // mode is the one most deployments will actually hit.
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response("upstream is unhappy", { status: 503 }),
      ) as unknown as typeof fetch;

    await expect(searchTool.invoke({ query: "node" })).rejects.toThrow(
      /DuckDuckGo search failed with status 503/,
    );
  });

  it("tolerates a DuckDuckGo payload with fields missing", async () => {
    // The Instant Answer API frequently omits AbstractURL, and related topics
    // arrive without Text or FirstURL. Each absent field must become an empty
    // string rather than "undefined" in the step output.
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          AbstractText: "A runtime",
          RelatedTopics: [{}, { Text: "npm" }, { FirstURL: "https://npmjs.com" }],
        }),
        { status: 200 },
      ),
    ) as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "node" })) as {
      results: { title: string; url: string; snippet: string }[];
    };

    expect(result.results[0]).toMatchObject({ title: "Summary", url: "" });
    for (const entry of result.results) {
      expect(typeof entry.url).toBe("string");
      expect(typeof entry.snippet).toBe("string");
      expect(entry.snippet).not.toContain("undefined");
    }
  });

  it("caps the number of DuckDuckGo results it returns", async () => {
    // A long related-topics list would otherwise flood the step output and the
    // audit trail.
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          RelatedTopics: Array.from({ length: 50 }, (_, index) => ({
            Text: `topic ${index}`,
            FirstURL: `https://example.test/${index}`,
          })),
        }),
        { status: 200 },
      ),
    ) as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "node" })) as { results: unknown[] };
    expect(result.results.length).toBeLessThanOrEqual(5);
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

describe("Tavily payloads with fields missing", () => {
  it("substitutes empty strings rather than leaking 'undefined' into step output", async () => {
    // Tavily omits `answer` for many queries and individual results can arrive
    // without a title, url or content. Each absent field has to become an empty
    // string, because the step output is fed to the model as text and the literal
    // word "undefined" reads to it as evidence.
    process.env.TAVILY_API_KEY = "tvly-test";
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(
        JSON.stringify({
          results: [{}, { title: "Only a title" }, { url: "https://x.test" }, { content: "body" }],
        }),
        { status: 200 },
      ),
    ) as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "obscure query" })) as {
      answer: string | null;
      results: { title: string; url: string; snippet: string }[];
      source: string;
    };

    expect(result.source).toBe("Tavily");
    // A missing answer is null, not the string "undefined".
    expect(result.answer).toBeNull();
    expect(result.results).toEqual([
      { title: "", url: "", snippet: "" },
      { title: "Only a title", url: "", snippet: "" },
      { title: "", url: "https://x.test", snippet: "" },
      { title: "", url: "", snippet: "body" },
    ]);
    const serialised = JSON.stringify(result);
    expect(serialised).not.toContain("undefined");
  });

  it("returns an empty result set when Tavily omits results entirely", async () => {
    process.env.TAVILY_API_KEY = "tvly-test";
    globalThis.fetch = vi
      .fn()
      .mockResolvedValue(
        new Response(JSON.stringify({ answer: "just an answer" }), { status: 200 }),
      ) as unknown as typeof fetch;

    const result = (await searchTool.invoke({ query: "q" })) as {
      answer: string;
      results: unknown[];
    };

    expect(result.answer).toBe("just an answer");
    expect(result.results).toEqual([]);
  });
});

/**
 * The calculator's security argument, made executable.
 *
 * `SAFE_EXPRESSION` is what makes dynamic evaluation defensible: with no letters
 * in the input there is no reachable identifier. The code still guards against a
 * non-number result afterwards, and that guard is unreachable today — nothing in
 * the permitted alphabet can produce a string, object or bigint. That is a claim
 * worth checking rather than asserting, because the guard exists precisely for
 * the day someone widens the alphabet.
 *
 * So instead of contriving an input to reach the unreachable branch, this asserts
 * the property the branch depends on: over the permitted alphabet, every input
 * either throws or yields a finite number. If a future change to the alphabet
 * breaks that, this fails and the guard behind it starts earning its place.
 */
describe("calculator result-type invariant", () => {
  const permitted = "0123456789 +-*/().%^";

  it("only ever yields a finite number or an error, over the permitted alphabet", async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.stringOf(fc.constantFrom(...permitted.split("")), { minLength: 1, maxLength: 24 }),
        async (expression) => {
          let value: unknown;
          try {
            value = await calculatorTool.invoke({ expression });
          } catch (error) {
            // Any rejection is an acceptable outcome; the point is that nothing
            // non-numeric is ever *returned*.
            expect(error).toBeInstanceOf(Error);
            return;
          }
          const { result } = value as { result: unknown };
          expect(typeof result).toBe("number");
          expect(Number.isFinite(result)).toBe(true);
        },
      ),
      { numRuns: 400 },
    );
  });

  it("never returns NaN or Infinity, which a later step would build on", async () => {
    // `0/0` and `1/0` evaluate cleanly in JavaScript. Returning them would let a
    // following step treat a meaningless value as a successful calculation.
    for (const expression of ["0/0", "1/0", "-1/0", "(1-1)/(1-1)", "9^9^9"]) {
      await expect(calculatorTool.invoke({ expression })).rejects.toThrow(
        /not a usable result|Failed to evaluate|exponent operators/,
      );
    }
  });
});

describe("http-api resolver edge cases", () => {
  it("refuses a host whose resolver returns no addresses", async () => {
    // An empty answer is not an implicit pass. Continuing with zero validated
    // addresses would leave the connection's destination decided by the OS
    // resolver at connect time, which is the rebinding hole all over again.
    await expect(
      assertUrlIsFetchable("https://nowhere.test/", () => Promise.resolve([])),
    ).rejects.toThrow(/Could not resolve host 'nowhere\.test'/);
  });

  it("propagates a resolver failure as an actionable message", async () => {
    await expect(
      assertUrlIsFetchable("https://broken.test/", () =>
        Promise.reject(new Error("ENOTFOUND broken.test")),
      ),
    ).rejects.toThrow(/ENOTFOUND broken\.test/);
  });

  it("refuses the whole request when only one of several answers is private", async () => {
    // "Any", not "all": filtering out the bad address and connecting on a
    // remaining one still lets an attacker who controls DNS reach inside.
    await expect(
      assertUrlIsFetchable("https://mixed.test/", () =>
        Promise.resolve(["93.184.216.34", "10.0.0.7"]),
      ),
    ).rejects.toThrow(/resolves to a private or loopback address \(10\.0\.0\.7\)/);
  });

  it("treats an answer that is not an IP literal as not-an-address", async () => {
    // `isBlockedAddress` classifies by address family, and a value that is
    // neither IPv4 nor IPv6 has no family. It is reported as unblocked here
    // because there is nothing to block — the connection then fails at the
    // socket, rather than this function inventing a verdict about a string it
    // cannot parse.
    expect(isBlockedAddress("not-an-address")).toBe(false);
    expect(isBlockedAddress("")).toBe(false);
    expect(isBlockedAddress("999.999.999.999")).toBe(false);
  });

  it("uses the real DNS resolver by default and reports an unresolvable host", async () => {
    // `.invalid` is reserved by RFC 2606 and is guaranteed never to be delegated,
    // so this exercises the default resolver without depending on the network
    // returning anything in particular.
    await expect(assertUrlIsFetchable("https://a-host-that-cannot-exist.invalid/")).rejects.toThrow(
      /Could not resolve host/,
    );
  });
});
