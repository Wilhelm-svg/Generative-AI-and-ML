import { beforeEach, describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";
import {
  boundForLog,
  MAX_LOGGED_OUTPUT_BYTES,
  MAX_SUBSTITUTION_CHARS,
  PREVIOUS_RESULT_TOKEN,
  resolveParams,
  ToolExecutor,
} from "./executor.js";
import { InMemoryLogger } from "./logger.js";
import { InMemoryToolRegistry } from "./toolRegistry.js";
import { circuitState, resetCircuit } from "../../shared/llmops.js";
import { ToolInputError } from "./errors.js";
import { calculatorTool } from "./tools/calculator.js";
import { createHttpApiTool } from "./tools/httpApi.js";
import type { Step, Tool } from "./types.js";

/** Unique per test, so the shared circuit-breaker registry cannot leak state. */
let counter = 0;
const uniqueName = (): string => `tool-${++counter}-${Math.random().toString(36).slice(2)}`;

/** Real backoff would dominate the suite; the delay itself is not under test. */
const FAST = { baseDelayMs: 1 };

function harness(...tools: Tool[]): { executor: ToolExecutor; logger: InMemoryLogger } {
  const logger = new InMemoryLogger();
  const registry = new InMemoryToolRegistry();
  for (const tool of tools) registry.register(tool);
  return { executor: new ToolExecutor(registry, logger, FAST), logger };
}

const step = (toolName: string, params: Record<string, unknown> = {}): Step => ({
  index: 0,
  toolName,
  params,
  description: "",
});

beforeEach(() => {
  resetCircuit();
});

describe("resolveParams", () => {
  it("leaves params untouched when no token is present", () => {
    const params = { expression: "2+2", nested: { a: [1, 2] } };
    // Same reference: no needless cloning on the common path.
    expect(resolveParams(params, { previousResult: "ignored" })).toBe(params);
  });

  it("substitutes the previous result into a string parameter", () => {
    const resolved = resolveParams(
      { query: `population of ${PREVIOUS_RESULT_TOKEN}` },
      { previousResult: "Tokyo" },
    );
    expect(resolved.query).toBe("population of Tokyo");
  });

  it("unwraps a calculator result to its bare value", () => {
    // The following step wants the number, not `{"expression":"...","result":375}`.
    const resolved = resolveParams(
      { query: PREVIOUS_RESULT_TOKEN },
      { previousResult: { expression: "2500*0.15", result: 375 } },
    );
    expect(resolved.query).toBe("375");
  });

  it("serialises a structured previous result", () => {
    const resolved = resolveParams({ query: PREVIOUS_RESULT_TOKEN }, { previousResult: { a: 1 } });
    expect(resolved.query).toBe('{"a":1}');
  });

  it("substitutes inside nested objects and arrays", () => {
    const resolved = resolveParams(
      { body: { items: [PREVIOUS_RESULT_TOKEN, "static"] } },
      { previousResult: "X" },
    );
    expect(resolved).toEqual({ body: { items: ["X", "static"] } });
  });

  it("renders an absent previous result as empty rather than 'undefined'", () => {
    // The literal string "undefined" reaching a search query is a silent bug.
    expect(resolveParams({ query: PREVIOUS_RESULT_TOKEN }, {}).query).toBe("");
    expect(resolveParams({ query: PREVIOUS_RESULT_TOKEN }, { previousResult: null }).query).toBe(
      "",
    );
  });

  it("replaces every occurrence", () => {
    const resolved = resolveParams(
      { query: `${PREVIOUS_RESULT_TOKEN} and ${PREVIOUS_RESULT_TOKEN}` },
      { previousResult: "A" },
    );
    expect(resolved.query).toBe("A and A");
  });

  it("never leaves the token behind for any string previous result", () => {
    fc.assert(
      fc.property(fc.string({ maxLength: 40 }), (previous) => {
        const resolved = resolveParams(
          { query: PREVIOUS_RESULT_TOKEN },
          { previousResult: previous },
        );
        return !String(resolved.query).includes(PREVIOUS_RESULT_TOKEN);
      }),
      { numRuns: 200 },
    );
  });
});

describe("step validation", () => {
  it("rejects a step with no tool name, params or index, without invoking anything", async () => {
    const invoke = vi.fn();
    const name = uniqueName();
    const { executor } = harness({ name, invoke });

    for (const malformed of [
      { index: 0, toolName: "", params: {}, description: "" },
      {
        index: 0,
        toolName: name,
        params: null as unknown as Record<string, unknown>,
        description: "",
      },
      { index: undefined as unknown as number, toolName: name, params: {}, description: "" },
    ]) {
      const result = await executor.execute(malformed, {});
      expect(result.success).toBe(false);
      expect(result.error).toMatch(/Invalid step/);
    }
    expect(invoke).not.toHaveBeenCalled();
  });

  it("reports an unregistered tool by name", async () => {
    const { executor, logger } = harness();
    const result = await executor.execute(step("ghost"), {});

    expect(result).toMatchObject({ success: false });
    expect(result.error).toMatch(/Tool not found: ghost/);
    expect(logger.getEntries().map((entry) => entry.event)).toEqual(["step_error"]);
  });
});

describe("execution outcomes", () => {
  it("returns the tool output and logs start, end and a duration", async () => {
    const name = uniqueName();
    const { executor, logger } = harness({ name, invoke: async () => ({ value: 42 }) });

    const result = await executor.execute(step(name, { a: 1 }), {});

    expect(result).toEqual({ success: true, output: { value: 42 } });
    const events = logger.getEntries();
    expect(events.map((entry) => entry.event)).toEqual(["step_start", "step_end"]);
    expect(events[0].input).toEqual({ a: 1 });
    expect(events[1].durationMs).toBeGreaterThanOrEqual(0);
  });

  it("treats a tool that resolves with nothing as a failure", async () => {
    // Letting this count as success means the next step builds on an empty value.
    for (const value of [undefined, null]) {
      const name = uniqueName();
      const { executor } = harness({ name, invoke: async () => value });
      const result = await executor.execute(step(name), {});
      expect(result.success).toBe(false);
      expect(result.error).toMatch(/returned no output/);
    }
  });

  it("never throws, whatever the tool does", async () => {
    // The agent reasons about a failed step; an exception would unwind the run
    // and lose the audit trail already collected.
    const cases = [
      () => Promise.reject(new Error("boom")),
      () => Promise.reject("a bare string"),
      () => {
        throw new Error("synchronous");
      },
    ];

    for (const invoke of cases) {
      const name = uniqueName();
      const { executor } = harness({ name, invoke: invoke as Tool["invoke"] });
      const result = await executor.execute(step(name), {});
      expect(result.success).toBe(false);
      expect(typeof result.error).toBe("string");
    }
  });

  it("retries a failing tool up to three attempts", async () => {
    const name = uniqueName();
    let calls = 0;
    const { executor } = harness({
      name,
      invoke: async () => {
        calls++;
        throw new Error("flaky");
      },
    });

    const result = await executor.execute(step(name), {});

    expect(result.success).toBe(false);
    expect(calls).toBe(3);
  });

  it("attempts a failing http-api POST exactly once, since it may already have been applied", async () => {
    let calls = 0;
    const { executor } = harness({
      name: "http-api",
      invoke: async () => {
        calls++;
        throw new Error("socket hang up");
      },
    });

    for (const method of ["POST", "put", "PATCH", "DELETE"]) {
      calls = 0;
      resetCircuit();
      const result = await executor.execute(step("http-api", { url: "http://x", method }), {});
      expect(result.success, method).toBe(false);
      expect(calls, method).toBe(1);
    }
  });

  it("still retries a failing http-api GET, explicit or by default", async () => {
    let calls = 0;
    const { executor } = harness({
      name: "http-api",
      invoke: async () => {
        calls++;
        throw new Error("timeout");
      },
    });

    for (const params of [{ url: "http://x", method: "GET" }, { url: "http://x" }]) {
      calls = 0;
      resetCircuit();
      await executor.execute(step("http-api", params), {});
      expect(calls).toBe(3);
    }
  });

  it("succeeds once a flaky tool recovers", async () => {
    const name = uniqueName();
    let calls = 0;
    const { executor } = harness({
      name,
      invoke: async () => {
        if (++calls < 3) throw new Error("not yet");
        return "recovered";
      },
    });

    const result = await executor.execute(step(name), {});

    expect(result).toEqual({ success: true, output: "recovered" });
    expect(calls).toBe(3);
  });

  it("opens the circuit after repeated failures and stops calling the tool", async () => {
    const name = uniqueName();
    let calls = 0;
    const { executor } = harness({
      name,
      invoke: async () => {
        calls++;
        throw new Error("down");
      },
    });

    // Each execute() exhausts its retries and counts as one circuit failure.
    for (let attempt = 0; attempt < 5; attempt++) {
      await executor.execute(step(name), {});
    }
    const callsBeforeOpen = calls;

    const result = await executor.execute(step(name), {});

    expect(result.success).toBe(false);
    expect(result.error).toMatch(/[Cc]ircuit/);
    // The point of the breaker: no further traffic reaches the failing tool.
    expect(calls).toBe(callsBeforeOpen);
  });

  it("does not retry a caller-caused error", async () => {
    const name = uniqueName();
    let calls = 0;
    const { executor } = harness({
      name,
      invoke: async () => {
        calls++;
        throw new ToolInputError("Unsafe expression");
      },
    });

    const result = await executor.execute(step(name), {});

    expect(result).toEqual({ success: false, error: "Unsafe expression" });
    expect(calls).toBe(1);
  });

  it("keeps the breaker closed through a burst of caller-caused failures", async () => {
    // One tenant's bad input must not open the breaker every other tenant shares.
    const { executor } = harness(
      calculatorTool,
      createHttpApiTool({ resolve: async () => ["93.184.216.34"] }),
    );
    const bad: [string, Record<string, unknown>][] = [
      ["calculator", { expression: "process.exit()" }], // Unsafe expression
      ["calculator", { expression: "1/0" }], // result the tool rejects
      ["calculator", {}], // validation
      ["http-api", { url: "http://[::ffff:7f00:1]/" }], // SSRF refusal
      ["http-api", { url: "http://x/", method: "TRACE" }], // Blocked method
    ];

    // Well past the default threshold of 5, for each tool.
    for (let round = 0; round < 4; round++) {
      for (const [toolName, params] of bad) {
        const result = await executor.execute(step(toolName, params), {});
        expect(result.success).toBe(false);
        expect(result.error).not.toMatch(/[Cc]ircuit/);
      }
    }
    expect(circuitState("tool:calculator")).toBe("closed");
    expect(circuitState("tool:http-api")).toBe("closed");

    // A different caller's valid call still goes through.
    expect(await executor.execute(step("calculator", { expression: "2+2" }), {})).toEqual({
      success: true,
      output: { expression: "2+2", result: 4 },
    });
  });

  it("still opens the breaker on real transport failures", async () => {
    const name = uniqueName();
    const { executor } = harness({
      name,
      invoke: async () => {
        throw Object.assign(new Error("socket hang up"), { code: "ECONNRESET" });
      },
    });

    for (let attempt = 0; attempt < 5; attempt++) {
      await executor.execute(step(name), {});
    }

    expect(circuitState(`tool:${name}`)).toBe("open");
    expect((await executor.execute(step(name), {})).error).toMatch(/[Cc]ircuit/);
  });

  it("passes the resolved params, not the raw ones, to the tool", async () => {
    const name = uniqueName();
    const seen: Record<string, unknown>[] = [];
    const { executor } = harness({
      name,
      invoke: async (params) => {
        seen.push(params);
        return "ok";
      },
    });

    await executor.execute(step(name, { query: PREVIOUS_RESULT_TOKEN }), {
      previousResult: "substituted",
    });

    expect(seen[0]).toEqual({ query: "substituted" });
  });
});

describe("resolveParams leaves non-string values alone", () => {
  const context = { previousResult: 42, logs: [] as never[] };

  it("preserves numbers, booleans and null while substituting strings", () => {
    // A planner emits typed params — a retry count, a flag, an explicit null. If
    // substitution walked them the way it walks strings they would come back as
    // strings, and a tool expecting a number would receive "3".
    const resolved = resolveParams(
      {
        expression: `${PREVIOUS_RESULT_TOKEN} * 2`,
        attempts: 3,
        verbose: false,
        fallback: null,
        ratio: 1.5,
      },
      context as never,
    );

    expect(resolved).toEqual({
      expression: "42 * 2",
      attempts: 3,
      verbose: false,
      fallback: null,
      ratio: 1.5,
    });
    // Types survive, not just values.
    expect(typeof resolved.attempts).toBe("number");
    expect(typeof resolved.verbose).toBe("boolean");
    expect(resolved.fallback).toBeNull();
  });

  it("walks into nested objects and arrays without flattening their types", () => {
    const resolved = resolveParams(
      {
        body: { total: `${PREVIOUS_RESULT_TOKEN}`, count: 7, tags: ["a", 2, null] },
        items: [`${PREVIOUS_RESULT_TOKEN}`, 5],
      },
      context as never,
    );

    expect(resolved).toEqual({
      body: { total: "42", count: 7, tags: ["a", 2, null] },
      items: ["42", 5],
    });
  });

  it("renders a previous string result and a previous object without a result field", () => {
    // The wrapper-unwrapping shortcut only applies when `result` is a scalar;
    // anything else has to be serialised or the tool receives "[object Object]".
    expect(
      resolveParams({ q: PREVIOUS_RESULT_TOKEN }, { previousResult: "plain text" } as never),
    ).toEqual({ q: "plain text" });

    expect(
      resolveParams({ q: PREVIOUS_RESULT_TOKEN }, { previousResult: { result: "7" } } as never),
    ).toEqual({ q: "7" });

    expect(
      resolveParams({ q: PREVIOUS_RESULT_TOKEN }, { previousResult: { status: 200 } } as never),
    ).toEqual({ q: '{"status":200}' });

    // A `result` that is itself an object is not a scalar, so the whole wrapper
    // is serialised rather than silently becoming "[object Object]".
    expect(
      resolveParams({ q: PREVIOUS_RESULT_TOKEN }, {
        previousResult: { result: { nested: true } },
      } as never),
    ).toEqual({ q: '{"result":{"nested":true}}' });

    expect(resolveParams({ q: PREVIOUS_RESULT_TOKEN }, { previousResult: null } as never)).toEqual({
      q: "",
    });
  });
});

describe("shared breaker and caller-chosen destinations", () => {
  const httpParams = { url: "https://203.0.113.9:81/" };
  const publicResolver = async (): Promise<string[]> => ["203.0.113.9"];

  it("does not open tool:http-api when the destination refuses, times out or cannot be resolved", async () => {
    // Five tasks aimed at a closed port or a blackhole used to open the breaker
    // for every tenant.
    const failures = [
      Object.assign(new Error("connect ECONNREFUSED 203.0.113.9:81"), { code: "ECONNREFUSED" }),
      new Error("Request to 203.0.113.9:81 timed out after 10000ms"),
      new Error("Could not resolve host 'nx.example'"),
    ];
    for (const failure of failures) {
      resetCircuit();
      const { executor } = harness(
        createHttpApiTool({
          resolve: publicResolver,
          transport: () => Promise.reject(failure),
        }),
      );

      for (let attempt = 0; attempt < 8; attempt++) {
        const result = await executor.execute(step("http-api", httpParams), {});
        expect(result.success).toBe(false);
        expect(result.error).toBe(failure.message);
      }
      expect(circuitState("tool:http-api")).toBe("closed");
    }
  });

  it("still retries a destination failure, since a reset can be transient", async () => {
    let calls = 0;
    const { executor } = harness(
      createHttpApiTool({
        resolve: publicResolver,
        transport: () => {
          calls++;
          return Promise.reject(new Error("socket hang up"));
        },
      }),
    );

    await executor.execute(step("http-api", httpParams), {});

    expect(calls).toBe(3);
  });

  it("a destination failure never trips a breaker for the next tenant", async () => {
    const { executor } = harness(
      createHttpApiTool({
        resolve: publicResolver,
        transport: (options) =>
          options.url.hostname === "good.example"
            ? Promise.resolve({ status: 200, headers: {}, body: "{}" })
            : Promise.reject(new Error("connect ECONNREFUSED")),
      }),
    );

    for (let attempt = 0; attempt < 6; attempt++) {
      await executor.execute(step("http-api", { url: `https://bad${attempt}.example/` }), {});
    }

    const result = await executor.execute(step("http-api", { url: "https://good.example/" }), {});
    expect(result.success).toBe(true);
  });

  it("does not retry or count malformed headers or body, and never reaches the network", async () => {
    const transport = vi.fn();
    const { executor } = harness(createHttpApiTool({ resolve: publicResolver, transport }));
    const malformed: Record<string, unknown>[] = [
      { ...httpParams, headers: ["not", "an", "object"] },
      { ...httpParams, headers: { "X-N": 5 } },
      { ...httpParams, headers: { Host: "evil.example" } },
      { ...httpParams, method: "POST", body: 12345 },
    ];

    for (let round = 0; round < 3; round++) {
      for (const params of malformed) {
        const result = await executor.execute(step("http-api", params), {});
        expect(result.success).toBe(false);
        expect(result.error).not.toMatch(/[Cc]ircuit/);
      }
    }

    expect(transport).not.toHaveBeenCalled();
    expect(circuitState("tool:http-api")).toBe("closed");
  });

  it("keeps the breaker meaningful for the search provider", async () => {
    // The provider is this service's own dependency, so its failures count.
    const { executor } = harness({
      name: "search",
      invoke: () => Promise.reject(new Error("Tavily search failed with status 500")),
    });

    for (let attempt = 0; attempt < 5; attempt++) {
      await executor.execute(step("search", { query: "q" }), {});
    }

    expect(circuitState("tool:search")).toBe("open");
  });
});

describe("previous-result substitution limits", () => {
  const withPrevious = (value: string): Record<string, unknown> => ({ x: value });

  it("refuses substitution into http-api url, method and headers", () => {
    const context = { previousResult: "http://169.254.169.254/" };

    expect(() => resolveParams({ url: PREVIOUS_RESULT_TOKEN }, context, "http-api")).toThrow(
      /not allowed in http-api 'url'/,
    );
    expect(() =>
      resolveParams({ url: `https://a.example/${PREVIOUS_RESULT_TOKEN}` }, context, "http-api"),
    ).toThrow(ToolInputError);
    expect(() =>
      resolveParams(
        { url: "https://a.example/", method: PREVIOUS_RESULT_TOKEN },
        context,
        "http-api",
      ),
    ).toThrow(/'method'/);
    expect(() =>
      resolveParams(
        { url: "https://a.example/", headers: { Authorization: PREVIOUS_RESULT_TOKEN } },
        context,
        "http-api",
      ),
    ).toThrow(/'headers'/);
  });

  it("still allows substitution into an http-api body and into other tools", () => {
    const context = { previousResult: "payload" };

    expect(
      resolveParams(
        { url: "https://a.example/", method: "POST", body: { q: PREVIOUS_RESULT_TOKEN } },
        context,
        "http-api",
      ),
    ).toEqual({ url: "https://a.example/", method: "POST", body: { q: "payload" } });
    expect(resolveParams({ query: PREVIOUS_RESULT_TOKEN }, context, "search")).toEqual({
      query: "payload",
    });
    // No tool name: the existing two-argument behaviour is unchanged.
    expect(resolveParams({ url: PREVIOUS_RESULT_TOKEN }, context)).toEqual({ url: "payload" });
  });

  it("caps the substituted length", () => {
    const resolved = resolveParams(
      withPrevious(`<${PREVIOUS_RESULT_TOKEN}>`),
      { previousResult: "A".repeat(50_000) },
      "search",
    );

    expect(resolved.x).toBe(`<${"A".repeat(MAX_SUBSTITUTION_CHARS)}>`);
  });

  it("caps a structured previous result as well", () => {
    const resolved = resolveParams(
      withPrevious(PREVIOUS_RESULT_TOKEN),
      { previousResult: { body: "B".repeat(50_000) } },
      "search",
    );
    expect((resolved.x as string).length).toBe(MAX_SUBSTITUTION_CHARS);
  });

  it("fails the step, without invoking the tool, when substitution is refused", async () => {
    const transport = vi.fn();
    const { executor, logger } = harness(
      createHttpApiTool({ resolve: async () => ["203.0.113.9"], transport }),
    );

    const result = await executor.execute(step("http-api", { url: PREVIOUS_RESULT_TOKEN }), {
      previousResult: "http://169.254.169.254/latest/meta-data/",
    });

    expect(result.success).toBe(false);
    expect(result.error).toMatch(/not allowed in http-api 'url'/);
    expect(transport).not.toHaveBeenCalled();
    expect(logger.getEntries().map((entry) => entry.event)).toEqual(["step_error"]);
  });
});

describe("audit output bound", () => {
  it("logs a small output unchanged", () => {
    const small = { status: 200, body: "ok" };
    expect(boundForLog(small)).toBe(small);
  });

  it("logs a large output as a marker with the original byte length and a bounded preview", async () => {
    const name = uniqueName();
    const huge = { body: "é".repeat(500_000) };
    const originalBytes = Buffer.byteLength(JSON.stringify(huge));
    const { executor, logger } = harness({ name, invoke: async () => huge });

    const result = await executor.execute(step(name), {});

    // The next step still receives the real output; only the record is bounded.
    expect(result).toEqual({ success: true, output: huge });
    const logged = logger.getEntries().find((entry) => entry.event === "step_end")!.output as {
      truncated: boolean;
      originalBytes: number;
      preview: string;
    };
    expect(logged).toMatchObject({ truncated: true, originalBytes });
    expect(Buffer.byteLength(logged.preview)).toBeLessThanOrEqual(MAX_LOGGED_OUTPUT_BYTES + 3);
    expect(JSON.stringify(logger.getEntries()).length).toBeLessThan(40_000);
  });

  it("leaves a value JSON cannot represent alone rather than throwing", () => {
    const fn = (): number => 1;
    expect(boundForLog(fn)).toBe(fn);
  });

  it("treats an output exactly at the limit as in bounds", () => {
    const filler = "x".repeat(MAX_LOGGED_OUTPUT_BYTES - JSON.stringify("").length);
    expect(boundForLog(filler)).toBe(filler);
    expect(boundForLog(`${filler}x`)).toMatchObject({ truncated: true });
  });
});
