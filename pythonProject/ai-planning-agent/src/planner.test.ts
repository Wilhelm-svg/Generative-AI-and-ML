import { beforeEach, describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";

const groqChatWithUsage = vi.fn();
vi.mock("./groq.js", () => ({
  groqChatWithUsage: (...args: unknown[]) => groqChatWithUsage(...args),
}));

const { LLMPlanner, MAX_STEPS, StubPlanner, TOOL_CONTRACTS, validatePlan } =
  await import("./planner.js");
const { HttpError } = await import("./errors.js");

beforeEach(() => {
  groqChatWithUsage.mockReset();
});

const validStep = {
  index: 0,
  toolName: "calculator",
  params: { expression: "2+2" },
  description: "add",
};

/**
 * `validatePlan` is the boundary where model output stops being trusted. Every
 * malformed shape below is something a model will eventually emit, and each one
 * would otherwise reach the executor as a confusing tool error or a step that
 * calls a tool with the wrong arguments.
 */
describe("validatePlan", () => {
  it("accepts a well-formed plan and normalises indices", () => {
    // Indices are reassigned from position rather than trusted: the executor
    // reports which step failed using them.
    const steps = validatePlan({
      steps: [
        { ...validStep, index: 7 },
        { index: 99, toolName: "search", params: { query: "x" }, description: "" },
      ],
    });

    expect(steps.map((step) => step.index)).toEqual([0, 1]);
    expect(steps[0].toolName).toBe("calculator");
  });

  it("defaults a missing description rather than failing", () => {
    // Cosmetic field; rejecting a plan over it would be needlessly brittle.
    const [step] = validatePlan({
      steps: [{ index: 0, toolName: "search", params: { query: "x" } }],
    });
    expect(step.description).toBe("");
  });

  it("rejects a non-object, or a plan with no steps", () => {
    for (const candidate of [null, "steps", 42, [], {}, { steps: [] }, { steps: "nope" }]) {
      expect(() => validatePlan(candidate)).toThrow(HttpError);
    }
  });

  it("rejects more steps than the limit", () => {
    const steps = Array.from({ length: MAX_STEPS + 1 }, () => validStep);
    expect(() => validatePlan({ steps })).toThrow(new RegExp(`limit is ${MAX_STEPS}`));
  });

  it("rejects an unknown tool and names the valid ones", () => {
    expect(() => validatePlan({ steps: [{ ...validStep, toolName: "shell" }] })).toThrow(
      /unknown tool 'shell'/,
    );
    // The message has to list the alternatives, or the operator is left guessing.
    expect(() => validatePlan({ steps: [{ ...validStep, toolName: "shell" }] })).toThrow(
      /calculator/,
    );
  });

  it("rejects a step with no params object", () => {
    for (const params of [undefined, null, "x", []]) {
      expect(() => validatePlan({ steps: [{ ...validStep, params }] })).toThrow(/no params object/);
    }
  });

  it("requires each tool's own mandatory parameter", () => {
    // Catching this here turns an opaque tool error into a precise statement
    // about which step the model got wrong.
    expect(() => validatePlan({ steps: [{ ...validStep, params: { wrong: "1+1" } }] })).toThrow(
      /missing required param 'expression'/,
    );
    expect(() =>
      validatePlan({ steps: [{ index: 0, toolName: "search", params: {}, description: "" }] }),
    ).toThrow(/missing required param 'query'/);
    expect(() =>
      validatePlan({ steps: [{ index: 0, toolName: "http-api", params: {}, description: "" }] }),
    ).toThrow(/missing required param 'url'/);
  });

  it("rejects a blank or non-string required parameter", () => {
    for (const expression of ["", "   ", 42, null]) {
      expect(() => validatePlan({ steps: [{ ...validStep, params: { expression } }] })).toThrow(
        /missing required param/,
      );
    }
  });

  it("reports the position of the offending step", () => {
    expect(() => validatePlan({ steps: [validStep, { ...validStep, toolName: "nope" }] })).toThrow(
      /Step 1/,
    );
  });

  it("classifies every failure as 502, not 500", () => {
    // A malformed plan is an upstream fault: the provider returned something
    // unusable. 500 would suggest a defect in this service.
    try {
      validatePlan({ steps: [{ ...validStep, toolName: "nope" }] });
      expect.unreachable("should have thrown");
    } catch (error) {
      expect(error).toBeInstanceOf(HttpError);
      expect((error as InstanceType<typeof HttpError>).status).toBe(502);
      expect((error as InstanceType<typeof HttpError>).code).toBe("invalid_plan");
    }
  });

  it("never returns a step naming a tool outside the registry contract", () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.record({
            toolName: fc.oneof(
              fc.constantFrom(...Object.keys(TOOL_CONTRACTS)),
              fc.string({ maxLength: 12 }),
            ),
            params: fc.constant({ expression: "1+1", query: "q", url: "https://example.com" }),
          }),
          { minLength: 1, maxLength: MAX_STEPS },
        ),
        (steps) => {
          let result;
          try {
            result = validatePlan({ steps });
          } catch {
            return true; // rejecting is always acceptable
          }
          // If it accepted, every tool must be one the executor can resolve.
          return result.every((step) => step.toolName in TOOL_CONTRACTS);
        },
      ),
      { numRuns: 200 },
    );
  });
});

describe("LLMPlanner", () => {
  function respond(plan: unknown, usage = { tokensIn: 40, tokensOut: 12 }): void {
    groqChatWithUsage.mockResolvedValue({
      content: JSON.stringify(plan),
      ...usage,
      model: "openai/gpt-oss-120b",
    });
  }

  it("requests provider-guaranteed JSON", async () => {
    // This replaced a cascade of four regexes that tried to recover an object
    // from prose. Structural validity is the provider's job.
    respond({ steps: [validStep] });
    await new LLMPlanner("key").plan("add two numbers");

    const [, , , options] = groqChatWithUsage.mock.calls[0] as [
      string,
      string,
      string,
      { json: boolean },
    ];
    expect(options.json).toBe(true);
  });

  it("passes the task through and returns usage for cost attribution", async () => {
    respond({ steps: [validStep] });
    const plan = await new LLMPlanner("key", { model: "openai/gpt-oss-20b" }).plan("add 2 and 2");

    const [, userMessage, apiKey, options] = groqChatWithUsage.mock.calls[0] as [
      string,
      string,
      string,
      { model?: string },
    ];
    expect(userMessage).toContain("add 2 and 2");
    expect(apiKey).toBe("key");
    expect(options.model).toBe("openai/gpt-oss-20b");
    expect(plan).toMatchObject({ tokensIn: 40, tokensOut: 12, model: "openai/gpt-oss-120b" });
  });

  it("rejects an empty task without calling the model", async () => {
    await expect(new LLMPlanner("key").plan("   ")).rejects.toThrow(/non-empty/);
    expect(groqChatWithUsage).not.toHaveBeenCalled();
  });

  it("reports unparsable output as an upstream fault", async () => {
    groqChatWithUsage.mockResolvedValue({
      content: "I'd be happy to help with that!",
      tokensIn: 1,
      tokensOut: 1,
      model: "m",
    });

    await expect(new LLMPlanner("key").plan("task")).rejects.toMatchObject({
      status: 502,
      code: "invalid_plan",
    });
  });

  it("propagates a validation failure rather than substituting a fallback plan", async () => {
    // Silently running an unrelated plan would be worse than returning the
    // error: the caller would receive a confident answer to a different task.
    respond({ steps: [{ ...validStep, toolName: "rm -rf" }] });
    await expect(new LLMPlanner("key").plan("task")).rejects.toThrow(/unknown tool/);
  });

  it("instructs the model to route arithmetic to the calculator", async () => {
    // The failure this guards against is the model answering "15% of 2500" from
    // its own weights — a plausible number with no computation behind it.
    respond({ steps: [validStep] });
    await new LLMPlanner("key").plan("what is 15% of 2500");

    const [systemPrompt] = groqChatWithUsage.mock.calls[0] as [string];
    expect(systemPrompt).toMatch(/ARITHMETIC/);
    expect(systemPrompt).toMatch(/never compute a result yourself/);
    // And it must document the chaining token, or the model will never emit it.
    expect(systemPrompt).toContain("{{previous}}");
  });
});

describe("StubPlanner", () => {
  it("rejects an empty task", async () => {
    await expect(new StubPlanner().plan("")).rejects.toThrow(/non-empty/);
    await expect(new StubPlanner().plan("   ")).rejects.toThrow(/non-empty/);
  });

  it("produces a plan that passes the real validator", async () => {
    // Guards against the stub drifting from the contract it stands in for.
    const plan = await new StubPlanner().plan("anything");
    expect(() => validatePlan(plan)).not.toThrow();
  });

  it("indexes steps from zero", async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.string({ minLength: 1, maxLength: 80 }).filter((task) => task.trim().length > 0),
        async (task) => {
          const plan = await new StubPlanner().plan(task);
          return plan.steps.every((step, position) => step.index === position);
        },
      ),
      { numRuns: 100 },
    );
  });
});

describe("validatePlan rejects a steps array of non-objects", () => {
  /**
   * `{"steps": ["add the numbers"]}` is one of the most common shapes a model
   * emits when it drifts from the schema: the right key, but plain strings where
   * step objects belong. Reading `.toolName` off a string yields undefined, so
   * without this check the failure surfaces much later as "unknown tool
   * 'undefined'", which points at the executor instead of the planner.
   */
  const cases: { why: string; step: unknown }[] = [
    { why: "a bare instruction string", step: "add the numbers" },
    { why: "null", step: null },
    { why: "a number", step: 1 },
    { why: "a boolean", step: true },
    { why: "a nested array", step: ["calculator", "2+2"] },
  ];

  for (const { why, step } of cases) {
    it(`rejects ${why} with the offending position`, () => {
      const thrown = (() => {
        try {
          validatePlan({ steps: [validStep, step] });
          return null;
        } catch (error) {
          return error;
        }
      })();

      expect(thrown).toBeInstanceOf(HttpError);
      expect(thrown).toMatchObject({ status: 502, code: "invalid_plan" });
      // The position matters: a plan can be long and only one step is wrong.
      expect((thrown as Error).message).toMatch(/Step 1 is not an object/);
    });
  }

  it("diagnoses an array step by shape, not as a missing tool name", () => {
    // Arrays are objects to `typeof`, so without an explicit `Array.isArray`
    // check this shape reaches the tool lookup and is reported as "unknown tool
    // 'undefined'" — which sends the reader to the tool registry rather than to
    // the plan the model produced.
    expect(() => validatePlan({ steps: [[]] })).toThrow(/Step 0 is not an object/);
    expect(() => validatePlan({ steps: [["calculator", "2+2"]] })).toThrow(
      /Step 0 is not an object/,
    );
  });
});

describe("validatePlan parameter schema", () => {
  const plan = (toolName: string, params: unknown): unknown => ({
    steps: [{ index: 0, toolName, params, description: "" }],
  });
  const rejects = (toolName: string, params: unknown, message: RegExp): void => {
    let error: unknown;
    try {
      validatePlan(plan(toolName, params));
    } catch (caught) {
      error = caught;
    }
    expect(error).toBeInstanceOf(HttpError);
    expect(error).toMatchObject({ status: 502, code: "invalid_plan" });
    expect((error as Error).message).toMatch(message);
  };

  it("rejects a parameter the tool does not define, for every tool", () => {
    rejects("calculator", { expression: "1+1", mode: "fast" }, /unexpected param 'mode'/);
    rejects("search", { query: "x", limit: 10 }, /unexpected param 'limit'/);
    rejects(
      "http-api",
      { url: "https://a.example", proxy: "http://p" },
      /unexpected param 'proxy'/,
    );
    // Names the allowed set, so the model's mistake is visible in the audit row.
    rejects("search", { query: "x", extra: 1 }, /allowed: query/);
  });

  it("does not treat inherited names as defined parameters", () => {
    rejects("search", { query: "x", constructor: "y" }, /unexpected param 'constructor'/);
    rejects("search", JSON.parse('{"query":"x","__proto__":"y"}'), /unexpected param '__proto__'/);
  });

  it("rejects a wrongly typed parameter instead of coercing it", () => {
    // An array `method` used to be accepted and silently became GET.
    rejects(
      "http-api",
      { url: "https://a.example", method: ["POST"] },
      /param 'method' must be a string/,
    );
    rejects("http-api", { url: "https://a.example", method: 5 }, /param 'method' must be a string/);
    rejects("search", { query: ["a", "b"] }, /missing required param 'query'/);
    rejects(
      "http-api",
      { url: "https://a.example", headers: "X: y" },
      /param 'headers' must be an object/,
    );
    rejects(
      "http-api",
      { url: "https://a.example", headers: [1] },
      /param 'headers' must be an object/,
    );
    rejects(
      "http-api",
      { url: "https://a.example", headers: { A: 1 } },
      /param 'headers' must have string values/,
    );
    rejects(
      "http-api",
      { url: "https://a.example", body: 7 },
      /param 'body' must be a string, object or array/,
    );
    rejects("http-api", { url: "https://a.example", body: null }, /param 'body' must be/);
  });

  it("enforces the method enum, case-insensitively", () => {
    rejects("http-api", { url: "https://a.example", method: "TRACE" }, /must be one of: GET, POST/);
    rejects("http-api", { url: "https://a.example", method: "CONNECT" }, /must be one of/);
    rejects("http-api", { url: "https://a.example", method: "" }, /must be one of/);
    for (const method of ["GET", "post", "Put", "PATCH", "DELETE", "HEAD"]) {
      const [step] = validatePlan(plan("http-api", { url: "https://a.example", method }));
      // The value is passed through as the model wrote it; the tool upper-cases.
      expect(step.params.method).toBe(method);
    }
  });

  it("caps parameter lengths", () => {
    rejects("calculator", { expression: "1".repeat(201) }, /param 'expression' exceeds 200/);
    rejects("search", { query: "q".repeat(501) }, /param 'query' exceeds 500/);
    rejects(
      "http-api",
      { url: `https://a.example/${"p".repeat(2_048)}` },
      /param 'url' exceeds 2048/,
    );
    rejects(
      "http-api",
      { url: "https://a.example", body: "b".repeat(8 * 1024 + 1) },
      /param 'body' exceeds/,
    );
    rejects(
      "http-api",
      { url: "https://a.example", body: { text: "b".repeat(8 * 1024) } },
      /param 'body' exceeds/,
    );
    const many = Object.fromEntries(Array.from({ length: 21 }, (_, i) => [`H${i}`, "v"]));
    rejects("http-api", { url: "https://a.example", headers: many }, /more than 20 entries/);

    expect(() => validatePlan(plan("calculator", { expression: "1".repeat(200) }))).not.toThrow();
    expect(() => validatePlan(plan("search", { query: "q".repeat(500) }))).not.toThrow();
  });

  it("accepts every optional http-api parameter in its valid form", () => {
    const params = {
      url: "https://a.example/x",
      method: "POST",
      headers: { Authorization: "Bearer t" },
      body: { a: [1, 2] },
    };
    expect(validatePlan(plan("http-api", params))[0].params).toEqual(params);
    expect(validatePlan(plan("http-api", { url: "https://a.example", body: "raw" }))).toHaveLength(
      1,
    );
  });

  it("still accepts the {{previous}} token in a body or query", () => {
    expect(() => validatePlan(plan("search", { query: "{{previous}}" }))).not.toThrow();
  });

  it("describes the schema to the model", async () => {
    groqChatWithUsage.mockResolvedValue({
      content: JSON.stringify(plan("calculator", { expression: "1+1" })),
      tokensIn: 1,
      tokensOut: 1,
      model: "m",
    });
    await new LLMPlanner("key").plan("x");
    const systemPrompt = groqChatWithUsage.mock.calls[0][0] as string;
    expect(systemPrompt).toContain("GET, POST, PUT, PATCH, DELETE, HEAD");
    expect(systemPrompt).toMatch(/only the parameters listed/);
  });
});
