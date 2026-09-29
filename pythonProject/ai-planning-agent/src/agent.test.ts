import { beforeEach, describe, expect, it, vi } from "vitest";
import * as fc from "fast-check";
import { PlanningAgent } from "./agent.js";
import { ToolExecutor } from "./executor.js";
import { InMemoryLogger } from "./logger.js";
import { StubPlanner } from "./planner.js";
import { InMemoryToolRegistry } from "./toolRegistry.js";
import { resetCircuit } from "../../shared/llmops.js";
import type { Plan, Planner, Step, Tool } from "./types.js";

const okTool = (name: string, output: unknown = "ok"): Tool => ({
  name,
  invoke: async () => output,
});

/** Real backoff would dominate the suite; the delay itself is not under test. */
const FAST = { baseDelayMs: 1 };

function build(
  steps: Step[],
  tools: Tool[],
  usage?: { tokensIn: number; tokensOut: number; model: string },
): { agent: PlanningAgent; logger: InMemoryLogger } {
  const logger = new InMemoryLogger();
  const registry = new InMemoryToolRegistry();
  for (const tool of tools) registry.register(tool);
  const planner: Planner = { plan: async () => ({ steps, ...(usage ?? {}) }) as Plan };
  return {
    agent: new PlanningAgent(planner, new ToolExecutor(registry, logger, FAST), logger),
    logger,
  };
}

const step = (index: number, toolName: string, params: Record<string, unknown> = {}): Step => ({
  index,
  toolName,
  params,
  description: `step ${index}`,
});

beforeEach(() => {
  resetCircuit();
});

describe("planning failure", () => {
  it("returns the planner's error without executing anything", async () => {
    const invoke = vi.fn();
    const logger = new InMemoryLogger();
    const registry = new InMemoryToolRegistry();
    registry.register({ name: "any", invoke });
    const planner: Planner = { plan: () => Promise.reject(new Error("no plan for you")) };

    const result = await new PlanningAgent(
      planner,
      new ToolExecutor(registry, logger, FAST),
      logger,
    ).run("task");

    expect(result).toMatchObject({ success: false, error: "no plan for you", plannedSteps: 0 });
    expect(invoke).not.toHaveBeenCalled();
    // The failure has to appear in the audit trail, not only in the return value.
    expect(result.logs.at(-1)).toMatchObject({ event: "summary" });
    expect(result.logs.at(-1)?.message).toMatch(/Planning failed/);
  });

  it("stringifies a non-Error rejection", async () => {
    const logger = new InMemoryLogger();
    const planner: Planner = { plan: () => Promise.reject("plain string") };
    const result = await new PlanningAgent(
      planner,
      new ToolExecutor(new InMemoryToolRegistry(), logger),
      logger,
    ).run("task");

    expect(result.error).toBe("plain string");
  });
});

describe("successful runs", () => {
  it("logs the plan before the first step starts", async () => {
    const { agent } = build([step(0, "a")], [okTool("a")]);
    const result = await agent.run("task");

    const planIndex = result.logs.findIndex((entry) => entry.event === "plan");
    const firstStart = result.logs.findIndex((entry) => entry.event === "step_start");
    expect(planIndex).toBe(0);
    expect(planIndex).toBeLessThan(firstStart);
  });

  it("executes steps in index order", async () => {
    const order: number[] = [];
    const tools = [0, 1, 2].map((index) => ({
      name: `t${index}`,
      invoke: async () => {
        order.push(index);
        return `r${index}`;
      },
    }));

    const { agent } = build([step(0, "t0"), step(1, "t1"), step(2, "t2")], tools);
    const result = await agent.run("task");

    expect(result.success).toBe(true);
    expect(order).toEqual([0, 1, 2]);
    expect(result.plannedSteps).toBe(3);
  });

  it("feeds each step's output to the next", async () => {
    // The chaining that `previousResult` exists for. Before the substitution was
    // implemented this value was inert and multi-step plans were really just
    // sequences of independent one-step plans.
    const seen: unknown[] = [];
    const tools: Tool[] = [
      { name: "first", invoke: async () => ({ expression: "2500*0.15", result: 375 }) },
      {
        name: "second",
        invoke: async (params) => {
          seen.push(params.query);
          return "done";
        },
      },
    ];

    const { agent } = build(
      [step(0, "first"), step(1, "second", { query: "{{previous}}" })],
      tools,
    );
    const result = await agent.run("chain them");

    expect(result.success).toBe(true);
    expect(seen).toEqual(["375"]);
  });

  it("reports planning token usage so the caller can attribute cost", async () => {
    const { agent } = build([step(0, "a")], [okTool("a")], {
      tokensIn: 120,
      tokensOut: 30,
      model: "openai/gpt-oss-120b",
    });

    const result = await agent.run("task");

    expect(result.usage).toEqual({
      tokensIn: 120,
      tokensOut: 30,
      model: "openai/gpt-oss-120b",
    });
  });

  it("omits usage entirely when the plan came from a stub", async () => {
    // An absent field is honest; zeros would look like a free model call.
    const { agent } = build([step(0, "a")], [okTool("a")]);
    expect((await agent.run("task")).usage).toBeUndefined();
  });

  it("bounds the summary so a large tool output cannot bloat every response", async () => {
    const { agent } = build([step(0, "big")], [okTool("big", "x".repeat(5_000))]);
    const result = await agent.run("task");

    expect(result.summary).toMatch(/truncated/);
    expect(result.summary!.length).toBeLessThan(700);
  });
});

describe("failure handling", () => {
  it("stops at the failed step and reports its index", async () => {
    const executed: number[] = [];
    const tools: Tool[] = [
      {
        name: "ok",
        invoke: async (params) => {
          executed.push(params.idx as number);
          return "fine";
        },
      },
      { name: "bad", invoke: () => Promise.reject(new Error("intentional")) },
    ];

    const { agent } = build(
      [step(0, "ok", { idx: 0 }), step(1, "bad"), step(2, "ok", { idx: 2 })],
      tools,
    );
    const result = await agent.run("task");

    expect(result).toMatchObject({ success: false, failedStep: 1, plannedSteps: 3 });
    expect(result.error).toMatch(/intentional/);
    // Step 2 must never run.
    expect(executed).toEqual([0]);
  });

  it("names the failing tool in the summary", async () => {
    const { agent } = build(
      [step(0, "bad")],
      [{ name: "bad", invoke: () => Promise.reject(new Error("upstream 500")) }],
    );
    const result = await agent.run("task");

    expect(result.logs.at(-1)?.message).toMatch(/Failed at step 0 \(bad\)/);
  });

  it("still reports usage when execution fails after a successful plan", async () => {
    // The planning tokens were spent regardless, so omitting them would
    // under-report cost for exactly the runs that went wrong.
    const { agent } = build(
      [step(0, "bad")],
      [{ name: "bad", invoke: () => Promise.reject(new Error("nope")) }],
      { tokensIn: 50, tokensOut: 10, model: "m" },
    );

    const result = await agent.run("task");

    expect(result.success).toBe(false);
    expect(result.usage).toEqual({ tokensIn: 50, tokensOut: 10, model: "m" });
  });
});

describe("audit trail invariants", () => {
  it("every entry carries an ISO 8601 timestamp and an event", async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.string({ minLength: 1, maxLength: 50 }).filter((task) => task.trim().length > 0),
        async (task) => {
          const logger = new InMemoryLogger();
          const registry = new InMemoryToolRegistry();
          registry.register(okTool("search", { results: [] }));
          registry.register(okTool("calculator", { expression: "1+1", result: 2 }));
          const agent = new PlanningAgent(
            new StubPlanner(),
            new ToolExecutor(registry, logger, FAST),
            logger,
          );

          const result = await agent.run(task);
          return (
            result.success &&
            result.logs.length > 0 &&
            result.logs.every(
              (entry) =>
                typeof entry.event === "string" &&
                entry.event.length > 0 &&
                /^\d{4}-\d{2}-\d{2}T/.test(entry.timestamp),
            )
          );
        },
      ),
      { numRuns: 30 },
    );
  });

  it("pairs every step_start with a step_end or step_error", async () => {
    const { agent } = build(
      [step(0, "ok"), step(1, "bad")],
      [okTool("ok"), { name: "bad", invoke: () => Promise.reject(new Error("x")) }],
    );
    const result = await agent.run("task");

    const starts = result.logs.filter((entry) => entry.event === "step_start").length;
    const finishes = result.logs.filter(
      (entry) => entry.event === "step_end" || entry.event === "step_error",
    ).length;
    // An unpaired start means a step vanished without a recorded outcome.
    expect(finishes).toBe(starts);
  });

  it("returns a copy of the trail, so a caller cannot rewrite history", async () => {
    const { agent, logger } = build([step(0, "a")], [okTool("a")]);
    const result = await agent.run("task");

    result.logs.push({ timestamp: "forged", event: "summary", message: "injected" });
    expect(logger.getEntries().some((entry) => entry.message === "injected")).toBe(false);
  });
});
