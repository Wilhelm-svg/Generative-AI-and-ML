/**
 * Task decomposition.
 *
 * The planner's only job is to turn a task into a validated list of steps. It
 * does not execute anything, and it refuses to emit a plan it cannot vouch for:
 * an unvalidated plan becomes an executor crash or, worse, a step that calls a
 * tool with the wrong shape of arguments and reports a confident wrong answer.
 */

import { groqChatWithUsage, type ChatOptions } from "./groq.js";
import { HttpError } from "./errors.js";
import type { Plan, Planner, Step } from "./types.js";

/** Tools the planner is allowed to reference, and the parameter each requires. */
export const TOOL_CONTRACTS: Record<string, { required: string[] }> = {
  search: { required: ["query"] },
  calculator: { required: ["expression"] },
  "http-api": { required: ["url"] },
};

export const MAX_STEPS = 4;

/**
 * The prompt is deliberately blunt about arithmetic.
 *
 * Left to itself the model answers "what is 15% of 2500?" from its own weights
 * and skips the calculator, which is exactly the failure mode a tool-using
 * agent exists to prevent — it produces a plausible number with no computation
 * behind it. Naming the rule explicitly is what fixes it; politely listing the
 * calculator among the available tools does not.
 */
const SYSTEM_PROMPT = `You are a task planner. Decompose the user's task into an ordered list of steps, each using exactly one tool.

Respond with a single JSON object of this shape:
{"steps":[{"index":0,"toolName":"calculator","params":{"expression":"2+2"},"description":"Calculate 2 + 2"}]}

Available tools and their required parameters:
- "calculator" — params: {"expression": string}. Arithmetic only: + - * / ( ) % ^
- "search" — params: {"query": string}. Web lookup for facts or current information.
- "http-api" — params: {"url": string, "method": string, "body"?: object}. Fetch a URL.

Rules:
- Use between 1 and ${MAX_STEPS} steps. Prefer the fewest that answer the task.
- "index" starts at 0 and increases by 1.
- "toolName" must be exactly one of: calculator, search, http-api.
- "params" must contain the required parameter for the chosen tool.
- To use the previous step's output inside a later step, write the literal token {{previous}} in a string parameter. It is replaced with that output before the tool runs.

Example of chaining:
Task: "Work out 15% of 2500, then search for that number"
{"steps":[{"index":0,"toolName":"calculator","params":{"expression":"2500*0.15"},"description":"Compute 15 percent of 2500"},{"index":1,"toolName":"search","params":{"query":"{{previous}}"},"description":"Search for the computed value"}]}

ARITHMETIC: never compute a result yourself and never search for it. Any calculation, however simple, must be a "calculator" step with the expression in "params.expression". Do not put the answer in "description".

Examples:
Task: "What is 15% of 2500?"
{"steps":[{"index":0,"toolName":"calculator","params":{"expression":"2500*0.15"},"description":"Compute 15 percent of 2500"}]}

Task: "Find the latest Node.js LTS version"
{"steps":[{"index":0,"toolName":"search","params":{"query":"latest Node.js LTS version"},"description":"Look up the current LTS release"}]}

Task: "Fetch https://example.com/data.json"
{"steps":[{"index":0,"toolName":"http-api","params":{"url":"https://example.com/data.json","method":"GET"},"description":"Fetch the JSON document"}]}`;

export interface PlanWithUsage extends Plan {
  tokensIn: number;
  tokensOut: number;
  model: string;
}

/**
 * Validate and normalise a decoded plan.
 *
 * Exported because this is the boundary where model output stops being trusted,
 * and that boundary deserves direct tests rather than only being exercised
 * through a live model call.
 */
export function validatePlan(candidate: unknown): Step[] {
  if (candidate === null || typeof candidate !== "object") {
    throw new HttpError(502, "invalid_plan", "Planner did not return a JSON object");
  }

  const steps = (candidate as { steps?: unknown }).steps;
  if (!Array.isArray(steps) || steps.length === 0) {
    throw new HttpError(502, "invalid_plan", "Planner returned a plan with no steps");
  }
  if (steps.length > MAX_STEPS) {
    throw new HttpError(
      502,
      "invalid_plan",
      `Planner returned ${steps.length} steps; the limit is ${MAX_STEPS}`,
    );
  }

  return steps.map((raw, position) => {
    // `Array.isArray` is checked separately because `typeof [] === "object"`.
    // Without it, `steps: [["calculator", "2+2"]]` — a shape models do emit —
    // reaches the tool lookup and is reported as "unknown tool 'undefined'",
    // which points the reader at the tool registry instead of the plan shape.
    if (raw === null || typeof raw !== "object" || Array.isArray(raw)) {
      throw new HttpError(502, "invalid_plan", `Step ${position} is not an object`);
    }
    const step = raw as Partial<Step>;

    if (typeof step.toolName !== "string" || !(step.toolName in TOOL_CONTRACTS)) {
      throw new HttpError(
        502,
        "invalid_plan",
        `Step ${position} names unknown tool '${String(step.toolName)}'; ` +
          `expected one of: ${Object.keys(TOOL_CONTRACTS).join(", ")}`,
      );
    }
    if (step.params === null || typeof step.params !== "object" || Array.isArray(step.params)) {
      throw new HttpError(502, "invalid_plan", `Step ${position} has no params object`);
    }

    // Catching a missing parameter here turns an opaque tool error into a
    // precise statement about which step the model got wrong.
    const params: Record<string, unknown> = step.params;
    for (const required of TOOL_CONTRACTS[step.toolName].required) {
      const value = params[required];
      if (typeof value !== "string" || value.trim().length === 0) {
        throw new HttpError(
          502,
          "invalid_plan",
          `Step ${position} (${step.toolName}) is missing required param '${required}'`,
        );
      }
    }

    return {
      // Indices are reassigned from position rather than trusted: the executor
      // relies on them to report which step failed.
      index: position,
      toolName: step.toolName,
      params,
      description: typeof step.description === "string" ? step.description : "",
    };
  });
}

export class LLMPlanner implements Planner {
  constructor(
    private readonly apiKey: string,
    private readonly options: ChatOptions = {},
  ) {}

  async plan(task: string): Promise<PlanWithUsage> {
    if (!task.trim()) throw new Error("Task must be a non-empty string");

    // `json: true` asks the provider to guarantee syntactically valid JSON,
    // which replaced a cascade of four regexes that tried to recover an object
    // from prose. Structural validity is the provider's problem; semantic
    // validity is still ours, below.
    const result = await groqChatWithUsage(SYSTEM_PROMPT, `Task: ${task}`, this.apiKey, {
      ...this.options,
      json: true,
    });

    let decoded: unknown;
    try {
      decoded = JSON.parse(result.content);
    } catch {
      throw new HttpError(
        502,
        "invalid_plan",
        "Planner response was not valid JSON despite requesting JSON output",
      );
    }

    return {
      steps: validatePlan(decoded),
      tokensIn: result.tokensIn,
      tokensOut: result.tokensOut,
      model: result.model,
    };
  }
}

/**
 * Fixed two-step plan, for exercising the agent without a model call.
 *
 * Used by the test suite and by the offline demo path; it is not a fallback for
 * a failed planner, because silently substituting an unrelated plan for the
 * user's task would be worse than returning the error.
 */
export class StubPlanner implements Planner {
  // Async to satisfy the Planner contract; there is nothing to await.
  // eslint-disable-next-line @typescript-eslint/require-await
  async plan(task: string): Promise<Plan> {
    if (!task.trim()) throw new Error("Task must be a non-empty string");
    return {
      steps: [
        { index: 0, toolName: "search", params: { query: task }, description: `Search: ${task}` },
        {
          index: 1,
          toolName: "calculator",
          params: { expression: "1+1" },
          description: "Trivial calculation",
        },
      ],
    };
  }
}
