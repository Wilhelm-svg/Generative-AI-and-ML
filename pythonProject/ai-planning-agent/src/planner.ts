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

/**
 * Shape of one parameter. `string` carries a length cap (and optionally an
 * enum); `headers` and `body` are the structured http-api parameters, whose
 * contents the tool validates again at call time.
 */
type ParamSpec =
  | { kind: "string"; maxLength: number; oneOf?: readonly string[] }
  | { kind: "headers" }
  | { kind: "body" };

interface ToolContract {
  required: string[];
  /** Every parameter the tool accepts. Anything else rejects the plan. */
  params: Record<string, ParamSpec>;
}

const HTTP_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"] as const;

/** Caps are generous for real use and tight enough to bound what a plan can carry. */
const MAX_URL_LENGTH = 2_048;
const MAX_PLAN_HEADERS = 20;
const MAX_PLAN_BODY_CHARS = 8 * 1024;

/**
 * Tools the planner is allowed to reference, and the parameters each accepts.
 *
 * A closed schema (no additional parameters): a parameter the tool does not
 * define is either a model mistake or an attempt to smuggle one in, and
 * silently dropping it hides which.
 */
export const TOOL_CONTRACTS: Record<string, ToolContract> = {
  search: { required: ["query"], params: { query: { kind: "string", maxLength: 500 } } },
  calculator: {
    required: ["expression"],
    // Matches the calculator's own 200-character ceiling.
    params: { expression: { kind: "string", maxLength: 200 } },
  },
  "http-api": {
    required: ["url"],
    params: {
      url: { kind: "string", maxLength: MAX_URL_LENGTH },
      method: { kind: "string", maxLength: 16, oneOf: HTTP_METHODS },
      headers: { kind: "headers" },
      body: { kind: "body" },
    },
  },
};

export const MAX_STEPS = 4;

/** Type and size check for one parameter; returns a description of the fault, or null. */
function paramFault(spec: ParamSpec, value: unknown): string | null {
  if (spec.kind === "string") {
    if (typeof value !== "string") return "must be a string";
    if (value.length > spec.maxLength) return `exceeds ${spec.maxLength} characters`;
    // Case-insensitive because the tool upper-cases the method itself.
    if (spec.oneOf && !spec.oneOf.includes(value.toUpperCase())) {
      return `must be one of: ${spec.oneOf.join(", ")}`;
    }
    return null;
  }
  if (spec.kind === "headers") {
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
      return "must be an object of string values";
    }
    const entries = Object.entries(value);
    if (entries.length > MAX_PLAN_HEADERS) return `has more than ${MAX_PLAN_HEADERS} entries`;
    if (entries.some(([, header]) => typeof header !== "string")) return "must have string values";
    return null;
  }
  // body
  if (value === null || (typeof value !== "string" && typeof value !== "object")) {
    return "must be a string, object or array";
  }
  const size = typeof value === "string" ? value.length : JSON.stringify(value).length;
  return size > MAX_PLAN_BODY_CHARS ? `exceeds ${MAX_PLAN_BODY_CHARS} characters` : null;
}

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
- "http-api" — params: {"url": string, "method": string, "body"?: object}. Fetch a URL. "method" is one of GET, POST, PUT, PATCH, DELETE, HEAD.

Rules:
- Use only the parameters listed for the tool; any other parameter makes the plan invalid.
- {{previous}} may not be used in "url" or "method" of an http-api step.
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
    const contract = TOOL_CONTRACTS[step.toolName];
    for (const required of contract.required) {
      const value = params[required];
      if (typeof value !== "string" || value.trim().length === 0) {
        throw new HttpError(
          502,
          "invalid_plan",
          `Step ${position} (${step.toolName}) is missing required param '${required}'`,
        );
      }
    }

    // Closed schema: reject what the tool does not define, then type- and
    // size-check what it does. Previously an array `method` was accepted and
    // silently became GET.
    for (const [name, value] of Object.entries(params)) {
      const spec = Object.hasOwn(contract.params, name) ? contract.params[name] : undefined;
      if (!spec) {
        throw new HttpError(
          502,
          "invalid_plan",
          `Step ${position} (${step.toolName}) has unexpected param '${name.slice(0, 40)}'; ` +
            `allowed: ${Object.keys(contract.params).join(", ")}`,
        );
      }
      const fault = paramFault(spec, value);
      if (fault) {
        throw new HttpError(
          502,
          "invalid_plan",
          `Step ${position} (${step.toolName}) param '${name}' ${fault}`,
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
