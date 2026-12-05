/**
 * Step execution.
 *
 * Wraps each tool call in validation, retry and a circuit breaker, and records
 * the outcome. A step never throws: a failed tool is a result the agent has to
 * reason about, not an exception that unwinds the run.
 */

import { circuitBreaker, withRetry } from "../../shared/llmops.js";
import { DestinationError, ToolInputError } from "./errors.js";
import type {
  ExecutionContext,
  Executor,
  Logger,
  Step,
  StepResult,
  ToolRegistry,
} from "./types.js";

/**
 * Retry and breaker budget.
 *
 * Exposed as constructor options rather than hard-coded because the right values
 * are a deployment decision: a tool calling a flaky third-party API wants more
 * attempts than one hitting a local service, and an operator should be able to
 * tune that without a code change.
 */
export interface ExecutorOptions {
  maxAttempts?: number;
  baseDelayMs?: number;
  failureThreshold?: number;
  resetTimeoutMs?: number;
}

const DEFAULTS: Required<ExecutorOptions> = {
  maxAttempts: 3,
  baseDelayMs: 500,
  failureThreshold: 5,
  resetTimeoutMs: 30_000,
};

/**
 * Placeholder a plan uses to feed one step's output into the next.
 *
 * Without this the `previousResult` passed between steps was inert — the
 * executor received it and no tool could ever read it, so every "multi-step"
 * plan was really a sequence of independent one-step plans. A task like
 * "work out 15% of 2500, then search for that number" could not be expressed.
 */
export const PREVIOUS_RESULT_TOKEN = "{{previous}}";

/**
 * Whether a failed call may be replayed. Every tool is side-effect free except
 * http-api with a method other than GET/HEAD; the tool defaults to GET when no
 * method is given, so an absent method is replayable.
 */
function isReplayable(toolName: string, params: Record<string, unknown>): boolean {
  if (toolName !== "http-api") return true;
  const method = typeof params["method"] === "string" ? params["method"].toUpperCase() : "GET";
  return method === "GET" || method === "HEAD";
}

/** Whether an error reflects the tool's dependencies rather than the caller's input. */
const isInfrastructureFailure = (error: unknown): boolean => !(error instanceof ToolInputError);

/**
 * Whether an error is evidence the tool itself is unhealthy.
 *
 * Narrower than "worth retrying". An unreachable destination chosen by the
 * caller (`DestinationError`) is still retried, since a reset can be transient,
 * but it is not counted: the breaker is keyed by tool name and shared by every
 * tenant, so counting it would let five tasks aimed at a closed port or a
 * blackhole open `tool:http-api` for everyone. It is deliberately not keyed by
 * destination host instead, because the process-global breaker map would then
 * grow without bound with model-chosen names. The search provider is this
 * service's own dependency, so its failures keep counting.
 */
const countsTowardBreaker = (error: unknown): boolean =>
  isInfrastructureFailure(error) && !(error instanceof DestinationError);

/**
 * Largest slice of a previous output pasted into one parameter.
 *
 * Search or HTTP content is attacker-influenced. Bounding what can be pasted
 * keeps a hostile page from becoming an arbitrarily large query or body.
 */
export const MAX_SUBSTITUTION_CHARS = 1_000;

/**
 * Largest step output kept in the audit trail, in bytes of JSON.
 *
 * An http-api response can be 1 MiB, and the trail is returned in every
 * response and stored in `agent_runs.steps`. The step's real output still flows
 * to the next step; only the record of it is bounded.
 */
export const MAX_LOGGED_OUTPUT_BYTES = 8 * 1024;

/**
 * Bound an output for the audit trail, saying so when it was cut.
 *
 * The marker carries the original byte length so a reader can tell a small
 * truncation from a huge one.
 */
export function boundForLog(output: unknown): unknown {
  const rendered = JSON.stringify(output);
  if (rendered === undefined) return output;
  const bytes = Buffer.byteLength(rendered);
  if (bytes <= MAX_LOGGED_OUTPUT_BYTES) return output;
  return {
    truncated: true,
    originalBytes: bytes,
    preview: Buffer.from(rendered).subarray(0, MAX_LOGGED_OUTPUT_BYTES).toString("utf-8"),
  };
}

function validateStep(step: Step): string | null {
  if (typeof step.toolName !== "string" || step.toolName.length === 0) {
    return "Step missing toolName";
  }
  if (step.params === null || typeof step.params !== "object") return "Step missing params";
  if (typeof step.index !== "number") return "Step missing index";
  return null;
}

/** Render the previous step's output as a string suitable for interpolation. */
function renderPrevious(previous: unknown): string {
  if (previous === undefined || previous === null) return "";
  if (typeof previous === "string") return previous;
  // A calculator result is the common case and its bare number is what a
  // following step actually wants, rather than the whole wrapper object.
  if (typeof previous === "object" && "result" in previous) {
    const { result } = previous;
    if (typeof result === "number" || typeof result === "string") return String(result);
  }
  return JSON.stringify(previous);
}

/**
 * Parameters of `http-api` that decide where a request goes and how it is
 * framed. The previous step's output is content from a search result or a
 * remote server, so it may fill a body but never these.
 */
const NON_SUBSTITUTABLE: Record<string, readonly string[]> = {
  "http-api": ["url", "method", "headers"],
};

/** Substitute the previous-result token into any string parameter. */
export function resolveParams(
  params: Record<string, unknown>,
  context: ExecutionContext,
  toolName?: string,
): Record<string, unknown> {
  if (!JSON.stringify(params).includes(PREVIOUS_RESULT_TOKEN)) return params;

  for (const name of (toolName && NON_SUBSTITUTABLE[toolName]) || []) {
    if (JSON.stringify(params[name] ?? null).includes(PREVIOUS_RESULT_TOKEN)) {
      throw new ToolInputError(
        `${PREVIOUS_RESULT_TOKEN} is not allowed in ${toolName} '${name}': the previous ` +
          `step's output is untrusted content and may not choose where a request goes`,
      );
    }
  }

  const rendered = renderPrevious(context.previousResult);
  const replacement =
    rendered.length > MAX_SUBSTITUTION_CHARS ? rendered.slice(0, MAX_SUBSTITUTION_CHARS) : rendered;
  const substitute = (value: unknown): unknown => {
    if (typeof value === "string") return value.split(PREVIOUS_RESULT_TOKEN).join(replacement);
    if (Array.isArray(value)) return value.map(substitute);
    if (value !== null && typeof value === "object") {
      return Object.fromEntries(
        Object.entries(value as Record<string, unknown>).map(([key, nested]) => [
          key,
          substitute(nested),
        ]),
      );
    }
    return value;
  };

  return substitute(params) as Record<string, unknown>;
}

export class ToolExecutor implements Executor {
  private readonly budget: Required<ExecutorOptions>;

  constructor(
    private readonly registry: ToolRegistry,
    private readonly logger: Logger,
    options: ExecutorOptions = {},
  ) {
    this.budget = { ...DEFAULTS, ...options };
  }

  async execute(step: Step, context: ExecutionContext): Promise<StepResult> {
    const invalid = validateStep(step);
    if (invalid) {
      const error = `Invalid step: ${invalid}`;
      this.logger.log({
        event: "step_error",
        stepIndex: step.index,
        toolName: step.toolName,
        message: error,
      });
      return { success: false, error };
    }

    const tool = this.registry.get(step.toolName);
    if (!tool) {
      const error = `Tool not found: ${step.toolName}`;
      this.logger.log({
        event: "step_error",
        stepIndex: step.index,
        toolName: step.toolName,
        message: error,
      });
      return { success: false, error };
    }

    let params: Record<string, unknown>;
    try {
      params = resolveParams(step.params, context, step.toolName);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.logger.log({
        event: "step_error",
        stepIndex: step.index,
        toolName: step.toolName,
        message,
      });
      return { success: false, error: message };
    }
    this.logger.log({
      event: "step_start",
      stepIndex: step.index,
      toolName: step.toolName,
      input: params,
    });

    const startedAt = Date.now();
    try {
      const output = await circuitBreaker(
        `tool:${step.toolName}`,
        () =>
          withRetry(() => tool.invoke(params), {
            // A POST/PUT/PATCH/DELETE that timed out or was reset may already
            // have been applied remotely, so replaying it is not safe.
            maxAttempts: isReplayable(step.toolName, params) ? this.budget.maxAttempts : 1,
            baseDelayMs: this.budget.baseDelayMs,
            label: `tool:${step.toolName}`,
            // The same bad input fails the same way, so replaying it only delays
            // the answer.
            shouldRetry: isInfrastructureFailure,
          }),
        {
          failureThreshold: this.budget.failureThreshold,
          resetTimeoutMs: this.budget.resetTimeoutMs,
          // The breaker is shared by every caller of the tool, so one caller's
          // bad input, or a destination they pointed the tool at, must not be
          // able to open it for the rest.
          isFailure: countsTowardBreaker,
        },
      );

      // A tool that resolves with nothing has not done its job, and letting
      // that count as success means the next step builds on an empty value.
      if (output === undefined || output === null) {
        const error = `Tool '${step.toolName}' returned no output`;
        this.logger.log({
          event: "step_error",
          stepIndex: step.index,
          toolName: step.toolName,
          message: error,
          durationMs: Date.now() - startedAt,
        });
        return { success: false, error };
      }

      this.logger.log({
        event: "step_end",
        stepIndex: step.index,
        toolName: step.toolName,
        output: boundForLog(output),
        durationMs: Date.now() - startedAt,
      });
      return { success: true, output };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.logger.log({
        event: "step_error",
        stepIndex: step.index,
        toolName: step.toolName,
        message,
        durationMs: Date.now() - startedAt,
      });
      return { success: false, error: message };
    }
  }
}
