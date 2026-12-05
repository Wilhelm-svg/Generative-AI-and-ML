/**
 * Agent loop: plan, then execute each step in order, stopping at the first
 * failure.
 *
 * Deliberately linear. There is no self-correction or replanning — a failed step
 * ends the run with the step index and the tool's own error, rather than the
 * agent improvising. That is a real limitation, documented in the README, and it
 * is preferred to a retry loop that can spend unbounded tokens reacting to a
 * failure it cannot fix.
 */

import { CircuitOpenError } from "../../shared/llmops.js";
import { HttpError } from "./errors.js";
import { GroqApiError } from "./groq.js";
import type { Agent, AgentResult, Executor, Logger, Planner, PlanUsage } from "./types.js";

function usageOf(plan: unknown): PlanUsage | undefined {
  if (plan === null || typeof plan !== "object") return undefined;
  const candidate = plan as Partial<PlanUsage>;
  return typeof candidate.model === "string" &&
    typeof candidate.tokensIn === "number" &&
    typeof candidate.tokensOut === "number"
    ? { tokensIn: candidate.tokensIn, tokensOut: candidate.tokensOut, model: candidate.model }
    : undefined;
}

/**
 * Map a planner failure onto the documented status and code.
 *
 * Every one of these means no plan was produced, which is the service or its
 * model provider failing, not an outcome of the user's task. They used to be
 * returned as `success: false` and answered 200, so a client could not tell a
 * provider outage from a task that failed on its own merits.
 */
export function toPlannerHttpError(error: unknown): HttpError {
  if (error instanceof HttpError) return error; // invalid_plan: 502
  if (error instanceof CircuitOpenError) {
    return new HttpError(
      503,
      "llm_circuit_open",
      `The planner circuit is open; retry in ${error.retryInSeconds}s`,
    );
  }
  if (error instanceof GroqApiError && error.status === 429) {
    return new HttpError(429, "llm_rate_limited", error.message);
  }
  const message = error instanceof Error ? error.message : String(error);
  return new HttpError(503, "llm_unavailable", `Planning failed: ${message}`);
}

export class PlanningAgent implements Agent {
  constructor(
    private readonly planner: Planner,
    private readonly executor: Executor,
    private readonly logger: Logger,
  ) {}

  async run(task: string): Promise<AgentResult> {
    let plan;
    try {
      plan = await this.planner.plan(task);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      this.logger.log({ event: "summary", message: `Planning failed: ${message}` });
      throw toPlannerHttpError(error);
    }

    const usage = usageOf(plan);
    this.logger.log({
      event: "plan",
      message: `Plan with ${plan.steps.length} step(s)`,
      output: plan.steps,
    });

    let context: { previousResult?: unknown } = {};
    for (const step of plan.steps) {
      const result = await this.executor.execute(step, context);

      if (!result.success) {
        const message = `Failed at step ${step.index} (${step.toolName}): ${result.error}`;
        this.logger.log({ event: "summary", message });
        return {
          success: false,
          error: result.error,
          failedStep: step.index,
          plannedSteps: plan.steps.length,
          logs: this.logger.getEntries(),
          ...(usage ? { usage } : {}),
        };
      }

      context = { previousResult: result.output };
    }

    const summary = summarise(plan.steps.length, context.previousResult);
    this.logger.log({ event: "summary", message: summary });

    return {
      success: true,
      summary,
      plannedSteps: plan.steps.length,
      logs: this.logger.getEntries(),
      ...(usage ? { usage } : {}),
    };
  }
}

/** Longest final output to inline in the summary before truncating. */
const MAX_SUMMARY_OUTPUT = 500;

function summarise(stepCount: number, finalOutput: unknown): string {
  // Bounded, because a search step's output can be several kilobytes and the
  // summary is written to a database column and returned in every response.
  const rendered = JSON.stringify(finalOutput) ?? "null";
  const output =
    rendered.length > MAX_SUMMARY_OUTPUT
      ? `${rendered.slice(0, MAX_SUMMARY_OUTPUT)}… (truncated)`
      : rendered;
  return `Completed ${stepCount} step(s). Final output: ${output}`;
}
