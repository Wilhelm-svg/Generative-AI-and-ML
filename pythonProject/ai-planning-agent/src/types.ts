// Core interfaces for the AI Planning Agent.

// ── Log ──────────────────────────────────────────────────────────────────────

export type LogEvent = "plan" | "step_start" | "step_end" | "step_error" | "summary";

export interface LogEntry {
  /** ISO 8601. */
  timestamp: string;
  event: LogEvent;
  stepIndex?: number;
  toolName?: string;
  input?: unknown;
  output?: unknown;
  message?: string;
  /** Wall-clock duration of a step, present on step_end and step_error. */
  durationMs?: number;
}

export interface Logger {
  log(entry: Omit<LogEntry, "timestamp">): void;
  getEntries(): LogEntry[];
}

// ── Plan ─────────────────────────────────────────────────────────────────────

export interface Step {
  index: number;
  toolName: string;
  params: Record<string, unknown>;
  description: string;
}

export interface Plan {
  steps: Step[];
}

/** Token usage, when the plan came from a model rather than a stub. */
export interface PlanUsage {
  tokensIn: number;
  tokensOut: number;
  model: string;
}

export interface Planner {
  plan(task: string): Promise<Plan | (Plan & PlanUsage)>;
}

// ── Execution ─────────────────────────────────────────────────────────────────

export interface ExecutionContext {
  /** Output of the preceding step, if any. */
  previousResult?: unknown;
}

export interface StepResult {
  success: boolean;
  output?: unknown;
  error?: string;
}

export interface Executor {
  execute(step: Step, context: ExecutionContext): Promise<StepResult>;
}

// ── Tools ─────────────────────────────────────────────────────────────────────

export interface Tool {
  name: string;
  invoke(params: Record<string, unknown>): Promise<unknown>;
}

export interface ToolRegistry {
  register(tool: Tool): void;
  get(name: string): Tool | undefined;
  /** Registered tool names, for the planner prompt and /status. */
  names(): string[];
}

// ── Agent ─────────────────────────────────────────────────────────────────────

export interface AgentResult {
  success: boolean;
  summary?: string;
  error?: string;
  /** Index of the step that failed, when one did. */
  failedStep?: number;
  /** Number of steps the plan contained, for telemetry. */
  plannedSteps: number;
  logs: LogEntry[];
  /** Planning token usage, absent when no model was called. */
  usage?: PlanUsage;
}

export interface Agent {
  run(task: string): Promise<AgentResult>;
}
