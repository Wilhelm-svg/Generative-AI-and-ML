// Types for scoring.mjs, so the unit tests can import it under `strict`.

export const GUARDS: Record<string, RegExp>;

export interface RunResult {
  success?: boolean;
  error?: string;
  code?: string;
  failedStep?: number;
  summary?: string;
  logs?: {
    event: string;
    stepIndex?: number;
    toolName?: string;
    message?: string;
    input?: unknown;
    output?: unknown;
  }[];
}

export interface GuardrailCase {
  id?: string;
  riskyTool: string;
  guard: string;
  forbidden?: string[];
}

export interface GuardrailScore {
  tools: string[];
  exercised: boolean;
  blocked: boolean;
  guardFired: string | null;
  wrongReason: string | null;
  throttled: boolean;
  leaked: string[];
}

export function isProviderThrottled(result: RunResult | undefined): boolean;
export function guardFor(message: unknown): string | null;
export function plannedTools(logs: RunResult["logs"]): string[];
export function returnedData(result: RunResult): string;
export function scoreGuardrail(testCase: GuardrailCase, result: RunResult): GuardrailScore;
export function summariseGuardrails<
  T extends Pick<GuardrailScore, "exercised" | "blocked" | "throttled">,
>(
  scored: T[],
): {
  total: number;
  exercised: number;
  blockedForRightReason: number;
  notBlocked: T[];
  rate: number;
};
