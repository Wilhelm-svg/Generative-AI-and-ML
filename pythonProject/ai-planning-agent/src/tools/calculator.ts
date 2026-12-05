import { ToolInputError } from "../errors.js";
import type { Tool } from "../types.js";

/**
 * Maximum expression length.
 *
 * Bounded because the expression reaches a JavaScript evaluator, and length is
 * the cheapest proxy for how much work it can demand.
 */
const MAX_EXPRESSION_LENGTH = 200;

/**
 * Only digits, whitespace and arithmetic operators. No letters, so no
 * identifiers: `require`, `process`, `globalThis` and every other reachable
 * name is excluded by construction rather than by blocklist.
 */
const SAFE_EXPRESSION = /^[\d\s+\-*/().%^]+$/;

/**
 * Exponentiation is capped, whether written `^` or `**`.
 *
 * This is a defence-in-depth limit, not a hang preventer. Every operand here is
 * an IEEE-754 double, so `9^9^9^9` (`9**9**9**9`) evaluates to Infinity at once
 * and the non-finite check below rejects it. Nothing in the alphabet can make a
 * single evaluation slow. The cap still bounds how contrived an expression may
 * be, and two chained exponents are enough for any legitimate arithmetic a
 * planner produces. `*` is in the character allowlist, so `**` is reachable
 * directly and has to be counted alongside `^`.
 */
const MAX_EXPONENT_OPERATORS = 2;

export const calculatorTool: Tool = {
  name: "calculator",
  // Synchronous work behind an async signature: the Tool contract is uniform so
  // the executor does not special-case local tools.
  // eslint-disable-next-line @typescript-eslint/require-await
  async invoke(params: Record<string, unknown>): Promise<unknown> {
    const expression = params["expression"];

    if (typeof expression !== "string" || expression.trim().length === 0) {
      throw new ToolInputError("Missing expression parameter");
    }
    if (expression.length > MAX_EXPRESSION_LENGTH) {
      throw new ToolInputError(
        `Expression exceeds ${MAX_EXPRESSION_LENGTH} characters (received ${expression.length})`,
      );
    }
    if (!SAFE_EXPRESSION.test(expression)) {
      throw new ToolInputError(`Unsafe expression: ${expression}`);
    }

    // `^` is bitwise XOR in JavaScript; planners write it meaning exponentiation.
    const jsExpression = expression.replace(/\^/g, "**");

    const exponentCount = (jsExpression.match(/\*\*/g) ?? []).length;
    if (exponentCount > MAX_EXPONENT_OPERATORS) {
      throw new ToolInputError(
        `Expression uses ${exponentCount} exponent operators; at most ${MAX_EXPONENT_OPERATORS} ` +
          `are allowed (^ and ** both count)`,
      );
    }

    let result: unknown;
    try {
      // Dynamic evaluation, deliberately. It is defensible only because of the
      // checks above: the input cannot contain a letter, so no identifier â€”
      // `require`, `process`, `globalThis` â€” is reachable, and both length and
      // exponent count are bounded. A real expression parser would be safer
      // still; this is ~10 lines with no dependency and a one-sentence security
      // argument. The rule is disabled here and nowhere else.
      // eslint-disable-next-line @typescript-eslint/no-implied-eval, @typescript-eslint/no-unsafe-call
      result = Function(`"use strict"; return (${jsExpression})`)() as unknown;
    } catch {
      // Syntactically valid characters can still form an invalid expression,
      // e.g. "1+" or "()". The evaluator's own message is not useful here.
      throw new ToolInputError(`Failed to evaluate: ${expression}`);
    }

    // Unreachable as the alphabet stands: with no letters permitted there is no
    // literal or identifier in `SAFE_EXPRESSION` that yields a string, object or
    // bigint, so anything that evaluates at all evaluates to a number. It is kept
    // because that is a property of the regex, not of this function, and widening
    // the alphabet would silently make it reachable. The property is asserted in
    // tools.test.ts ("calculator result-type invariant"), which fuzzes the
    // permitted alphabet and fails if any input ever returns a non-number â€” so
    // this branch is verified to be unreachable rather than assumed to be.
    if (typeof result !== "number") {
      throw new ToolInputError(`Expression did not evaluate to a number: ${expression}`);
    }
    // NaN and Infinity are not answers. Returning them lets a downstream step
    // treat "0/0" as a successful calculation and build on a meaningless value.
    if (!Number.isFinite(result)) {
      throw new ToolInputError(
        `Expression evaluated to ${String(result)}, which is not a usable result: ${expression}`,
      );
    }

    return { expression, result };
  },
};
