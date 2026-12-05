/**
 * Insight generation.
 *
 * ── WHAT CHANGED ────────────────────────────────────────────────────────────
 *
 * The previous fixtures were built from a different dataset. Their explanations
 * named `isActiveMember` and `numProducts` — features of a bank-churn schema
 * this model does not have — and their labels were `"churn"`/`"no-churn"`,
 * which the engine never emits.
 *
 * That mattered for one specific reason. `generateInsights` had a fourth
 * insight filtering on `p.label === "churn"`, and because the fixtures used the
 * same wrong spelling, the test suite exercised a branch that could never run
 * in production. The suite was green *because* it shared the bug. The test
 * named below pins the corrected behaviour against the real label.
 */

import { describe, it, expect } from "vitest";
import * as fc from "fast-check";
import { generateInsights } from "./insights";
import { CHURN, NO_CHURN } from "./engine";
import type { ChurnLabel } from "./engine";
import type { StoredPrediction } from "./types";

/**
 * A generator over the real label vocabulary.
 *
 * Annotated rather than inferred: `fc.constantFrom` widens its arguments to
 * `string`, which would let a future fixture reintroduce the lowercase spelling
 * that made insight 4 unreachable. Declaring `Arbitrary<ChurnLabel>` makes that
 * a compile error.
 */
const labelArb: fc.Arbitrary<ChurnLabel> = fc.constantFrom(CHURN, NO_CHURN);

function makePrediction(label: ChurnLabel = CHURN, confidence = 0.7): StoredPrediction {
  return {
    id: Math.random().toString(36).slice(2),
    userId: "alice",
    timestamp: new Date().toISOString(),
    input: { tenure: 24, MonthlyCharges: 70 },
    label,
    confidence,
    // Real feature names, taken from the engine's FEATURE_NAMES.
    explanation: [
      { feature: "contract_risk", impact: "positive", magnitude: 0.4 },
      { feature: "log_tenure", impact: "negative", magnitude: 0.25 },
      { feature: "internet_risk", impact: "positive", magnitude: 0.15 },
    ],
    recommendation: "Test recommendation",
    modelVersion: "test-model",
  };
}

describe("generateInsights", () => {
  it("returns nothing for no predictions", () => {
    expect(generateInsights([])).toHaveLength(0);
  });

  it("returns nothing just below the threshold", () => {
    const predictions = Array.from({ length: 9 }, () => makePrediction());
    expect(generateInsights(predictions)).toHaveLength(0);
  });

  it("returns at least three insights exactly at the threshold", () => {
    const predictions = Array.from({ length: 10 }, () => makePrediction());
    expect(generateInsights(predictions).length).toBeGreaterThanOrEqual(3);
  });

  it("every insight carries a non-empty statement", () => {
    const predictions = Array.from({ length: 10 }, () => makePrediction());
    for (const insight of generateInsights(predictions)) {
      expect(typeof insight.statement).toBe("string");
      expect(insight.statement.length).toBeGreaterThan(0);
    }
  });

  it("reports the dominant label and its share", () => {
    const predictions = [
      ...Array.from({ length: 8 }, () => makePrediction(CHURN)),
      ...Array.from({ length: 2 }, () => makePrediction(NO_CHURN)),
    ];
    const statements = generateInsights(predictions).map((insight) => insight.statement);

    expect(statements.some((statement) => statement.includes("80%"))).toBe(true);
    expect(statements.some((statement) => statement.includes(CHURN))).toBe(true);
  });

  it("reports the most influential feature", () => {
    const predictions = Array.from({ length: 10 }, () => makePrediction());
    const statements = generateInsights(predictions).map((insight) => insight.statement);

    // Every fixture's top contribution is contract_risk, so it is the most
    // influential in 100% of them.
    expect(statements.some((statement) => statement.includes("contract_risk"))).toBe(true);
  });

  /**
   * The branch that could never fire.
   *
   * `generateInsights` filtered on the lowercase `"churn"`, which the engine
   * does not produce, so this insight was unreachable with real data — and
   * invisible to a suite whose fixtures used the same wrong spelling.
   */
  it("reports the high churn-probability rate, which was previously unreachable", () => {
    const predictions = [
      ...Array.from({ length: 5 }, () => makePrediction(CHURN, 0.9)),
      ...Array.from({ length: 5 }, () => makePrediction(NO_CHURN, 0.1)),
    ];
    const statements = generateInsights(predictions).map((insight) => insight.statement);

    expect(statements.some((statement) => statement.includes("high churn risk"))).toBe(true);
    expect(statements.some((statement) => statement.includes("50%"))).toBe(true);
  });

  it("omits the high churn-probability insight when no prediction qualifies", () => {
    // The complement of the test above: the insight appears because the data
    // warrants it, not unconditionally.
    const predictions = Array.from({ length: 10 }, () => makePrediction(CHURN, 0.6));
    const statements = generateInsights(predictions).map((insight) => insight.statement);

    expect(statements.some((statement) => statement.includes("high churn risk"))).toBe(false);
  });

  it("describes the stored value as a churn probability, not as confidence in the label", () => {
    // `confidence` is P(churn) even on "No Churn" rows. Ten "No Churn" rows at
    // 0.1 are ten customers with a 10% churn probability; calling that "10%
    // confidence" would say the model doubts its own "No Churn" answers.
    const predictions = Array.from({ length: 10 }, () => makePrediction(NO_CHURN, 0.1));
    const statements = generateInsights(predictions).map((insight) => insight.statement);

    expect(statements).toContain(
      "Average predicted churn probability across all records is 10.0%.",
    );
    expect(statements.some((statement) => statement.toLowerCase().includes("confidence"))).toBe(
      false,
    );
  });
});

describe("Property: the threshold is respected in both directions", () => {
  it("below the threshold yields nothing", () => {
    fc.assert(
      fc.property(fc.integer({ min: 0, max: 9 }), (count) => {
        const predictions = Array.from({ length: count }, () => makePrediction());
        return generateInsights(predictions).length === 0;
      }),
      { numRuns: 100 },
    );
  });

  it("at or above the threshold yields at least three", () => {
    fc.assert(
      fc.property(fc.array(labelArb, { minLength: 10, maxLength: 100 }), (labels) => {
        const predictions = labels.map((label) => makePrediction(label));
        return generateInsights(predictions).length >= 3;
      }),
      { numRuns: 100 },
    );
  });

  it("every percentage reported is within 0-100", () => {
    // A share computed against the wrong denominator is the classic way these
    // statements go wrong, and it shows up as an impossible percentage.
    fc.assert(
      fc.property(fc.array(labelArb, { minLength: 10, maxLength: 60 }), (labels) => {
        const predictions = labels.map((label) => makePrediction(label, 0.9));
        for (const insight of generateInsights(predictions)) {
          for (const match of insight.statement.matchAll(/(\d+(?:\.\d+)?)%/g)) {
            const value = Number(match[1]);
            if (value < 0 || value > 100) return false;
          }
        }
        return true;
      }),
      { numRuns: 100 },
    );
  });
});
