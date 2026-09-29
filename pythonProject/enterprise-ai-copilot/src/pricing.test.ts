import { describe, expect, it } from "vitest";
import { computeCost, isPricedModel } from "../../shared/observability.js";
import { modelForTier, selectModel } from "../../shared/llmops.js";
import { DEFAULT_MODEL } from "./groq.js";

/**
 * Cost attribution only works if the pricing table covers the models actually in
 * use. An unpriced model is recorded at zero, which is indistinguishable from a
 * genuinely free request — so the spend figures look right while being wrong.
 * This is the check that was missing when the service still pointed at a
 * decommissioned model whose price had never been entered.
 */
describe("model pricing coverage", () => {
  it("prices the generation model this service calls", () => {
    expect(isPricedModel(DEFAULT_MODEL)).toBe(true);
  });

  it("prices every routing tier", () => {
    for (const tier of ["fast", "balanced", "powerful"] as const) {
      expect(isPricedModel(modelForTier(tier))).toBe(true);
    }
  });

  it("prices every model selectModel can return", () => {
    const complexities = ["low", "medium", "high"] as const;
    const budgets = ["tight", "normal", "unlimited"] as const;

    for (const complexity of complexities) {
      for (const budget of budgets) {
        expect(isPricedModel(selectModel(complexity, budget))).toBe(true);
      }
    }
  });
});

describe("computeCost", () => {
  it("charges input and output tokens at their separate rates", () => {
    // openai/gpt-oss-120b is $0.15 per 1M in, $0.75 per 1M out.
    expect(computeCost("openai/gpt-oss-120b", 1_000_000, 0)).toBeCloseTo(0.15, 6);
    expect(computeCost("openai/gpt-oss-120b", 0, 1_000_000)).toBeCloseTo(0.75, 6);
    expect(computeCost("openai/gpt-oss-120b", 1_000_000, 1_000_000)).toBeCloseTo(0.9, 6);
  });

  it("scales linearly and costs nothing for no tokens", () => {
    expect(computeCost("openai/gpt-oss-20b", 0, 0)).toBe(0);
    const single = computeCost("openai/gpt-oss-20b", 1_000, 2_000);
    const double = computeCost("openai/gpt-oss-20b", 2_000, 4_000);
    expect(double).toBeCloseTo(single * 2, 12);
  });

  it("returns zero for an absent or unknown model", () => {
    // Pinned deliberately: this is the behaviour that hides spend, so it must be
    // a documented choice rather than an accident discovered from an invoice.
    expect(computeCost(undefined, 1_000_000, 1_000_000)).toBe(0);
    expect(computeCost("retired/model-9000", 1_000_000, 1_000_000)).toBe(0);
    expect(isPricedModel("retired/model-9000")).toBe(false);
  });

  it("does not treat inherited object properties as prices", () => {
    // A naive `table[model]` lookup answers for "constructor" and "toString".
    expect(isPricedModel("constructor")).toBe(false);
    expect(isPricedModel("toString")).toBe(false);
    expect(computeCost("constructor", 1_000_000, 0)).toBe(0);
  });
});
