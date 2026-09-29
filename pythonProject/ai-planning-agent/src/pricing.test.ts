import { describe, expect, it } from "vitest";
import { isPricedModel } from "../../shared/observability.js";
import { modelForTier, selectModel } from "../../shared/llmops.js";
import { DEFAULT_MODEL } from "./groq.js";

/**
 * Cost attribution only works if the pricing table covers the models in use. An
 * unpriced model is recorded at zero, indistinguishable from a genuinely free
 * request — so spend figures look right while being wrong.
 *
 * This service is the reason the check matters: it defaulted to
 * `llama-3.3-70b-versatile`, which Groq has decommissioned and which was never
 * in the pricing table. Every request 404'd, and any that had succeeded would
 * have been billed at zero.
 */
describe("model pricing coverage", () => {
  it("prices the planner's default model", () => {
    expect(isPricedModel(DEFAULT_MODEL)).toBe(true);
  });

  it("prices every routing tier", () => {
    for (const tier of ["fast", "balanced", "powerful"] as const) {
      expect(isPricedModel(modelForTier(tier)), tier).toBe(true);
    }
  });

  it("prices every model selectModel can return for a /run request", () => {
    // /run maps its `complexity` field straight onto selectModel, so these are
    // precisely the models this service will ask for in production.
    for (const complexity of ["low", "medium", "high"] as const) {
      for (const budget of ["tight", "normal", "unlimited"] as const) {
        expect(isPricedModel(selectModel(complexity, budget)), `${complexity}/${budget}`).toBe(
          true,
        );
      }
    }
  });

  it("does not reference a decommissioned Llama model anywhere in routing", () => {
    const routed = [
      DEFAULT_MODEL,
      ...(["low", "medium", "high"] as const).map((complexity) => selectModel(complexity)),
    ];
    for (const model of routed) {
      expect(model).not.toMatch(/^llama-/);
    }
  });
});
