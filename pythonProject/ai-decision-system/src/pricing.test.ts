import { describe, expect, it } from "vitest";
import { computeCost, isPricedModel } from "../../shared/observability.js";
import { MODEL_VERSION } from "./engine.js";

/**
 * Why this file exists.
 *
 * The pricing table in `shared/observability.ts` pinned the exact string
 * `churn-logreg-55f-thr0.5400`. `MODEL_VERSION` encodes the decision threshold,
 * so when the threshold was retuned from 0.5400 to 0.3300 the served model fell
 * out of the table — and every prediction began logging "No price for model"
 * and recording a cost of 0 for the *we do not know* reason rather than the
 * *it is genuinely free* reason.
 *
 * The copilot and the planning agent both had a pricing test. This service did
 * not, which is the only reason the regression was silent. The assertion reads
 * `MODEL_VERSION` from the engine rather than restating it, so the next retune
 * fails the build instead of degrading the ledger.
 */
describe("model pricing coverage", () => {
  it("prices the model this service actually serves", () => {
    expect(isPricedModel(MODEL_VERSION), MODEL_VERSION).toBe(true);
  });

  it("records a local prediction as costing exactly zero", () => {
    // Zero tokens is the honest input: a dot product consumes none. The point
    // is that the result is a known zero, not a fallback zero.
    expect(computeCost(MODEL_VERSION, 0, 0)).toBe(0);
  });

  it("stays priced if the threshold is retuned again", () => {
    // The scenario that broke it. A threshold change renames the model; the
    // ledger must not care.
    // Not anchored at the end: the version now ends in the model hash.
    const retuned = MODEL_VERSION.replace(/thr[\d.]+/, "thr0.4100");
    expect(retuned).not.toBe(MODEL_VERSION);
    expect(isPricedModel(retuned), retuned).toBe(true);
  });

  it("still reports a genuinely unknown model as unpriced", () => {
    // Guards the obvious over-correction: a prefix rule broad enough to price
    // everything would make the warning unreachable and the check worthless.
    expect(isPricedModel("retired/model-9000")).toBe(false);
    expect(isPricedModel("logreg-something-else")).toBe(false);
  });
});
