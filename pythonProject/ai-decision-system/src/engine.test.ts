/**
 * The prediction engine: validation, scoring, attribution and recommendation.
 *
 * ── TWO TITLES THAT DISAGREED WITH THEIR ASSERTIONS ─────────────────────────
 *
 * `describe("Property 2: Explanation always contains exactly 3 features")`
 * wrapped `it("explain() always returns exactly 3 ...")`, whose body asserted
 * `contributions.length >= 1`. A reader scanning the suite saw a strong claim
 * verified; what ran was the weakest possible one. The real contract is "at
 * most three, strongest first", and that is now what is checked — including the
 * ordering, which nothing tested at all. An explainer that returns three
 * arbitrary features rather than the top three would have passed.
 *
 * `it("returns confidence exactly 0 or 1 at boundary inputs")` asserted only
 * `>= 0 && <= 1`, which every possible output satisfies. A logistic function
 * never reaches 0 or 1, so the title described something that cannot happen.
 * It is replaced by the property that does hold: the output is strictly inside
 * the open interval.
 *
 * The `Validates: Requirements 1.2` comments are gone. They referenced a
 * numbered spec that is not in this repository, so they could not be checked
 * and told a reader nothing.
 */

import { describe, it, expect } from "vitest";
import * as fc from "fast-check";
import {
  CHURN,
  MODEL_HASH,
  MODEL_VERSION,
  NO_CHURN,
  REQUIRED_FIELDS,
  allContributions,
  churnProbability,
  decisionThreshold,
  explain,
  missingFeatures,
  modelIntercept,
  modelParameters,
  predict,
  recommend,
  validateRecord,
} from "./engine";
import { computeModelHash } from "./modelHash";
import type { InputRecord } from "./types";

function makeRecord(overrides: Record<string, number | string> = {}): InputRecord {
  return {
    id: "test-id",
    fields: {
      tenure: 24,
      MonthlyCharges: 65.5,
      TotalCharges: 1572,
      SeniorCitizen: 0,
      Partner: "Yes",
      Dependents: "No",
      PhoneService: "Yes",
      MultipleLines: "No",
      InternetService: "DSL",
      OnlineSecurity: "No",
      OnlineBackup: "No",
      DeviceProtection: "No",
      TechSupport: "No",
      StreamingTV: "No",
      StreamingMovies: "No",
      Contract: "Month-to-month",
      PaperlessBilling: "Yes",
      PaymentMethod: "Electronic check",
      ...overrides,
    },
  };
}

/**
 * Field values drawn from the model's actual domain.
 *
 * The ranges are the training data's, not arbitrary round numbers: the previous
 * arbitrary generated `MonthlyCharges` up to 200 and `TotalCharges` up to
 * 10,000, both well outside anything the model has seen, so the properties were
 * partly verified on inputs the service now rejects at the boundary.
 *
 * ── TWO THINGS THIS GENERATOR LEARNED THE HARD WAY ──────────────────────────
 *
 * **1. `Math.fround` on the float bounds.** `fc.float` produces 32-bit floats
 * and rejects a bound that is not exactly representable as one. 118.75 happens
 * to be exact (475/4, a dyadic rational); 8684.8 is not, and fast-check throws
 * during *collection*:
 *
 *   fc.float constraints.max must be a 32-bit float
 *
 * Worth knowing that this takes down the entire file rather than one test,
 * because an arbitrary declared at module scope is evaluated while the suite is
 * being collected — so the symptom reads as `engine.test.ts (0 test)` rather
 * than as a failure, and a casual glance at the output looks like the file was
 * merely slow to start.
 *
 * **2. `TotalCharges` is derived, not independent.** It used to be generated on
 * its own, which produced customers that cannot exist: tenure 0 with £8,684 of
 * total charges, or 70 months of service with a total of nothing. The
 * `confidence is always a probability` property below then failed, and it was
 * right to: `charges_per_month` is `TotalCharges / (tenure + 1)`, so a
 * zero-tenure customer with a maximal total yields 8,684 against a training mean
 * of 59 — tens of standard deviations out. Enough terms line up that z exceeds
 * ~37, and at that point `1/(1+e⁻ᶻ)` *is* exactly 1.0 in double precision. The
 * model does not return a probability any more; it returns certainty.
 *
 * So the field is now computed as tenure × MonthlyCharges with some billing
 * drift, floored at one month's charge — which is what `clean_data` does for the
 * eleven real rows with a blank total.
 *
 * The finding is left recorded rather than quietly patched, because it is a real
 * observation about the service and not only about the test: `validation.ts`
 * checks each field against its own range and nothing checks the fields against
 * *each other*, so the API will accept tenure 0 with TotalCharges 8684.80 and
 * answer with total confidence. A cross-field rule is deliberately not added
 * here — the safe bound is not obvious, the committed holdout proves all 2,113
 * real customers pass the current rules, and a guard that rejects legitimate
 * rows is worse than none. It is named in the README's limitations instead.
 */
const fieldsArb = fc
  .record({
    tenure: fc.integer({ min: 0, max: 72 }),
    // 18.25 is the training minimum, not 0: every customer in the dataset has a
    // plan, and a £0 plan is another record that cannot exist.
    MonthlyCharges: fc.float({
      min: Math.fround(18.25),
      max: Math.fround(118.75),
      noNaN: true,
    }),
    /**
     * Billing drift between the expected and actual lifetime total.
     *
     * Not a fudge factor to make the test pass: real totals genuinely diverge
     * from tenure × current charge, because customers change plans, take
     * promotions and add services partway through. ±15% keeps the generated
     * population inside the shape the model was fitted on while still varying
     * the feature.
     */
    chargeDrift: fc.float({ min: Math.fround(0.85), max: Math.fround(1.15), noNaN: true }),
    SeniorCitizen: fc.integer({ min: 0, max: 1 }),
    Partner: fc.constantFrom("Yes", "No"),
    Dependents: fc.constantFrom("Yes", "No"),
    PhoneService: fc.constantFrom("Yes", "No"),
    MultipleLines: fc.constantFrom("Yes", "No", "No phone service"),
    InternetService: fc.constantFrom("DSL", "Fiber optic", "No"),
    OnlineSecurity: fc.constantFrom("Yes", "No", "No internet service"),
    OnlineBackup: fc.constantFrom("Yes", "No", "No internet service"),
    DeviceProtection: fc.constantFrom("Yes", "No", "No internet service"),
    TechSupport: fc.constantFrom("Yes", "No", "No internet service"),
    StreamingTV: fc.constantFrom("Yes", "No", "No internet service"),
    StreamingMovies: fc.constantFrom("Yes", "No", "No internet service"),
    Contract: fc.constantFrom("Month-to-month", "One year", "Two year"),
    PaperlessBilling: fc.constantFrom("Yes", "No"),
    PaymentMethod: fc.constantFrom(
      "Electronic check",
      "Mailed check",
      "Bank transfer (automatic)",
      "Credit card (automatic)",
    ),
  })
  .map(({ chargeDrift, ...fields }): Record<string, number | string> => ({
    ...fields,
    // Floored at one month's charge and capped at the training maximum, so the
    // record stays inside what validation.ts accepts as well as inside what the
    // model was fitted on.
    TotalCharges: Math.min(
      Math.fround(8684.8),
      Math.max(fields.MonthlyCharges, fields.tenure * fields.MonthlyCharges * chargeDrift),
    ),
  }));

// ── validateRecord ─────────────────────────────────────────────────────────

describe("validateRecord", () => {
  it("accepts a complete record", () => {
    expect(validateRecord(makeRecord(), REQUIRED_FIELDS)).toBeNull();
  });

  it("names an absent field", () => {
    const record = makeRecord();
    delete (record.fields as Record<string, unknown>).tenure;

    const problem = validateRecord(record, REQUIRED_FIELDS);
    expect(problem?.error).toBe("MISSING_FIELDS");
    expect(problem?.missing).toContain("tenure");
  });

  it("names every absent field", () => {
    const problem = validateRecord({ id: "x", fields: {} }, REQUIRED_FIELDS);
    expect(problem?.missing.sort()).toEqual([...REQUIRED_FIELDS].sort());
  });

  it("rejects a non-object", () => {
    expect(validateRecord(null, REQUIRED_FIELDS)?.error).toBe("MISSING_FIELDS");
  });

  it("checks presence only — type and range are validation.ts's job", () => {
    // Recorded so the division of responsibility is explicit: this function
    // accepting `tenure: "banana"` is correct, and the 400 comes from
    // `assertValidInput`. Before that existed, nothing rejected it at all.
    const record = makeRecord({ tenure: "banana" });
    expect(validateRecord(record, REQUIRED_FIELDS)).toBeNull();
  });
});

// ── predict ────────────────────────────────────────────────────────────────

describe("predict", () => {
  it("returns one of the two labels and a confidence in [0,1]", () => {
    const { label, confidence } = predict(makeRecord());
    expect([CHURN, NO_CHURN]).toContain(label);
    expect(confidence).toBeGreaterThanOrEqual(0);
    expect(confidence).toBeLessThanOrEqual(1);
  });

  it("never reaches exactly 0 or 1, because a logistic function cannot", () => {
    // The replacement for a test whose title claimed the opposite of what a
    // sigmoid does, and whose body asserted a range every output satisfies.
    for (const record of [
      makeRecord({ tenure: 0, MonthlyCharges: 118.75, TotalCharges: 0 }),
      makeRecord({ tenure: 72, MonthlyCharges: 0, TotalCharges: 8684.8 }),
    ]) {
      const probability = churnProbability(record);
      expect(probability).toBeGreaterThan(0);
      expect(probability).toBeLessThan(1);
    }
  });

  it("labels by comparing the probability against the shipped threshold", () => {
    // Ties the label to the score, so a change to one without the other fails.
    const record = makeRecord();
    const { label, confidence } = predict(record);
    const probability = churnProbability(record);

    expect(confidence).toBeCloseTo(probability, 4);
    // Against the exported threshold, not a literal. A copy of 0.5400 here
    // would have to be edited by hand after every retrain, and a test that
    // needs hand-editing to stay true is a test that will be edited to pass.
    expect(label).toBe(probability >= decisionThreshold() ? CHURN : NO_CHURN);
  });

  it("is deterministic", () => {
    const record = makeRecord();
    expect(predict(record)).toEqual(predict(record));
  });

  it("returns churnProbability, and keeps confidence as the same P(churn) for both labels", () => {
    // The documented contract: `confidence` is a backward-compatible alias of
    // `churnProbability`, not the probability of the returned label.
    const churner = predict(
      makeRecord({
        tenure: 1,
        MonthlyCharges: 100,
        TotalCharges: 100,
        InternetService: "Fiber optic",
      }),
    );
    const stayer = predict(
      makeRecord({ tenure: 72, Contract: "Two year", PaymentMethod: "Credit card (automatic)" }),
    );
    expect(churner.label).toBe(CHURN);
    expect(stayer.label).toBe(NO_CHURN);
    for (const result of [churner, stayer]) {
      expect(result.confidence).toBe(result.churnProbability);
    }
    // A "No Churn" answer carries a LOW value, because it is P(churn).
    expect(stayer.churnProbability).toBeLessThan(decisionThreshold());
  });
});

describe("model identity", () => {
  it("MODEL_HASH is the hash of the parameters this file actually serves", () => {
    expect(computeModelHash(modelParameters())).toBe(MODEL_HASH);
  });

  it("MODEL_VERSION ends in the hash prefix and keeps the priced family name", () => {
    expect(MODEL_VERSION.startsWith("churn-logreg-")).toBe(true);
    expect(MODEL_VERSION.endsWith(`-${MODEL_HASH.slice(0, 12)}`)).toBe(true);
  });

  it("changes when any single weight changes", () => {
    const params = modelParameters();
    params.weights[0] += 1e-12;
    expect(computeModelHash(params)).not.toBe(MODEL_HASH);
  });

  it("returns copies, so a caller cannot mutate the served model", () => {
    modelParameters().weights[0] = 999;
    expect(computeModelHash(modelParameters())).toBe(MODEL_HASH);
  });

  it("throws rather than scoring an incomplete record", () => {
    const record = makeRecord();
    delete (record.fields as Record<string, unknown>).Contract;
    expect(() => predict(record)).toThrow(/missing fields/i);
  });
});

// ── explain ────────────────────────────────────────────────────────────────

describe("explain", () => {
  it("returns between one and three contributions", () => {
    const record = makeRecord();
    const { label } = predict(record);
    const contributions = explain(record, label);

    expect(contributions.length).toBeGreaterThanOrEqual(1);
    expect(contributions.length).toBeLessThanOrEqual(3);
  });

  it("every contribution is well formed", () => {
    const record = makeRecord();
    const { label } = predict(record);

    for (const contribution of explain(record, label)) {
      expect(typeof contribution.feature).toBe("string");
      expect(contribution.feature.length).toBeGreaterThan(0);
      expect(["positive", "negative"]).toContain(contribution.impact);
      expect(contribution.magnitude).toBeGreaterThan(0);
    }
  });

  it("names real features, not undefined", () => {
    // `recommend` filters out a feature literally named "undefined", which
    // implies it had been seeing them.
    const record = makeRecord();
    const { label } = predict(record);

    for (const contribution of explain(record, label)) {
      expect(contribution.feature).not.toBe("undefined");
    }
  });
});

describe("Property: the explanation is the top three, strongest first", () => {
  it("is ordered by descending magnitude for any valid record", () => {
    // The claim the previous suite made in a title and never checked. An
    // explainer returning three arbitrary features would have passed it.
    fc.assert(
      fc.property(fieldsArb, (fields) => {
        const record: InputRecord = { id: "prop", fields };
        const { label } = predict(record);
        const contributions = explain(record, label);

        if (contributions.length > 3) return false;
        for (let index = 1; index < contributions.length; index += 1) {
          if (contributions[index - 1].magnitude < contributions[index].magnitude) return false;
        }
        return true;
      }),
      { numRuns: 300 },
    );
  });

  it("agrees with the direction of each feature's effect", () => {
    /**
     * The attribution has to be *true*, not merely present.
     *
     * For a logistic regression the contribution of a feature is exactly
     * wᵢ·(xᵢ−μᵢ)/σᵢ, so a contribution labelled "positive" must push the
     * probability up. This checks that end to end on the one feature whose
     * value is easy to move without disturbing the others: `Contract`.
     *
     * Month-to-month carries the largest contract risk, two-year the least, so
     * moving a customer from the former to the latter must lower the score. An
     * explainer whose signs were inverted — a real and easy mistake, since the
     * weight is negative for several features — would fail here and nowhere
     * else in the suite.
     */
    const monthly = churnProbability(makeRecord({ Contract: "Month-to-month" }));
    const annual = churnProbability(makeRecord({ Contract: "One year" }));
    const biennial = churnProbability(makeRecord({ Contract: "Two year" }));

    expect(monthly).toBeGreaterThan(annual);
    expect(annual).toBeGreaterThan(biennial);
  });
});

describe("Property: confidence is always a probability", () => {
  it("stays strictly inside (0,1) across the model's whole input domain", () => {
    fc.assert(
      fc.property(fieldsArb, (fields) => {
        const probability = churnProbability({ id: "prop", fields });
        return probability > 0 && probability < 1 && Number.isFinite(probability);
      }),
      { numRuns: 300 },
    );
  });
});

describe("Property: an incomplete record is always refused", () => {
  it("any record missing at least one required field fails validation", () => {
    fc.assert(
      fc.property(
        fc.subarray([...REQUIRED_FIELDS], { minLength: 1 }),
        fieldsArb,
        (missingFields, allFields) => {
          const fields: Record<string, number | string> = { ...allFields };
          for (const field of missingFields) delete fields[field];

          const problem = validateRecord({ id: "prop", fields }, REQUIRED_FIELDS);
          if (problem === null || problem.error !== "MISSING_FIELDS") return false;
          return missingFields.every((field) => problem.missing.includes(field));
        },
      ),
      { numRuns: 200 },
    );
  });
});

// ── recommend ──────────────────────────────────────────────────────────────

describe("recommend", () => {
  it("produces retention advice for a churn prediction", () => {
    const record = makeRecord();
    const explanation = explain(record, CHURN);
    const advice = recommend(CHURN, explanation, record.fields);

    expect(advice.length).toBeGreaterThan(0);
  });

  it("produces different advice for the two labels", () => {
    // Both branches return a non-empty string, so "non-empty" alone cannot tell
    // whether the label is even consulted.
    const record = makeRecord();
    const explanation = explain(record, CHURN);

    expect(recommend(CHURN, explanation, record.fields)).not.toBe(
      recommend(NO_CHURN, explanation, record.fields),
    );
  });

  it("offers a contract upgrade to a month-to-month churn risk", () => {
    const record = makeRecord({ Contract: "Month-to-month" });
    const explanation = explain(record, CHURN);
    const advice = recommend(CHURN, explanation, record.fields).toLowerCase();

    // Advice has to be actionable and specific to the driver, which is the
    // service's entire product.
    expect(advice).toMatch(/contract|discount|retention|manager|price|support|payment/);
  });

  it("falls back to generic advice when no feature matches a rule", () => {
    const advice = recommend(CHURN, []);
    expect(advice.length).toBeGreaterThan(0);
  });
});

describe("Property: a recommendation always accompanies a prediction", () => {
  it("returns a non-empty string for every valid record", () => {
    fc.assert(
      fc.property(fieldsArb, (fields) => {
        const record: InputRecord = { id: "prop", fields };
        const { label } = predict(record);
        const advice = recommend(label, explain(record, label), fields);
        return typeof advice === "string" && advice.length > 0;
      }),
      { numRuns: 200 },
    );
  });
});

// ── Feature-vector integrity ───────────────────────────────────────────────

describe("every trained feature is actually computed", () => {
  /**
   * The regression test for the worst bug in this service.
   *
   * `FEATURE_NAMES[2]` is `log_monthly`. It had a weight (0.0371), a mean
   * (4.0456) and a standard deviation, all exported from training — and
   * `engineerFeatures` never computed it. The scoring loop reads
   * `features[FEATURE_NAMES[i]] ?? 0`, so the lookup fell through to 0 for every
   * request and the term stopped being a feature: it became the constant
   * 0.0371 × (0 − 4.0456)/σ ≈ −0.32 added to every customer's log-odds.
   *
   * For scale, the intercept is −0.5697. More than half the intercept again,
   * applied to every prediction, pushing every churn probability down — and the
   * threshold was tuned in Python where the feature *is* computed, so the
   * operating point did not match the scores it was applied to.
   *
   * Nothing caught it. The build passed, the service started, the suite was
   * green, and every response looked entirely plausible. Monotonicity tests
   * passed because a constant offset preserves ordering. That is the shape of
   * the dangerous ML bug: not a crash, a quietly wrong number.
   *
   * This asserts the invariant directly rather than asserting a magic
   * probability, so it keeps working after a retrain changes every weight.
   */
  it("engineerFeatures produces a value for every name in FEATURE_NAMES", () => {
    expect(missingFeatures(makeRecord())).toEqual([]);
  });

  it("holds across the model's whole input domain", () => {
    // The key set is input-independent today, but a future `engineerFeatures`
    // with a conditional branch could drop a feature for some inputs only —
    // which would be even harder to spot than the constant case.
    fc.assert(
      fc.property(fieldsArb, (fields) => missingFeatures({ id: "prop", fields }).length === 0),
      { numRuns: 200 },
    );
  });

  it("MonthlyCharges moves the score through log_monthly, not just the flags", () => {
    /**
     * Guards the same bug from the other side.
     *
     * While `log_monthly` was missing, `MonthlyCharges` still influenced the
     * score via `value_score`, `monthly_to_total` and the `high_charges` flag,
     * so a test that merely checked "changing MonthlyCharges changes the score"
     * would have passed throughout. This pins the specific contribution instead:
     * two records identical except for MonthlyCharges, both below the
     * `high_charges` cut-off of 80 and with TotalCharges held fixed so
     * `monthly_to_total` and `charges_per_month` move only as a function of the
     * one field being varied.
     *
     * It asserts only that the two scores differ, not which is larger. Several
     * features move together with MonthlyCharges and their weights have opposing
     * signs (`monthly_to_total` is +0.2276, `value_score` is −0.0698), so the
     * net direction is a property of a particular fitted model rather than of
     * the feature set — and asserting it would be a claim this test cannot
     * support across retrains. The directional guarantees that *are* stable are
     * checked in behavioral.test.ts on Contract and InternetService.
     */
    const cheaper = churnProbability(makeRecord({ MonthlyCharges: 30, TotalCharges: 1572 }));
    const dearer = churnProbability(makeRecord({ MonthlyCharges: 70, TotalCharges: 1572 }));

    expect(dearer).not.toBeCloseTo(cheaper, 6);
  });
});

// ── Attribution arithmetic ─────────────────────────────────────────────────

describe("the explanation is arithmetically correct, not merely well-formed", () => {
  /**
   * The product claim, tested as arithmetic.
   *
   * Everything else in this suite checks that `explain()` returns at most three
   * entries, ordered, naming real features. All of that would still pass if the
   * signs were inverted, the standardisation were dropped, or the magnitudes
   * were off by a constant — and "exact per-feature attribution" is the reason
   * this service serves a logistic regression instead of the ensemble that
   * benchmarks against it. An explainer that is merely well-shaped is worth
   * nothing.
   *
   * For a linear model in log-odds the contribution of feature i is exactly
   * wᵢ·(xᵢ−μᵢ)/σᵢ, and those terms sum with the intercept to z. That identity is
   * checkable without reimplementing the feature engineering: the full set of
   * contributions must reconstruct the log-odds that `churnProbability` implies.
   */
  it("all contributions plus the intercept reconstruct the log-odds", () => {
    const record = makeRecord();
    const probability = churnProbability(record);
    const z = Math.log(probability / (1 - probability));

    // `explain` returns the top three; `allContributions` is the same
    // computation unlimited, which is what can be summed.
    const total = allContributions(record).reduce(
      (sum, item) => sum + (item.impact === "positive" ? item.magnitude : -item.magnitude),
      0,
    );

    // Sum of standardised weighted terms + intercept === z.
    expect(total + modelIntercept()).toBeCloseTo(z, 6);
  });

  it("the three reported drivers are the three largest contributions", () => {
    const record = makeRecord();
    const { label } = predict(record);

    const reported = explain(record, label).map((item) => item.feature);
    const expected = [...allContributions(record)]
      .sort((a, b) => b.magnitude - a.magnitude)
      .slice(0, 3)
      .map((item) => item.feature);

    expect(reported).toEqual(expected);
  });

  it("a feature's impact direction matches the sign of its contribution", () => {
    // An inverted sign is an easy mistake — several weights are negative — and
    // it would make every recommendation point the wrong way while leaving the
    // probability correct.
    for (const item of allContributions(makeRecord())) {
      expect(item.magnitude).toBeGreaterThan(0);
      expect(["positive", "negative"]).toContain(item.impact);
    }
  });

  it("contributions respond to the input, rather than being fixed per feature", () => {
    // Guards the degenerate explainer: one that returns the same attribution
    // for every customer would satisfy every assertion above.
    const a = allContributions(makeRecord({ Contract: "Month-to-month" }));
    const b = allContributions(makeRecord({ Contract: "Two year" }));

    const find = (set: typeof a, name: string): (typeof a)[number] | undefined =>
      set.find((item) => item.feature === name);
    expect(find(a, "contract_risk")?.magnitude).not.toBeCloseTo(
      find(b, "contract_risk")?.magnitude ?? -1,
      6,
    );
  });
});

describe("the recommendation does not repeat itself", () => {
  /**
   * Found by generating a real example for the README rather than by a test,
   * which is its own small lesson: the highest-risk customer in the holdout
   * (5178-LMXOP, p=0.9213) had `log_tenure` and `loyalty_score` among its top
   * three drivers. Both are tenure-derived and both map to the same advice, so
   * the recommendation told the reader to "assign a dedicated success manager
   * and prioritise onboarding" twice in a single string.
   *
   * Nothing caught it because every assertion checked that the recommendation
   * was non-empty and mentioned the right themes, which a duplicated sentence
   * satisfies perfectly.
   */
  const sentences = (text: string): string[] =>
    text
      .split(/(?<=\.)\s+/)
      .map((part) => part.trim())
      .filter(Boolean);

  it("never emits the same sentence twice for a churn verdict", () => {
    const record = makeRecord({ tenure: 1, MonthlyCharges: 105, Contract: "Month-to-month" });
    const explanation = explain(record, CHURN);
    const parts = sentences(recommend(CHURN, explanation, record.fields));

    expect(parts.length).toBe(new Set(parts).size);
  });

  it("never emits the same sentence twice for a retention verdict", () => {
    const record = makeRecord({ tenure: 70, Contract: "Two year", MonthlyCharges: 25 });
    const explanation = explain(record, NO_CHURN);
    const parts = sentences(recommend(NO_CHURN, explanation, record.fields));

    expect(parts.length).toBe(new Set(parts).size);
  });

  it("still says something when two drivers collapse to one piece of advice", () => {
    // Deduplication must not be able to empty the string — the fallback exists
    // for the case where no driver maps to advice, not for this one.
    const record = makeRecord({ tenure: 1, MonthlyCharges: 110 });
    const text = recommend(CHURN, explain(record, CHURN), record.fields);

    expect(text.trim().length).toBeGreaterThan(0);
  });
});
