/**
 * In-memory store: the contract both stores share, and tenant scoping.
 *
 * ── WHAT CHANGED ────────────────────────────────────────────────────────────
 *
 * Every fixture in the previous version used the labels `"churn"`,
 * `"no-churn"` and `"fraud"`. The engine emits `"Churn"` and `"No Churn"`, and
 * `"fraud"` is not a label this service has ever produced — so the suite
 * verified the store against a vocabulary the rest of the system does not use.
 * It passed, because a store that filters strings does not care which strings.
 * What it could not catch is the thing that was actually broken: `insights.ts`
 * and `pgStore.getStats` both filtered on the lowercase spelling, so both had
 * branches that could never fire on real data.
 *
 * Labels now come from `engine.ts`, which is the only place the vocabulary is
 * defined, and `ChurnLabel` makes a wrong one a type error rather than a
 * passing test.
 */

import { describe, it, expect, beforeEach } from "vitest";
import * as fc from "fast-check";
import { InMemoryPredictionStore, type OwnerScope } from "./store";
import { CHURN, NO_CHURN } from "./engine";
import type { ChurnLabel } from "./engine";
import type { StoredPrediction } from "./types";

/**
 * A generator over the real label vocabulary.
 *
 * Annotated rather than inferred: `fc.constantFrom` widens to `string`, which
 * is how the previous suite came to generate `"churn"` and `"fraud"` — labels
 * this service never produces. `Arbitrary<ChurnLabel>` makes that a compile
 * error instead of a passing test.
 */
const labelArb: fc.Arbitrary<ChurnLabel> = fc.constantFrom(CHURN, NO_CHURN);

const ALL: OwnerScope = { kind: "all" };
const ALICE: OwnerScope = { kind: "own", userId: "alice" };
const BOB: OwnerScope = { kind: "own", userId: "bob" };

function makePrediction(overrides: Partial<StoredPrediction> = {}): StoredPrediction {
  return {
    id: Math.random().toString(36).slice(2),
    userId: "alice",
    timestamp: new Date().toISOString(),
    input: { tenure: 24, MonthlyCharges: 70 },
    label: CHURN,
    confidence: 0.7,
    explanation: [
      { feature: "log_tenure", impact: "positive", magnitude: 0.3 },
      { feature: "contract_risk", impact: "positive", magnitude: 0.2 },
      { feature: "internet_risk", impact: "negative", magnitude: 0.1 },
    ],
    recommendation: "Test recommendation",
    modelVersion: "test-model",
    ...overrides,
  };
}

describe("InMemoryPredictionStore", () => {
  let store: InMemoryPredictionStore;

  beforeEach(() => {
    store = new InMemoryPredictionStore();
  });

  it("starts empty", async () => {
    expect(await store.getAll(ALL)).toHaveLength(0);
  });

  it("adds and returns a prediction", async () => {
    const prediction = makePrediction();
    await store.add(prediction);

    const all = await store.getAll(ALL);
    expect(all).toHaveLength(1);
    expect(all[0]).toEqual(prediction);
  });

  it("getById returns the matching prediction", async () => {
    const prediction = makePrediction({ id: "abc" });
    await store.add(prediction);
    expect(await store.getById("abc", ALL)).toEqual(prediction);
  });

  it("getById returns undefined for an unknown id", async () => {
    expect(await store.getById("nope", ALL)).toBeUndefined();
  });

  it("getByLabel returns only matching predictions", async () => {
    await store.add(makePrediction({ id: "1", label: CHURN }));
    await store.add(makePrediction({ id: "2", label: NO_CHURN }));
    await store.add(makePrediction({ id: "3", label: CHURN }));

    const churns = await store.getByLabel(CHURN, ALL);
    expect(churns).toHaveLength(2);
    expect(churns.every((prediction) => prediction.label === CHURN)).toBe(true);
  });

  it("getLabelDistribution counts each label", async () => {
    await store.add(makePrediction({ label: CHURN }));
    await store.add(makePrediction({ label: CHURN }));
    await store.add(makePrediction({ label: NO_CHURN }));

    const distribution = await store.getLabelDistribution(ALL);
    expect(distribution[CHURN]).toBe(2);
    expect(distribution[NO_CHURN]).toBe(1);
  });

  it("returns a copy, so a caller cannot mutate the store", async () => {
    await store.add(makePrediction({ id: "x" }));
    const all = await store.getAll(ALL);
    all.push(makePrediction({ id: "y" }));

    expect(await store.getAll(ALL)).toHaveLength(1);
  });

  it("returns newest first, matching ORDER BY created_at DESC", async () => {
    // The previous implementation returned insertion order, so `/predictions`
    // was oldest-first in memory and newest-first against a database — a
    // difference nothing tested because nothing tested the database.
    await store.add(makePrediction({ id: "first" }));
    await store.add(makePrediction({ id: "second" }));

    const all = await store.getAll(ALL);
    expect(all.map((prediction) => prediction.id)).toEqual(["second", "first"]);
  });

  it("ignores a duplicate id, matching ON CONFLICT DO NOTHING", async () => {
    await store.add(makePrediction({ id: "dup", confidence: 0.1 }));
    await store.add(makePrediction({ id: "dup", confidence: 0.9 }));

    const all = await store.getAll(ALL);
    expect(all).toHaveLength(1);
    expect(all[0].confidence).toBe(0.1);
  });

  describe("aggregates", () => {
    it("reports nulls rather than zero for an empty store", async () => {
      // An average over no rows is not 0, and reporting 0 would put "no data"
      // and "average confidence of zero" into the same value.
      expect(await store.getStats(ALL)).toEqual({
        total: 0,
        churn: 0,
        noChurn: 0,
        avgConfidence: null,
      });
    });

    it("counts by the labels the engine actually emits", async () => {
      await store.add(makePrediction({ label: CHURN, confidence: 0.8 }));
      await store.add(makePrediction({ label: NO_CHURN, confidence: 0.2 }));

      const stats = await store.getStats(ALL);
      expect(stats.total).toBe(2);
      expect(stats.churn).toBe(1);
      expect(stats.noChurn).toBe(1);
      expect(stats.avgConfidence).toBeCloseTo(0.5, 10);
    });
  });
});

describe("tenant scoping", () => {
  let store: InMemoryPredictionStore;

  beforeEach(async () => {
    store = new InMemoryPredictionStore();
    await store.add(makePrediction({ id: "a1", userId: "alice", label: CHURN }));
    await store.add(makePrediction({ id: "a2", userId: "alice", label: NO_CHURN }));
    await store.add(makePrediction({ id: "b1", userId: "bob", label: CHURN }));
  });

  it("a caller sees only their own predictions", async () => {
    const mine = await store.getAll(ALICE);
    expect(mine.map((prediction) => prediction.id).sort()).toEqual(["a1", "a2"]);
  });

  it("an admin sees everything", async () => {
    expect(await store.getAll(ALL)).toHaveLength(3);
  });

  it("another caller's prediction reads as absent, not forbidden", async () => {
    // 404 rather than 403, so the endpoint cannot be used to discover which ids
    // exist — the same choice the automation system makes for /jobs/{id}.
    expect(await store.getById("b1", ALICE)).toBeUndefined();
    expect(await store.getById("b1", BOB)).toBeDefined();
  });

  it("the label filter is scoped too", async () => {
    const aliceChurn = await store.getByLabel(CHURN, ALICE);
    expect(aliceChurn.map((prediction) => prediction.id)).toEqual(["a1"]);

    const allChurn = await store.getByLabel(CHURN, ALL);
    expect(allChurn).toHaveLength(2);
  });

  it("the distribution is scoped too", async () => {
    expect(await store.getLabelDistribution(ALICE)).toEqual({ [CHURN]: 1, [NO_CHURN]: 1 });
    expect(await store.getLabelDistribution(ALL)).toEqual({ [CHURN]: 2, [NO_CHURN]: 1 });
  });

  it("aggregates are scoped too", async () => {
    expect((await store.getStats(ALICE)).total).toBe(2);
    expect((await store.getStats(ALL)).total).toBe(3);
  });

  it("an unowned legacy row is visible only to an admin", async () => {
    // Rows written before `predictions.user_id` existed have a null owner.
    await store.add(makePrediction({ id: "legacy", userId: null }));

    expect(await store.getById("legacy", ALICE)).toBeUndefined();
    expect(await store.getById("legacy", ALL)).toBeDefined();
  });
});

describe("Property: the label filter never returns a non-matching record", () => {
  it("holds for any mix of labels and owners", async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.array(
          fc.record({
            id: fc.uuid(),
            label: labelArb,
            userId: fc.constantFrom("alice", "bob"),
            confidence: fc.float({ min: 0, max: 1, noNaN: true }),
          }),
          { minLength: 0, maxLength: 50 },
        ),
        labelArb,
        fc.constantFrom<OwnerScope[]>(ALL, ALICE, BOB),
        async (items, filterLabel, scope) => {
          const subject = new InMemoryPredictionStore();
          for (const item of items) {
            await subject.add(makePrediction(item));
          }
          const filtered = await subject.getByLabel(filterLabel, scope);
          // Both invariants at once: the right label, and nothing belonging to
          // anyone else.
          return filtered.every(
            (prediction) =>
              prediction.label === filterLabel &&
              (scope.kind === "all" || prediction.userId === scope.userId),
          );
        },
      ),
      { numRuns: 200 },
    );
  });
});

describe("Property: the distribution matches the stored frequencies exactly", () => {
  it("holds for any sequence of labels", async () => {
    await fc.assert(
      fc.asyncProperty(fc.array(labelArb, { minLength: 0, maxLength: 100 }), async (labels) => {
        const subject = new InMemoryPredictionStore();
        for (const [index, label] of labels.entries()) {
          await subject.add(makePrediction({ id: `p${index}`, label }));
        }

        const distribution = await subject.getLabelDistribution(ALL);
        const expected: Record<string, number> = {};
        for (const label of labels) expected[label] = (expected[label] ?? 0) + 1;

        // Compared in both directions, so a label present in one and absent
        // from the other fails rather than being skipped.
        const keys = new Set([...Object.keys(distribution), ...Object.keys(expected)]);
        for (const key of keys) {
          if ((distribution[key] ?? 0) !== (expected[key] ?? 0)) return false;
        }
        return true;
      }),
      { numRuns: 200 },
    );
  });
});
