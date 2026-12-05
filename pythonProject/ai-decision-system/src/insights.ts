/**
 * Insight generator — derives plain-language insights from stored predictions
 */

import type { StoredPrediction, Insight } from "./types.js";
import { CHURN } from "./engine.js";

const INSIGHTS_THRESHOLD = 10;
/**
 * How many of the most recent predictions `/insights` reads.
 *
 * It loaded the whole table, so an admin's request grew with every prediction
 * ever stored. Insights describe recent behaviour, so a fixed window loses
 * little, and the response reports it as `recordsWindow` so a caller can tell a
 * windowed answer from a complete one.
 */
export const INSIGHTS_WINDOW = 1000;

/**
 * Churn probability at or above which a churn prediction is called high-risk.
 *
 * `StoredPrediction.confidence` is P(churn) for every row, including "No
 * Churn" rows — it is not the probability of the stored label. The insights
 * below therefore describe it as a churn probability. They used to call it
 * "confidence", so an average over mostly-"No Churn" rows read as "the model
 * is 25% confident" when it meant "the average customer has a 25% churn
 * probability".
 *
 * Unchanged at 0.75, but it now means what it says, and that is worth recording
 * because the same constant used to mean something weaker.
 *
 * The exported model was previously fitted with `class_weight="balanced"`, which
 * is equivalent to fitting on a 50/50 dataset and inflates every probability
 * relative to the true 26.5% base rate. `scripts/evaluate.mjs` measured the
 * consequence: predictions in the 0.7–0.8 band churned at 52%. So this cut-off
 * described a customer as high-confidence churn when the observed rate was
 * nowhere near 0.75, and it fired often because the scores were pushed upward.
 *
 * The model now ships unweighted, so a score of 0.75 is an estimate of a 75%
 * chance of leaving. The cut-off therefore fires *less* often — which is the
 * correct behaviour, not a regression. Genuinely high-confidence churn is rare,
 * and an insight that fired on half the population was not identifying anything.
 *
 * Kept as an absolute probability rather than tied to `decisionThreshold()` on
 * purpose: "we estimate a 3-in-4 chance this customer leaves" is a statement a
 * retention team can act on, where "well above our operating point" is a
 * statement about our configuration.
 */
const HIGH_CONFIDENCE = 0.75;

/**
 * Generate at least 3 plain-language insights from stored predictions.
 * Returns an empty array when fewer than INSIGHTS_THRESHOLD predictions exist.
 */
export function generateInsights(predictions: StoredPrediction[]): Insight[] {
  if (predictions.length < INSIGHTS_THRESHOLD) {
    return [];
  }

  const insights: Insight[] = [];
  const total = predictions.length;

  // --- Insight 1: Label distribution ---
  const labelCounts: Record<string, number> = {};
  for (const p of predictions) {
    labelCounts[p.label] = (labelCounts[p.label] ?? 0) + 1;
  }
  const topLabel = Object.entries(labelCounts).sort((a, b) => b[1] - a[1])[0];
  if (topLabel) {
    const pct = Math.round((topLabel[1] / total) * 100);
    insights.push({
      statement: `${pct}% of submitted records were classified as "${topLabel[0]}" (${topLabel[1]} of ${total} records).`,
    });
  }

  // --- Insight 2: Average churn probability ---
  const validProbabilities = predictions.filter(
    (p) => typeof p.confidence === "number" && !isNaN(p.confidence),
  );
  if (validProbabilities.length > 0) {
    const avgChurnProbability =
      validProbabilities.reduce((sum, p) => sum + p.confidence, 0) / validProbabilities.length;
    insights.push({
      statement: `Average predicted churn probability across all records is ${(avgChurnProbability * 100).toFixed(1)}%.`,
    });
  }

  // --- Insight 3: Most common top feature ---
  const featureCounts: Record<string, number> = {};
  for (const p of predictions) {
    const top = p.explanation[0]?.feature;
    if (top) featureCounts[top] = (featureCounts[top] ?? 0) + 1;
  }
  const topFeatureEntry = Object.entries(featureCounts).sort((a, b) => b[1] - a[1])[0];
  if (topFeatureEntry) {
    const pct = Math.round((topFeatureEntry[1] / total) * 100);
    insights.push({
      statement: `"${topFeatureEntry[0]}" is the most influential feature in ${pct}% of predictions.`,
    });
  }

  // --- Insight 4: High churn-probability rate ---
  //
  // This filtered on the string "churn". The engine only ever emits "Churn",
  // so the comparison was false for every record ever produced and this insight
  // could not fire on real data — a dead branch that looked like a feature. The
  // label now comes from `engine.ts`, which is the only place the vocabulary is
  // defined, so the comparison cannot drift away from the producer again.
  const highConfidenceChurn = predictions.filter(
    (p) => p.label === CHURN && p.confidence >= HIGH_CONFIDENCE,
  );
  if (highConfidenceChurn.length > 0) {
    const pct = Math.round((highConfidenceChurn.length / total) * 100);
    insights.push({
      statement: `${pct}% of records show high churn risk (churn probability ≥ ${Math.round(
        HIGH_CONFIDENCE * 100,
      )}%).`,
    });
  }

  return insights;
}
