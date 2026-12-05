/**
 * Recomputes the served model's identity from its parameters.
 *
 * The TypeScript half of `model_hash` in train_model.py, and it must stay byte
 * for byte identical to it:
 *
 *     UTF-8( JSON(featureNames) ) || 0x0A
 *     || float64-LE(weights) || float64-LE(intercept)
 *     || float64-LE(means)   || float64-LE(stds)
 *     || float64-LE(threshold)
 *
 * Raw IEEE-754 bytes rather than decimal text, because Python and JavaScript
 * print some doubles differently (`1e-05` against `0.00001`) while agreeing on
 * their bits. Python's `json.dumps(..., separators=(",", ":"), ensure_ascii=True)`
 * and `JSON.stringify` agree on an array of ASCII strings.
 *
 * `scripts/evaluate.mjs` compares the result against `MODEL_HASH` and against
 * the holdout fixture's provenance, so an engine whose weights were edited, or a
 * fixture exported for another model, fails the evaluation.
 */

import { createHash } from "node:crypto";

export interface ModelParameters {
  featureNames: string[];
  weights: number[];
  intercept: number;
  means: number[];
  stds: number[];
  threshold: number;
}

export function computeModelHash(params: ModelParameters): string {
  const values = [
    ...params.weights,
    params.intercept,
    ...params.means,
    ...params.stds,
    params.threshold,
  ];
  const numbers = Buffer.alloc(values.length * 8);
  values.forEach((value, index) => numbers.writeDoubleLE(value, index * 8));
  return createHash("sha256")
    .update(Buffer.from(JSON.stringify(params.featureNames) + "\n", "utf-8"))
    .update(numbers)
    .digest("hex");
}
