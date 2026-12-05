/**
 * Core type definitions for the AI Decision System.
 */

import type { ChurnLabel } from "./engine.js";

/** A single input data row submitted for prediction. */
export interface InputRecord {
  id: string;
  fields: Record<string, number | string>;
}

/** A single feature's contribution to a prediction. */
export interface FeatureContribution {
  feature: string;
  impact: "positive" | "negative";
  magnitude: number;
}

/**
 * How long until this customer is likely to churn.
 *
 * Derived from the Kaplan-Meier survival table in `engine.ts`. This was
 * computed by `estimateTimeToChurn`, which was exported and never called by any
 * route — so the survival table was dead weight at runtime while the root
 * README advertised "WHEN they churn" as a feature of the service.
 *
 * It is returned but deliberately **not persisted**: the `predictions` table
 * has no column for it, and widening the schema for a value that is a pure
 * function of `input_features` would store a derived figure that could silently
 * disagree with the table it came from.
 */
export interface TimeToChurnEstimate {
  medianMonths: number;
  rangeMonths: [number, number];
  confidence: "low" | "medium" | "high";
}

/** Response returned by the prediction engine. */
export interface PredictionResponse {
  id: string;
  label: ChurnLabel;
  /** P(churn), 0–1, whichever label was returned. */
  churnProbability: number;
  /**
   * The same value as `churnProbability`, kept for backward compatibility. It
   * is NOT the probability of `label`: for "No Churn" that is 1 − confidence.
   */
  confidence: number;
  explanation: FeatureContribution[]; // up to 3
  recommendation: string;
  timeToChurn: TimeToChurnEstimate;
  modelVersion: string;
}

/** A prediction record as stored in the prediction store. */
export interface StoredPrediction {
  id: string;
  /**
   * The subject that submitted it, for tenant scoping.
   *
   * Null only for rows written before `predictions.user_id` existed, which are
   * visible to `admin` alone.
   */
  userId: string | null;
  timestamp: string;
  input: Record<string, unknown>;
  label: ChurnLabel;
  /** P(churn) at prediction time, for both labels (`predictions.confidence`). */
  confidence: number;
  explanation: FeatureContribution[];
  recommendation: string;
  /**
   * Which model produced this decision.
   *
   * `predictions.model_version` existed in the schema from the beginning and
   * nothing ever wrote it, so every stored row was anonymous as to its origin.
   * A decision you cannot attribute to a model version is a decision you cannot
   * audit or reproduce.
   */
  modelVersion: string;
}

/** Aggregate counts over the stored predictions, used by `/status`. */
export interface PredictionStats {
  total: number;
  churn: number;
  noChurn: number;
  avgConfidence: number | null;
}

/** Validation failure detail returned inside the shared error envelope. */
export interface ValidationError {
  error: "MISSING_FIELDS";
  missing: string[];
}

/** A plain-language insight derived from prediction patterns. */
export interface Insight {
  statement: string;
}
