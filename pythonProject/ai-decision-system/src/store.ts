/**
 * The prediction-store contract, and the in-memory implementation of it.
 *
 * The interface is declared explicitly rather than left as a structural
 * coincidence between two classes, which matters here more than it usually
 * would: the two stores had already drifted. `PgPredictionStore` had a
 * `getStats` method and `InMemoryPredictionStore` did not, so any route calling
 * it would have worked against Postgres and thrown against memory. Neither
 * class declared an interface, so nothing checked. Both now implement
 * `PredictionStore` and `tsc` fails if either falls behind.
 *
 * The in-memory store is for tests and for local runs without a database. It
 * deliberately mirrors the Postgres semantics — insert conflict handling and
 * result ordering included — because a fallback that behaves differently from
 * the real thing is how a bug reaches production having passed every test.
 */

import type { PredictionStats, StoredPrediction } from "./types.js";
import { CHURN, NO_CHURN } from "./engine.js";

/**
 * Whose predictions a read may see.
 *
 * Reads take this rather than offering an unscoped variant, so forgetting to
 * scope a query is a type error rather than a cross-tenant data leak. `all` is
 * reachable only for the `admin` role.
 */
export type OwnerScope = { kind: "all" } | { kind: "own"; userId: string };

/**
 * Where a page starts: strictly after this row in `(timestamp, id)` order.
 *
 * `id` breaks ties between rows sharing a `created_at`. Without it a page
 * boundary inside a tie either repeats or skips rows, depending on which side
 * the cursor lands.
 */
export interface PageCursor {
  timestamp: string;
  id: string;
}

export interface PredictionStore {
  add(prediction: StoredPrediction): Promise<void>;
  /**
   * Up to `limit` rows, newest first, ordered by `(created_at, prediction_id)`
   * descending and starting strictly after `after` when given. Both stores
   * implement the same order, so a cursor means the same thing in either.
   */
  getPage(
    scope: OwnerScope,
    limit: number,
    after?: PageCursor,
    label?: string,
  ): Promise<StoredPrediction[]>;
  getAll(scope: OwnerScope): Promise<StoredPrediction[]>;
  getById(id: string, scope: OwnerScope): Promise<StoredPrediction | undefined>;
  getByLabel(label: string, scope: OwnerScope): Promise<StoredPrediction[]>;
  getLabelDistribution(scope: OwnerScope): Promise<Record<string, number>>;
  getStats(scope: OwnerScope): Promise<PredictionStats>;
}

/** Whether a stored row is visible under a scope. */
function visible(prediction: StoredPrediction, scope: OwnerScope): boolean {
  return scope.kind === "all" || prediction.userId === scope.userId;
}

export class InMemoryPredictionStore implements PredictionStore {
  private predictions: StoredPrediction[] = [];

  async add(prediction: StoredPrediction): Promise<void> {
    // Mirrors the Postgres `ON CONFLICT (prediction_id) DO NOTHING`. Without
    // it, re-submitting an id behaved differently depending on which store was
    // configured — and the tests only ever exercised this one.
    if (this.predictions.some((existing) => existing.id === prediction.id)) return;
    this.predictions.push(prediction);
  }

  async getPage(
    scope: OwnerScope,
    limit: number,
    after?: PageCursor,
    label?: string,
  ): Promise<StoredPrediction[]> {
    // Compared as instants and then as plain code units, to match the SQL's
    // `created_at` and `prediction_id COLLATE "C"`. Comparing the ISO strings
    // directly would order two spellings of one instant differently.
    const compare = (a: PageCursor, b: PageCursor): number =>
      Date.parse(b.timestamp) - Date.parse(a.timestamp) || (a.id < b.id ? 1 : a.id > b.id ? -1 : 0);
    return this.visibleRows(scope)
      .filter((prediction) => label === undefined || prediction.label === label)
      .sort(compare)
      .filter((prediction) => !after || compare(after, prediction) < 0)
      .slice(0, limit);
  }

  async getAll(scope: OwnerScope): Promise<StoredPrediction[]> {
    // Newest first, matching `ORDER BY created_at DESC`. The previous version
    // returned insertion order, so `/predictions` was oldest-first in memory
    // and newest-first against a database.
    return this.visibleRows(scope);
  }

  async getById(id: string, scope: OwnerScope): Promise<StoredPrediction | undefined> {
    const found = this.predictions.find((prediction) => prediction.id === id);
    // Someone else's row reads as absent, not forbidden, so the endpoint cannot
    // be used to discover which ids exist.
    return found && visible(found, scope) ? found : undefined;
  }

  async getByLabel(label: string, scope: OwnerScope): Promise<StoredPrediction[]> {
    return this.visibleRows(scope).filter((prediction) => prediction.label === label);
  }

  async getLabelDistribution(scope: OwnerScope): Promise<Record<string, number>> {
    const distribution: Record<string, number> = {};
    for (const prediction of this.visibleRows(scope)) {
      distribution[prediction.label] = (distribution[prediction.label] ?? 0) + 1;
    }
    return distribution;
  }

  async getStats(scope: OwnerScope): Promise<PredictionStats> {
    const rows = this.visibleRows(scope);
    if (rows.length === 0) {
      return { total: 0, churn: 0, noChurn: 0, avgConfidence: null };
    }
    return {
      total: rows.length,
      churn: rows.filter((prediction) => prediction.label === CHURN).length,
      noChurn: rows.filter((prediction) => prediction.label === NO_CHURN).length,
      avgConfidence: rows.reduce((sum, prediction) => sum + prediction.confidence, 0) / rows.length,
    };
  }

  private visibleRows(scope: OwnerScope): StoredPrediction[] {
    return [...this.predictions].reverse().filter((prediction) => visible(prediction, scope));
  }
}
