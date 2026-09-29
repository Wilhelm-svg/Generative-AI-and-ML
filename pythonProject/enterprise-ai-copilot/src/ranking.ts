/**
 * Ranking primitives for hybrid retrieval.
 *
 * Postgres does the heavy lifting in production (pgvector for cosine distance,
 * `ts_rank` for the keyword leg), but these pure implementations are used for
 * in-process reranking and are the unit under test for the ranking maths.
 */

export interface RankedItem {
  id: string;
  score: number;
}

/**
 * Cosine similarity of two equal-length vectors, in [-1, 1].
 * Returns 0 when either vector is all zeros (undefined direction).
 */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Cannot compare vectors of different lengths (${a.length} vs ${b.length})`);
  }

  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  const denominator = Math.sqrt(normA) * Math.sqrt(normB);
  if (denominator === 0) return 0;

  // Cosine similarity is mathematically bounded by [-1, 1], but the squaring
  // above loses precision badly for very small components, and the ratio can
  // come out slightly outside the range. Callers treat `1 - similarity` as a
  // distance, so an unclamped 1.0000000004 becomes a negative distance and
  // sorts ahead of a perfect match. Clamping keeps the contract the name implies.
  return Math.min(1, Math.max(-1, dot / denominator));
}

const BM25_K1 = 1.5; // term-frequency saturation
const BM25_B = 0.75; // document-length normalisation

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
}

/**
 * Okapi BM25 score of one document against a query.
 *
 * Document frequency is counted over whole tokens. Matching on raw substrings
 * (the previous behaviour) inflates df — "cat" would match "concatenate" — which
 * depresses idf and flattens the ranking.
 */
export function bm25Score(
  query: string,
  document: string,
  corpus: readonly string[],
  k1 = BM25_K1,
  b = BM25_B,
): number {
  const queryTerms = tokenize(query);
  if (queryTerms.length === 0 || corpus.length === 0) return 0;

  const documentTerms = tokenize(document);
  const documentLength = documentTerms.length;
  if (documentLength === 0) return 0;

  const corpusTokens = corpus.map((entry) => tokenize(entry));
  const averageLength =
    corpusTokens.reduce((total, tokens) => total + tokens.length, 0) / corpusTokens.length;
  if (averageLength === 0) return 0;

  let score = 0;
  for (const term of queryTerms) {
    let termFrequency = 0;
    for (const token of documentTerms) if (token === term) termFrequency++;
    if (termFrequency === 0) continue;

    let documentFrequency = 0;
    for (const tokens of corpusTokens) if (tokens.includes(term)) documentFrequency++;

    const idf = Math.log(
      (corpusTokens.length - documentFrequency + 0.5) / (documentFrequency + 0.5) + 1,
    );
    const numerator = termFrequency * (k1 + 1);
    const denominator = termFrequency + k1 * (1 - b + b * (documentLength / averageLength));

    score += idf * (numerator / denominator);
  }

  return score;
}

/** Default RRF damping constant, from the original Cormack et al. paper. */
export const RRF_K = 60;

/**
 * Reciprocal Rank Fusion.
 *
 * Merges ranked lists using position rather than score, which is what makes it
 * possible to combine cosine distance and `ts_rank` — two scores on completely
 * different scales — without calibrating either. Items appearing in several
 * lists accumulate their contributions and rise to the top.
 */
export function reciprocalRankFusion(
  rankings: readonly (readonly RankedItem[])[],
  k = RRF_K,
): RankedItem[] {
  const fused = new Map<string, number>();

  for (const ranking of rankings) {
    ranking.forEach((item, index) => {
      fused.set(item.id, (fused.get(item.id) ?? 0) + 1 / (k + index + 1));
    });
  }

  return [...fused.entries()]
    .map(([id, score]) => ({ id, score }))
    .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}
