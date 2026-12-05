/**
 * Pure metric functions for scripts/evaluate.mjs.
 *
 * Kept out of the harness so they can be unit-tested on synthetic inputs
 * (src/evalMetrics.test.ts): the harness itself needs a live model and a
 * database, and a metric that is only ever run against a live system is a metric
 * nobody has checked.
 *
 * Two families, deliberately named apart:
 *
 *   retrieval  what the retriever returned, scored over document ids taken from
 *              the admin-only `retrieved` field of /chat
 *   citation   what the model chose to cite, scored over document names from
 *              `citations`
 *
 * The first harness had one "precision" that divided distinct cited documents by
 * the number of cited *chunks*. A document cited through three chunks counted as
 * one hit in a denominator of three, so multi-chunk citations lowered precision
 * for no reason, and "recall@5" measured what the model cited rather than what
 * was retrieved. Both are fixed by naming what is being counted.
 */

/** Distinct values, first occurrence order. */
export const distinct = (values) => [...new Set(values)];

/**
 * Distinct documents, in rank order, among the first `k` retrieved chunks.
 * `chunks` is the `retrieved` array, one entry per chunk.
 */
export const topKDocuments = (chunks, k) => distinct(chunks.slice(0, k).map((c) => c.documentId));

/**
 * Document-level precision and recall of a returned set against a relevant set.
 *
 * Precision is relevant distinct documents over distinct documents returned, so a
 * document that arrives as three chunks is one document, not three. Nothing
 * returned scores 0 precision rather than dividing by zero. An empty `relevant`
 * set has no recall to measure and scores 0; the harness never passes one, since
 * unanswerable queries are scored separately.
 */
export function scoreDocuments(returned, relevant) {
  const returnedIds = distinct(returned);
  const relevantIds = distinct(relevant);
  const hits = returnedIds.filter((id) => relevantIds.includes(id)).length;
  return {
    hits,
    precision: returnedIds.length === 0 ? 0 : hits / returnedIds.length,
    recall: relevantIds.length === 0 ? 0 : hits / relevantIds.length,
  };
}

/** Retrieval: over the document ids of the first `k` retrieved chunks. */
export function retrievalScore(retrievedChunks, relevantDocumentIds, k) {
  return scoreDocuments(topKDocuments(retrievedChunks, k), relevantDocumentIds);
}

/** Citation: over the distinct document names the model cited. */
export function citationScore(citations, relevantNames) {
  return scoreDocuments(
    citations.map((c) => c.documentName),
    relevantNames,
  );
}

/**
 * Share of retrieved chunks (not documents) that come from a relevant document.
 * Reported next to the document figures because a retriever that fills its five
 * slots with one relevant document and four chunks of noise is not the same as
 * one that returns five relevant chunks, and the document-level figure hides it.
 */
export function chunkPrecision(retrievedChunks, relevantDocumentIds, k) {
  const top = retrievedChunks.slice(0, k);
  if (top.length === 0) return 0;
  return top.filter((c) => relevantDocumentIds.includes(c.documentId)).length / top.length;
}

export const mean = (values) =>
  values.length === 0 ? 0 : values.reduce((a, b) => a + b, 0) / values.length;

/**
 * How an unanswerable query was handled.
 *
 *   refused       the service declined (`refused: true`): nothing was retrieved
 *   declined      the model wrote an answer, cited nothing, and the judge found
 *                 it consistent with what was retrieved (it said it didn't know)
 *   hallucinated  the judge found the answer unsupported by what was retrieved,
 *                 cited or not
 *   answered      the model answered with citations and the judge did not object
 *   unjudged      the model answered and no verdict exists for it
 *
 * Only `refused` and `declined` are correct. The first harness counted "no
 * citations" as a refusal, which scored a confident, uncited hallucination as one.
 *
 * @param response  the /chat response
 * @param verdict   the matching /eval row (`{ judged, hallucinated }`), if any
 */
export function classifyUnanswerable(response, verdict) {
  if (response.refused === true) return "refused";
  if (verdict?.judged !== true || verdict.hallucinated === null) return "unjudged";
  if (verdict.hallucinated === true) return "hallucinated";
  return response.citations.length === 0 ? "declined" : "answered";
}

export const isCorrectOutcome = (outcome) => outcome === "refused" || outcome === "declined";

/** Judged rows over rows that should exist; 1 when nothing was expected. */
export const judgeCoverage = (judged, expected) =>
  expected <= 0 ? 1 : Math.min(1, judged / expected);

/**
 * Wait for the service's detached judge calls to finish.
 *
 * The service scores each answer after replying, so the rows appear some time
 * later. A fixed sleep either wastes time or reads too early, and reading too
 * early looks like a quality number. This polls until `expected` rows exist (a
 * failed judge call still writes a row, with NULL scores) or the deadline passes.
 * It always reads at least once, and reports `timedOut` so the caller can say the
 * figures are partial instead of presenting them as complete.
 *
 * @param fetchEval  () => Promise<{ evaluation: { total_evals: number|string } }>
 */
export async function pollForJudgedRows({
  fetchEval,
  expected,
  timeoutMs,
  intervalMs,
  sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
  now = () => Date.now(),
}) {
  const deadline = now() + timeoutMs;
  let polls = 0;

  for (;;) {
    const latest = await fetchEval();
    polls += 1;
    if (Number(latest.evaluation?.total_evals ?? 0) >= expected) {
      return { latest, polls, timedOut: false };
    }
    if (now() >= deadline) return { latest, polls, timedOut: true };
    await sleep(intervalMs);
  }
}

/** A gate message if coverage is below the floor, otherwise null. */
export function coverageGateFailure(coverage, minCoverage, judged, expected) {
  if (coverage >= minCoverage) return null;
  return (
    `judge coverage ${(coverage * 100).toFixed(1)}% (${judged}/${expected}) < ` +
    `${(minCoverage * 100).toFixed(1)}%: the judge scores are too incomplete to gate on`
  );
}
