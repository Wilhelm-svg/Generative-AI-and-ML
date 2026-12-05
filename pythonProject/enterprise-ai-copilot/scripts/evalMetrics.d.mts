/** Types for evalMetrics.mjs, so the unit test is type-checked. */

export interface RetrievedChunkRef {
  documentId: string | null;
  documentName?: string;
}

export interface DocumentScore {
  hits: number;
  precision: number;
  recall: number;
}

export type UnansweredOutcome = "refused" | "declined" | "hallucinated" | "answered" | "unjudged";

export interface JudgeVerdict {
  judged: boolean;
  hallucinated: boolean | null;
}

export function distinct<T>(values: T[]): T[];
export function topKDocuments(chunks: RetrievedChunkRef[], k: number): (string | null)[];
export function scoreDocuments(returned: unknown[], relevant: unknown[]): DocumentScore;
export function retrievalScore(
  retrievedChunks: RetrievedChunkRef[],
  relevantDocumentIds: string[],
  k: number,
): DocumentScore;
export function citationScore(
  citations: { documentName: string }[],
  relevantNames: string[],
): DocumentScore;
export function chunkPrecision(
  retrievedChunks: RetrievedChunkRef[],
  relevantDocumentIds: string[],
  k: number,
): number;
export function mean(values: number[]): number;
export function classifyUnanswerable(
  response: { refused?: boolean; citations: unknown[] },
  verdict?: JudgeVerdict,
): UnansweredOutcome;
export function isCorrectOutcome(outcome: UnansweredOutcome): boolean;
export function judgeCoverage(judged: number, expected: number): number;
export function pollForJudgedRows(options: {
  fetchEval: () => Promise<{ evaluation?: { total_evals?: number | string } }>;
  expected: number;
  timeoutMs: number;
  intervalMs: number;
  sleep?: (ms: number) => Promise<void>;
  now?: () => number;
}): Promise<{
  latest: { evaluation?: { total_evals?: number | string } };
  polls: number;
  timedOut: boolean;
}>;
export function coverageGateFailure(
  coverage: number,
  minCoverage: number,
  judged: number,
  expected: number,
): string | null;
